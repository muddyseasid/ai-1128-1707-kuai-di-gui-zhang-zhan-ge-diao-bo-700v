from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

from .locker_scans.service import load_compartment_scan_packet
from .receipt_cutoffs.contracts import ScanRevisionWindow
from .receipt_cutoffs.service import trace_scan_revision, reconstruct_compartment_scan_history
from .receipt_cutoffs.borrowing import plan_receipt_borrowing
from .parcel_signals.service import describe_slot_occupancy_inputs, explain_indicators
from .dwell_neighbors.service import fit, estimate_compartment_scan
from .locker_replay.service import replay_spillover_sheet, review_slot_occupancy
from .locker_replay.banks import check_bank_receipt_pools
from .transfer_cells.contracts import SpilloverSheetCapacity
from .transfer_cells.service import prepare_spillover_sheet, propose_spillover_sheet_line
from .locker_balance.service import compare, districts, spillover_sheet_physical_readout, balance_spillover_sheet, large_parcel_replay_regressions
from .parcel_handoff.export import digest
from .settings import AREA_LIMIT, CHANNELS, CHANNEL_LIMITS, DEFAULT_BUDGET, SIGNALS, TARGET_NAME
from .settings import EVALUATION_END, FREEZE, VALIDATION_START, EMBARGO_HOURS, MODEL_LABEL, CAPACITY_LABEL, FIRST_SHIFT_DISPATCH_CUTOFF, LARGE_PARCEL_LITRES

ROOT = Path(__file__).resolve().parents[2]


class SpilloverSheetDesk:
    def __init__(self, records=ROOT / 'sample_data', scan_revision_window=None):
        self.scan_revision_window = scan_revision_window or ScanRevisionWindow(VALIDATION_START, EVALUATION_END, FREEZE, EMBARGO_HOURS, FIRST_SHIFT_DISPATCH_CUTOFF)
        self.compartment_scan_intake, pickup_confirmations, self.pickup_confirmation_rejections = load_compartment_scan_packet(records)
        self.compartment_scan_population = reconstruct_compartment_scan_history(self.compartment_scan_intake.records, pickup_confirmations, self.scan_revision_window)
        self.slot_occupancy_model = fit(self.compartment_scan_population.slot_occupancy_training)
        self.compartment_check_report = replay_spillover_sheet(self.slot_occupancy_model, self.compartment_scan_population.compartment_check_holdout)
        self.receipt_pools = plan_receipt_borrowing(self.compartment_scan_population)
        self.bank_checks = check_bank_receipt_pools(self.receipt_pools)
        self.bank_models = {bank: check.slot_occupancy_estimator for bank, check in self.bank_checks.items() if check.slot_occupancy_estimator is not None}
        self.active_compartment_scans = {row.key: row for row in self.compartment_scan_population.active_compartment_scans}
        self.slot_occupancys = {key: estimate_compartment_scan(self.bank_model_for(compartment_scan), compartment_scan, attribution=True)
                                for key, compartment_scan in self.active_compartment_scans.items()}
        self.forecasts = {key: review_slot_occupancy(self.active_compartment_scans[key], slot_occupancy, self.compartment_check_report,
                                                     self.bank_checks.get(self.active_compartment_scans[key].locker_bank))
                          for key, slot_occupancy in self.slot_occupancys.items()}
        self.replay_regressions = lru_cache(maxsize=16)(self._replay_regressions)
        self.replay = lru_cache(maxsize=16)(self._replay)

    def bank_model_for(self, compartment_scan):
        return self.bank_models.get(compartment_scan.locker_bank, self.slot_occupancy_model)

    def _replay(self, budget):
        return compare(self.slot_occupancy_model, self.compartment_check_report, self.compartment_scan_population.compartment_check_holdout,
                       self.spillover_sheet_capacity(budget), bank_models=self.bank_models, bank_checks=self.bank_checks).json()

    def _replay_regressions(self, budget):
        return large_parcel_replay_regressions(self.slot_occupancy_model, self.compartment_check_report,
                                               self.compartment_scan_population.compartment_check_holdout, self.spillover_sheet_capacity(budget),
                                               bank_models=self.bank_models, bank_checks=self.bank_checks)

    def replay_guard(self, budget=DEFAULT_BUDGET):
        return self.replay_regressions(budget)

    def bank_trust(self):
        return {bank: check.summary() for bank, check in self.bank_checks.items()}

    def receipt_borrowing(self):
        return {bank: pool.summary() for bank, pool in self.receipt_pools.items()}

    def spillover_sheet_capacity(self, budget):
        if not isinstance(budget, int) or not 0 <= budget <= 150:
            raise ValueError('budget_out_of_range')
        return SpilloverSheetCapacity(budget, CHANNEL_LIMITS, AREA_LIMIT)

    def spillover_sheet(self, budget=DEFAULT_BUDGET):
        spillover_sheet_capacity = self.spillover_sheet_capacity(budget)
        regressed = set(self.replay_guard(budget)['review_cohorts'])
        spillover_sheet = prepare_spillover_sheet(self.plan_candidates(budget), spillover_sheet_capacity)
        audit = balance_spillover_sheet(spillover_sheet, spillover_sheet_capacity)
        rows = []
        for item in spillover_sheet.rows:
            key = item.propose_spillover_sheet_line.key
            rows.append({**item.compartment_scan_reference(), **self.forecasts[key].serialize(),
                         'revision': self.active_compartment_scans[key].scanner_revision, 'impact': self.active_compartment_scans[key].pickup_rank,
                         'bank': self.active_compartment_scans[key].locker_bank,
                         'review_evidence': self.review_evidence(key, regressed),
                         'operational_evidence': spillover_sheet_physical_readout(self.active_compartment_scans[key], self.forecasts[key].chosen, item, self.bank_model_for(self.active_compartment_scans[key]).compartment_scan_reference)})
        return {'budget': budget, 'freeze': self.scan_revision_window.scan_revision_frozen_at.isoformat(), 'audit': audit,
                'model_validated': self.compartment_check_report.usable, 'rows': rows, 'districts': districts(spillover_sheet),
                'receipt_policy': self.receipt_borrowing(), 'bank_trust': self.bank_trust()}

    def plan_candidates(self, budget=DEFAULT_BUDGET):
        regressed = set(self.replay_guard(budget)['review_cohorts'])
        return [propose_spillover_sheet_line(row, self.forecasts[key], self.scan_revision_window.scan_revision_frozen_at,
                                             pending_review=self._pending_review(row, self.forecasts[key], regressed))
                for key, row in self.active_compartment_scans.items()]

    def _pending_review(self, compartment_scan, forecast, regressed):
        """回放比现行派法漏掉更多长占大件时，该类大件单转待核。"""
        return compartment_scan.pickup_class in regressed and forecast is not None and self._requires_large_slot(compartment_scan)

    @staticmethod
    def _requires_large_slot(compartment_scan):
        volume = compartment_scan.values[1]
        return volume is not None and volume > LARGE_PARCEL_LITRES

    def review_evidence(self, key, regressed=None):
        """入选与待核的业务依据：柜点回执来源、可信区间、回放大件对比。"""
        row = self.active_compartment_scans[key]
        forecast = self.forecasts[key]
        check = self.bank_checks.get(row.locker_bank)
        pool = self.receipt_pools.get(row.locker_bank)
        if regressed is None:
            regressed = set(self.replay_guard()['review_cohorts'])
        return {
            'bank': row.locker_bank,
            'receipt_source': None if pool is None else pool.decision,
            'donors': [] if pool is None else list(pool.donors),
            'late_receipts': 0 if pool is None else pool.late_receipts,
            'interval_trusted': forecast.interval_trusted,
            'interval': [round(forecast.lower, 4), round(forecast.upper, 4)],
            'trust_reason': None if check is None else check.reason,
            'replay_pending': row.pickup_class in regressed and self._requires_large_slot(row),
        }

    def pending_review_register(self, budget=DEFAULT_BUDGET):
        """待核清单：因柜点回执不可信或回放大件回归而未入选的单据。"""
        spillover_sheet = self.spillover_sheet(budget)
        rows = [{'key': item['key'], 'bank': item['bank'], 'cohort': item['cohort'], 'reason': item['reason'],
                 'evidence': item['review_evidence']}
                for item in spillover_sheet['rows'] if item['status'] == 'held' and item['reason'] in {'untrusted_interval', 'replay_regression'}]
        return {'budget': budget, 'rows': rows}

    def preview_spillover_sheet(self, budget=DEFAULT_BUDGET):
        spillover_sheet = self.spillover_sheet(budget)
        return {'plan': spillover_sheet, 'document': digest(spillover_sheet), 'backcheck': self.compartment_check_report.serialize(),
                'replay': self.replay(budget), 'replay_guard': self.replay_guard(budget),
                'dataset': self.compartment_scan_population.counts(),
                'model': MODEL_LABEL, 'capacity_label': CAPACITY_LABEL, 'target': TARGET_NAME, 'channels': CHANNELS}

    def survey(self):
        return {'counts': self.compartment_scan_population.counts(), 'retries': self.compartment_scan_intake.compartment_scan_retries,
                'rejected': [asdict(entry) for entry in self.compartment_scan_intake.compartment_scan_rejections],
                'invalid_receipts': [asdict(entry) for entry in self.pickup_confirmation_rejections]}

    def detail(self, key):
        if key not in self.active_compartment_scans:
            evidence = trace_scan_revision(self.compartment_scan_population, key)
            return {'key': key, 'evidence': evidence} if evidence else None
        row = self.active_compartment_scans[key]
        measurements = {label: value for (_, label, *_), value in zip(SIGNALS, row.values, strict=True)}
        model = self.bank_model_for(row)
        return {'key': key, 'area': row.locker_bank, 'cohort': row.pickup_class, 'due_at': row.swap_closes.isoformat(),
                'evidence': trace_scan_revision(self.compartment_scan_population, key), 'measurements': measurements,
                'indicators': explain_indicators(model.compartment_scan_reference, row),
                'estimator': self.slot_occupancys[key].display(), 'review': self.forecasts[key].serialize(),
                'receipt_source': self.review_evidence(key), 'bank_check': None if row.locker_bank not in self.bank_checks else self.bank_checks[row.locker_bank].summary()}

    def spillover_sheet_channel_audit(self):
        from .locker_balance.service import operations_readout
        choices = self.plan_candidates(DEFAULT_BUDGET)
        sheet = prepare_spillover_sheet(choices, self.spillover_sheet_capacity(DEFAULT_BUDGET))
        pickup_confirmation_outcomes = {key: slot_occupancy.value for key, slot_occupancy in self.slot_occupancys.items()}
        return operations_readout(sheet, pickup_confirmation_outcomes)

    def features(self):
        return describe_slot_occupancy_inputs(self.slot_occupancy_model.compartment_scan_reference)

    def slot_occupancy_stability(self, key):
        from .dwell_neighbors.service import slot_occupancy_sensitivity
        compartment_scan = self.active_compartment_scans.get(key)
        return slot_occupancy_sensitivity(self.bank_model_for(compartment_scan), compartment_scan) if compartment_scan else None

    def stamps(self, key):
        from .receipt_cutoffs.service import compartment_scan_offered_versions
        return compartment_scan_offered_versions(self.compartment_scan_population, self.compartment_scan_intake.records, key)

    def compartment_check_signal_summary(self):
        from .parcel_signals.service import drift_report
        from .locker_replay.service import compartment_check_register
        return {'population': drift_report(self.compartment_scan_population.slot_occupancy_training, self.active_compartment_scans.values()),
                'cohorts': compartment_check_register(self.active_compartment_scans.values(), self.slot_occupancys, self.compartment_check_report)}

    def alternatives(self, before, after):
        from .transfer_cells.service import scenario
        return scenario(self.plan_candidates(before), self.spillover_sheet_capacity(before), self.spillover_sheet_capacity(after))

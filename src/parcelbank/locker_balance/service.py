from itertools import groupby
from collections import Counter, defaultdict
from datetime import timedelta

from ..transfer_cells.contracts import SpilloverSheetCapacity
from ..transfer_cells.service import prepare_spillover_sheet, propose_spillover_sheet_line
from ..locker_replay.service import review_slot_occupancy as make_decision
from ..dwell_neighbors.service import estimate_compartment_scan_batch
from ..settings import EXPOSURE_LIMIT
from .accounting import slot_occupancy_observed_risk, balance_spillover_sheet, settle_spillover_sheet
from .contracts import Comparison, Readout


def is_long_dwell_large(candidate, observed_risk):
    """大格口长占件：占大格额度且实际占格达到高风险线。"""
    return candidate.spillover_sheet_resource_units[1] > 0 and observed_risk >= EXPOSURE_LIMIT


def _missed_long_large(sheet, pickup_confirmation_outcomes):
    missed = Counter()
    for row in sheet.rows:
        candidate = row.propose_spillover_sheet_line
        risk = slot_occupancy_observed_risk(pickup_confirmation_outcomes[candidate.key])
        if row.status != 'scheduled' and is_long_dwell_large(candidate, risk):
            missed[candidate.pickup_class] += 1
    return missed


def large_parcel_replay_regressions(slot_occupancy_fit, compartment_check_report, compartment_scan_history, spillover_sheet_capacity,
                                    bank_models=None, bank_checks=None):
    """同样大格额度下，回放比现行派法漏掉更多某类长占大件时列出该类。"""
    model_missed, baseline_missed, exposed = Counter(), Counter(), Counter()
    for trial, incumbent, pickup_confirmation_outcomes in spillover_sheet_replay_batches(
            slot_occupancy_fit, compartment_check_report, compartment_scan_history, spillover_sheet_capacity,
            bank_models=bank_models, bank_checks=bank_checks):
        model_missed.update(_missed_long_large(trial, pickup_confirmation_outcomes))
        baseline_missed.update(_missed_long_large(incumbent, pickup_confirmation_outcomes))
        for row in trial.rows:
            candidate = row.propose_spillover_sheet_line
            risk = slot_occupancy_observed_risk(pickup_confirmation_outcomes[candidate.key])
            if is_long_dwell_large(candidate, risk):
                exposed[candidate.pickup_class] += 1
    cohorts = []
    for cohort in sorted(exposed):
        if model_missed[cohort] > baseline_missed[cohort]:
            cohorts.append({'cohort': cohort, 'model_missed': model_missed[cohort],
                            'baseline_missed': baseline_missed[cohort],
                            'delta': model_missed[cohort] - baseline_missed[cohort],
                            'exposed': exposed[cohort]})
    return {'budget': spillover_sheet_capacity.total, 'cohorts': cohorts,
            'review_cohorts': [row['cohort'] for row in cohorts]}


def spillover_sheet_replay_shift(compartment_scan_observed):
    """末端站日与写字楼班。"""
    scan_revision_stamp = compartment_scan_observed.first_scan_at
    return (scan_revision_stamp.date(), compartment_scan_observed.pickup_class.endswith('写字楼柜'))


def spillover_sheet_replay_batches(slot_occupancy_fit, compartment_check_report, compartment_scan_history, spillover_sheet_capacity,
                                   bank_models=None, bank_checks=None):
    locker_transfer_log_history = sorted(compartment_scan_history, key=lambda item: (spillover_sheet_replay_shift(item.compartment_scan), item.compartment_scan.key))
    for _, segment in groupby(locker_transfer_log_history, key=lambda item: spillover_sheet_replay_shift(item.compartment_scan)):
        rows = list(segment)
        tickets = [sample.compartment_scan for sample in rows]
        forecasts = _replay_forecasts(slot_occupancy_fit, tickets, bank_models)
        locker_transfer_log_signed_at = max(ticket.route_received for ticket in tickets) + timedelta(minutes=2)
        first_pass, traditional = [], []
        pickup_confirmation_outcomes = {}
        for index, slot in enumerate(tickets):
            slot_occupancy = forecasts[index]
            bank_check = None if bank_checks is None else bank_checks.get(slot.locker_bank)
            approved = make_decision(slot, slot_occupancy, compartment_check_report, bank_check)
            first_pass.append(propose_spillover_sheet_line(slot, approved, locker_transfer_log_signed_at))
            traditional.append(propose_spillover_sheet_line(slot, approved, locker_transfer_log_signed_at, slot_occupancy_observed_risk(slot_occupancy.slot_occupancy_baseline)))
            pickup_confirmation_outcomes[slot.key] = rows[index].target
        trial, incumbent = [prepare_spillover_sheet(plan_set, spillover_sheet_capacity) for plan_set in (first_pass, traditional)]
        balance_spillover_sheet(trial, spillover_sheet_capacity)
        balance_spillover_sheet(incumbent, spillover_sheet_capacity)
        yield trial, incumbent, pickup_confirmation_outcomes


def _replay_forecasts(slot_occupancy_fit, tickets, bank_models):
    if not bank_models:
        return estimate_compartment_scan_batch(slot_occupancy_fit, tickets)
    by_bank = defaultdict(list)
    for index, ticket in enumerate(tickets):
        by_bank[ticket.locker_bank].append(index)
    result = [None] * len(tickets)
    for bank, indices in by_bank.items():
        model = bank_models.get(bank, slot_occupancy_fit)
        estimates = estimate_compartment_scan_batch(model, (tickets[index] for index in indices))
        for index, estimate in zip(indices, estimates, strict=True):
            result[index] = estimate
    return result


def _aggregate(readouts):
    compartment_scan_population = defaultdict(lambda: defaultdict(int))
    for sheet in readouts:
        for group, counters in sheet.per_group.items():
            for name, delta in counters.items():
                compartment_scan_population[group][name] += delta
    return Readout(sum(sheet.spillover_sheet_selected for sheet in readouts), sum(sheet.exposed for sheet in readouts),
                   sum(sheet.missed for sheet in readouts), sum(sheet.held_exposure for sheet in readouts),
                   round(sum(sheet.value for sheet in readouts), 4), {key: dict(value) for key, value in compartment_scan_population.items()})


def compare(slot_occupancy_fit, compartment_check_report, compartment_scan_history, spillover_sheet_capacity,
            bank_models=None, bank_checks=None):
    slot_occupancy_model, slot_occupancy_baseline, gained, lost = [], [], set(), set()
    for slot_occupancy, prior, outcome in spillover_sheet_replay_batches(
            slot_occupancy_fit, compartment_check_report, compartment_scan_history, spillover_sheet_capacity,
            bank_models=bank_models, bank_checks=bank_checks):
        slot_occupancy_model.append(settle_spillover_sheet(slot_occupancy, outcome))
        slot_occupancy_baseline.append(settle_spillover_sheet(prior, outcome))
        a = {row.propose_spillover_sheet_line.key for row in slot_occupancy.spillover_sheet_selected()}
        b = {row.propose_spillover_sheet_line.key for row in prior.spillover_sheet_selected()}
        gained.update(a - b)
        lost.update(b - a)
    return Comparison(_aggregate(slot_occupancy_model), _aggregate(slot_occupancy_baseline), tuple(sorted(lost)), tuple(sorted(gained)))


def districts(spillover_sheet):
    from .accounting import spillover_sheet_totals
    return spillover_sheet_totals(spillover_sheet)


def spillover_sheet_budget_curve(slot_occupancy_fit, compartment_check_report, compartment_scan_history, maximum=30, step=5,
                                 bank_models=None, bank_checks=None):
    if not 0 < maximum <= 150 or step < 1:
        raise ValueError('invalid_curve_range')
    curve = []
    for amount in range(0, maximum + 1, step):
        result = compare(slot_occupancy_fit, compartment_check_report, compartment_scan_history, SpilloverSheetCapacity(amount, tuple([amount * 3] * 3), 6),
                         bank_models=bank_models, bank_checks=bank_checks).json()
        curve.append({'budget': amount, 'selected': result['model']['selected'], 'exposed': result['model']['exposed'],
                      'missed': result['model']['missed'], 'value': result['model']['value'],
                      'delta': result['delta']})
    return curve


def operations_readout(spillover_sheet, pickup_confirmation_outcomes):
    from .audit import spillover_sheet_channel_summary, slot_occupancy_exposure_by_group, order_key
    accepted = spillover_sheet.spillover_sheet_selected()
    ordered = sorted(
        (order_key(row.propose_spillover_sheet_line.spillover_sheet_priority, row.propose_spillover_sheet_line.spillover_sheet_hours_left, row.propose_spillover_sheet_line.key) for row in accepted)
    )
    return {'channels': spillover_sheet_channel_summary(spillover_sheet), 'groups': slot_occupancy_exposure_by_group(spillover_sheet.rows, pickup_confirmation_outcomes),
            'first_scheduled': ordered[0][2] if ordered else None,
            'last_scheduled': ordered[-1][2] if ordered else None}


def spillover_sheet_physical_readout(compartment_scan, estimate, assignment, compartment_scan_reference):
    from .physical_cost import spillover_sheet_dispatch_evidence
    centers = tuple(scale.center for scale in compartment_scan_reference.compartment_scan_scales)
    return spillover_sheet_dispatch_evidence(compartment_scan, estimate, assignment.propose_spillover_sheet_line.spillover_sheet_resource_units, centers, assignment.status != 'held')

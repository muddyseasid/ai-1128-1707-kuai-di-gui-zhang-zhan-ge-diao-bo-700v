from dataclasses import replace
from datetime import timedelta

import pytest

from parcelbank.receipt_cutoffs.borrowing import plan_receipt_borrowing
from parcelbank.receipt_cutoffs.service import reconstruct_compartment_scan_history
from parcelbank.locker_replay.banks import check_bank_receipt_pools


def _population(pairs, window, pickup_confirmations=()):
    rows = [pair.compartment_scan for pair in pairs]
    return reconstruct_compartment_scan_history(rows, pickup_confirmations, window)


def test_first_shift_cutoff_marks_later_receipts_late(spillover_sheet_desk):
    window = spillover_sheet_desk.scan_revision_window
    pair = spillover_sheet_desk.compartment_scan_population.slot_occupancy_training[0]
    baseline = _population([pair], window, [pair.pickup_confirmation])
    assert baseline.slot_occupancy_training
    # 首班派单截止提前到回执到达之前：回执变为晚到，不参与训练。
    cutoff = pair.pickup_confirmation.route_received - timedelta(minutes=1)
    shift_window = replace(window, first_shift_dispatch_cutoff=cutoff)
    late = _population([pair], shift_window, [pair.pickup_confirmation])
    assert not late.slot_occupancy_training
    assert late.excluded.get('late_receipt') == 1
    assert late.late_receipts_by_bank.get(pair.compartment_scan.locker_bank) == 1


def test_first_shift_cutoff_also_removes_late_holdout_labels(spillover_sheet_desk):
    window = spillover_sheet_desk.scan_revision_window
    pair = spillover_sheet_desk.compartment_scan_population.compartment_check_holdout[0]
    assert _population([pair], window, [pair.pickup_confirmation]).compartment_check_holdout
    cutoff = pair.pickup_confirmation.route_received - timedelta(minutes=1)
    late = _population([pair], replace(window, first_shift_dispatch_cutoff=cutoff), [pair.pickup_confirmation])
    assert not late.compartment_check_holdout
    assert late.excluded.get('late_receipt') == 1


def test_holdout_cannot_reuse_a_training_package(spillover_sheet_desk):
    population = spillover_sheet_desk.compartment_scan_population
    trained = population.slot_occupancy_training[0]
    holdout = population.compartment_check_holdout[0]
    # 把同一个包裹同时放进训练窗和留出窗：回验侧必须剔除，只认训练没见过的包裹。
    forged_holdout = replace(holdout, compartment_scan=trained.compartment_scan)
    pool = plan_receipt_borrowing(population)[trained.compartment_scan.locker_bank]
    assert pool.decision != 'self_sufficient' or trained.compartment_scan.key not in {pair.compartment_scan.key for pair in pool.holdout}
    assert all(pair.compartment_scan.key not in {p.compartment_scan.key for p in pool.training} for pair in pool.holdout)
    # 直接把同号留出样本拼进池子，去重规则也会剔除。
    forged = replace(pool, own_holdout=(forged_holdout,))
    assert forged_holdout.compartment_scan.key in {p.compartment_scan.key for p in forged.training}
    assert forged_holdout.compartment_scan.key not in {pair.compartment_scan.key for pair in forged.holdout}


def test_borrow_only_compatible_neighbour_banks(spillover_sheet_desk):
    pools = plan_receipt_borrowing(spillover_sheet_desk.compartment_scan_population)
    for bank, pool in pools.items():
        if pool.decision == 'borrowed':
            assert pool.donors
            assert bank not in pool.donors
            for donor in pool.donors:
                assert donor.split('-', 1)[0] == bank.split('-', 1)[0]
                donor_reference = pools[donor].reference
                assert donor_reference is not None
                assert abs(donor_reference - pool.reference) <= pool.tolerance + 1e-9
    # 大件画像孤立的柜点宁可不出区间，也不借会掩盖大件偏差的邻柜。
    isolated = [bank for bank, pool in pools.items() if pool.decision == 'no_compatible_donor']
    assert isolated


def test_pool_including_borrowed_rows_must_still_pass_backcheck(spillover_sheet_desk):
    pools = plan_receipt_borrowing(spillover_sheet_desk.compartment_scan_population)
    checks = check_bank_receipt_pools(pools)
    for bank, check in checks.items():
        if check.pool_decision == 'pool_too_small':
            assert not check.trusted and check.band is None
        if check.pool_decision == 'no_compatible_donor':
            assert not check.trusted and check.band is None
        if check.trusted:
            assert check.band is not None
            assert check.model_loss is not None and check.baseline_loss is not None
            assert check.model_loss <= check.baseline_loss


def test_untrusted_bank_routes_to_manual_without_a_trusted_interval(spillover_sheet_desk):
    banks = {row.locker_bank for row in spillover_sheet_desk.active_compartment_scans.values()}
    bank = next(bank for bank, check in spillover_sheet_desk.bank_checks.items() if not check.trusted and bank in banks)
    ticket = next(row for row in spillover_sheet_desk.active_compartment_scans.values() if row.locker_bank == bank)
    forecast = spillover_sheet_desk.forecasts[ticket.key]
    assert forecast.interval_trusted is False
    assert forecast.requires_review is True
    assert forecast.fallback == 'bank_interval_untrusted'
    plan = spillover_sheet_desk.spillover_sheet()
    line = next(row for row in plan['rows'] if row['key'] == ticket.key)
    if not ticket.customer_hold and ticket.dispatch_approved:
        assert line['status'] == 'held'
        assert line['reason'] == 'untrusted_interval'


def test_trusted_bank_uses_its_own_interval(spillover_sheet_desk):
    banks = {row.locker_bank for row in spillover_sheet_desk.active_compartment_scans.values()}
    bank, check = next((bank, check) for bank, check in spillover_sheet_desk.bank_checks.items() if check.trusted and bank in banks)
    assert check.band is not None
    ticket = next(row for row in spillover_sheet_desk.active_compartment_scans.values() if row.locker_bank == bank)
    forecast = spillover_sheet_desk.forecasts[ticket.key]
    assert forecast.bank == bank
    if forecast.fallback is None:
        assert forecast.interval_trusted is True
        assert forecast.upper - forecast.lower == pytest.approx(2 * check.band)


def test_plan_exposes_receipt_source_and_review_evidence(spillover_sheet_desk):
    plan = spillover_sheet_desk.preview_spillover_sheet()
    assert plan['plan']['receipt_policy'] == spillover_sheet_desk.receipt_borrowing()
    assert plan['plan']['bank_trust'] == spillover_sheet_desk.bank_trust()
    for row in plan['plan']['rows']:
        evidence = row['review_evidence']
        assert evidence['bank'] == row['bank']
        assert evidence['receipt_source'] in {'self_sufficient', 'borrowed', 'no_compatible_donor', 'pool_too_small'}
        assert evidence['interval_trusted'] == row['interval_trusted']
        assert evidence['replay_pending'] is (row['reason'] == 'replay_regression')
    pending = spillover_sheet_desk.pending_review_register()
    assert all(item['reason'] in {'untrusted_interval', 'replay_regression'} for item in pending['rows'])
    assert {item['key'] for item in pending['rows']} <= {row['key'] for row in plan['plan']['rows'] if row['status'] == 'held'}


def test_large_parcel_replay_guard_flags_only_regressed_cohorts(spillover_sheet_desk):
    from parcelbank.locker_balance.service import large_parcel_replay_regressions
    guard = large_parcel_replay_regressions(
        spillover_sheet_desk.slot_occupancy_model, spillover_sheet_desk.compartment_check_report,
        spillover_sheet_desk.compartment_scan_population.compartment_check_holdout, spillover_sheet_desk.spillover_sheet_capacity(15))
    for row in guard['cohorts']:
        assert row['model_missed'] > row['baseline_missed']
        assert row['delta'] == row['model_missed'] - row['baseline_missed']
        assert row['cohort'] in guard['review_cohorts']


def test_replay_regressed_cohort_turns_large_orders_pending(spillover_sheet_desk):
    from parcelbank.transfer_cells.service import propose_spillover_sheet_line
    large = next(row for row in spillover_sheet_desk.active_compartment_scans.values()
                 if row.values[1] is not None and row.values[1] > 29 and not row.customer_hold and row.dispatch_approved)
    candidate = propose_spillover_sheet_line(large, spillover_sheet_desk.forecasts[large.key],
                                             spillover_sheet_desk.scan_revision_window.scan_revision_frozen_at, pending_review=True)
    assert candidate.spillover_sheet_hold_reason == 'replay_regression'
    small = propose_spillover_sheet_line(large, spillover_sheet_desk.forecasts[large.key],
                                         spillover_sheet_desk.scan_revision_window.scan_revision_frozen_at, pending_review=False)
    assert small.spillover_sheet_hold_reason != 'replay_regression'


def test_missed_long_large_counts_only_unscheduled_large_long_risk():
    from collections import Counter
    from parcelbank.locker_balance.service import _missed_long_large
    from parcelbank.transfer_cells.contracts import SpilloverSheet, SpilloverSheetCandidate, SpilloverSheetLine
    from parcelbank.settings import EXPOSURE_LIMIT

    def line(key, cost, status, cohort='边缘柜'):
        candidate = SpilloverSheetCandidate(key, '东区-1', cohort, cost, 1, 1.0, None, '规则', 8, 2)
        return SpilloverSheetLine(candidate, status, 'assigned' if status == 'scheduled' else 'budget_exhausted')

    sheet = SpilloverSheet((line('large-missed', (0, 1, 1), 'queued'),
                            line('large-caught', (0, 1, 1), 'scheduled'),
                            line('small-missed', (1, 0, 1), 'queued'),
                            line('large-short', (0, 1, 1), 'queued')), 0, (8, 6, 9), (0, 0, 0))
    outcomes = {'large-missed': EXPOSURE_LIMIT + 5, 'large-caught': EXPOSURE_LIMIT + 5,
                'small-missed': EXPOSURE_LIMIT + 5, 'large-short': EXPOSURE_LIMIT - 5}
    assert _missed_long_large(sheet, outcomes) == Counter({'边缘柜': 1})


def test_replay_guard_holds_only_large_orders_of_a_regressed_cohort(spillover_sheet_desk):
    from parcelbank.transfer_cells.domain import spillover_sheet_eligibility
    def plain(row):
        remaining = (row.swap_closes - spillover_sheet_desk.scan_revision_window.scan_revision_frozen_at).total_seconds() / 3600
        _, local_hold, _, _ = spillover_sheet_eligibility(row, remaining)
        forecast = spillover_sheet_desk.forecasts[row.key]
        return (not row.customer_hold and row.dispatch_approved and local_hold is None
                and not forecast.requires_review and forecast.interval_trusted)
    large = next(row for row in spillover_sheet_desk.active_compartment_scans.values()
                 if row.values[1] is not None and row.values[1] > 29 and plain(row))
    small = next(row for row in spillover_sheet_desk.active_compartment_scans.values()
                 if row.pickup_class == large.pickup_class and row.values[1] is not None and row.values[1] <= 29 and plain(row))
    regressed = {large.pickup_class}
    original = spillover_sheet_desk.replay_regressions
    spillover_sheet_desk.replay_regressions = lambda budget: {'budget': budget, 'cohorts': [], 'review_cohorts': sorted(regressed)}
    try:
        plan = spillover_sheet_desk.spillover_sheet()
        candidates = spillover_sheet_desk.plan_candidates(0)
    finally:
        spillover_sheet_desk.replay_regressions = original
    decisions = {row['key']: row for row in plan['rows']}
    assert decisions[large.key]['reason'] == 'replay_regression'
    assert decisions[large.key]['status'] == 'held'
    assert decisions[large.key]['review_evidence']['replay_pending'] is True
    assert decisions[small.key]['reason'] != 'replay_regression'
    pending = {row.key for row in candidates if row.spillover_sheet_hold_reason == 'replay_regression'}
    assert large.key in pending and small.key not in pending

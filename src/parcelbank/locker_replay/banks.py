"""按柜点复核可借回执，并给出可信占格区间。

一个柜点的回执池由本柜训练回执和获准借入的邻柜回执组成。池子先按时间窗重训，
再在只含训练未见包裹的留出样本上回验；回验通过才产出该柜点可信的误差区间。
没有通过就不出区间，相关单据转人工，大格额度留给别的单。
"""
from dataclasses import dataclass

from ..dwell_neighbors.service import fit
from ..settings import MIN_HOLDOUT, MIN_TRAINING
from .service import replay_spillover_sheet


@dataclass(frozen=True, slots=True)
class BankCheck:
    bank: str
    pool_decision: str
    donors: tuple[str, ...]
    training_size: int
    holdout_size: int
    model_loss: float | None
    baseline_loss: float | None
    band: float | None
    usable: bool
    reason: str
    reference: float | None
    tolerance: float
    late_receipts: int
    slot_occupancy_estimator: object | None = None

    @property
    def trusted(self):
        return self.usable and self.band is not None and self.slot_occupancy_estimator is not None

    def summary(self):
        return {
            'bank': self.bank, 'pool_decision': self.pool_decision, 'donors': list(self.donors),
            'training': self.training_size, 'holdout': self.holdout_size,
            'model_loss': None if self.model_loss is None else round(self.model_loss, 4),
            'baseline_loss': None if self.baseline_loss is None else round(self.baseline_loss, 4),
            'band': None if self.band is None else round(self.band, 4),
            'trusted': self.trusted, 'reason': self.reason,
            'large_reference': None if self.reference is None else round(self.reference, 3),
            'tolerance': round(self.tolerance, 3), 'late_receipts': self.late_receipts,
        }


def _untrusted(pool, reason):
    return BankCheck(pool.bank, pool.decision, pool.donors, len(pool.training), len(pool.holdout),
                     None, None, None, False, reason, pool.reference, pool.tolerance, pool.late_receipts)


def check_bank_receipt_pool(pool):
    if pool.decision == 'no_compatible_donor':
        return _untrusted(pool, 'no_compatible_donor')
    if pool.decision == 'pool_too_small':
        return _untrusted(pool, 'pool_too_small')
    if len(pool.training) < MIN_TRAINING:
        return _untrusted(pool, 'insufficient_training')
    try:
        model = fit(pool.training)
    except ValueError as error:
        return _untrusted(pool, str(error))
    if len(pool.holdout) < MIN_HOLDOUT:
        return bank_check(pool, model, None, 'holdout_too_small')
    report = replay_spillover_sheet(model, pool.holdout)
    if not report.usable:
        return bank_check(pool, model, report.overall, report.reason)
    if report.overall.slot_occupancy_error > report.overall.slot_occupancy_baseline_error:
        return bank_check(pool, model, report.overall, 'baseline_better')
    band = report.overall.slot_occupancy_error_width
    if band is None:
        return bank_check(pool, model, report.overall, 'no_residual_band')
    return bank_check(pool, model, report.overall, 'backcheck_ok')


def bank_check(pool, model, overall, reason):
    usable = overall is not None and reason == 'backcheck_ok'
    band = overall.slot_occupancy_error_width if usable and overall is not None else None
    return BankCheck(pool.bank, pool.decision, pool.donors, len(pool.training), len(pool.holdout),
                     None if overall is None else overall.slot_occupancy_error,
                     None if overall is None else overall.slot_occupancy_baseline_error,
                     band, usable, reason, pool.reference, pool.tolerance, pool.late_receipts, model)


def check_bank_receipt_pools(pools):
    return {bank: check_bank_receipt_pool(pool) for bank, pool in sorted(pools.items())}

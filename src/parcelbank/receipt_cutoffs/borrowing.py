"""决定首班哪些柜的回执可借。

新柜点首班等本柜回执攒够会错过交班，可以直接借同片区邻柜的历史回执。
但大件占格偏差会被邻柜样本平均掉，所以只允许大件占格画像相容的邻柜出借。
所有判断只用训练窗内、首班派单截止前到齐的回执，避免把回验袋的信息带进选择。
"""
from collections import defaultdict
from dataclasses import dataclass, replace
from statistics import median

from ..settings import (
    BORROW_DONOR_MIN_TRAINING, BORROW_OWN_REFERENCE_MIN_LARGE, BORROW_POOL_MIN_HOLDOUT,
    BORROW_POOL_MIN_TRAINING, BORROW_REFERENCE_MIN_LARGE, BORROW_TOLERANCE_FLOOR_HOURS,
    BORROW_TOLERANCE_MAD_MULTIPLE, LARGE_PARCEL_LITRES, MIN_HOLDOUT, MIN_TRAINING,
)
from .contracts import CompartmentScanEvidence


def parcel_is_large(pair: CompartmentScanEvidence) -> bool:
    volume = pair.compartment_scan.values[1]
    return volume is not None and volume > LARGE_PARCEL_LITRES


def large_dwell_median(pairs) -> float | None:
    values = [pair.target for pair in pairs if parcel_is_large(pair)]
    return median(values) if values else None


def large_dwell_mad(pairs) -> float | None:
    values = [pair.target for pair in pairs if parcel_is_large(pair)]
    if not values:
        return None
    middle = median(values)
    return median(abs(value - middle) for value in values)


def district_of(locker_bank: str) -> str:
    return locker_bank.split('-', 1)[0]


@dataclass(frozen=True, slots=True)
class BankReceiptPool:
    bank: str
    own_training: tuple[CompartmentScanEvidence, ...]
    own_holdout: tuple[CompartmentScanEvidence, ...]
    donors: tuple[str, ...]
    borrowed_training: tuple[CompartmentScanEvidence, ...]
    borrowed_holdout: tuple[CompartmentScanEvidence, ...]
    reference: float | None
    tolerance: float
    decision: str
    late_receipts: int

    @property
    def training(self):
        return (*self.own_training, *self.borrowed_training)

    @property
    def holdout(self):
        # 回验只认训练没见过的包裹：即使跨柜也按业务单号去重。
        trained = {pair.compartment_scan.key for pair in self.training}
        return tuple(pair for pair in (*self.own_holdout, *self.borrowed_holdout) if pair.compartment_scan.key not in trained)

    @property
    def trusted(self):
        return (self.decision in {'self_sufficient', 'borrowed'}
                and len(self.training) >= MIN_TRAINING and len(self.holdout) >= MIN_HOLDOUT)

    def summary(self):
        return {
            'bank': self.bank, 'district': district_of(self.bank), 'decision': self.decision,
            'donors': list(self.donors), 'own_training': len(self.own_training), 'own_holdout': len(self.own_holdout),
            'training': len(self.training), 'holdout': len(self.holdout),
            'large_reference': None if self.reference is None else round(self.reference, 3),
            'tolerance': round(self.tolerance, 3), 'late_receipts': self.late_receipts,
            'trusted': self.trusted,
        }


def _donor_reference(training):
    reference = large_dwell_median(training)
    large = sum(1 for pair in training if parcel_is_large(pair))
    return reference if large >= BORROW_REFERENCE_MIN_LARGE else None


def plan_receipt_borrowing(population) -> dict[str, BankReceiptPool]:
    training_by_bank = defaultdict(list)
    holdout_by_bank = defaultdict(list)
    for pair in population.slot_occupancy_training:
        training_by_bank[pair.compartment_scan.locker_bank].append(pair)
    for pair in population.compartment_check_holdout:
        holdout_by_bank[pair.compartment_scan.locker_bank].append(pair)
    all_training = population.slot_occupancy_training
    pooled_reference = large_dwell_median(all_training)
    pooled_mad = large_dwell_mad(all_training)
    tolerance = max(BORROW_TOLERANCE_FLOOR_HOURS, BORROW_TOLERANCE_MAD_MULTIPLE * (pooled_mad or 0.0))
    late_by_bank = getattr(population, 'late_receipts_by_bank', {}) or {}

    candidate_donors = {}
    for bank, pairs in training_by_bank.items():
        reference = _donor_reference(pairs)
        if reference is not None and len(pairs) >= BORROW_DONOR_MIN_TRAINING:
            candidate_donors[bank] = reference

    pools = {}
    banks = (set(training_by_bank) | set(holdout_by_bank) | set(late_by_bank)
             | {row.locker_bank for row in getattr(population, 'active_compartment_scans', ())})
    for bank in sorted(banks):
        own_training = tuple(training_by_bank.get(bank, ()))
        own_holdout = tuple(holdout_by_bank.get(bank, ()))
        own_large = sum(1 for pair in own_training if parcel_is_large(pair))
        own_reference = large_dwell_median(own_training) if own_large >= BORROW_OWN_REFERENCE_MIN_LARGE else pooled_reference
        district = district_of(bank)
        donors = tuple(
            other for other, reference in sorted(candidate_donors.items())
            if other != bank and district_of(other) == district
            and own_reference is not None and abs(reference - own_reference) <= tolerance
        )
        if len(own_training) >= MIN_TRAINING and len(own_holdout) >= MIN_HOLDOUT:
            donors = ()
        borrowed_training = tuple(pair for donor in donors for pair in training_by_bank.get(donor, ()))
        borrowed_holdout = tuple(pair for donor in donors for pair in holdout_by_bank.get(donor, ()))
        pool = BankReceiptPool(bank, own_training, own_holdout, donors, borrowed_training, borrowed_holdout,
                               own_reference, tolerance, 'self_sufficient', int(late_by_bank.get(bank, 0)))
        # 用去重后的真实样本量判定，防止跨柜同号包裹把池子撑到门槛。
        pool_training, pool_holdout = len(pool.training), len(pool.holdout)
        if not donors:
            decision = 'self_sufficient' if (len(own_training) >= MIN_TRAINING and len(own_holdout) >= MIN_HOLDOUT) else 'no_compatible_donor'
        elif pool_training >= BORROW_POOL_MIN_TRAINING and pool_holdout >= BORROW_POOL_MIN_HOLDOUT:
            decision = 'borrowed'
        else:
            decision = 'pool_too_small'
        pools[bank] = replace(pool, decision=decision)
    return pools

from dataclasses import dataclass, field
from datetime import datetime, timedelta

from ..locker_scans.contracts import CompartmentScan, PickupConfirmation


@dataclass(frozen=True, slots=True)
class ScanRevisionWindow:
    compartment_check_holdout_start: datetime
    compartment_check_holdout_end: datetime
    scan_revision_frozen_at: datetime
    embargo_hours: int
    first_shift_dispatch_cutoff: datetime | None = None

    def __post_init__(self):
        dates = (self.compartment_check_holdout_start, self.compartment_check_holdout_end, self.scan_revision_frozen_at)
        if any(point.utcoffset() is None for point in dates):
            raise ValueError('window_timezone_required')
        if not self.compartment_check_holdout_start < self.compartment_check_holdout_end <= self.scan_revision_frozen_at or self.embargo_hours < 0:
            raise ValueError('window_order')
        if self.first_shift_dispatch_cutoff is not None:
            if self.first_shift_dispatch_cutoff.utcoffset() is None:
                raise ValueError('window_timezone_required')
            if self.first_shift_dispatch_cutoff > self.scan_revision_frozen_at:
                raise ValueError('window_order')

    @property
    def slot_occupancy_fit_end(self):
        return self.compartment_check_holdout_start - timedelta(hours=self.embargo_hours)

    def label_cutoff(self, window_cutoff):
        """回执须在首班派单截止前到达；晚到回执不参与训练和回验。"""
        if self.first_shift_dispatch_cutoff is None:
            return window_cutoff
        return min(window_cutoff, self.first_shift_dispatch_cutoff)

    @property
    def is_first_shift(self):
        return self.first_shift_dispatch_cutoff is not None


@dataclass(frozen=True, slots=True)
class CompartmentScanEvidence:
    compartment_scan: CompartmentScan
    pickup_confirmation: PickupConfirmation

    @property
    def target(self):
        return self.pickup_confirmation.value


@dataclass(frozen=True, slots=True)
class CompartmentScanWindowedPopulation:
    slot_occupancy_training: tuple[CompartmentScanEvidence, ...]
    compartment_check_holdout: tuple[CompartmentScanEvidence, ...]
    active_compartment_scans: tuple[CompartmentScan, ...]
    excluded: dict[str, int]
    scan_revision_window: ScanRevisionWindow
    late_receipts_by_bank: dict[str, int] = field(default_factory=dict)

    def counts(self):
        return {
            'training': len(self.slot_occupancy_training), 'holdout': len(self.compartment_check_holdout),
            'current': len(self.active_compartment_scans), 'excluded': dict(sorted(self.excluded.items())),
            'late_receipts_by_bank': dict(sorted(self.late_receipts_by_bank.items())),
        }

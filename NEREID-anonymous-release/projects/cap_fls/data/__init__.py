"""Minimal canonical data API used by training and inference."""

from __future__ import annotations

import random

import numpy as np
import torch

from .augmentation import (
    AugmentSpec,
    EpochShuffleSampler,
    augmentation_profile_settings,
    sample_augment_spec,
)
from .canonical import CanonicalGeometry, CanonicalSegmentationDataset
from .compact_dataset import (
    CanonicalCompactPriorDataset,
    CanonicalControlDataset,
    CanonicalDirectPriorDataset,
    calibrate_dch_flow_scale,
    compact_direct_target,
    compact_record_to_payload,
)


def seed_worker(worker_id: int) -> None:
    """Seed Python and NumPy from the worker seed selected by PyTorch."""

    del worker_id
    seed = int(torch.initial_seed() % (2**32))
    random.seed(seed)
    np.random.seed(seed)


__all__ = [
    "AugmentSpec",
    "CanonicalCompactPriorDataset",
    "CanonicalControlDataset",
    "CanonicalDirectPriorDataset",
    "CanonicalGeometry",
    "CanonicalSegmentationDataset",
    "EpochShuffleSampler",
    "augmentation_profile_settings",
    "calibrate_dch_flow_scale",
    "compact_direct_target",
    "compact_record_to_payload",
    "sample_augment_spec",
    "seed_worker",
]

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from projects.cap_fls.data.compact_dataset import (
    CanonicalCompactPriorDataset,
    calibrate_dch_flow_scale,
)


def _dataset(tmp_path: Path, rows: list[tuple[torch.Tensor, bool]], monkeypatch) -> CanonicalCompactPriorDataset:
    dataset = object.__new__(CanonicalCompactPriorDataset)
    dataset.split = "train"
    dataset.include_dch_flow = True
    dataset.marginal = "symmetric"
    dataset.ids = [f"sample-{index}" for index in range(len(rows))]
    dataset.base = SimpleNamespace(split_ids=list(dataset.ids))
    dataset.cache_root = tmp_path
    dataset._common_layer = "common"
    dataset._uot_layer = "uot_symmetric"
    for layer in (dataset._common_layer, dataset._uot_layer):
        (tmp_path / layer).mkdir()
        for image_id in dataset.ids:
            (tmp_path / layer / f"{image_id}.npz").touch()

    def projection(self, index: int):
        flow, valid = rows[index]
        return {
            "sample_id": self.ids[index],
            "radial_edge_flow": flow,
            "dch_valid": torch.tensor(valid),
            "dch_positive_representable": torch.tensor(True),
        }

    monkeypatch.setattr(CanonicalCompactPriorDataset, "identity_dch_projection", projection)
    return dataset


def test_global_q95_uses_every_positive_train_flow(tmp_path: Path, monkeypatch) -> None:
    dataset = _dataset(
        tmp_path,
        [
            (torch.tensor([0.0, 1.0, 2.0], dtype=torch.float32), True),
            (torch.tensor([3.0, 4.0, 0.0], dtype=torch.float32), True),
        ],
        monkeypatch,
    )
    scale = calibrate_dch_flow_scale(dataset)
    assert scale == pytest.approx(float(np.quantile([1.0, 2.0, 3.0, 4.0], 0.95)))


def test_calibration_rejects_positive_flow_from_invalid_sample(tmp_path: Path, monkeypatch) -> None:
    dataset = _dataset(
        tmp_path,
        [(torch.tensor([0.0, 0.1], dtype=torch.float32), False)],
        monkeypatch,
    )
    with pytest.raises(ValueError, match="invalid identity DCH sample"):
        calibrate_dch_flow_scale(dataset)

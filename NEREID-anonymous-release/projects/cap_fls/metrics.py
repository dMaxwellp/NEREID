from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch


class SegmentationMetrics:
    def __init__(self, num_classes: int, ignore_index: int) -> None:
        self.num_classes = int(num_classes)
        self.ignore_index = int(ignore_index)
        if self.num_classes <= 0:
            raise ValueError("num_classes must be positive")
        self.histogram = torch.zeros(
            (self.num_classes, self.num_classes), dtype=torch.float64
        )

    @torch.no_grad()
    def update(self, logits: torch.Tensor, target: torch.Tensor) -> None:
        if logits.ndim != 4 or target.shape != (
            logits.shape[0],
            logits.shape[2],
            logits.shape[3],
        ):
            raise ValueError(
                f"incompatible logits/target shapes: {tuple(logits.shape)}, {tuple(target.shape)}"
            )
        self.update_predictions(logits.argmax(dim=1), target)

    @torch.no_grad()
    def update_predictions(
        self, prediction: torch.Tensor | np.ndarray, target: torch.Tensor | np.ndarray
    ) -> None:
        prediction_tensor = torch.as_tensor(prediction, device="cpu")
        target_tensor = torch.as_tensor(target, device="cpu")
        if prediction_tensor.shape != target_tensor.shape:
            raise ValueError(
                "prediction and target shapes differ: "
                f"{tuple(prediction_tensor.shape)} != {tuple(target_tensor.shape)}"
            )
        valid = (
            target_tensor.ne(self.ignore_index)
            & target_tensor.ge(0)
            & target_tensor.lt(self.num_classes)
        )
        valid_prediction = prediction_tensor[valid].to(torch.int64)
        if valid_prediction.numel() and (
            bool(valid_prediction.lt(0).any())
            or bool(valid_prediction.ge(self.num_classes).any())
        ):
            raise ValueError("prediction contains a class outside [0, num_classes)")
        encoded = (
            self.num_classes * target_tensor[valid].to(torch.int64) + valid_prediction
        )
        counts = torch.bincount(encoded, minlength=self.num_classes**2)
        self.histogram += counts.reshape(self.num_classes, self.num_classes)

    def compute(self) -> dict[str, Any]:
        histogram = self.histogram
        diagonal = histogram.diag()
        union = histogram.sum(1) + histogram.sum(0) - diagonal
        target_total = histogram.sum(1)
        iou = torch.where(union > 0, diagonal / union, torch.nan)
        recall = torch.where(target_total > 0, diagonal / target_total, torch.nan)
        total = histogram.sum()
        pixel_accuracy = (diagonal.sum() / total).item() if total > 0 else math.nan
        return {
            "miou": float(torch.nanmean(iou)),
            "fg_miou": float(torch.nanmean(iou[1:])),
            "mpa": float(torch.nanmean(recall)),
            "pixel_accuracy": float(pixel_accuracy),
            "per_class_iou": [float(value) for value in iou],
            "confusion_matrix": histogram.to(torch.int64).tolist(),
        }


__all__ = ["SegmentationMetrics"]

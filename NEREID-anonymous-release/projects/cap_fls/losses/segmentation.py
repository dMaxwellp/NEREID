from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch
import torch.nn.functional as F
from torch import nn


class SegmentationLoss(nn.Module):
    MODES = {"ce", "ce_dice", "ce_dice_focal"}

    def __init__(
        self,
        mode: str,
        num_classes: int,
        ignore_index: int,
        weights: Mapping[str, float] | None = None,
        focal_alpha: float = 0.5,
        focal_gamma: float = 2.0,
        smooth: float = 1e-5,
        class_weights: Sequence[float] | torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        if mode not in self.MODES:
            raise ValueError(f"Unknown loss mode {mode!r}; expected one of {sorted(self.MODES)}")
        self.mode = mode
        self.num_classes = int(num_classes)
        self.ignore_index = int(ignore_index)
        self.weights = {"ce": 1.0, "dice": 1.0, "focal": 1.0}
        if weights:
            self.weights.update({key: float(value) for key, value in weights.items()})
        self.focal_alpha = float(focal_alpha)
        self.focal_gamma = float(focal_gamma)
        self.smooth = float(smooth)
        if class_weights is None:
            resolved_class_weights = None
        else:
            resolved_class_weights = torch.as_tensor(
                class_weights, dtype=torch.float32
            ).reshape(-1)
            if resolved_class_weights.shape != (self.num_classes,):
                raise ValueError(
                    "class_weights must contain exactly one value per class"
                )
            if not bool(torch.isfinite(resolved_class_weights).all()) or bool(
                (resolved_class_weights <= 0).any()
            ):
                raise ValueError("class_weights must be finite and strictly positive")
        self.register_buffer(
            "class_weights", resolved_class_weights, persistent=True
        )

    def _dice(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        valid = target.ne(self.ignore_index)
        safe_target = target.clamp(0, self.num_classes - 1)
        one_hot = F.one_hot(safe_target, self.num_classes).permute(0, 3, 1, 2).to(logits.dtype)
        valid_map = valid.unsqueeze(1)
        one_hot = one_hot * valid_map
        probabilities = torch.softmax(logits, dim=1) * valid_map
        reduce_dims = (0, 2, 3)
        true_positive = (one_hot * probabilities).sum(reduce_dims)
        false_positive = probabilities.sum(reduce_dims) - true_positive
        false_negative = one_hot.sum(reduce_dims) - true_positive
        score = (2 * true_positive + self.smooth) / (
            2 * true_positive + false_positive + false_negative + self.smooth
        )
        return 1 - score.mean()

    def _focal(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        valid = target.ne(self.ignore_index)
        ce_map = F.cross_entropy(logits, target, ignore_index=self.ignore_index, reduction="none")
        probability = torch.exp(-ce_map)
        focal = self.focal_alpha * (1 - probability).pow(self.focal_gamma) * ce_map
        return focal[valid].mean()

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if logits.ndim != 4 or target.ndim != 3:
            raise ValueError(f"Expected logits [B,C,H,W] and target [B,H,W], got {logits.shape}, {target.shape}")
        if logits.shape[1] != self.num_classes:
            raise ValueError(f"Expected {self.num_classes} logit channels, got {logits.shape[1]}")
        if not target.ne(self.ignore_index).any():
            raise ValueError("Batch contains no valid target pixels")
        parts: dict[str, torch.Tensor] = {
            "ce": F.cross_entropy(
                logits,
                target,
                weight=self.class_weights,
                ignore_index=self.ignore_index,
            )
        }
        if self.mode in {"ce_dice", "ce_dice_focal"}:
            parts["dice"] = self._dice(logits, target)
        if self.mode == "ce_dice_focal":
            parts["focal"] = self._focal(logits, target)
        total = sum(self.weights[name] * value for name, value in parts.items())
        return total, parts

"""Non-invasive NEREID wrapper around the bundled UPerNet."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from .user_upernet import get_c4_module


@dataclass
class CAPFLSOutput:
    logits: torch.Tensor
    c4: torch.Tensor
    cupt_prediction: dict[str, torch.Tensor] | None = None
    dch_result: Any = None
    direct_source_sink_prediction: dict[str, torch.Tensor] | None = None
    ctda_aux: dict[str, torch.Tensor] | None = None


class CAPFLSModel(nn.Module):
    """Observe/adapt C4 with a forward hook; never edit the UPerNet source.

    CUPT, direct source/sink, and DCH are training-only observers.  For the
    bundled model, C4 is captured at encoder layer3 but CTDA is applied
    only to the layer3 entry passed into the FPN.  Encoder layer4 therefore
    computes the original C5, matching ``[C2, C3, CTDA(C4), C5]`` rather than
    changing both C4 and C5.
    """

    def __init__(
        self,
        segmentor: nn.Module,
        *,
        cupt_head: nn.Module | None = None,
        direct_source_sink_head: nn.Module | None = None,
        dch: nn.Module | None = None,
        ctda: nn.Module | None = None,
        c4_module: nn.Module | None = None,
        fpn_module: nn.Module | None = None,
        ctda_geometry: Any = None,
        strict_shape_contract: bool = False,
    ) -> None:
        super().__init__()
        self.segmentor = segmentor
        self.cupt_head = cupt_head
        self.direct_source_sink_head = direct_source_sink_head
        self.dch = dch
        self.ctda = ctda
        self._ctda_accepts_return_aux = ctda is not None
        # CTDA is part of the deployment graph, so it may use only fixed
        # calibration geometry bundled with the model/config.  Runtime
        # ``geometry`` below belongs to the privileged DCH target and must not
        # make CTDA's training function differ from image-only inference.
        self._ctda_geometry = ctda_geometry
        self.strict_shape_contract = bool(strict_shape_contract)
        observed_module = c4_module if c4_module is not None else get_c4_module(segmentor)
        if fpn_module is None and c4_module is None:
            try:
                fpn_module = segmentor.backbone.fpn
            except AttributeError as exc:
                raise TypeError("bundled UPerNet does not expose its FPN seam") from exc
        self._active_geometry: Any = None
        self._active_prior: Any = None
        self._raw_c4: torch.Tensor | None = None
        self._captured_c4: torch.Tensor | None = None
        self._ctda_aux: dict[str, torch.Tensor] | None = None
        self._active_return_aux = False
        self._active_image_hw: tuple[int, int] | None = None
        self._forward_active = False
        self._fpn_module = fpn_module
        self._c4_hook_handle = observed_module.register_forward_hook(self._capture_c4)
        self._fpn_hook_handle = (
            fpn_module.register_forward_pre_hook(self._adapt_fpn_input)
            if fpn_module is not None
            else None
        )

    @staticmethod
    def _module_enabled(module: nn.Module | None) -> bool:
        return module is not None and bool(getattr(module, "enabled", True))

    def _apply_ctda(self, c4: torch.Tensor) -> torch.Tensor:
        if not self._module_enabled(self.ctda):
            return c4
        ctda_geometry = self._ctda_geometry
        # Spatial augmentation changes the image coordinate frame.  During
        # training only, the dataset may provide geometry deterministically
        # derived from the fixed deployment calibration and the public
        # AugmentSpec.  Copy only the four whitelisted geometric fields: no
        # cached source/sink/mass target can enter the deployment adapter.
        if (self.training or self.strict_shape_contract) and isinstance(
            self._active_geometry, Mapping
        ):
            public = self._active_geometry.get("ctda_public_geometry")
            if public is not None:
                if not isinstance(public, Mapping):
                    raise TypeError("ctda_public_geometry must be a mapping")
                marker = torch.as_tensor(public.get("augmentation_derived", False))
                if marker.dtype != torch.bool or not bool(marker.all()):
                    raise ValueError(
                        "dynamic CTDA geometry lacks its public augmentation marker"
                    )
                required = ("origin_xy", "reference_hw", "fan_mask")
                missing = [name for name in required if name not in public]
                if missing:
                    raise ValueError(
                        f"dynamic CTDA geometry is missing fields: {missing}"
                    )
                if self.strict_shape_contract:
                    if self._active_image_hw is None:
                        raise RuntimeError("strict CTDA shape check lacks active image shape")
                    reference_hw = self._uniform_hw(
                        public["reference_hw"], "CTDA reference_hw"
                    )
                    if reference_hw != self._active_image_hw:
                        raise ValueError(
                            "CTDA reference_hw/image shape mismatch: "
                            f"reference={reference_hw}, image={self._active_image_hw}"
                        )
                    fan = torch.as_tensor(public["fan_mask"])
                    if fan.ndim < 2 or tuple(int(v) for v in fan.shape[-2:]) != self._active_image_hw:
                        raise ValueError(
                            "CTDA public fan_mask/image shape mismatch: "
                            f"fan={tuple(fan.shape)}, image={self._active_image_hw}"
                        )
                ctda_geometry = {
                    name: public[name]
                    for name in (
                        "origin_xy",
                        "reference_hw",
                        "fan_mask",
                        "tangential_handedness",
                    )
                    if name in public
                }
        request_aux = self._active_return_aux and self._ctda_accepts_return_aux
        if request_aux:
            result = self.ctda(
                c4,
                ctda_geometry,
                None,
                return_aux=True,
            )
        else:
            result = self.ctda(c4, ctda_geometry, None)
        if isinstance(result, tuple):
            if len(result) != 2 or not isinstance(result[0], torch.Tensor):
                raise TypeError("CTDA auxiliary return must be (tensor, mapping)")
            adapted, aux = result
            if not isinstance(aux, Mapping):
                raise TypeError("CTDA auxiliary payload must be a mapping")
            self._ctda_aux = dict(aux)
            return adapted
        if not isinstance(result, torch.Tensor):
            raise TypeError("CTDA must return a tensor or (tensor, auxiliary mapping)")
        return result

    @staticmethod
    def _uniform_hw(value: Any, label: str) -> tuple[int, int]:
        tensor = torch.as_tensor(value, device="cpu")
        if tensor.numel() == 2:
            rows = tensor.reshape(1, 2)
        elif tensor.ndim >= 2 and tensor.shape[-1] == 2:
            rows = tensor.reshape(-1, 2)
        else:
            raise ValueError(f"{label} must contain [H,W] pairs")
        numeric = rows.to(dtype=torch.float64)
        if not bool(torch.isfinite(numeric).all()):
            raise ValueError(f"{label} must be finite")
        rounded = numeric.round()
        if not bool(torch.equal(numeric, rounded)) or bool((rounded <= 0).any()):
            raise ValueError(f"{label} must contain positive integer dimensions")
        if not bool(torch.equal(rounded, rounded[:1].expand_as(rounded))):
            raise ValueError(f"{label} differs within a batch")
        return int(rounded[0, 0]), int(rounded[0, 1])

    def _validate_auxiliary_shapes(
        self,
        image: torch.Tensor,
        c4: torch.Tensor,
        prior: Any,
        *,
        return_aux: bool,
    ) -> None:
        if not self.strict_shape_contract or not return_aux:
            return
        compact_enabled = self._module_enabled(self.cupt_head) or self._module_enabled(
            self.dch
        )
        if not compact_enabled:
            return
        if not isinstance(prior, Mapping):
            raise TypeError("strict CUPT/DCH forward requires a prior mapping")
        if "dch_feature_hw" not in prior:
            raise KeyError("strict compact prior lacks dch_feature_hw")
        cached_c4 = self._uniform_hw(prior["dch_feature_hw"], "dch_feature_hw")
        live_c4 = tuple(int(v) for v in c4.shape[-2:])
        if cached_c4 != live_c4:
            raise ValueError(
                "cached/live C4 shape mismatch for model forward: "
                f"cached={cached_c4}, live={live_c4}"
            )
        transform = prior.get("transform")
        if not isinstance(transform, Mapping) or "target_hw" not in transform:
            raise KeyError("strict compact prior lacks transform.target_hw")
        target_hw = self._uniform_hw(transform["target_hw"], "transform.target_hw")
        image_hw = tuple(int(v) for v in image.shape[-2:])
        if target_hw != image_hw:
            raise ValueError(
                "compact target/image shape mismatch: "
                f"target={target_hw}, image={image_hw}"
            )

    def _capture_c4(
        self, module: nn.Module, inputs: tuple[torch.Tensor, ...], output: torch.Tensor
    ) -> torch.Tensor:
        del module, inputs
        if not isinstance(output, torch.Tensor):
            raise TypeError("C4 module returned a non-tensor value")
        # The supplied segmentor may still be evaluated directly for baseline
        # comparisons after wrapping; the hook must be transparent in that case.
        if not self._forward_active:
            return output
        self._raw_c4 = output
        if self._fpn_module is not None:
            # C5 must be computed from this untouched layer3 output.
            return output
        adapted = self._apply_ctda(output)
        self._captured_c4 = adapted
        return adapted

    def _adapt_fpn_input(
        self, module: nn.Module, inputs: tuple[Any, ...]
    ) -> tuple[Any, ...] | None:
        del module
        if not self._forward_active:
            return None
        if len(inputs) < 1 or not isinstance(inputs[0], dict):
            raise TypeError("FPN must receive a feature dictionary")
        if self._raw_c4 is None:
            raise RuntimeError("FPN ran before the C4 capture hook")
        features = inputs[0]
        if features.get("resnet_layer3") is not self._raw_c4:
            raise RuntimeError("FPN layer3 entry differs from the captured C4 tensor")
        adapted = self._apply_ctda(self._raw_c4)
        self._captured_c4 = adapted
        if adapted is self._raw_c4:
            return None
        replaced = dict(features)
        replaced["resnet_layer3"] = adapted
        return (replaced, *inputs[1:])

    def forward(
        self,
        image: torch.Tensor,
        *,
        prior: Any = None,
        geometry: Any = None,
        return_aux: bool = False,
    ) -> torch.Tensor | CAPFLSOutput:
        if geometry is None and isinstance(prior, dict):
            geometry = prior.get("geometry")
        if self._forward_active:
            raise RuntimeError("CAPFLSModel does not support re-entrant/concurrent forward calls")
        if image.ndim != 4:
            raise ValueError(f"image must be [B,C,H,W], got {tuple(image.shape)}")
        self._forward_active = True
        self._active_return_aux = bool(return_aux)
        self._active_prior = prior
        self._active_geometry = geometry
        self._active_image_hw = tuple(int(v) for v in image.shape[-2:])
        try:
            logits = self.segmentor(image)
            c4 = self._captured_c4
            if c4 is None:
                raise RuntimeError("C4 hook did not run during UPerNet forward")
            self._validate_auxiliary_shapes(
                image, c4, prior, return_aux=bool(return_aux)
            )
            if not return_aux:
                return logits
            cupt_prediction = self.cupt_head(c4) if self._module_enabled(self.cupt_head) else None
            direct_source_sink_prediction = (
                self.direct_source_sink_head(c4)
                if self._module_enabled(self.direct_source_sink_head)
                else None
            )
            dch_result = (
                self.dch(c4, geometry=geometry, prior=prior)
                if self._module_enabled(self.dch)
                else None
            )
            return CAPFLSOutput(
                logits=logits,
                c4=c4,
                cupt_prediction=cupt_prediction,
                dch_result=dch_result,
                direct_source_sink_prediction=direct_source_sink_prediction,
                ctda_aux=self._ctda_aux,
            )
        finally:
            self._active_prior = None
            self._active_geometry = None
            self._raw_c4 = None
            self._captured_c4 = None
            self._ctda_aux = None
            self._active_return_aux = False
            self._active_image_hw = None
            self._forward_active = False

    def close(self) -> None:
        """Remove the observation hook when permanently dismantling a wrapper."""

        if self._c4_hook_handle is not None:
            self._c4_hook_handle.remove()
            self._c4_hook_handle = None
        if self._fpn_hook_handle is not None:
            self._fpn_hook_handle.remove()
            self._fpn_hook_handle = None


__all__ = ["CAPFLSModel", "CAPFLSOutput"]

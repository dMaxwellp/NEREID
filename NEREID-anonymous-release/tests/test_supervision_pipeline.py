from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import types

import numpy as np
from PIL import Image
import pytest

from projects.cap_fls import caster
from projects.cap_fls.data.canonical import CanonicalGeometry
from projects.cap_fls.priors import causal_uot
from projects.cap_fls.priors.caster_adapter import pair_prior_from_intermediates
from projects.cap_fls.priors.compact_cache_v3 import (
    direct_source_sink_view,
    load_common_record,
    load_uot_record,
    save_common_record,
    save_uot_record,
)
from projects.cap_fls.tools import prepare_supervision as supervision


def _intermediates(fan: np.ndarray, *, relation_valid: bool) -> dict[str, object]:
    height, width = fan.shape
    source = np.zeros((1, height, width), dtype=np.uint8)
    source[0, 5, 4] = 1
    source_evidence = source[0].astype(np.float32) * 0.8
    shadow_evidence = np.zeros((height, width), dtype=np.float32)
    if relation_valid:
        sinks = np.zeros((1, height, width), dtype=np.uint8)
        sinks[0, 2, 4] = 1
        shadow_evidence[2, 4] = 0.7
        pair_k = np.array([7], dtype=np.int32)
        pair_l = np.array([1], dtype=np.int32)
        rho = np.array([0.7], dtype=np.float32)
        gamma = np.array([0.9], dtype=np.float32)
    else:
        sinks = np.zeros((0, height, width), dtype=np.uint8)
        pair_k = np.zeros(0, dtype=np.int32)
        pair_l = np.zeros(0, dtype=np.int32)
        rho = np.zeros(0, dtype=np.float32)
        gamma = np.zeros(0, dtype=np.float32)
    return {
        "D_o_1": source_evidence,
        "D_s_1": shadow_evidence,
        "C_masks": source,
        "S_masks": sinks,
        "candidate_ids": np.array([7], dtype=np.int32),
        "pair_k_ids": pair_k,
        "pair_l_ids": pair_l,
        "pi_k": np.array([0.8], dtype=np.float32),
        "rho_kl": rho,
        "gamma_kl": gamma,
        "fan_mask": fan.astype(np.uint8),
        "sonar_origin_xy": np.array([4.0, 7.0], dtype=np.float32),
        "relation_valid": relation_valid,
    }


def _install_exact_one_edge_pot(monkeypatch: pytest.MonkeyPatch) -> None:
    def sinkhorn_unbalanced(
        source_mass: np.ndarray,
        sink_mass: np.ndarray,
        cost: np.ndarray,
        *,
        reg: float,
        reg_m: tuple[float, float],
        **_kwargs: object,
    ) -> tuple[np.ndarray, dict[str, list[float]]]:
        assert source_mass.shape == sink_mass.shape == (1,)
        assert cost.shape == (1, 1)
        tau_source, tau_sink = reg_m
        denominator = reg + tau_source + tau_sink
        log_plan = (
            -float(cost[0, 0])
            + reg
            * (
                math.log(float(source_mass[0]))
                + math.log(float(sink_mass[0]))
            )
            + tau_source * math.log(float(source_mass[0]))
            + tau_sink * math.log(float(sink_mass[0]))
        ) / denominator
        return np.array([[math.exp(log_plan)]], dtype=np.float64), {"err": [0.0]}

    fake = types.SimpleNamespace(
        __version__="0.9.7",
        unbalanced=types.SimpleNamespace(sinkhorn_unbalanced=sinkhorn_unbalanced),
    )
    monkeypatch.setitem(sys.modules, "ot", fake)


def _write_canonical_sample(root: Path, image_id: str, fan: np.ndarray) -> None:
    geometry = CanonicalGeometry.create(fan.shape, fan.shape, "exact_resize")
    geometry_path = root / "geometry" / f"{image_id}.json"
    geometry_path.parent.mkdir(parents=True)
    geometry_path.write_text(json.dumps(geometry.to_dict()), encoding="utf-8")
    (root / "acoustic_fan").mkdir(parents=True)
    (root / "caster_gray_content").mkdir(parents=True)
    Image.fromarray(fan.astype(np.uint8) * 255, mode="L").save(
        root / "acoustic_fan" / f"{image_id}.png"
    )
    gray = np.arange(fan.size, dtype=np.uint8).reshape(fan.shape)
    Image.fromarray(gray, mode="L").save(
        root / "caster_gray_content" / f"{image_id}.png"
    )


def test_forced_public_fan_is_exact_and_context_is_released() -> None:
    image = np.zeros((8, 8), dtype=np.uint8)
    first = np.zeros((8, 8), dtype=bool)
    first[1:, 2:6] = True
    second = np.zeros((8, 8), dtype=bool)
    second[2:, 3:5] = True
    with caster.forced_fan_mask(first):
        assert np.array_equal(caster.base_v5.make_fan_mask(image), first)
        with pytest.raises(RuntimeError, match="nested forced_fan_mask"):
            with caster.forced_fan_mask(second):
                pass
    with caster.forced_fan_mask(second):
        assert np.array_equal(caster.base_v5.make_fan_mask(image), second)


def test_synthetic_supervision_pipeline_and_compact_roundtrip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_exact_one_edge_pot(monkeypatch)
    image_id = "sample"
    fan = np.zeros((8, 8), dtype=bool)
    fan[1:, 2:7] = True
    canonical_root = tmp_path / "canonical"
    output_root = tmp_path / "supervision"
    _write_canonical_sample(canonical_root, image_id, fan)

    def generate(
        gray: np.ndarray,
        supplied_fan: np.ndarray,
        supplied_id: str,
        _params: dict[str, object],
        _bundle: dict[str, object],
        *,
        profile: str,
    ) -> tuple[np.ndarray, dict[str, object]]:
        assert gray.shape == fan.shape
        assert supplied_id == image_id and profile == "baseline"
        assert np.array_equal(supplied_fan, fan)
        return gray.copy(), _intermediates(supplied_fan, relation_valid=True)

    monkeypatch.setattr(supervision, "generate_intermediates", generate)
    config = {
        "data": {"input_size": [8, 8]},
        "caster": {"profile": "baseline", "relation": {"sink_dedup_iou": 0.8}},
        "uot": {
            "branches": {
                "symmetric": {"tau_source": 1.0, "tau_sink": 1.0},
                "asymmetric": {"tau_source": 1.0, "tau_sink": 0.5},
            }
        },
    }
    counts = supervision.prepare_split(
        canonical_root, output_root, [image_id], config, {}, {}
    )
    assert counts == {"relation_valid": 1, "valid_empty": 0}

    common = load_common_record(output_root / "common" / f"{image_id}.npz")
    symmetric = load_uot_record(
        output_root / "uot_symmetric" / f"{image_id}.npz", common
    )
    asymmetric = load_uot_record(
        output_root / "uot_asymmetric" / f"{image_id}.npz", common
    )
    assert common.state == "relation_valid"
    assert np.array_equal(common.fan_mask, fan)
    assert common.relation_edges.tolist() == [[0, 0]]
    assert common.relation_legal.tolist() == [True]
    assert symmetric.plan.shape == asymmetric.plan.shape == (1, 1)
    assert float(symmetric.plan[0, 0]) > 0.0
    assert float(asymmetric.plan[0, 0]) > 0.0
    direct = direct_source_sink_view(common)
    assert direct["valid"] is True
    assert float(np.asarray(direct["source_support_target"]).max()) == pytest.approx(0.8)


def test_valid_empty_roundtrip_never_invokes_uot_solver(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fan = np.ones((8, 8), dtype=bool)
    prior = pair_prior_from_intermediates(_intermediates(fan, relation_valid=False))
    assert prior.valid is False and prior.metadata["state"] == "valid_empty"

    def forbidden_solver(_version: str) -> object:
        raise AssertionError("POT must not run for valid-empty supervision")

    monkeypatch.setattr(causal_uot, "_require_pot", forbidden_solver)
    result = causal_uot.solve_causal_uot(prior)
    assert result.valid is False and result.status == "invalid_prior"
    common = supervision.common_from_prior("empty", prior, result)
    uot = supervision.uot_from_result(result, "asymmetric")
    assert common.state == "valid_empty"
    assert uot.plan.shape == (0, 0)

    common_path = save_common_record(tmp_path / "common.npz", common)
    uot_path = save_uot_record(tmp_path / "uot.npz", uot, common=common)
    loaded_common = load_common_record(common_path)
    loaded_uot = load_uot_record(uot_path, loaded_common)
    assert loaded_common.state == "valid_empty"
    assert loaded_uot.plan.shape == (0, 0)
    assert loaded_uot.source_mass.size == loaded_uot.sink_mass.size == 0
    assert direct_source_sink_view(loaded_common)["valid"] is False

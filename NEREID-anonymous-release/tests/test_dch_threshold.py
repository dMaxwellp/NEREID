from __future__ import annotations

from typing import Any

import torch

from projects.cap_fls.models.dch import DCHReg


def _edge_count(height: int, width: int) -> int:
    return height * (width - 1) + (height - 1) * width


def _prior(batch: int, height: int, width: int) -> dict[str, Any]:
    origin = torch.tensor([(width - 1) / 2.0, height - 1.0]).repeat(batch, 1)
    fan = torch.ones(batch, 1, height, width)
    return {
        "valid": torch.ones(batch, dtype=torch.bool),
        "geometry": {
            "origin_xy": origin,
            "reference_hw": torch.tensor([height, width], dtype=torch.float32),
            "fan_mask": fan,
        },
        "fan_mask": fan,
        "radial_edge_flow": torch.zeros(batch, _edge_count(height, width)),
    }


def test_zero_threshold_excludes_zero_and_keeps_tiny_positive_flow() -> None:
    features = torch.randn(1, 4, 4, 5)
    prior = _prior(1, 4, 5)
    prior["radial_edge_flow"][0, :2] = torch.tensor([0.0, 1e-12])
    result = DCHReg(
        in_channels=4,
        embed_channels=4,
        flow_scale=1.0,
        occupancy_threshold=0.0,
    )(features, geometry=prior["geometry"], prior=prior)
    expected = result.raw_target_flow.gt(0.0)
    assert not result.target_occupancy[0, 0]
    assert result.target_occupancy[0, 1]
    assert torch.equal(result.target_occupancy, expected)
    assert torch.equal(result.edge_weight.gt(0), expected)


def test_thresholded_positive_subgraph_drives_all_flow_terms() -> None:
    features = torch.randn(1, 4, 4, 5)
    prior = _prior(1, 4, 5)
    prior["radial_edge_flow"][0, :4] = torch.tensor([0.0, 0.1, 0.2, 0.8])
    result = DCHReg(
        in_channels=4,
        embed_channels=4,
        flow_scale=0.4,
        occupancy_threshold=0.5,
    )(features, geometry=prior["geometry"], prior=prior)
    expected = torch.zeros_like(result.target_occupancy)
    expected[0, 2:4] = True
    assert torch.equal(result.target_occupancy, expected)
    assert torch.equal(result.edge_weight.gt(0), expected)
    assert torch.count_nonzero(result.target_magnitude[~expected]) == 0
    active_nodes = torch.zeros_like(result.target_divergence, dtype=torch.bool)
    active_nodes[0, result.edge_src[0, expected[0]]] = True
    active_nodes[0, result.edge_dst[0, expected[0]]] = True
    assert torch.count_nonzero(result.predicted_divergence[~active_nodes]) == 0
    assert torch.count_nonzero(result.target_divergence[~active_nodes]) == 0
    assert int(result.diagnostics["active_edges"].item()) == 2
    assert int(result.diagnostics["positive_edges"].item()) == 2
    assert int(result.diagnostics["candidate_edges"].item()) > 2


def test_partial_threshold_empty_has_stable_zero_supervision() -> None:
    features = torch.randn(1, 4, 4, 5, requires_grad=True)
    prior = _prior(1, 4, 5)
    prior["radial_edge_flow"][0, 0] = 0.01
    prior["dch_positive_representable"] = torch.tensor([False])
    prior["dch_transport_relation_count"] = torch.tensor([2])
    prior["dch_represented_relation_count"] = torch.tensor([1])
    result = DCHReg(
        in_channels=4,
        embed_channels=4,
        flow_scale=1.0,
        occupancy_threshold=0.05,
    )(features, geometry=prior["geometry"], prior=prior)
    assert not result.target_occupancy.any()
    assert not result.occupancy_supervision.any()
    assert not result.edge_weight.any()
    for value in (
        result.occupancy_loss,
        result.magnitude_loss,
        result.divergence_loss,
        result.loss,
    ):
        assert torch.isfinite(value)
        torch.testing.assert_close(value, value.new_zeros(()), rtol=0, atol=0)
    result.loss.backward()
    assert features.grad is not None
    assert torch.count_nonzero(features.grad) == 0


def test_explicit_valid_empty_is_negative_only() -> None:
    features = torch.randn(1, 4, 4, 5)
    prior = _prior(1, 4, 5)
    prior["valid_empty"] = torch.tensor([True])
    prior["relation_valid"] = torch.tensor([False])
    result = DCHReg(
        in_channels=4,
        embed_channels=4,
        flow_scale=1.0,
        occupancy_threshold=0.05,
    )(features, geometry=prior["geometry"], prior=prior)
    assert not result.target_occupancy.any()
    assert result.occupancy_supervision.any()
    assert not result.edge_weight.any()
    assert torch.isfinite(result.occupancy_loss)
    assert float(result.occupancy_loss) > 0.0
    for value in (result.magnitude_loss, result.divergence_loss):
        torch.testing.assert_close(value, value.new_zeros(()), rtol=0, atol=0)

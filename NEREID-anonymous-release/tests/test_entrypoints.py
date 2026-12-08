from __future__ import annotations

import importlib
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

from projects.cap_fls.runtime import ModuleFlags
from projects.cap_fls.tools import infer, train


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class _DeployGraph(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Linear(3, 4)
        self.decoder = nn.Linear(4, 2)


def test_deployment_checkpoint_projection_is_strict(tmp_path: Path) -> None:
    source = _DeployGraph()
    with torch.no_grad():
        for index, parameter in enumerate(source.parameters(), start=1):
            parameter.fill_(float(index))
    training_state = dict(source.state_dict())
    training_state["dch_head.training_only"] = torch.ones(1)
    checkpoint = tmp_path / "training.pth"
    torch.save({"model": training_state}, checkpoint)

    deployed = _DeployGraph()
    infer._load_deployment_state(deployed, infer._checkpoint_state(checkpoint))
    for name, expected in source.state_dict().items():
        torch.testing.assert_close(deployed.state_dict()[name], expected)

    missing = dict(training_state)
    missing.pop("decoder.bias")
    with pytest.raises(ValueError, match="lacks deployment keys"):
        infer._load_deployment_state(_DeployGraph(), missing)

    incompatible = dict(training_state)
    incompatible["encoder.weight"] = incompatible["encoder.weight"].double()
    with pytest.raises(ValueError, match="shape/dtype"):
        infer._load_deployment_state(_DeployGraph(), incompatible)


def test_resume_fields_bind_dch_target_scalars() -> None:
    config = {
        "data": {"num_classes": 12, "input_size": [480, 320], "c4_hw": [30, 20]},
        "model": {"encoder_layers": [3, 4, 6, 3]},
        "cupt": {"marginal": "symmetric"},
        "dch": {
            "flow_scale": 7.25,
            "flow_scale_quantile": 0.95,
            "occupancy_threshold": 0.05,
        },
        "experiment": {"seed": 1},
    }
    flags = ModuleFlags(cupt=True, dch=True, ctda=True)
    schedule = {"epochs": 3, "steps_per_epoch": 4, "total_steps": 12}

    fields = train._resume_fields(config, flags, schedule)

    assert fields["flow_scale"] == pytest.approx(7.25)
    assert fields["flow_scale_quantile"] == pytest.approx(0.95)
    assert fields["occupancy_threshold"] == pytest.approx(0.05)
    assert fields["schedule"] == schedule


def test_resume_fields_allow_dch_disabled_without_scale() -> None:
    config = {
        "data": {"num_classes": 12, "input_size": [480, 320], "c4_hw": [30, 20]},
        "model": {"encoder_layers": [3, 4, 6, 3]},
        "dch": {"flow_scale": None},
        "experiment": {"seed": 1},
    }
    fields = train._resume_fields(
        config,
        ModuleFlags(cupt=False, dch=False, ctda=False),
        {"epochs": 1, "steps_per_epoch": 1, "total_steps": 1},
    )
    assert "flow_scale" not in fields
    assert "occupancy_threshold" not in fields


def test_adamw_consumes_eps_and_amsgrad() -> None:
    model = _DeployGraph()
    config = {
        "optimizer": {
            "type": "adamw",
            "lr": 1.0e-4,
            "betas": [0.8, 0.9],
            "eps": 3.0e-7,
            "amsgrad": True,
            "weight_decay": 5.0e-4,
        }
    }

    optimizer = train._optimizer(model, config)

    assert optimizer.defaults["eps"] == pytest.approx(3.0e-7)
    assert optimizer.defaults["amsgrad"] is True
    assert all(group["eps"] == pytest.approx(3.0e-7) for group in optimizer.param_groups)
    assert all(group["amsgrad"] is True for group in optimizer.param_groups)


@pytest.mark.parametrize(
    "module_name, expected",
    [
        ("projects.cap_fls.tools.train", "--run-dir"),
        ("projects.cap_fls.tools.infer", "--checkpoint"),
    ],
)
def test_cli_and_import_smoke(module_name: str, expected: str) -> None:
    assert importlib.import_module(module_name) is not None
    environment = dict(os.environ)
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    completed = subprocess.run(
        [sys.executable, "-m", module_name, "--help"],
        cwd=PROJECT_ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert expected in completed.stdout

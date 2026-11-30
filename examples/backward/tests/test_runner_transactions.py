"""Regression controls for runner state, FD and isolated validation reports."""

import json
from pathlib import Path
from importlib import import_module
import sys
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import example_runtime as rt
import validate_examples as validation

bunny = import_module("1_diff_bunny_bump.main")


def test_two_launches_cannot_share_an_unwritten_checkpoint_directory(tmp_path):
    default = tmp_path / "same-timestamp"
    first = rt.reserve_run_directory(None, default)
    second = rt.reserve_run_directory(None, default)
    assert first == default and first != second
    requested = tmp_path / "explicit"
    requested.mkdir()
    assert rt.reserve_run_directory(requested, default) == requested
    with pytest.raises(FileExistsError):
        rt.reserve_run_directory(requested, default)


def test_failed_checkpoint_restore_does_not_publish_design():
    design = torch.nn.Parameter(torch.tensor([2.0]))
    applied = []
    demo = SimpleNamespace()
    demo.parameter = SimpleNamespace(U=lambda: design, sync=lambda: applied.append(design.item()))
    demo.world = SimpleNamespace(recover=lambda frame: False, frame=lambda: 0, retrieve=lambda: None)
    demo.design_check = None
    with pytest.raises(RuntimeError, match="frame.zero|frame 0"):
        bunny.restore(demo, torch.tensor([5.0]))
    assert design.item() == 2.0 and not applied
    with pytest.raises(RuntimeError, match="frame.zero|frame 0"):
        bunny.reset(demo)
    assert not applied


def test_unexpected_wolfe_trial_error_restores_design_and_scene(monkeypatch):
    design = torch.nn.Parameter(torch.tensor([0.0], dtype=torch.float64))
    state = {"native": 0.0, "scene": 0.0}
    demo = SimpleNamespace()
    demo.parameter = SimpleNamespace(U=lambda: design, physical_values=lambda: design)
    demo.args = bunny.parser("test", frames=1, inner=3).parse_args([])
    demo.module = torch.nn.Module()
    demo.module.register_parameter("u", design)
    demo.optimizer_scale = 1.0
    demo.trace, demo.backward_evaluations = [], 0
    demo.design_projector = None
    demo.world = SimpleNamespace(is_valid=lambda: True,
                                 retrieve=lambda: state.update(scene=state["native"]))

    def restore(u):
        with torch.no_grad():
            design.copy_(u)
        state["native"] = design.item()

    def evaluate(grad=False):
        state["native"] = design.item()
        if design.item() > 0:
            raise IndexError("Observation index is incorrect")
        with torch.set_grad_enabled(grad):
            return (design - 2).square().sum(), design.detach().clone()

    demo.restore, demo.evaluate = restore, evaluate
    monkeypatch.setattr(bunny, "DiffSimLR", lambda *a: SimpleNamespace(_hook=SimpleNamespace(remove=lambda: None)))
    with pytest.raises(IndexError, match="Observation index"):
        bunny.optimize_once(demo)
    assert design.item() == state["native"] == state["scene"] == 0.0
    assert not demo.trace


def test_fd_relative_only_tolerance_handles_exact_stationary_derivative(tmp_path):
    design = torch.nn.Parameter(torch.tensor([0.], dtype=torch.float64))
    demo = SimpleNamespace()
    demo.parameter = SimpleNamespace(U=lambda: design, physical_values=lambda: design)
    demo.args = bunny.parser("test", frames=1).parse_args(["--output", str(tmp_path), "--fd-atol", "0"])
    demo.backward_evaluations, demo.optimizer_scale = 0, 1.0

    def restore(u):
        with torch.no_grad():
            design.copy_(u)

    def evaluate(grad=False):
        with torch.set_grad_enabled(grad):
            return (design * 0).sum(), design

    demo.restore, demo.evaluate = restore, evaluate
    rows = rt.check_fd(demo)
    assert demo.fd_status["passed"] and len(rows) == 2
    assert all(r["fd"] == 0 and r["tolerance"] == 0 for r in rows)


@pytest.mark.parametrize("mode", ["missing", "missing_fd", "failed_fd", "invalid_json"])
def test_successful_child_without_requested_evidence_fails_validation(tmp_path, monkeypatch, mode):
    # Execute tiny real CLI children. A zero child exit alone cannot verify its output.
    child = tmp_path / "test_case" / "main.py"
    child.parent.mkdir(parents=True)
    data = {"final_loss": 1.0}
    if mode == "failed_fd":
        data.update(finite_difference_status={"passed": False, "groups": []})
    body = "pass"
    if mode != "missing":
        contents = "{" if mode == "invalid_json" else json.dumps(data)
        body = ("import pathlib, sys\n"
                "target=pathlib.Path(sys.argv[sys.argv.index('--output')+1]);target.mkdir()\n"
                f"(target/'results.json').write_text({contents!r})\n")
    child.write_text(body)
    monkeypatch.setattr(validation, "ROOT", tmp_path)
    monkeypatch.setattr(validation, "CORE", ["test_case/main.py"])
    run = tmp_path / "run"
    monkeypatch.setattr(sys, "argv", ["validate_examples", "--suite", "core", "--fd", "--output", str(run)])
    assert validation.main() != 0
    (record,) = json.loads((run/"summary.json").read_text())
    assert record["exit_code"] == 0 and record["validation_error"]


@pytest.mark.parametrize("corrupt", ["none", "single", "failed", "wrong_error", "nonadjacent",
                                     "orphan", "missing_axis"])
def test_fd_verdict_requires_consistent_measured_pairs(tmp_path, corrupt):
    checks = [dict(direction=0, relative_step=h, used_for_validation=i != 0,
                   analytic=1.0, fd=1.0, absolute_error=0.0, tolerance=1e-3, passed=True)
              for i, h in enumerate((1e-2, 1e-3, 1e-4))]
    group = dict(direction=0, kind="coordinate", axis=0, passed=True, probe_indices=[0, 1, 2],
                 accepted_steps=[1e-3, 1e-4])
    if corrupt == "single":
        checks[1]["used_for_validation"] = False
    elif corrupt == "failed":
        checks[1].update(fd=10.0, absolute_error=9.0, passed=False)
    elif corrupt == "wrong_error":
        for row in checks:
            row["fd"] = 10.0
    elif corrupt == "nonadjacent":
        checks[0]["used_for_validation"] = True
        checks[1]["used_for_validation"] = False
        group["accepted_steps"] = [1e-2, 1e-4]
    elif corrupt == "orphan":
        checks.append(dict(checks[-1], direction=1))
    path = tmp_path / "results.json"
    path.write_text(json.dumps(dict(final_loss=1.0, design=[0.0, 0.0] if corrupt == "missing_axis" else [0.0],
                                    finite_differences=checks,
                                    finite_difference_status=dict(passed=True, groups=[group]))))
    summary = dict(fd_requested=True, gui_smoke=False)
    if corrupt == "none":
        validation.add_result_evidence(summary, path)
        assert summary["fd_passed"]
    else:
        with pytest.raises(ValueError, match="probe pair"):
            validation.add_result_evidence(summary, path)
        assert summary["fd_passed"] is False

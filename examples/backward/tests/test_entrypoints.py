"""Portable checks for the migrated launchers and notebook entry points."""

import ast
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock
import torch

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import example_runtime
from validate_examples import ADDITIONAL, CORE
from example_runtime import fd_stable_pair
from validate_case import main as validate_one
from _sample_test_support import arguments, case_callback


@pytest.mark.parametrize(
    "options",
    [
        ["--dt", "inf"],
        ["--frames", "0"],
        ["--inner-iterations", "0"],
        ["--fd-steps", "nan"],
        ["--fd-atol", "0", "--fd-rtol", "0"],
        ["--fd-rtol", "-1"],
        ["--fd-max-probes", "1"],
        ["--optimizer", "pure_gradient_descent", "--search-radius", "0"],
        ["--gpu", "-1"],
        ["--fd-directions", "0"],
        ["--gui-smoke", "--fd-after-first-step"],
        ["--fd-after-first-step", "--epochs", "0"],
    ],
)
def test_invalid_numerical_controls_do_not_create_output(tmp_path, options):
    output = tmp_path / "new-run"
    with pytest.raises(SystemExit) as error:
        validate_one([str(ROOT / CORE[1]), "--output", str(output), *options])
    assert error.value.code == 2
    assert not output.exists()


def test_fd_accepts_only_an_adjacent_consistent_pair():
    def row(step, fd, passed=True):
        return dict(relative_step=step, fd=fd, passed=passed, tolerance=0.01)

    probes = [row(1e-4, 1.2, False), row(3e-5, 1.001)]
    assert fd_stable_pair(probes) is None
    probes.append(row(1e-5, 1.002))
    assert fd_stable_pair(probes) == [1, 2]
    assert fd_stable_pair([row(1e-4, 0.991), row(3e-5, 1.009)]) is None
    assert fd_stable_pair([row(1e-4, 1.0), row(3e-5, 2.0, False), row(1e-5, 1.0)]) is None
    assert fd_stable_pair([row(1e-4, None, False), row(3e-5, 1.0)]) is None
    assert fd_stable_pair([row(1e-4, 1.0), row(1e-4, 1.0)]) is None


@pytest.mark.parametrize("wrong_gradient", [False, True])
def test_fd_sweep_refines_truncation_error_but_rejects_wrong_derivatives(tmp_path, wrong_gradient):
    design = torch.nn.Parameter(torch.zeros(1, dtype=torch.float64))
    demo = SimpleNamespace()
    demo.args = arguments(tmp_path)
    demo.parameter = SimpleNamespace(U=lambda: design, physical_values=lambda: 3 * design + 2)
    demo.optimizer_scale = 1.0
    demo.backward_evaluations = 0

    def evaluate(grad=False):
        with torch.set_grad_enabled(grad):
            loss = (
                (design + 0.1 * design.detach()).sum()
                if wrong_gradient
                else (design + 1e14 * design**5).sum()
            )
        return loss, design.detach().clone()

    def restore(value):
        with torch.no_grad():
            design.copy_(value)

    demo.evaluate = evaluate
    demo.restore = restore
    probes = example_runtime.check_fd(demo)
    assert demo.fd_status["passed"] is not wrong_gradient
    assert demo.fd_status["physical_parameters"] == [2.0]
    torch.testing.assert_close(design, torch.zeros_like(design))
    if wrong_gradient:
        assert not any(row["used_for_validation"] for row in probes)
    else:
        assert len(probes) == 3
        assert not probes[0]["passed"]
        assert sum(row["used_for_validation"] for row in probes) == 2


def test_invalid_wolfe_trial_recovers_with_a_bounded_gradient_step():
    parameter = torch.nn.Parameter(torch.zeros(1, dtype=torch.float64))
    model = torch.nn.Module()
    model.register_parameter("design", parameter)
    rejected = []

    def objective():
        if parameter.detach().item() > 0.4:
            rejected.append(parameter.item())
            raise ValueError("Trial leaves the simulation domain")
        return (parameter - 2).square().sum(), parameter.detach()

    def restore(value):
        with torch.no_grad():
            parameter.copy_(value)

    hooks = []

    def attach_hooks(model, optimizer):
        hook = Mock(spec=["close"])
        hooks.append(hook)
        return hook

    step = case_callback(
        "9_beam/main.py", "optimize_once",
        model=model, parameters=SimpleNamespace(U=lambda: parameter),
        args=SimpleNamespace(inner_iterations=3), loss_scale=1.0,
        world=SimpleNamespace(retrieve=lambda: None, is_valid=lambda: True),
        objective=objective, restore=restore,
        DiffSimLR=attach_hooks,
    )
    loss = step()
    assert len(hooks) == len(rejected) + 1
    for hook in hooks:
        hook.close.assert_called_once_with()
    assert len(rejected) == 2
    assert parameter.item() == 0.25
    assert loss < 4.0


def test_post_step_fd_counts_the_real_update_in_epoch_budget(tmp_path, monkeypatch):
    args = arguments(tmp_path, "--fd-after-first-step", "--epochs", "3", "--inner-iterations", "4")
    updates = []
    checked = []
    demo = SimpleNamespace(args=args, initial_objective=None)
    demo.evaluate = lambda: (torch.tensor(2.0), None)
    demo.optimize_once = lambda: updates.append(args.inner_iterations)

    def check(example):
        checked.append((list(updates), args.inner_iterations))
        example.fd_status = dict(passed=True)
        return []

    monkeypatch.setattr(example_runtime, "check_fd", check)
    probes, completed = example_runtime.check_before_optimization(demo)
    assert probes == []
    assert completed == 1
    assert checked == [([1], 4)]
    assert updates == [1] and args.inner_iterations == 4


@pytest.mark.parametrize("relative", CORE + ADDITIONAL)
def test_sample_shows_the_differentiable_pipeline(relative):
    source = ROOT / relative
    tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
    calls = [node.func for node in ast.walk(tree) if isinstance(node, ast.Call)]
    names = {call.id for call in calls if isinstance(call, ast.Name)}
    methods = {call.attr for call in calls if isinstance(call, ast.Attribute)}
    functions = {node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
    bindings = {
        node.args[0].value
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "create"
        and node.args
        and isinstance(node.args[0], ast.Constant)
        and isinstance(node.args[0].value, str)
        and node.args[0].value.startswith("diff/")
    }
    assert {"DiffSimParameter", "World", "DiffSimModule", "model"} <= names
    assert {"select", "objective"} <= functions
    assert {"init", "backward"} <= methods
    assert bindings, "The physical binding must be visible in the sample"
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.module == "example_runtime":
                assert {alias.name for alias in node.names} == {"RejectedTrial"}
            assert node.module not in {"native_baselines", "validate_case", "validate_examples"}
    assert not any(isinstance(node, ast.Constant) and node.value in (
        "--fd", "--gui-smoke", "results.json",
    ) for node in ast.walk(tree))
    if not relative.startswith("0_check_libuipc/"):
        assert {"zero_grad", "step"} <= methods


@pytest.mark.parametrize("case", [Path(relative).parent.name for relative in ADDITIONAL])
def test_native_baseline_notebook_calls_its_own_entrypoint(case):
    folder = ROOT / case
    ast.parse((folder / "main.py").read_text(encoding="utf-8"))
    notebook = json.loads((folder / "optimize.ipynb").read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4
    assert len({cell["id"] for cell in notebook["cells"]}) == len(notebook["cells"])
    sources = []
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            source = "".join(cell["source"])
            ast.parse(source)
            sources.append(source)
            assert cell["execution_count"] is None and not cell["outputs"]
    source = "\n".join(sources)
    assert case in source and "subprocess.run(command" in source
    assert "sys.executable" in source and "check=True" in source
    assert "rm -r" not in source and "polyfem" not in source.lower()

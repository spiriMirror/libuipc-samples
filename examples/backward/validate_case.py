"""Test one actual sample without putting test machinery in its entry point."""

from __future__ import annotations

import argparse
from importlib import util
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import torch
import uipc

from example_runtime import RejectedTrial, check_before_optimization, reserve_run_directory


def validation_options(parser):
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--inner-iterations", type=int, default=1)
    parser.add_argument("--frames", type=int)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--dt", type=float, help="Override the step size in an imported FEM case")
    parser.add_argument("--fd", action="store_true")
    parser.add_argument("--fd-steps", type=float, nargs="+")
    parser.add_argument("--fd-atol", type=float, default=5e-6)
    parser.add_argument("--fd-rtol", type=float, default=2e-3)
    parser.add_argument("--fd-max-probes", type=int, default=7)
    parser.add_argument("--fd-directions", type=int, default=3)
    parser.add_argument("--optimizer", choices=("default", "pure_gradient_descent"), default="default")
    parser.add_argument("--search-radius", type=float, default=1.0)
    parser.add_argument("--gui-smoke", action="store_true")


def check_options(args, parser):
    if args.epochs < 0 or args.inner_iterations < 1 or (args.frames is not None and args.frames < 1):
        parser.error("epochs must be nonnegative; frames and inner iterations must be positive")
    if args.gpu < 0 or args.search_radius <= 0 or not math.isfinite(args.search_radius):
        parser.error("gpu must be nonnegative and search-radius finite and positive")
    if args.dt is not None and (args.dt <= 0 or not math.isfinite(args.dt)):
        parser.error("dt must be finite and positive")
    if args.fd_steps and any(h <= 0 or not math.isfinite(h) for h in args.fd_steps):
        parser.error("FD steps must be finite and positive")
    if (not all(math.isfinite(tol) and tol >= 0 for tol in (args.fd_atol, args.fd_rtol))
            or not (args.fd_atol or args.fd_rtol)):
        parser.error("FD tolerances must be finite and nonnegative, with at least one positive")
    if args.fd_max_probes < 2 or args.fd_directions < 1:
        parser.error("FD needs at least two probes per direction and one or more directions")


def default_fd_steps(folder, variant):
    if folder.name == "12_tentacles" or (folder.name == "6_diff_Qs" and variant == "two"):
        return [3e-5, 1e-5]
    path = folder / "opt.json"
    if path.is_file():
        inputs = json.loads(path.read_text(encoding="utf-8"))
        step = inputs.get("solver", {}).get("nonlinear", {}).get("advanced", {}).get("gradient_fd_eps")
        if step is not None:
            return [float(step), 0.3 * float(step)]
    return [1e-4, 3e-5]


def smoke_viewer(show, scene, world, parameters, step, restore, targets, frames, output):
    """Exercise the sample's actual callbacks without modifying the sample viewer."""
    import polyscope as ps
    from polyscope import imgui

    schedule = (("Run / Stop", "run"), ("Reset", "reset"), ("Optimize", "optimize"))
    actions = []
    phase = 0
    original_set_callback = ps.set_user_callback
    original_show = ps.show

    def button(label):
        if phase >= len(schedule) or label != schedule[phase][0]:
            return False
        actions.append(schedule[phase][1])
        return True

    def set_callback(callback):
        def update():
            nonlocal phase
            callback()
            phase += 1

        original_set_callback(update)

    with patch.object(imgui, "Button", button), patch.object(ps, "set_user_callback", set_callback):
        with patch.object(ps, "show", lambda: original_show(forFrames=6)):
            show(scene, world, parameters, step, restore, targets, frames)
    assert actions == ["run", "reset", "optimize"]
    assert world.is_valid()
    ps.screenshot(str(output / "viewer.png"), include_UI=True)
    return actions


def main(argv=None):
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("entry", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variant", choices=("two", "three"))
    parser.add_argument("--layout")
    parser.add_argument("--fd-after-first-step", action="store_true")
    validation_options(parser)
    args = parser.parse_args(argv)
    check_options(args, parser)
    if args.fd_after_first_step and (args.gui_smoke or args.epochs < 1):
        parser.error("fd-after-first-step requires a headless run with at least one epoch")
    args.fd |= args.fd_after_first_step

    entry = args.entry.resolve()
    folder = entry.parent
    probe = folder.name == "0_check_libuipc"
    spec = util.spec_from_file_location("sample", entry)
    sample = util.module_from_spec(spec)
    sys.modules[spec.name] = sample
    spec.loader.exec_module(sample)

    sample_flags = ["--gpu", str(args.gpu)]
    if not args.gui_smoke and not probe:
        sample_flags.append("--headless")
    for key in ("frames", "variant", "layout", "dt"):
        if (value := getattr(args, key)) is not None:
            sample_flags.extend(("--" + key, str(value)))
    controls = sample.parse_args(sample_flags)
    controls.inner_iterations = args.inner_iterations
    for key in ("fd", "fd_after_first_step", "fd_atol", "fd_rtol", "fd_max_probes",
                "fd_directions", "search_radius"):
        setattr(controls, key, getattr(args, key))
    controls.fd_steps = args.fd_steps or default_fd_steps(folder, args.variant)
    controls.lr = 0.01 if folder.name == "7_diff_abd_transform" else 1.0
    controls.output = reserve_run_directory(args.output, args.output)
    scene, world, parameters, objective, optimize, restore, targets = sample.build_case(
        controls, controls.output / "world"
    )
    state = SimpleNamespace(
        args=controls, parameter=parameters, world=world, restore=restore, trace=[],
        initial_design=parameters.U().detach().clone(), backward_evaluations=0, fd_status=None,
        design_projector=None, design_check=None,
    )
    if args.optimizer == "pure_gradient_descent" and folder.name in (
        "8_bunnies", "11_puzzle_piece", "12_tentacles",
    ):
        inputs = json.loads((folder / "opt.json").read_text(encoding="utf-8"))
        bounds = inputs.get("solver", {}).get("nonlinear", {}).get("box_constraints", {}).get("bounds")
        if bounds is not None:
            lo, hi = (torch.as_tensor(v, dtype=parameters.U().dtype) for v in bounds)
            state.design_projector = lambda u: torch.minimum(torch.maximum(u, lo), hi)

    def evaluate(grad=False):
        with torch.set_grad_enabled(grad):
            loss, observations = objective()
        if not bool(torch.isfinite(loss)):
            raise RejectedTrial("Nonfinite loss")
        return loss, observations

    state.evaluate = evaluate
    initial = None if probe else evaluate()[0].item()
    state.optimizer_scale = 1.0
    if (folder / "opt.json").is_file():
        state.optimizer_scale = 1 / max(abs(initial), 1e-12)

    def step():
        if args.optimizer == "pure_gradient_descent":
            from pure_gradient_descent import pure_gradient_descent_step

            return pure_gradient_descent_step(state)["after"]
        loss = optimize()
        state.trace.append({"after": loss, "design": parameters.U().detach().tolist()})
        return loss

    state.optimize_once = step
    fd, completed, actions = None, 0, None
    if probe:
        optimize()
    else:
        if args.fd:
            fd, completed = check_before_optimization(state)
        if not args.fd or state.fd_status["passed"]:
            if args.gui_smoke:
                actions = smoke_viewer(sample.show, scene, world, parameters, step, restore,
                                       targets, controls.frames, controls.output)
            else:
                for _ in range(completed, args.epochs):
                    step()
    loss, observations = evaluate()
    result = {
        "name": folder.name + ("_" + controls.variant if hasattr(controls, "variant") else ""),
        "frames": controls.frames,
        "dt": controls.dt,
        "backend_version": uipc.__version__,
        "initial_design": state.initial_design.tolist(),
        "design": parameters.U().detach().tolist(),
        "physical_parameters": parameters.physical_values().detach().tolist(),
        "observed_dofs": observations.detach().tolist(),
        "initial_loss": initial,
        "final_loss": loss.item(),
        "finite_differences": fd,
        "finite_difference_status": state.fd_status,
        "optimization": state.trace,
        "configuration": {"epochs": args.epochs, "inner_iterations": args.inner_iterations,
                          "fd_directions": args.fd_directions, "fd_steps": controls.fd_steps},
        "metadata": {"gui_actions": actions},
    }
    (controls.output / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return 1 if state.fd_status is not None and not state.fd_status["passed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())

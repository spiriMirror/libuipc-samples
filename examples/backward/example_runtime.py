"""Shared execution and validation for the original differentiable examples.

Scene geometry, targets and parameter bindings remain in each example.
This module never imports examples from another source checkout.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
from pathlib import Path
import platform
import tempfile
import time
from typing import Callable

import numpy as np
import torch
import uipc
from uipc import Engine, Scene, World, Logger, builtin, view
from uipc.torch import DiffSimParameter, DiffSimModule, DiffSimLR

ROOT = Path(__file__).resolve().parent
SAMPLES_ROOT = ROOT.parents[1]
OUTPUT_ROOT = SAMPLES_ROOT / "output" / "examples" / "backward"


class RejectedTrial(RuntimeError):
    """The proposed design or its forward rollout is outside the objective's domain."""


def parser(description, *, frames, dt=0.01, inner=10):
    result = argparse.ArgumentParser(description=description)
    mode = result.add_mutually_exclusive_group()
    mode.add_argument(
        "--headless", action="store_true", help="Run optimization without opening a window"
    )
    mode.add_argument("--gui", action="store_true", help="Open the interactive viewer (default)")
    result.add_argument("--frames", type=int, default=frames)
    result.add_argument("--dt", type=float, default=dt)
    result.add_argument("--epochs", type=int, default=3, help="Number of headless optimizer steps")
    result.add_argument("--inner-iterations", type=int, default=inner)
    result.add_argument("--lr", type=float, default=1.0)
    result.add_argument(
        "--optimizer", choices=["default", "pure_gradient_descent"], default="default",
        help="Use the example's optimizer or take negative-gradient steps with a forward line search.",
    )
    result.add_argument("--search-radius", type=float, default=1.0,
                        help="Initial gradient step length relative to max(1, max(abs(initial design)))")
    result.add_argument("--gpu", type=int, default=0, help="CUDA device index")
    result.add_argument(
        "--verbose", action="store_true", help="Print native nonlinear/linear solver diagnostics"
    )
    result.add_argument(
        "--resistance",
        type=float,
        default=1e9,
        help="Requested contact resistance; the native initialization clamp applies",
    )
    result.add_argument("--newton-tol", type=float, default=1e-8)
    result.add_argument(
        "--adjoint-tol",
        type=float,
        default=1e-14,
        help="Relative preconditioned-residual target for backward solves",
    )
    result.add_argument("--assets", type=Path, default=SAMPLES_ROOT / "assets")
    result.add_argument(
        "--output", type=Path, help="New run directory (must not already contain results)"
    )
    result.add_argument(
        "--fd", action="store_true", help="Check the objective gradient using a stable FD step pair"
    )
    result.add_argument(
        "--fd-after-first-step",
        action="store_true",
        help="Headless: check FD after one actual optimizer iteration (counted in epochs)",
    )
    result.add_argument(
        "--fd-steps",
        type=float,
        nargs="+",
        default=[1e-4, 3e-5],
        help="Initial relative FD probes, multiplied by max(1, abs(design coordinate))",
    )
    result.add_argument("--fd-atol", type=float, default=5e-6)
    result.add_argument("--fd-rtol", type=float, default=2e-3)
    result.add_argument(
        "--fd-max-probes",
        type=int,
        default=7,
        help="Maximum FD probes per direction when the initial pair is unresolved",
    )
    result.add_argument(
        "--fd-directions",
        type=int,
        default=3,
        help="Number of directional checks when there are more than eight design variables",
    )
    result.add_argument(
        "--gui-smoke",
        action="store_true",
        help="Open viewer, run one real optimization step, render and close",
    )
    return result


def reserve_run_directory(requested, default):
    run = (requested or default).resolve()
    run.parent.mkdir(parents=True, exist_ok=True)
    if requested is None:
        try:
            run.mkdir()
        except FileExistsError:
            run = Path(tempfile.mkdtemp(prefix=run.name + "-", dir=run.parent))
    else:
        run.mkdir(exist_ok=True)
        if any(run.iterdir()):
            raise FileExistsError(f"Refusing to overwrite an existing run: {run}")
    # An explicit empty directory can otherwise be selected twice before the
    # first Engine has written anything. Only one process can claim it.
    (run / ".uipc-run").touch(exist_ok=False)
    return run


def prepare(args, name):
    if args.headless and args.gui_smoke:
        raise ValueError("gui-smoke requires the interactive viewer")
    if args.fd_after_first_step:
        if not args.headless or args.epochs < 1:
            raise ValueError("fd-after-first-step requires headless mode and at least one epoch")
        args.fd = True
    if args.frames < 1 or args.epochs < 0 or args.inner_iterations < 1:
        raise ValueError("frames/inner-iterations must be positive and epochs nonnegative")
    if not np.isfinite(args.search_radius) or args.search_radius <= 0:
        raise ValueError("search-radius must be finite and positive")
    controls = np.array([args.dt, args.lr, args.newton_tol], dtype=float)
    if not np.isfinite(controls).all() or np.any(controls <= 0):
        raise ValueError("dt, lr and newton-tol must be finite and positive")
    if not np.isfinite(args.adjoint_tol) or not 0 < args.adjoint_tol < 1:
        raise ValueError("adjoint-tol must be finite and strictly between zero and one")
    if not np.isfinite(args.resistance) or args.resistance < 0:
        raise ValueError("Differentiation requires a finite nonnegative contact resistance")
    if args.gpu < 0 or any(not np.isfinite(step) or step <= 0 for step in args.fd_steps):
        raise ValueError("GPU index must be nonnegative and FD steps positive")
    tolerances = np.array([args.fd_atol, args.fd_rtol])
    if not np.isfinite(tolerances).all() or np.any(tolerances < 0) or not np.any(tolerances > 0):
        raise ValueError("FD tolerances must be finite and nonnegative, with at least one positive")
    if args.fd_directions < 1:
        raise ValueError("fd-directions must be positive")
    if args.fd_max_probes < 2:
        raise ValueError("fd-max-probes must be at least two")
    args.assets = args.assets.resolve()
    if not args.assets.is_dir():
        raise FileNotFoundError(f"Assets directory not found: {args.assets}")
    args.output = reserve_run_directory(
        args.output, OUTPUT_ROOT / name / time.strftime("%Y%m%d-%H%M%S")
    )
    Logger.set_level(Logger.Level.Info if args.verbose else Logger.Level.Warn)
    return args


def config(args, *, contact=True, friction=True, d_hat=0.001, gravity=-9.81):
    cfg = Scene.default_config()
    cfg["dt"] = args.dt
    cfg["gravity"] = [[0.0], [float(gravity)], [0.0]]
    cfg["contact"]["enable"] = contact
    cfg["contact"]["friction"]["enable"] = friction
    cfg["contact"]["d_hat"] = d_hat
    cfg["newton"]["semi_implicit"]["enable"] = 0
    cfg["newton"]["velocity_tol"] = args.newton_tol
    cfg["newton"]["velocity_tol_relative"] = 0.0
    cfg["linear_system"]["tol_rate"] = 1e-10
    cfg["diff_sim"]["linear_system"]["tol_rate"] = args.adjoint_tol
    return cfg


def parameter(scene, initial, mapping=None):
    initial = torch.as_tensor(initial, dtype=torch.float64).reshape(-1)
    result = DiffSimParameter(scene, initial.numel(), mapping)
    with torch.no_grad():
        result.U().copy_(initial)
        result.sync()
    return result


def attribute(collection, name, value):
    found = collection.find(name)
    return found if found is not None else collection.create(name, value)


def offset(slot):
    return int(np.asarray(view(slot.geometry().meta().find(builtin.dof_offset))).reshape(-1)[0])


def tet_volume(mesh):
    x = np.asarray(view(mesh.positions())).reshape(-1, 3)
    t = np.asarray(view(mesh.tetrahedra().topo())).reshape(-1, 4)
    edges = np.stack([x[t[:, j]] - x[t[:, 0]] for j in (1, 2, 3)], axis=-1)
    return float(np.abs(np.linalg.det(edges)).sum() / 6)


def affine_points(q, points):
    """Native libuipc stores q=(translation, row0(A), row1(A), row2(A))."""
    return q[..., :3].unsqueeze(-2) + torch.einsum(
        "...ij,vj->...vi",
        q[..., 3:].reshape(*q.shape[:-1], 3, 3),
        torch.as_tensor(points, dtype=q.dtype, device=q.device),
    )


def fd_stable_pair(rows):
    """Require adjacent tested steps to agree with AD and with each other."""
    order = sorted(range(len(rows)), key=lambda i: rows[i]["relative_step"], reverse=True)
    for a, b in zip(order, order[1:]):
        left, right = rows[a], rows[b]
        if left["relative_step"] < 1.5 * right["relative_step"]:
            continue
        if not left["passed"] or not right["passed"]:
            continue
        tolerance = min(left["tolerance"], right["tolerance"])
        if abs(left["fd"] - right["fd"]) <= tolerance:
            return [a, b]
    return None


def fd_error_ratio(error, tolerance):
    # With only a relative tolerance, two matching zero derivatives give 0/0.
    return error / tolerance if tolerance else (0.0 if error == 0 else float("inf"))


@dataclass
class Demo:
    name: str
    args: argparse.Namespace
    scene: Scene
    parameter: DiffSimParameter
    select: Callable
    loss: Callable
    metadata: dict = field(default_factory=dict)
    targets: np.ndarray | None = None
    optimizer_kind: str = "lbfgs"
    slots: list = field(default_factory=list)
    forward_evaluations: int = 0
    backward_evaluations: int = 0
    trace: list = field(default_factory=list)
    design_check: Callable | None = None
    state_check: Callable | None = None
    extra_report: Callable | None = None
    design_projector: Callable | None = None
    optimizer_scale: float = 1.0
    fd_status: dict | None = None
    initial_objective: float | None = None

    def __post_init__(self):
        cfg = Engine.default_config()
        cfg["gpu"]["device"] = self.args.gpu
        cfg["extras"]["gui"]["enable"] = not self.args.headless
        self.engine = Engine("cuda", str(self.args.output / "world"), cfg)
        self.world = World(self.engine)
        self.world.init(self.scene)
        if not self.world.is_valid():
            raise RuntimeError(
                "Scene initialization failed; see the native diagnostics in the run directory"
            )

        def select(info):
            if not self.engine.frame_stats()["converged"]:
                raise RejectedTrial(f"Forward frame {info.frame()} did not converge")
            return self.select(info)

        self.module = DiffSimModule(self.world, self.args.frames, self.parameter, select)
        self.initial_design = self.parameter.U().detach().clone()

    def evaluate(self, grad=False):
        if self.design_check:
            self.design_check()
        with torch.set_grad_enabled(grad):
            output = self.module()
            if self.state_check:
                self.state_check(output)
            value = self.loss(output)
        self.forward_evaluations += 1
        if value.ndim != 0:
            raise RuntimeError("The objective must be a scalar")
        if not bool(torch.isfinite(value)):
            raise RejectedTrial("The objective must be finite")
        return value, output

    def restore(self, design):
        self._recover_initial_frame()
        with torch.no_grad():
            previous = self.parameter.U().detach().clone()
            try:
                self.parameter.U().copy_(design)
                if self.design_check:
                    self.design_check()
                self.parameter.sync()
            except Exception:
                self.parameter.U().copy_(previous)
                raise

    def _recover_initial_frame(self):
        if not self.world.recover(0) or self.world.frame() != 0:
            raise RuntimeError("Could not recover the simulation checkpoint at frame 0")

    def reset(self):
        self._recover_initial_frame()
        self.parameter.sync()
        self.world.retrieve()

    def check_fd(self):
        baseline = self.parameter.U().detach().clone()
        physical_baseline = self.parameter.physical_values().detach().clone()
        self.fd_status = None
        if baseline.numel() == 0:
            raise ValueError("No selected design coordinates to validate")
        groups = []
        results = []
        try:
            value, _ = self.evaluate(True)
            (gradient,) = torch.autograd.grad(value, self.parameter.U())
            self.backward_evaluations += 1
            if not bool(torch.isfinite(gradient).all()):
                raise RuntimeError("Nonfinite objective gradient")
            scale = baseline.abs().clamp_min(1.0)
            directions = []
            if baseline.numel() <= 8:
                for axis in range(baseline.numel()):
                    direction = torch.zeros_like(baseline)
                    direction[axis] = scale[axis]
                    directions.append((dict(kind="coordinate", axis=axis), direction))
            else:
                weighted = gradient.detach() * scale
                if weighted.norm() > 0:
                    directions.append(
                        (dict(kind="gradient", axis=None), scale * weighted / weighted.norm())
                    )
                rng = torch.Generator().manual_seed(0)
                while len(directions) < self.args.fd_directions:
                    direction = torch.randn(
                        baseline.numel(), generator=rng, dtype=torch.float64
                    ).to(baseline.device)
                    directions.append(
                        (
                            dict(kind="random", axis=None, seed=0, number=len(directions)),
                            scale * direction / direction.norm(),
                        )
                    )
                np.savez_compressed(
                    self.args.output / "fd_directions.npz",
                    **{str(i): d.detach().cpu().numpy() for i, (_, d) in enumerate(directions)},
                )
            largest, smallest = max(self.args.fd_steps), min(self.args.fd_steps)
            candidates = list(self.args.fd_steps) + [
                3 * largest,
                smallest / 3,
                smallest / 10,
                10 * largest,
                smallest / 30,
            ]
            steps = []
            for step in candidates:
                if not any(abs(step - old) <= 1e-12 * max(step, old) for old in steps):
                    steps.append(step)
            steps = steps[:self.args.fd_max_probes]
            probe_grid = steps
            for number, (description, direction) in enumerate(directions):
                steps = list(probe_grid)
                analytic = torch.dot(gradient.flatten(), direction.flatten()).item()
                first = len(results)
                rows = []
                pair = None
                for step in steps:
                    row = dict(
                        description,
                        direction=number,
                        relative_step=step,
                        direction_norm=direction.norm().item(),
                        analytic=analytic,
                        used_for_validation=False,
                    )
                    try:
                        values = []
                        for multiplier in (-2, -1, 1, 2):
                            self.restore(baseline + multiplier * step * direction)
                            values.append(self.evaluate()[0].item())
                        fd = (values[0] - 8 * values[1] + 8 * values[2] - values[3]) / (12 * step)
                        error = abs(analytic - fd)
                        absolute_tolerance = self.args.fd_atol / max(1.0, self.optimizer_scale)
                        tolerance = absolute_tolerance + self.args.fd_rtol * max(
                            abs(fd), abs(analytic)
                        )
                        row.update(
                            fd=fd,
                            samples=values,
                            absolute_error=error,
                            tolerance=tolerance,
                            passed=error <= tolerance,
                        )
                        print(
                            f"FD {number+1}/{len(directions)}, h={step:g}: "
                            f"AD={analytic:.8g}, FD={fd:.8g}, "
                            f"error/tolerance={fd_error_ratio(error, tolerance):.3g}",
                            flush=True,
                        )
                    except (ValueError, RejectedTrial) as error:
                        # A perturbation may leave the rest-mesh domain or fail to converge.
                        row.update(fd=None, passed=False, invalid=str(error))
                        print(f"FD h={step:g}: invalid perturbation: {error}", flush=True)
                    rows.append(row)
                    results.append(row)
                    pair = fd_stable_pair(rows)
                    if pair is not None:
                        for index in pair:
                            rows[index]["used_for_validation"] = True
                    (self.args.output / "fd_progress.json").write_text(
                        json.dumps(results, indent=2), encoding="utf-8"
                    )
                    if pair is not None:
                        break
                    if len(rows) == len(self.args.fd_steps) and len(rows) >= 2:
                        # Prefer refinement for decreasing truncation error,
                        # but larger steps when the smaller probe is noisier.
                        low = min(rows, key=lambda row: row["relative_step"])
                        high = max(rows, key=lambda row: row["relative_step"])
                        refine = high.get("fd") is None or (
                            low.get("fd") is not None
                            and low["absolute_error"] <= high["absolute_error"]
                        )
                        remaining = steps[len(rows) :]
                        smaller = sorted((h for h in remaining if h < smallest), reverse=True)
                        larger = sorted(h for h in remaining if h >= smallest)
                        steps[len(rows) :] = smaller + larger if refine else larger + smaller
                groups.append(
                    dict(
                        description,
                        direction=number,
                        passed=pair is not None,
                        accepted_steps=[rows[i]["relative_step"] for i in pair] if pair else [],
                        probe_indices=list(range(first, len(results))),
                    )
                )
            self.fd_status = dict(
                passed=all(group["passed"] for group in groups),
                groups=groups,
                design=baseline.tolist(),
                physical_parameters=physical_baseline.tolist(),
                stage=(
                    "after_one_actual_optimizer_iteration"
                    if self.args.fd_after_first_step
                    else "initial"
                ),
                rule="Two adjacent tested step sizes separated by at least a factor of 1.5 must both match AD and agree with one another within the stricter of their error tolerances.",
            )
            return results
        finally:
            self.restore(baseline)

    def optimize_once(self):
        if getattr(self.args, "optimizer", "default") == "pure_gradient_descent":
            from pure_gradient_descent import pure_gradient_descent_step

            return pure_gradient_descent_step(self)
        baseline = self.parameter.U().detach().clone()
        try:
            return self._default_step(baseline)
        except Exception:
            if self.world.is_valid():
                self.restore(baseline)
                self.world.retrieve()
            raise

    def _default_step(self, baseline):
        before = self.evaluate()[0].item()
        failures = []
        # A failed native trial must not leave the next trial at a different
        # design or reuse an optimizer history belonging to the rejected step.
        for attempt in range(8):
            self.restore(baseline)
            rate = self.args.lr * (0.5**attempt)
            fallback = self.optimizer_kind != "adamax" and attempt > 0
            inner_iterations = 1 if fallback else self.args.inner_iterations
            if self.optimizer_kind == "adamax":
                optimizer = torch.optim.Adamax(self.module.parameters(), lr=rate)
            else:
                optimizer = torch.optim.LBFGS(
                    self.module.parameters(),
                    lr=rate,
                    max_iter=inner_iterations,
                    max_eval=max(12, 2 * self.args.inner_iterations),
                    history_size=10,
                    # A fresh one-iteration LBFGS update is a normalized
                    # gradient step. Do not let Wolfe re-expand a step after
                    # a simulation/domain failure.
                    line_search_fn=None if fallback else "strong_wolfe",
                    tolerance_grad=1e-12,
                    tolerance_change=1e-15,
                )
            feasibility = DiffSimLR(self.module, optimizer)

            def closure():
                optimizer.zero_grad()
                value, _ = self.evaluate(True)
                scaled = value * self.optimizer_scale
                scaled.backward()
                self.backward_evaluations += 1
                if self.parameter.U().grad is None or not bool(
                    torch.isfinite(self.parameter.U().grad).all()
                ):
                    raise RuntimeError("Nonfinite or missing physical gradient")
                return scaled

            try:
                if self.optimizer_kind == "adamax":
                    for _ in range(self.args.inner_iterations):
                        optimizer.step(closure)
                else:
                    optimizer.step(closure)
                if self.design_projector:
                    self.restore(self.design_projector(self.parameter.U().detach()))
                after = self.evaluate()[0].item()
                if after > before + 1e-10 * max(1.0, abs(before)):
                    raise RuntimeError(f"Trial increased the objective from {before} to {after}")
                record = dict(
                    before=before,
                    after=after,
                    learning_rate=rate,
                    inner_iterations=inner_iterations,
                    method="gradient_backtracking" if fallback else self.optimizer_kind,
                    rejected_trials=failures,
                    design=self.parameter.U().detach().tolist(),
                    physical_parameters=self.parameter.physical_values().detach().tolist(),
                )
                self.world.retrieve()
                self.trace.append(record)
                print(
                    json.dumps(
                        {
                            key: record[key]
                            for key in ("before", "after", "learning_rate", "rejected_trials")
                        }
                        | dict(
                            parameter_count=len(record["design"]),
                            physical_preview=record["physical_parameters"][:6],
                        )
                    ),
                    flush=True,
                )
                return record
            except (RuntimeError, ValueError, uipc.Exception) as error:
                failures.append(str(error).splitlines()[0])
            finally:
                # The scheduler owns a step hook. Releasing it avoids retaining
                # an optimizer/module cycle between independent attempts.
                feasibility._hook.remove()
        raise RuntimeError(
            "No acceptable optimization step after eight retries: " + "; ".join(failures)
        )

    def report(self, fd=None):
        value, output = self.evaluate()
        self.world.retrieve()
        record = dict(
            name=self.name,
            frames=self.args.frames,
            dt=self.args.dt,
            backend_version=uipc.__version__,
            torch_version=torch.__version__,
            python_version=platform.python_version(),
            configuration={
                key: str(value) if isinstance(value, Path) else value
                for key, value in vars(self.args).items()
            },
            metadata=self.metadata,
            initial_design=self.initial_design.tolist(),
            design=self.parameter.U().detach().tolist(),
            physical_parameters=self.parameter.physical_values().detach().tolist(),
            final_loss=value.item(),
            initial_loss=(
                self.initial_objective
                if self.initial_objective is not None
                else (self.trace[0]["before"] if self.trace else None)
            ),
            observed_dofs=output.detach().tolist(),
            finite_differences=fd,
            finite_difference_status=self.fd_status,
            optimization=self.trace,
            forward_evaluations=self.forward_evaluations,
            backward_evaluations=self.backward_evaluations,
        )
        record["optimizer_objective_scale"] = self.optimizer_scale
        if self.extra_report:
            record.update(self.extra_report(output))
        (self.args.output / "results.json").write_text(
            json.dumps(record, indent=2), encoding="utf-8"
        )
        if self.slots:
            transforms = {
                str(i): np.array(view(slot.geometry().transforms()), copy=True)
                for i, slot in enumerate(self.slots)
            }
            np.savez(self.args.output / "final_transforms.npz", **transforms)
        return record


def show(demo):
    import polyscope as ps
    from polyscope import imgui
    from uipc.gui import SceneGUI

    ps.set_program_name(demo.name)
    ps.init()
    ps.set_up_dir("y_up")
    gui = SceneGUI(demo.scene, surf_type="split")
    gui.register()
    if demo.targets is not None:
        target = ps.register_point_cloud("Target", np.asarray(demo.targets).reshape(-1, 3))
        target.set_color((0.9, 0.15, 0.15))
        target.set_radius(0.015, relative=True)

    def fit_view():
        ps.update_scene_extents()
        lo, hi = map(np.asarray, ps.get_bounding_box())
        center = (lo + hi) / 2
        diagonal = max(float(np.linalg.norm(hi - lo)), 1e-3)
        direction = np.array([1.0, 0.7, 2.0])
        direction /= np.linalg.norm(direction)
        ps.look_at(center + 2 * diagonal * direction, center)

    # Fit all objects with space for the controls. Optimization preserves
    # the user's camera unless Fit View is selected.
    fit_view()
    state = dict(run=False, error="", loss=None, smoke_phase=0, actions=[])

    def update():
        imgui.TextUnformatted(f"Frame: {demo.world.frame()} / {demo.args.frames}")
        physical = demo.parameter.physical_values().detach()
        preview = ", ".join(f"{v:.6g}" for v in physical[:6].tolist())
        imgui.TextUnformatted(
            f"Parameters: {preview}"
            + (f" ... ({physical.numel()} entries)" if physical.numel() > 6 else "")
        )
        if state["loss"] is not None:
            imgui.TextUnformatted(f"Loss: {state['loss']:.8g}")
        try:
            if imgui.Button("Fit View"):
                fit_view()
            phase = state["smoke_phase"] if demo.args.gui_smoke else -1
            if imgui.Button("Run / Stop") or phase == 0:
                state["run"] = not state["run"]
                if state["run"]:
                    demo.reset()
                    gui.update()
                    state["actions"].append("run")
            if imgui.Button("Reset") or phase == 1:
                state["run"] = False
                demo.reset()
                gui.update()
                state["actions"].append("reset")
            optimize = imgui.Button("Optimize")
            if phase == 2:
                optimize = True
            if optimize:
                state["run"] = False
                state["loss"] = demo.optimize_once()["after"]
                gui.update()
                state["actions"].append("optimize")
                demo.metadata["gui_actions"] = list(state["actions"])
                demo.report()
            if state["run"]:
                if demo.world.frame() < demo.args.frames:
                    demo.world.advance()
                    if not demo.world.is_valid() or not demo.engine.frame_stats()["converged"]:
                        raise RuntimeError(f"Preview failed at frame {demo.world.frame()}")
                    demo.world.retrieve()
                    gui.update()
                else:
                    state["run"] = False
            state["smoke_phase"] += 1
        except Exception as error:
            state["error"] = str(error).splitlines()[0]
            state["run"] = False
            if demo.args.gui_smoke:
                raise
        if state["error"]:
            imgui.TextUnformatted(state["error"])

    ps.set_user_callback(update)
    ps.show(forFrames=6 if demo.args.gui_smoke else None)
    if demo.args.gui_smoke:
        if state["error"] or state["actions"] != ["run", "reset", "optimize"]:
            raise RuntimeError(f"GUI smoke did not complete its actions: {state}")
        ps.screenshot(str(demo.args.output / "viewer.png"), include_UI=True)
    ps.remove_all_structures()


def run(demo):
    if demo.args.headless:
        demo.initial_objective = demo.evaluate()[0].item()
        print(f"Initial loss: {demo.initial_objective:.12g}", flush=True)
    completed = 0
    if demo.args.fd_after_first_step:
        print("Checking FD at the design reached by one actual optimizer iteration.", flush=True)
        original_inner = demo.args.inner_iterations
        try:
            demo.args.inner_iterations = 1
            demo.optimize_once()
        finally:
            demo.args.inner_iterations = original_inner
        completed = 1
    fd = demo.check_fd() if demo.args.fd else None
    if fd is not None and not demo.fd_status["passed"]:
        demo.report(fd)
        raise RuntimeError(
            f"Finite-difference check failed; see {demo.args.output / 'results.json'}"
        )
    if demo.args.headless:
        for _ in range(completed, demo.args.epochs):
            demo.optimize_once()
        demo.report(fd)
    else:
        show(demo)
        demo.report(fd)
    print(f"Results: {demo.args.output}", flush=True)
    return 0

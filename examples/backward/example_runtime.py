"""Optional finite-difference checks and output paths for the sample suite."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
OUTPUT_ROOT = ROOT.parents[1] / "output" / "examples" / "backward"


class RejectedTrial(RuntimeError):
    """The proposed design or its forward rollout is outside the objective's domain."""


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


def check_before_optimization(example):
    """Optionally take one real step before checking gradients."""
    completed = 0
    if example.args.fd_after_first_step:
        print("Checking FD at the design reached by one actual optimizer iteration.", flush=True)
        original_inner = example.args.inner_iterations
        try:
            example.args.inner_iterations = 1
            example.optimize_once()
        finally:
            example.args.inner_iterations = original_inner
        completed = 1
    return check_fd(example), completed


def check_fd(example):
    baseline = example.parameter.U().detach().clone()
    physical_baseline = example.parameter.physical_values().detach().clone()
    example.fd_status = None
    if baseline.numel() == 0:
        raise ValueError("No selected design coordinates to validate")
    groups = []
    results = []
    try:
        value, _ = example.evaluate(True)
        (gradient,) = torch.autograd.grad(value, example.parameter.U())
        example.backward_evaluations += 1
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
            while len(directions) < example.args.fd_directions:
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
                example.args.output / "fd_directions.npz",
                **{str(i): d.detach().cpu().numpy() for i, (_, d) in enumerate(directions)},
            )
        largest, smallest = max(example.args.fd_steps), min(example.args.fd_steps)
        candidates = list(example.args.fd_steps) + [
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
        steps = steps[:example.args.fd_max_probes]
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
                        example.restore(baseline + multiplier * step * direction)
                        values.append(example.evaluate()[0].item())
                    fd = (values[0] - 8 * values[1] + 8 * values[2] - values[3]) / (12 * step)
                    error = abs(analytic - fd)
                    absolute_tolerance = example.args.fd_atol / max(1.0, example.optimizer_scale)
                    tolerance = absolute_tolerance + example.args.fd_rtol * max(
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
                (example.args.output / "fd_progress.json").write_text(
                    json.dumps(results, indent=2), encoding="utf-8"
                )
                if pair is not None:
                    break
                if len(rows) == len(example.args.fd_steps) and len(rows) >= 2:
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
        example.fd_status = dict(
            passed=all(group["passed"] for group in groups),
            groups=groups,
            design=baseline.tolist(),
            physical_parameters=physical_baseline.tolist(),
            stage=(
                "after_one_actual_optimizer_iteration"
                if example.args.fd_after_first_step
                else "initial"
            ),
            rule="Two adjacent tested step sizes separated by at least a factor of 1.5 must both match AD and agree with one another within the stricter of their error tolerances.",
        )
        return results
    finally:
        example.restore(baseline)

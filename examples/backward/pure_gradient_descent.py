"""Backtracking line search along the negative adjoint gradient in design space."""

import json
import math

import torch
import uipc
from uipc.diff_sim import LearningRateFeature
from uipc.torch.diff_sim_module import BufferUtils

from example_runtime import RejectedTrial


@torch.no_grad()
def _feasible_trial(demo, feasibility, base, direction, length):
    """Shorten the step on the same ray until its mapped design is feasible."""
    demo.restore(base)
    for _ in range(12):
        candidate = base + length * direction
        if torch.equal(candidate, base):
            return None
        if demo.design_projector and not torch.equal(demo.design_projector(candidate.clone()), candidate):
            length *= 0.5
            continue
        demo.parameter.U().copy_(candidate)
        if demo.design_check:
            try:
                demo.design_check()
            except ValueError:
                length *= 0.5
                continue
        try:
            physical = demo.parameter.physical_values().detach().to("cpu", torch.float64).contiguous()
            if not torch.isfinite(physical).all():
                raise ValueError("Physical parameters must be finite")
            rate = feasibility.learning_rate(BufferUtils.tensor2bufferview(physical))
            if not math.isfinite(rate) or rate < 0:
                raise RuntimeError(f"Invalid native feasibility fraction: {rate}")
            if rate >= 1 - 1e-12:
                demo.parameter.sync()
                return candidate, length
        except (ValueError, uipc.Exception):
            if not demo.world.is_valid():
                raise
            demo.restore(base)
            length *= 0.5
            continue
        length *= max(0.1, min(0.8, 0.9 * rate))
    raise RejectedTrial("No feasible step found along the negative gradient")


def pure_gradient_descent_step(demo):
    """Choose a positive step length using full forward losses on a single ray."""
    base = demo.parameter.U().detach().clone()
    initial_length = demo.args.lr * demo.args.search_radius
    # A larger parameter count alone should not enlarge the first trial.
    initial_length *= max(1.0, demo.initial_design.abs().max().item())
    if not math.isfinite(initial_length) or initial_length <= 0:
        raise ValueError("Initial line search step must be finite and positive")
    previous = demo.trace[-1] if demo.trace and demo.trace[-1].get("method") == "pure_gradient_descent" else {}
    radius = previous.get("next_radius", initial_length)
    budget = demo.args.inner_iterations
    feasibility = demo.world.features().find(LearningRateFeature)
    if feasibility is None:
        raise RuntimeError("The world has no differentiable learning-rate feature")

    winner = base
    accepted_length = 0.0
    failures = []
    trials = []
    try:
        loss, _ = demo.evaluate(True)
        before = best = loss.item()
        if not loss.requires_grad:
            raise RuntimeError("The objective has no gradient with respect to the design")
        (gradient,) = torch.autograd.grad(loss, demo.parameter.U())
        demo.backward_evaluations += 1
        norm = gradient.norm().item()
        if not math.isfinite(norm):
            raise RuntimeError("The adjoint returned a nonfinite design gradient")
        if norm > 0:
            direction = -gradient.detach() / norm
            length = radius if budget == 1 else 2 * radius
            for _ in range(budget):
                try:
                    proposal = _feasible_trial(demo, feasibility, base, direction, length)
                    if proposal is None:
                        break
                    candidate, length = proposal
                    value = demo.evaluate(False)[0].item()
                    trials.append({"length": length, "loss": value})
                    if value < best and value <= before - 1e-4 * length * norm:
                        best, winner, accepted_length = value, candidate, length
                except RejectedTrial as error:
                    if not demo.world.is_valid():
                        raise
                    failures.append(str(error).splitlines()[0])
                length *= 0.5

        # Recheck the decrease on a new rollout and leave the viewer at its end.
        demo.restore(winner)
        try:
            after = demo.evaluate(False)[0].item()
        except RejectedTrial as error:
            if not accepted_length or not demo.world.is_valid():
                raise
            failures.append(str(error).splitlines()[0])
            after = math.inf
        if accepted_length and (after >= before or after > before - 1e-4 * accepted_length * norm):
            winner, accepted_length = base, 0.0
            demo.restore(base)
            after = demo.evaluate(False)[0].item()

        next_radius = accepted_length * 1.25 if accepted_length else radius * 0.25
        demo.world.retrieve()
        record = dict(
            method="pure_gradient_descent", selected="gradient" if accepted_length else "incumbent",
            before=before, after=after, learning_rate=demo.args.lr,
            inner_iterations=budget, radius=radius, next_radius=next_radius,
            gradient_norm=norm, step_length=accepted_length,
            alpha=accepted_length / norm if accepted_length else 0.0,
            trials=trials, rejected_trials=failures,
            design=winner.tolist(),
            physical_parameters=demo.parameter.physical_values().detach().tolist(),
        )
        demo.trace.append(record)
    except Exception:
        if demo.world.is_valid():
            demo.restore(base)
            demo.world.retrieve()
        raise
    print(json.dumps({k: record[k] for k in ("method", "before", "after", "alpha")}), flush=True)
    return record

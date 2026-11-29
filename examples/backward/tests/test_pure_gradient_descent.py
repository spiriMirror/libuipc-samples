"""CPU controls for the adjoint gradient line search and trial restoration."""

from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pure_gradient_descent import pure_gradient_descent_step
from example_runtime import RejectedTrial


class ObjectiveDemo:
    """Use autograd for loss gradients and keep an independent mock native design."""

    def __init__(self, initial, objective):
        self.design = torch.nn.Parameter(torch.as_tensor(initial, dtype=torch.float64).clone())
        self.initial_design = self.design.detach().clone()
        self.native_design = self.initial_design.clone()
        self.objective = objective
        self.parameter = SimpleNamespace(U=lambda: self.design,
                                         physical_values=lambda: self.design,
                                         sync=self.sync)
        self.module = torch.nn.Module()
        self.module.register_parameter("design", self.design)
        self.feasibility = SimpleNamespace(learning_rate=lambda candidate: 1.0)
        self.world = SimpleNamespace(
            recover=lambda frame: frame == 0,
            is_valid=lambda: True,
            retrieve=lambda: None,
            features=lambda: SimpleNamespace(find=lambda feature: self.feasibility),
        )
        self.args = SimpleNamespace(search_radius=1.0, lr=1.0, inner_iterations=3)
        self.trace = []
        self.rollouts = []
        self.design_check = None
        self.design_projector = None
        self.optimizer_scale = 1.0
        self.backward_evaluations = 0
        self.forward_evaluations = 0

    def sync(self):
        self.native_design.copy_(self.design.detach())

    def restore(self, design):
        with torch.no_grad():
            self.design.copy_(design)
            if self.design_check:
                self.design_check()
            self.sync()

    def evaluate(self, grad=False):
        if self.design_check:
            self.design_check()
        self.sync()
        self.rollouts.append(self.native_design.clone())
        self.forward_evaluations += 1
        with torch.set_grad_enabled(grad):
            return self.objective(self.design), self.design.detach().clone()


def test_zero_gradient_on_a_shelf_keeps_the_incumbent():
    def shelf(x):
        high_loss = 10 + 0 * x[0]
        return torch.where(x[0] >= 0.25, (x[0] - 1.0).square(), high_loss)

    demo = ObjectiveDemo([0.0], shelf)
    assert torch.autograd.grad(shelf(demo.design), demo.design)[0].item() == 0.0
    record = pure_gradient_descent_step(demo)
    assert record["after"] == record["before"] == 10.0
    assert record["alpha"] == 0 and not record["trials"]
    assert all(torch.equal(point, demo.initial_design) for point in demo.rollouts)
    assert shelf(demo.design).item() == pytest.approx(record["after"])
    torch.testing.assert_close(demo.native_design, demo.design.detach())


@pytest.mark.parametrize("objective", [lambda x: x.detach().sum(), lambda x: x[0].sqrt()])
def test_missing_or_nonfinite_gradient_fails_at_the_incumbent(objective):
    demo = ObjectiveDemo([0.0], objective)
    with pytest.raises(RuntimeError, match="gradient"):
        pure_gradient_descent_step(demo)
    assert all(torch.equal(point, demo.initial_design) for point in demo.rollouts)
    torch.testing.assert_close(demo.design.detach(), demo.initial_design)
    torch.testing.assert_close(demo.native_design, demo.initial_design)
    assert not demo.trace


def test_rejected_candidates_leave_the_incumbent_usable():
    demo = ObjectiveDemo([0.0], lambda x: (x[0] - 1.0).square())
    rejected = []

    def require_origin():
        if demo.design.item() != 0.0:
            rejected.append(demo.design.item())
            raise ValueError("Trial design leaves the feasible domain")

    demo.design_check = require_origin
    record = pure_gradient_descent_step(demo)
    assert rejected
    assert record["after"] == pytest.approx(1.0)
    torch.testing.assert_close(demo.design, demo.initial_design)
    torch.testing.assert_close(demo.native_design, demo.initial_design)
    demo.design_check = None
    assert pure_gradient_descent_step(demo)["after"] < 1.0


def test_nonlinear_feasibility_is_rechecked_before_rollout():
    demo = ObjectiveDemo([0.0], lambda x: (x[0] - 2.0).square())
    demo.parameter.physical_values = lambda: demo.design.exp()
    limited = []

    def feasible_fraction(candidate):
        old = demo.native_design.exp().item()
        proposed = demo.parameter.physical_values().item()
        if proposed <= 1.5:
            return 1.0
        limited.append(proposed)
        return (1.5 - old) / (proposed - old)

    demo.feasibility.learning_rate = feasible_fraction
    record = pure_gradient_descent_step(demo)
    assert limited
    assert record["after"] < record["before"]
    assert all(x.exp().item() <= 1.5 for x in demo.rollouts)
    assert record["physical_parameters"] == pytest.approx(demo.design.detach().exp().tolist())


def test_unexpected_evaluation_error_restores_live_and_native_design():
    def objective(x):
        if x[0].item() != 0.0:
            raise RuntimeError("User loss indexed the wrong observation")
        return (x[0] - 1.0).square()

    demo = ObjectiveDemo([0.0], objective)
    with pytest.raises(RuntimeError, match="wrong observation"):
        pure_gradient_descent_step(demo)
    torch.testing.assert_close(demo.design, demo.initial_design)
    torch.testing.assert_close(demo.native_design, demo.initial_design)
    assert not demo.trace


@pytest.mark.parametrize("replay", ["increased_loss", "nonconverged_frame"])
def test_provisional_gain_must_survive_an_independent_final_rollout(replay):
    seen = set()

    def unstable_trial(x):
        value = x[0].item()
        if value == 0.0:
            return 10.0 - x[0]
        if value not in seen:
            seen.add(value)
            return 1.0 + 0.0 * x[0]
        if replay == "nonconverged_frame":
            raise RejectedTrial("Forward frame 7 did not converge")
        return 20.0 + 0.0 * x[0]

    demo = ObjectiveDemo([0.0], unstable_trial)
    record = pure_gradient_descent_step(demo)
    assert seen
    assert record["selected"] == "incumbent"
    assert record["before"] == record["after"] == 10.0
    torch.testing.assert_close(demo.design, demo.initial_design)
    torch.testing.assert_close(demo.native_design, demo.initial_design)


def assert_trials_follow_gradient(rollouts, start, gradient):
    lengths = []
    for point in rollouts:
        delta = point - start
        if torch.equal(point, start):
            continue
        # Reconstruct a *single* positive learning rate for all coordinates.
        alpha = -torch.dot(delta, gradient) / torch.dot(gradient, gradient)
        assert alpha.item() > 0
        torch.testing.assert_close(delta, -alpha * gradient, rtol=1e-10, atol=1e-13)
        lengths.append(alpha.item())
    return lengths


@pytest.mark.parametrize("count", [2, 1024])
def test_all_trial_lengths_follow_current_negative_gradient(count):
    # Unequal starting coordinates and curvature expose coordinatewise
    # scaling or reuse of a direction computed at a previous design.
    inc = torch.linspace(-0.4, 5.0, count, dtype=torch.float64)
    curvature = torch.linspace(0.5, 1.9, count, dtype=torch.float64)
    goal = torch.linspace(1.0, -1.0, count, dtype=torch.float64)
    demo = ObjectiveDemo(inc, lambda x: (curvature * (x - goal).square()).sum())
    for epoch in range(2):
        start = demo.design.detach().clone()
        gradient = 2 * curvature * (start - goal)
        demo.rollouts.clear()
        record = pure_gradient_descent_step(demo)
        if epoch == 0:
            assert record["after"] < record["before"]
        assert record["after"] <= record["before"]
        torch.testing.assert_close(demo.design.detach(), start - record["alpha"] * gradient)
        lengths = assert_trials_follow_gradient(demo.rollouts, start, gradient)
        assert len(set(lengths)) >= 2
        assert len(demo.rollouts) <= demo.args.inner_iterations + 2
        torch.testing.assert_close(demo.design.detach(), demo.native_design)


def test_box_feasibility_keeps_trials_on_the_gradient_ray():
    start = torch.zeros(2, dtype=torch.float64)
    goal = torch.tensor([2.0, 1.0], dtype=torch.float64)
    demo = ObjectiveDemo(start, lambda x: (x - goal).square().sum())
    # Clipping just x would rotate a large step. Feasible shorter steps exist.
    upper = torch.tensor([0.2, 10.0], dtype=torch.float64)
    demo.design_projector = lambda x: torch.minimum(x, upper)
    record = pure_gradient_descent_step(demo)
    assert record["after"] <= record["before"]
    assert all((point <= upper).all() for point in demo.rollouts)
    assert_trials_follow_gradient(demo.rollouts, start, -2 * goal)

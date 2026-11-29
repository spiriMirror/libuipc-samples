# Bunny impact: initial-velocity optimization

Optimizes the first bunny's initial x/z velocity to move the second bunny toward translation (2, 0, 0). The original meshes, 25-frame horizon and mass-weighted translation loss are retained.

From this directory, using the Python environment that contains the updated
differentiable CUDA backend:

```shell
python main.py
python main.py --headless --fd --epochs 3
python main.py --headless --optimizer pure_gradient_descent --epochs 13
```

See the [differentiable sample guide](../README.md).
Results use a new directory under the repository's `output/examples/backward/` by default.
Pass `--output` to choose another new directory. Forward frames and optimizer
iterations are separate controls (`--frames` and `--inner-iterations`).

`python main.py --optimizer pure_gradient_descent` opens the viewer with the same gradient
descent. Each click on **Optimize** computes the adjoint gradient with respect
to the striker's x/z velocity and tries step lengths along its negative
direction. The objective measures the receiver's full translation error at
the terminal frame. The [setup guide](../README.md) describes the step
length and forward evaluation budget.

From `(4, 0)` on an RTX 5090, 13 epochs reduced the loss from 83.37137 to
0.62922 using 67 forward evaluations and 13 adjoints. The final velocity was
`(11.80474, -0.83622)` and the receiver's terminal translation was 0.07883
from the target. Eight epochs accepted a positive step length and five retained
the previous velocity. Recomputing the gradients in a fresh world reproduced
the direction of each accepted update and the final loss.

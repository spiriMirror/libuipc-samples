# Bunny impact: initial-velocity optimization

Optimizes the first bunny's initial x/z velocity to move the second bunny toward translation (2, 0, 0). The original meshes, 25-frame horizon and mass-weighted translation loss are retained.

From this directory, using the Python environment that contains the updated
differentiable CUDA backend:

```shell
python main.py
python main.py --headless --epochs 3
```

Read `build_case` for the velocity bindings, terminal observation, and PyTorch
optimizer step. See the [differentiable sample guide](../README.md) for
standalone validation commands.

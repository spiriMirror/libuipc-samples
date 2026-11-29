# Hinge-bending optimization

Optimizes the raw Discrete Shells kappa, initially 1500, to place the free corner at y = -0.3 at frame 30. Kappa is not Young's modulus. Use --initial-kappa to choose another positive initial coefficient.

From this directory, using the Python environment that contains the updated
differentiable CUDA backend:

```shell
python main.py
python main.py --headless --fd --epochs 3
```

See the [differentiable sample guide](../README.md).
Results use a new directory under the repository's `output/examples/backward/` by default.
Pass `--output` to choose another new directory. Forward frames and optimizer
iterations are separate controls (`--frames` and `--inner-iterations`).

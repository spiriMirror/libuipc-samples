# Ground-friction optimization

Optimizes one ground-contact friction coefficient. The terminal translation target is (0.3, 0, 0) at frame 20. The sine parameter map is initialized before World initialization.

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

# Ground-friction optimization

Optimizes one ground-contact friction coefficient. The terminal translation target is (0.3, 0, 0) at frame 20. The sine parameter map is initialized before World initialization.

From this directory, using the Python environment that contains the updated
differentiable CUDA backend:

```shell
python main.py
python main.py --headless --epochs 3
```

See the [differentiable sample guide](../README.md).

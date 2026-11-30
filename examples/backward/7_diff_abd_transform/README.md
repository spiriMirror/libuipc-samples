# Differentiable physical layout

Optimizes initial x/z translations of the supplied objects under a sampled footprint-containment objective. The default is the bundled cube layout. Use --layout NAME or --mesh-dir PATH, and optionally --reference-object NAME. This is a physical initial-placement optimizer, not a rest-shape or image-generation pipeline.

Each object must be a closed triangular surface so that Libuipc can compute
its mass. The original `tablelamp_low` preset contains an open surface and
is not bundled. Use `--layout tablelamp` for the closed-mesh version.

From this directory, using the Python environment that contains the updated
differentiable CUDA backend:

```shell
python main.py
python main.py --headless --epochs 3
```

See the [differentiable sample guide](../README.md).

The footprint loss contains min/max operations. The exactly symmetric initial
layout does not provide a reliable centered-FD point for every coordinate.
The validation tool keeps that initial layout and checks finite differences
after one actual update:

```shell
python ../validate_examples.py --suite core --case 7_diff_abd_transform --fd
```

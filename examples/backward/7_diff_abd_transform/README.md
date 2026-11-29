# Differentiable physical layout

Optimizes initial x/z translations of the supplied objects under a sampled footprint-containment objective. The default is the bundled cube layout. Use --layout NAME or --mesh-dir PATH, and optionally --reference-object NAME. This is a physical initial-placement optimizer, not a rest-shape or image-generation pipeline.

Each object must be a closed triangular surface so that Libuipc can compute
its mass. The original `tablelamp_low` preset contains an open surface and
is not bundled. Use `--layout tablelamp` for the closed-mesh version.

From this directory, using the Python environment that contains the updated
differentiable CUDA backend:

```shell
python main.py
python main.py --headless --fd-after-first-step --epochs 3
```

See the [differentiable sample guide](../README.md).
Results use a new directory under the repository's `output/examples/backward/` by default.
Pass `--output` to choose another new directory. Forward frames and optimizer
iterations are separate controls (`--frames` and `--inner-iterations`).

The footprint loss contains min/max operations. The exactly symmetric initial
layout does not provide a reliable centered-FD point for every coordinate.
`--fd-after-first-step` keeps that initial layout, performs one actual optimizer
iteration, and checks the reached design before continuing. The first update
counts toward `--epochs`; the FD location is recorded explicitly. No initial
offset or target is substituted by hand.

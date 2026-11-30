# Differentiable Simulation Samples

Build or install `pyuipc` with
[differentiable CUDA support](https://github.com/spiriMirror/libuipc/blob/dtest/docs/build_install/differentiable.md).
Use the same interpreter for these commands from the repository root:

```sh
python -m pip install -r examples/backward/requirements.txt
python examples/backward/0_check_libuipc/main.py
python examples/backward/1_diff_bunny_bump/main.py --headless --epochs 1
```

The first sample runs a two-frame CUDA simulation and checks its exact
initial-velocity derivative. The second takes one optimizer step and prints
the loss. Omit `--headless` to use the viewer. Use `--gpu N` to select a
device. Demo checkpoints go to new folders under `output/examples/backward/`.

## Sample catalog

Entry points below are relative to `examples/backward/`. An absolute
script path works from any working directory.

The differentiable samples load meshes from `assets/` in this directory or
from their individual case folders, preserving the original inputs.

Start in a case's `main.py`. It constructs the scene, binds the design
variables, initializes the world, selects the observed DoFs, and uses
`DiffSimModule` to evaluate the loss. Each optimization case also defines its
PyTorch closure, `optimizer.step`, and viewer callbacks in that file. The
batch runner and optional finite-difference checks are separate from scene
construction and optimization.

The `diff/*` attributes in each entry point link an object's physical
properties to indices in the physical parameter vector `P`. For example,
`diff/mu=0` uses `P[0]` as a membrane's shear coefficient. A `-1` entry
keeps the original value. The trainable variables are `U`; the optional
`u2p` map produces `P`.

| Entry point | Optimized input | Objective and default horizon |
|---|---|---|
| `0_check_libuipc/main.py` | Initial velocity self-test | Two-frame exact free-particle check |
| `1_diff_bunny_bump/main.py` | First bunny's initial x/z velocity | Second bunny translation `(2,0,0)`, 25 frames |
| `2_diff_neo_hookean_shell/main.py` | Native membrane mu | Middle vertices' height `-0.2`, 20 frames |
| `3_diff_bunny_ground_friction/main.py` | One ground friction coefficient | Bunny translation `(0.3,0,0)`, 20 frames |
| `4_diff_bunny_box_friction/main.py` | One mesh-contact friction coefficient | Bunny x translation `0.5`, 30 frames |
| `5_diff_discrete_shell_bending/main.py` | Raw hinge kappa | Free-corner height `-0.3`, 30 frames |
| `6_diff_Qs/main.py` | Three bodies' initial x/z translations | Sampled world-space center tracking, 300 frames |
| `6_diff_Qs/main.py --variant two` | Two bodies' initial xyz translations | Terminal world-space center tracking, 500 frames |
| `7_diff_abd_transform/main.py` | Layout bodies' initial x/z translations | Sampled footprint containment, 200 frames |
| `8_bunnies/main.py` | Moving bunny's initial xyz velocity | Second bunny's terminal center, 40 frames |
| `9_beam/main.py` | Free boundary rest/initial xyz positions | Stress, volume and boundary smoothing, 8 relaxation steps |
| `10_hook/main.py` | Free boundary rest/initial xy positions | Stress, area and boundary smoothing, 8 relaxation steps |
| `11_puzzle_piece/main.py` | Initial xy velocity | Reference surface trajectory, 30 frames |
| `12_tentacles/main.py` | First tentacle's initial xyz velocity | Reference center trajectories, 100 frames |
| `13_sine_bar/main.py` | Per-triangle Lamé coefficients | Prescribed sinusoidal boundary deformation, 8 relaxation steps |
| `14_material_bridge/main.py` | Per-triangle Lamé coefficients | Reference deformation field, 8 relaxation steps |
| `15_static_cube/main.py` | Two shared Lamé coefficients | Supplied material-point targets, 8 relaxation steps |
| `16_static_microstructure/main.py` | Young's modulus and Poisson ratio | Supplied material-point targets, 8 relaxation steps |
| `17_kangaroo/main.py` | Moving body's two Lamé coefficients | Reference surface trajectory, 60 frames |
| `18_friction_bunny/main.py` | One contact friction coefficient | Reference trajectory, 200 frames |
| `19_bounce_ball/main.py` | Per-triangle Lamé coefficients | Negative final integrated height, 30 frames |

Examples 6 and 7 retain the original velocity-free predictor
(`is_dynamic=0`). Inertia is still part of each forward solve. They do not
differentiate through an extra post-frame velocity edit.

The bending example uses raw `kappa=1500` initially, not Young's modulus.
Friction parameter maps and material coefficients are initialized before the
native World. The transform examples use the native row-stacked affine map and
actual body DoF offsets.

For layout optimization, `--layout cube` selects the bundled default.
`--mesh-dir PATH` selects a custom OBJ folder. `--reference-object NAME`
sets the reference footprint. Otherwise `block1` is preferred, followed by
the lowest object with the largest footprint. This example optimizes initial
placement, not individual mesh
vertices or an image-generation model.

Use `--frames` for an explicitly shorter smoke check, not to claim a full
default-horizon validation. `--epochs` counts outer optimizer calls and
`--inner-iterations` limits their internal steps. Both are distinct from
forward simulation frames.

The models, source inputs and interpretation of examples 8–19 are documented
[here](ADDITIONAL_EXAMPLES.md).

## Validate

```sh
python -m pytest -q examples/backward/tests
python examples/backward/validate_examples.py --suite all --timeout 1800
python examples/backward/validate_examples.py --suite core --case 1_diff_bunny_bump --fd
```

The validation tool calls the functions defined by each sample and writes
the results to JSON. Its `--output PATH` option accepts a new or empty
directory. Finite differences and result reporting are not part of the demo.

The [frontend guide](DIFFERENTIABLE_FRONTEND.md) explains the parameter map,
loss, viewer controls, optimizers, and result fields. The sample inputs
come from `spiriMirror/libuipc-diff-examples` at `3dd8740`, based on
[`KemengHuang/diffGIPC-examples` at `0154a2f`](https://github.com/KemengHuang/diffGIPC-examples/tree/0154a2f1b73f6fc5ccf368094c02cc1bd76da6dd).
The static-bridge shape example remains excluded.


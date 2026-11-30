# Additional differentiable examples (8–19)

Every case below has a standalone `main.py` and a native `optimize.ipynb`.
They use the source meshes, selections, boundary conditions, parameter
intent and objective data. The FEM setup, binding, loss, and optimization
are spelled out in the case's entry point. Common input code reads the
Gmsh meshes, boundary selections, and marker locations. No DiffIPC
executable is called.

| Folder | Native optimized input | Objective |
|---|---|---|
| 8_bunnies | First moving bunny's initial xyz velocity | Second bunny's terminal volume-weighted center |
| 9_beam | Free boundary rest/initial xyz positions | Stress norm, volume constraint and boundary smoothing |
| 10_hook | Free boundary rest/initial xy positions | Stress norm, area constraint and boundary smoothing |
| 11_puzzle_piece | Puzzle's initial xy velocity | Surface trajectory from the supplied target setup |
| 12_tentacles | First tentacle's initial xyz velocity | Center trajectories from the supplied target setup |
| 13_sine_bar | Per-triangle Lamé field | Upper/lower boundary agreement with the authored sine functions |
| 14_material_bridge | Per-triangle Lamé field | Deformation field of the authored reference material |
| 15_static_cube | Two shared Lamé coefficients | Supplied material-point target positions |
| 16_static_microstructure | Young's modulus and Poisson ratio | Supplied material-point target positions under cap loading |
| 17_kangaroo | Moving body's two Lamé coefficients | Surface trajectory from the supplied target setup |
| 18_friction_bunny | One contact friction coefficient | Trajectory generated with the authored reference friction |
| 19_bounce_ball | Per-triangle Lamé field | Negative final integrated height |

## Execution

These examples require the differentiable CUDA backend, including
per-coordinate FEM constraints and the differentiable linear membrane. See
the [setup guide](README.md), then run from the repository root:

```shell
python examples/backward/16_static_microstructure/main.py --headless --epochs 3
python examples/backward/13_sine_bar/main.py --headless --fd --epochs 2
python examples/backward/validate_examples.py --suite baselines --fd --timeout 1800
```

The default physical dynamic horizon comes from the original input.
The friction-bunny port uses dt=0.01 and 200 frames for the same two-second
task. Its original dt=0.05 amplifies tiny forward rounding differences into
different late-contact trajectories. The finer step resolves a repeatable
trajectory and a stable FD window, keeping the original friction guess 0.5,
mesh, velocity and target coefficient unchanged. Use `--dt 0.05` to reproduce
the source stepping choice. Other dynamic ports retain the source dt.
Static inputs use eight velocity-free predictor steps, with dt chosen from
mesh size and elastic wave speed. This is a native relaxation procedure,
not a mass-free static solve. Results report the last-frame relative motion
and minimum element Jacobian. Increase the horizon and check stabilization
when evaluating a different design.

Parameter maps enforce positive material coefficients and the source log
bounds where supplied. The 3-D native coefficient is
`lambda_native = lambda_Lame + mu_Lame`. Initial-velocity bounds apply to
accepted designs. Removing unused parameters of fixed obstacles avoids
presenting zero-sensitivity inputs as useful optimization variables.

The optimizer uses a fixed scale based on the initial objective to avoid
premature stopping on small material-field gradients. The original loss
weights, reported loss and FD quantities are unchanged. Absolute FD tolerance
is tightened for objectives below unit scale. Rejected optimizer trials restore
the accepted native state and retry with a smaller step.

The stiff 3-D beam uses backward `--adjoint-tol 1e-20`. Its stress-based
rest-shape gradient subtracts large direct and implicit contributions, so the
usual 1e-14 preconditioned-residual ratio leaves a visible gradient error.
The tighter target resolves that cancellation without changing Young's modulus,
loads or the objective. The option is exposed for similarly conditioned tasks.
An unattainable residual target still raises an error rather than accepting an
unconverged adjoint.

The tentacle case uses relative FD steps `3e-5` and `1e-5`.
The coarser `1e-4` velocity perturbation does not give the same local
derivative along its long contact trajectory. This is a step-refinement
choice, not a looser error criterion. The full refinement results are recorded
in the validation report.

## Deliberate native-model differences

- Meshes use native linear triangles/tetrahedra (P1), not the source P2
  discretization. Higher-order unused nodes are removed. Supplied markers are
  interpolated at their original material positions rather than reindexed
  silently onto different vertices.
- Three-dimensional elasticity is libuipc's Stable Neo-Hookean model.
  Planar Neo-Hookean inputs use `NeoHookeanShell`. Linear-elastic inputs
  use the new `LinearElasticShell`, not a renamed nonlinear model.
- Planar inputs fix out-of-plane coordinates and use a positive thickness of
  `1e-6` by default. Mass, elasticity, tractions and requested contact
  resistance carry the same thickness scale. The native contact calibration
  still determines the effective resistance. This is a thin 3-D native
  contact representation, not a separate 2-D collision algorithm.
- Reference JSONs are run with the native forward solver to generate their
  target trajectories. External `data.txt` observations in the cube and
  microstructure cases are retained directly.
- Uniform transient objectives weight frames 1 through T by dt. Final-only
  objectives use the final state. P1 squared field errors are integrated
  exactly over each element. Sinusoidal boundary targets use three-point
  Gaussian edge quadrature.
- Boundary smoothing implements the power requested by the source JSON:
  `sum_i ||X_i - mean_{j in N(i)} X_j||^power` on selected boundary edges.
  The inspected external solver's non-scale-invariant implementation uses a
  quadratic penalty even when the JSON says power 4. This port follows the
  authored objective, so it does not claim numerical identity with that code.
- Shape trials that invert/collapse reference or simulated elements are
  rejected. Automatic MMG/Gmsh remeshing and SLIM interior-node propagation
  are not part of the native port.

The retained meshes and target data are unchanged and remain with their
original cases. The notebooks call the same native entry points as the
command line and never rewrite inputs.

The inspected external semantics were pinned to PolyFEM
`ddadb5398f0fae2e825dedcf754aa7dd00bc3bb0`. The native ports are executable
inverse-problem examples, not a new timing comparison or a claim to reproduce
historical paper figures.

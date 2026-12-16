# Forward Simulation Samples

These are the original numbered Libuipc samples (0–53). From the repository
root, check your installation with:

```sh
python examples/forward/0_check_libuipc/main.py
```

The meshes and robot descriptions used by these examples remain in the
repository's [assets directory](../../assets/). Generated results go under
`output/examples/forward/`. See the [repository README](../../README.md) for
installation and headless simulation commands.

## Adapting cloth materials

When the supplied stretch moduli already give the target tensile response,
pass `strain_rate=0.0` explicitly to `StrainLimitingBaraffWitkinShell.apply_to`.
At fractional extension `eps`, the axial tangent stiffness is the initial
stiffness multiplied by `1 + 3 * strain_rate * eps`. With the default 100
at 1% extension, the factor is `1 + 3 * 100 * 0.01 = 4`. At that same
extension the axial force increases by a factor of 2.5.

Keep the original values when reproducing a benchmark. In particular,
sample 51 uses `strain_rate=10000` for that scene. Choose the coefficient
for a new cloth from its own tensile response. See the
[directional cloth example](53_anisotropic_cloth/README.md#material-api-and-interpretation).

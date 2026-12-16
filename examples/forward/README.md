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
The default 100 adds extra stiffening in tension. At 1% extension it gives
2.5 times the axial force and 4 times the tangent stiffness.

Keep the original values when reproducing a benchmark. In particular,
sample 51 uses `strain_rate=10000` for that scene. Choose the coefficient
for a new cloth from its own tensile response. See the
[directional cloth example](53_anisotropic_cloth/README.md#material-api-and-interpretation).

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

## Cloth stretch stiffness

For `StrainLimitingBaraffWitkinShell`, the cubic tensile energy coefficient
is `base stretch stiffness * strain_rate`. This keeps compression soft
while resisting stretch and helps reduce membrane locking. The default
`strain_rate` is 100.

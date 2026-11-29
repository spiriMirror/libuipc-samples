"""Differentiable affine layout optimization."""

from config import parse_options
from phys_optim import PhysOptim


def main():
    args, _ = parse_options()
    return PhysOptim(args).run()


if __name__ == "__main__":
    raise SystemExit(main())

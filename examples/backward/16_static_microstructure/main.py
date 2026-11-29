"""Run the native libuipc-diff version of 16_static_microstructure."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from native_baselines import main

if __name__ == "__main__":
    raise SystemExit(main(Path(__file__).resolve().parent))

"""Compatibility entry point for the repository reproduction scripts."""
from pathlib import Path
import runpy


if __name__ == "__main__":
    runpy.run_path(str(Path(__file__).resolve().parents[1] /
                       "acestep_mlx/export_tensors.py"), run_name="__main__")

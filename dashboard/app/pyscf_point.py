"""Run one fixed-geometry PySCF single point."""

import argparse
from pathlib import Path

from dashboard.core.chemistry import pyscf_point


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_path", type=Path)
    parser.add_argument("--charge", type=int, required=True)
    parser.add_argument("--multiplicity", type=int, required=True)
    parser.add_argument("--threads", type=int, required=True)
    parser.add_argument(
        "--max-cycles", type=int, default=pyscf_point.DEFAULT_MAX_CYCLES
    )
    return parser


def main() -> None:
    pyscf_point.main(**vars(get_parser().parse_args()))


if __name__ == "__main__":
    main()

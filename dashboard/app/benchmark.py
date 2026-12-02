"""Generate the five-guest literature benchmark from the published values."""

import argparse
from pathlib import Path

from dashboard.core.chemistry import benchmark


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, required=True, help="Plot output directory"
    )
    return parser


def main() -> None:
    options = get_parser().parse_args()
    benchmark.main(output=options.output)


if __name__ == "__main__":
    main()

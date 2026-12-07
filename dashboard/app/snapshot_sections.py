"""Build independently loadable sections from an existing dashboard export."""

import argparse
from pathlib import Path

from dashboard.core import snapshot


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    return parser


def main() -> None:
    snapshot.export_existing(output=get_parser().parse_args().output)


if __name__ == "__main__":
    main()

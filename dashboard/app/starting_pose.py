"""Isolated starting-pose preparation command."""

import argparse
from pathlib import Path

from dashboard.core.chemistry import starting_pose


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host")
    parser.add_argument("guest")
    parser.add_argument("output", type=Path)
    return parser


def main() -> None:
    args = get_parser().parse_args()
    starting_pose.write_pose(host=args.host, guest=args.guest, output=args.output)


if __name__ == "__main__":
    main()

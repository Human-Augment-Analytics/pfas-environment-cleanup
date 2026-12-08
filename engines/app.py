"""Print shell-quoted native scientific commands without executing them."""

import argparse
import shlex
from collections.abc import Callable, Sequence

from engines import xtb

PROGRAM = "python -m engines"
EXAMPLES = """Examples:
  python -m engines xtb --input-file geometry.xyz --charge -1 --cpus 4
  python -m engines xtb --input-file geometry.xyz --optimize
  python -m engines xtb --input-file geometry.xyz | python -m engine_cli slurm-command --mem 8G

Output is one shell-quoted command. Inspect, save, or pipe it to bash.
No geometry is read and no calculation is executed. Set thread environment
variables separately; Python callers can use XTBAdapter.get_environment(cpus=...).
"""
CommandFunction = Callable[..., list[str]]


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=PROGRAM,
        description=__doc__,
        epilog=EXAMPLES,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    child = parser.add_subparsers().add_parser(
        "xtb",
        help="construct a native GFN2-xTB command",
        description="Generate an xTB single-point or geometry optimization command.",
        epilog=EXAMPLES,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    child.set_defaults(func=xtb.XTBAdapter.get_command)
    add_xtb_arguments(parser=child)
    return parser


def add_xtb_arguments(*, parser: argparse.ArgumentParser) -> None:
    """Keep scientific CLI defaults aligned with the native adapter."""
    parser.add_argument(
        "--input-file", required=True, help="native XYZ path (not read)"
    )
    for name, default, description in (
        ("charge", xtb.DEFAULT_CHARGE, "total charge"),
        ("multiplicity", xtb.DEFAULT_MULTIPLICITY, "spin multiplicity, 2S+1"),
        ("cpus", xtb.DEFAULT_CPUS, "positive thread count"),
    ):
        parser.add_argument(
            f"--{name}",
            type=int,
            default=default,
            help=f"{description} (default: %(default)s)",
        )
    parser.add_argument(
        "--optimize",
        action="store_true",
        help="optimize geometry (default: single point)",
    )


def main(*, func: CommandFunction, **kwargs: object) -> None:
    print(shlex.join(func(**kwargs)))


def main_from_argv(*, argv: Sequence[str] | None = None) -> None:
    parser = get_parser()
    args = parser.parse_args(argv)
    if not vars(args):
        parser.print_help()
        return
    try:
        main(**vars(args))
    except ValueError as error:
        parser.error(str(error))

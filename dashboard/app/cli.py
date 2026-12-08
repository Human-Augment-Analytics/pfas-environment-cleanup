"""Public PFAS CLI: backend startup, export, and HTTP job management."""

import argparse
import sys
from collections.abc import Sequence

from dashboard.app import jobs_cli
from dashboard.core import main as workflow


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m dashboard",
        description="PFAS scientific computing backend and job client",
        epilog="Start: python -m dashboard serve. Review: jobs preview --request request.json --save-review reviewed.json. Submit: jobs submit --request reviewed.json. All job/environment commands require the backend.",
    )
    parser.set_defaults(func=workflow.main)
    commands = parser.add_subparsers()
    serve = commands.add_parser(
        "serve", help="start the backend; frontend build is optional"
    )
    serve.set_defaults(func=workflow.main, action="serve")
    serve.add_argument(
        "--dev", action="store_true", help="start Vite for frontend development"
    )
    serve.add_argument(
        "--frontend",
        dest="frontend_enabled",
        action="store_true",
        help="install and build frontend before startup",
    )
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    export = commands.add_parser("export", help="build a static frontend snapshot")
    export.set_defaults(func=workflow.main, action="export")
    export.add_argument("--output")
    jobs_cli.add_parsers(commands)
    return parser


def main_from_argv(*, argv: Sequence[str] | None = None) -> int:
    args = get_parser().parse_args(argv)
    function = args.func
    del args.func
    try:
        function(**vars(args))
    except (ValueError, OSError) as error:
        print(str(error), file=sys.stderr)
        return 1
    return 0


def main() -> None:
    raise SystemExit(main_from_argv())


if __name__ == "__main__":
    main()

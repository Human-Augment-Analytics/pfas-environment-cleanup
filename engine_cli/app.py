"""Print shell-quoted argument vectors; never execute the generated commands."""

import argparse
import shlex
import sys
from collections.abc import Callable, Sequence

from engine_cli import core

PROGRAM = "python -m engine_cli"
EXAMPLES = """Examples:
  python -m engine_cli apptainer-command --image qe.sif --workdir /calc -- pw.x -in input.in
  echo 'pw.x -in input.in' | python -m engine_cli slurm-command --mem 16G
  python -m engine_cli apptainer-build --image qe.sif --definition chemistry.def
  python -m engine_cli apptainer-pull --image qe.sif --uri docker://example/qe

Output is one shell-quoted command. Inspect, save, or pipe it to bash.
Command input is either arguments after -- or shell-quoted text on stdin,
never both. Stdin is an argument vector, not a shell program.
"""
CommandFunction = Callable[..., list[str]]


def environment(*, assignments: Sequence[str]) -> dict[str, str]:
    result: dict[str, str] = {}
    for assignment in assignments:
        name, separator, value = assignment.partition("=")
        if not separator:
            raise ValueError("--env requires NAME=VALUE")
        result[name] = value
    return result


def command_input(*, argv: Sequence[str]) -> list[str]:
    serialized = "" if sys.stdin.isatty() else sys.stdin.read()
    if argv and serialized.strip():
        raise ValueError("Use either arguments after -- or stdin, not both")
    return list(argv) if argv else shlex.split(serialized)


def add_command_input(*, parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "argv",
        nargs=argparse.REMAINDER,
        help="-- EXECUTABLE [ARG ...]; otherwise read stdin",
    )


def add_slurm_resources(*, parser: argparse.ArgumentParser) -> None:
    for name in (
        "nodes",
        "ntasks",
        "cpus-per-task",
        "mem",
        "time",
        "partition",
        "account",
        "qos",
    ):
        parser.add_argument(
            f"--{name}",
            type=int if name in ("nodes", "ntasks", "cpus-per-task") else str,
            help="explicit Slurm resource; default: scheduler setting",
        )


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=PROGRAM,
        description=__doc__,
        epilog=EXAMPLES,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers()
    # Subparser destinations mirror constructor parameters for direct keyword dispatch.
    for name, function in (
        ("apptainer-command", core.apptainer_command),
        ("apptainer-build", core.apptainer_build),
        ("apptainer-pull", core.apptainer_pull),
        ("sbatch-command", core.sbatch_command),
        ("slurm-command", core.slurm_command),
    ):
        child = subparsers.add_parser(
            name,
            help=function.__doc__,
            description=function.__doc__,
            epilog=EXAMPLES,
            formatter_class=argparse.RawDescriptionHelpFormatter,
        )
        child.set_defaults(func=function)
        if function is not core.slurm_command:
            child.add_argument(
                "--image", required=True, help="explicit image path (never discovered)"
            )
        if function is core.apptainer_command:
            child.add_argument(
                "--cleanenv", action="store_true", help="isolate container environment"
            )
            child.add_argument(
                "--workdir", required=True, help="host directory to bind to /work"
            )
            child.add_argument(
                "--env", action="append", default=[], metavar="NAME=VALUE"
            )
            child.add_argument(
                "--bind",
                dest="binds",
                action="append",
                default=[],
                help="additional Apptainer bind specification",
            )
        if function is core.apptainer_build:
            child.add_argument("--definition", required=True)
            child.add_argument("--fakeroot", action="store_true")
        if function is core.apptainer_pull:
            child.add_argument("--uri", required=True)
        if function is core.slurm_command:
            add_slurm_resources(parser=child)
        if function in (core.apptainer_command, core.slurm_command):
            add_command_input(parser=child)
    return parser


def main(*, func: CommandFunction, **kwargs: object) -> None:
    print(shlex.join(func(**kwargs)))


def main_from_argv(*, argv: Sequence[str] | None = None) -> None:
    parser = get_parser()
    options = vars(parser.parse_args(argv))
    if not options:
        parser.print_help()
        return
    # Normalize only the two CLI-specific encodings before calling the constructor.
    try:
        if "argv" in options:
            arguments = options["argv"]
            options["argv"] = command_input(
                argv=arguments[1:] if arguments[:1] == ["--"] else arguments
            )
        if "env" in options:
            options["env"] = environment(assignments=options["env"])
        main(**options)
    except ValueError as error:
        parser.error(str(error))

"""Argument parsing for the standalone command printer."""

import argparse
import sys

from engine_cli import core


def positive(value: str) -> str:
    if not value.isdecimal() or int(value) < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


PROGRAM = "python -m engine_cli"
COMMAND_EXAMPLES = """Examples (prefix with uv run --no-default-groups if using uv):
  python -m engine_cli command -- pw.x -in input.in
  python -m engine_cli command --apptainer --image qe.sif -- pw.x -in input.in
  python -m engine_cli command --slurm --mem 4G -- orca input.in | sbatch

Everything after -- is passed literally to the engine, including MPI launchers.
Output is a Bash script. Save it with > job.sh, pipe to bash for local execution,
or pipe a Slurm script to sbatch. Nothing runs until you execute the output.
"""
SETUP_EXAMPLES = """Examples (prefix with uv run --no-default-groups if using uv):
  python -m engine_cli setup --module quantum-espresso
  python -m engine_cli setup --venv .venv
  python -m engine_cli setup --definition containers/chemistry.def --image qe.sif

Prints setup only; pipe to bash to build an image. To activate an environment in
this shell: source <(python -m engine_cli setup --venv .venv)
"""
RESOURCE_HELP = {
    "ntasks": "Slurm task count (default: 1); does not add an MPI launcher",
    "cpus-per-task": "Slurm CPUs per task (default: 1); does not set engine threads",
    "mem": "Slurm memory per node, e.g. 4G (default: scheduler setting)",
    "time": "Slurm time limit, e.g. 00:30:00 (default: scheduler setting)",
    "partition": "Slurm partition (default: scheduler setting)",
    "account": "Slurm billing account (default: scheduler setting)",
    "qos": "Slurm quality of service (default: scheduler setting)",
}


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=PROGRAM,
        description="Print Bash scripts for engine commands or environment setup. Nothing is executed.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=COMMAND_EXAMPLES,
    )
    actions = parser.add_subparsers(dest="action", title="subcommands")
    for action, description, examples in (
        (
            "command",
            "Print a local launch script or single-node Slurm batch script.",
            COMMAND_EXAMPLES,
        ),
        (
            "setup",
            "Print module loads, virtual environment activation, or an Apptainer build.",
            SETUP_EXAMPLES,
        ),
    ):
        child = actions.add_parser(
            action,
            help=description,
            description=description,
            epilog=examples,
            formatter_class=argparse.RawDescriptionHelpFormatter,
        )
        child.set_defaults(action_parser=child)
        add_setup_arguments(child)
        if action == "command":
            add_command_arguments(child)
    return parser


def add_setup_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--module",
        dest="modules",
        action="append",
        default=[],
        help="module to load before running; repeat for multiple modules",
    )
    parser.add_argument(
        "--module-init",
        metavar="FILE",
        help="source this module initialization script first",
    )
    parser.add_argument(
        "--venv",
        metavar="DIR",
        help="activate an existing virtual environment (native execution only)",
    )
    parser.add_argument(
        "--image",
        metavar="SIF",
        help="image to execute with --apptainer, or build with setup --definition",
    )
    parser.add_argument(
        "--definition",
        metavar="FILE",
        help="Apptainer definition to build (setup only; requires --image)",
    )


def add_command_arguments(parser: argparse.ArgumentParser) -> None:
    target = parser.add_mutually_exclusive_group()
    target.add_argument(
        "--local", action="store_true", help="print a local launch script (default)"
    )
    target.add_argument(
        "--slurm",
        action="store_true",
        help="print a batch script for sbatch; requests one node",
    )
    runtime = parser.add_mutually_exclusive_group()
    runtime.add_argument(
        "--native",
        action="store_true",
        help="run the supplied executable directly (default)",
    )
    runtime.add_argument(
        "--apptainer",
        action="store_true",
        help="wrap the command in apptainer exec; requires --image",
    )
    parser.add_argument(
        "--workdir",
        default=".",
        metavar="DIR",
        help="working directory, bound to /work in Apptainer (default: current directory)",
    )
    resources = parser.add_argument_group("Slurm resources (require --slurm)")
    for name in core.RESOURCE_NAMES:
        resources.add_argument(
            f"--{name}",
            help=RESOURCE_HELP[name],
            type=positive if name in core.RESOURCE_NAMES[:2] else str,
        )
    parser.add_argument(
        "command",
        nargs=argparse.REMAINDER,
        metavar="-- EXECUTABLE [ARG ...]",
        help="native command and arguments; use -- to separate CLI flags from engine flags",
    )


def main() -> None:
    parser = get_parser()
    options = vars(parser.parse_args())
    if not options.get("action"):
        parser.print_help()
        return
    action_parser = options.pop("action_parser")
    if options["action"] == "command" and options["command"] in ([], ["--"]):
        action_parser.print_help(file=sys.stderr)
        action_parser.exit(
            2, "\nSupply a native command after --, for example: -- pw.x -in input.in\n"
        )
    resources = {
        name: options.pop(name.replace("-", "_"))
        for name in core.RESOURCE_NAMES
        if options.get(name.replace("-", "_")) is not None
    }
    for name in core.RESOURCE_NAMES:
        options.pop(name.replace("-", "_"), None)
    command = options.pop("command", [])
    if command[:1] == ["--"]:
        command = command[1:]
    options.pop("local", None)
    options.pop("native", None)
    try:
        validate_resources(resources)
        print(
            core.main(
                slurm=options.pop("slurm", False),
                apptainer=options.pop("apptainer", False),
                workdir=options.pop("workdir", "."),
                resources=resources,
                command=command,
                **options,
            ),
            end="",
        )
    except ValueError as error:
        action_parser.error(str(error))


def validate_resources(resources: dict[str, str]) -> None:
    if any("\n" in value or "\r" in value for value in resources.values()):
        raise ValueError("Resource values cannot contain newlines")

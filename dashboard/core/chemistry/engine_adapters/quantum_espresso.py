"""Prepare reviewed periodic decks and interpret pw.x scientific evidence."""

from pathlib import Path

from dashboard.core import execution, models
from dashboard.core.backends.specs import CommandSpec
from dashboard.core.chemistry import inputs, preparation, qe_output
from engines.core import command_builders

EXECUTABLE = "pw.x"
OPERATIONS = (execution.TaskKind.QE, execution.TaskKind.ESTIMATE_RAM)
VERSION_PROBE = CommandSpec(EXECUTABLE, ("-version",))


def command() -> CommandSpec:
    """Use the same native deck argument for direct, local and exported jobs."""
    builder = command_builders.QuantumESPRESSOCommandBuilder(
        input_file=Path(execution.INPUT_FILE), pseudopotentials=()
    )
    argv = builder.get_command()
    return CommandSpec(argv[0], tuple(argv[1:]))


def prepare_deck(text: str, *, dry_run: bool) -> str:
    """Validate reviewed file references and optionally request QE's RAM-only mode."""
    inputs.validate_references(text)
    return inputs.dry_input(text) if dry_run else text


def pseudopotentials(text: str) -> tuple[str, ...]:
    """Declare logical UPF filenames used by the reviewed periodic deck."""
    return tuple(preparation.pseudo_names(text))


def parse(text: str, calculation: str) -> models.Evidence:
    """Read convergence and completion evidence from a native QE log."""
    return qe_output.evidence(text, calculation)

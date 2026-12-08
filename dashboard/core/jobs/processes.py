"""Compatibility imports for process and QE evidence readers."""

from dashboard.core.backends import local
from dashboard.core.chemistry import qe_output

execute = local.execute
tail = local.tail
terminate = local.terminate
evidence = qe_output.evidence

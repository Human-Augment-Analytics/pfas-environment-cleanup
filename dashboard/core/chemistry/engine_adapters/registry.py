"""Explicit registration of the molecular protocols shipped with the application."""

from collections.abc import Callable
from dataclasses import dataclass
from types import MappingProxyType

from dashboard.core.backends.specs import CommandSpec, FileDependency
from dashboard.core.chemistry.engine_adapters import (
    base,
    censo,
    cp2k,
    crest,
    orca,
    output,
    pyscf,
    xtb,
)
from dashboard.core.chemistry.engine_models import Engine, Operation, ScientificResult


@dataclass(frozen=True)
class Adapter:
    """Science operations and declarations used to compose an engine job."""

    operations: tuple[Operation, ...]
    prepare: Callable[[base.Calculation], base.EngineJobSpec]
    parse: Callable[[Operation, output.CalculationArtifacts], ScientificResult]
    version_probe: CommandSpec | None
    dependencies: tuple[FileDependency, ...] = ()
    required_version: str | None = None


ADAPTERS = MappingProxyType(
    {
        Engine.ORCA: Adapter(
            orca.OPERATIONS, orca.prepare, orca.parse, orca.VERSION_PROBE
        ),
        Engine.CP2K: Adapter(
            cp2k.OPERATIONS,
            cp2k.prepare,
            cp2k.parse,
            cp2k.VERSION_PROBE,
            cp2k.DEPENDENCIES,
        ),
        Engine.XTB: Adapter(xtb.OPERATIONS, xtb.prepare, xtb.parse, xtb.VERSION_PROBE),
        Engine.CREST: Adapter(
            crest.OPERATIONS, crest.prepare, crest.parse, crest.VERSION_PROBE
        ),
        Engine.CENSO: Adapter(
            censo.OPERATIONS,
            censo.prepare,
            censo.parse,
            censo.VERSION_PROBE,
            censo.DEPENDENCIES,
        ),
        Engine.PYSCF: Adapter(
            pyscf.OPERATIONS,
            pyscf.prepare,
            pyscf.parse,
            pyscf.VERSION_PROBE,
            required_version=pyscf.REQUIRED_VERSION,
        ),
    }
)

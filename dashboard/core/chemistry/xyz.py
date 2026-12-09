"""Compatibility imports for reviewed dashboard preparation consumers.

Ordered coordinate validation belongs to the scientific application. Retain this
module until existing chemistry adapters and lifecycle callers are migrated.
"""

from pfas.core.coordinates import (  # noqa: F401
    ELEMENTS,
    MAX_XYZ_BYTES,
    MIN_ATOM_FIELDS,
    Geometry,
    atom,
    ensemble,
    frame,
    validate_spin,
)

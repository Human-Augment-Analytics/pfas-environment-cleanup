"""Parse and validate molecular XYZ and ordered conformer ensembles."""

import math
from dataclasses import dataclass
from itertools import islice

MAX_XYZ_BYTES = 1_000_000
MIN_ATOM_FIELDS = 4


@dataclass(frozen=True)
class Geometry:
    elements: tuple[str, ...]
    coordinates: str
    xyz: str
    comment: str


def atom(line: str) -> tuple[str, tuple[float, ...]]:
    fields = line.split()
    if len(fields) != MIN_ATOM_FIELDS or not fields[0].isalpha():
        raise ValueError("Expected an element symbol and three XYZ coordinates")
    element = fields[0].capitalize()
    if element not in ELEMENTS:
        raise ValueError(f"Invalid element symbol {element}")
    coordinates = tuple(float(value) for value in fields[1:])
    if not all(map(math.isfinite, coordinates)):
        raise ValueError("XYZ coordinates must be finite")
    return element, coordinates


# Element symbols are also used to reject pseudo-atoms and engine input directives.
ELEMENTS = tuple(
    """H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn
    Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce
    Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn
    Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl
    Mc Lv Ts Og""".split()  # noqa: SIM905 - periodic-table order is visible here
)


def frame(lines: list[str]) -> Geometry:
    atoms = [atom(line) for line in lines[2:]]
    if not atoms:
        raise ValueError("XYZ must contain atoms")
    coordinates = "\n".join(
        f"{element} " + " ".join(format(value, ".17g") for value in values)
        for element, values in atoms
    )
    xyz = f"{len(atoms)}\n{lines[1]}\n{coordinates}\n"
    return Geometry(tuple(element for element, _ in atoms), coordinates, xyz, lines[1])


def ensemble(text: str) -> list[Geometry]:
    if len(text.encode()) > MAX_XYZ_BYTES:
        raise ValueError("XYZ exceeds the pilot size limit")
    lines = iter(text.splitlines())
    frames = []
    for line in lines:
        if not line.strip():
            continue
        count = int(line)
        if count < 1 or count > MAX_XYZ_BYTES:
            raise ValueError("Invalid XYZ atom count")
        geometry = list(islice(lines, count + 1))
        if len(geometry) != count + 1:
            raise ValueError("Truncated XYZ geometry")
        frames.append(frame([line, *geometry]))
    if not frames or any(item.elements != frames[0].elements for item in frames):
        raise ValueError("XYZ frames must share a nonempty ordered atom list")
    return frames


def validate_spin(geometry: Geometry, charge: int, multiplicity: int) -> None:
    if type(charge) is not int or type(multiplicity) is not int:
        raise ValueError("Charge and multiplicity must be integers")
    electrons = (
        sum(ELEMENTS.index(element) + 1 for element in geometry.elements) - charge
    )
    spin = multiplicity - 1
    if electrons < 1 or not 0 <= spin <= electrons or (electrons - spin) % 2:
        raise ValueError(
            "Charge and multiplicity are incompatible with the electron count"
        )

"""Two-molecule placement, immutable provenance and preparation-only xTB pipes."""

import json
import sqlite3
from pathlib import Path

import numpy as np
import pytest

from pfas.core import (
    complexes,
    coordinates,
    embedding,
    migration,
    optimization,
    scientific,
    workspace,
)


@pytest.fixture
def catalog(tmp_path: Path) -> Path:
    workspace.initialize(workspace=tmp_path)
    migration.migrate(workspace=tmp_path)
    return tmp_path


def test_exterior_extent_and_xy_alignment() -> None:
    host = "2\nhost\nH 10 20 30\nH 12 24 33\n"
    guest = "2\nguest\nH -30 70 -10\nH -32 72 -8\n"
    combined = complexes.combine(host_xyz=host, guest_xyz=guest)
    primary, secondary = complexes.fragments(xyz=combined, boundary=2)
    host_points = np.array(
        [coordinates.atom(line)[1] for line in primary.coordinates.splitlines()]
    )
    guest_points = np.array(
        [coordinates.atom(line)[1] for line in secondary.coordinates.splitlines()]
    )
    assert host_points.tolist() == [[10, 20, 30], [12, 24, 33]]
    assert np.allclose(host_points.mean(axis=0)[:2], guest_points.mean(axis=0)[:2])
    assert guest_points[:, 2].min() - host_points[:, 2].max() == 2.5
    with pytest.raises(ValueError, match="overlapping"):
        complexes.combine(
            host_xyz="1\n\nHe 0 0 0\n", guest_xyz="1\n\nHe 0 0 0\n", gap=0.1
        )
    for gap in (0, -1, float("nan")):
        with pytest.raises(ValueError):
            complexes.combine(host_xyz=host, guest_xyz=guest, gap=gap)


def test_complex_cache_lineage_and_spin(catalog: Path) -> None:
    host = embedding.generate(workspace=catalog, value="CCO")
    guest = embedding.generate(workspace=catalog, value="O=C(O)C(F)(F)F")
    complex_data = complexes.combine_geometries(
        workspace=catalog,
        host=str(host["geometry_id"]),
        guest=str(guest["geometry_id"]),
    )
    assert complex_data["fragment_boundary"] == 9
    assert complex_data["secondary_molecule_id"] == guest["molecule_id"]
    assert complex_data["charge"] == 0 and complex_data["multiplicity"] == 1
    assert complex_data["parent_geometry_id"] == host["geometry_id"]
    assert complex_data["secondary_parent_geometry_id"] == guest["geometry_id"]
    assert (
        complexes.combine_geometries(
            workspace=catalog,
            host=str(host["geometry_id"]),
            guest=str(guest["geometry_id"]),
        )
        == complex_data
    )
    another_host = embedding.generate(workspace=catalog, value="CCO", force=True)
    another = complexes.combine_geometries(
        workspace=catalog,
        host=str(another_host["geometry_id"]),
        guest=str(guest["geometry_id"]),
    )
    assert another["xyz"] == complex_data["xyz"]
    assert another["geometry_id"] != complex_data["geometry_id"]
    radical = embedding.generate(workspace=catalog, value="[CH3]")
    unresolved = complexes.combine_geometries(
        workspace=catalog,
        host=str(radical["geometry_id"]),
        guest=str(guest["geometry_id"]),
    )
    assert unresolved["multiplicity"] is None
    with pytest.raises(ValueError, match="Resolved"):
        optimization.validate_input(data=unresolved)
    with pytest.raises(ValueError, match="unsupported"):
        complexes.combine_geometries(
            workspace=catalog,
            host=str(complex_data["geometry_id"]),
            guest=str(guest["geometry_id"]),
        )


def test_complex_preoptimization_preserves_components(catalog: Path) -> None:
    host = embedding.generate(workspace=catalog, value="CCO")
    guest = embedding.generate(workspace=catalog, value="O")
    data = complexes.combine_geometries(
        workspace=catalog,
        host=str(host["geometry_id"]),
        guest=str(guest["geometry_id"]),
    )
    executable = catalog / "xtb-fixture"
    executable.write_text("""#!/bin/sh
if [ "$1" = '--version' ]; then echo 'xtb version 6.7.1'; exit 0; fi
cp geometry.xyz xtbopt.xyz
printf '| TOTAL ENERGY -5.0 Eh\nconvergence criteria satisfied\nGEOMETRY OPTIMIZATION CONVERGED\nnormal termination of xtb\n'
""")
    executable.chmod(0o755)
    optimized = optimization.optimize(
        workspace=catalog, data=data, executable=str(executable)
    )
    assert optimized["parent_geometry_id"] == data["geometry_id"]
    for key in (
        "molecule_id",
        "secondary_molecule_id",
        "fragment_boundary",
        "charge",
        "multiplicity",
    ):
        assert optimized[key] == data[key]
    for change in (
        {"fragment_boundary": 8},
        {"secondary_molecule_id": 1},
        {"secondary_smiles": "N"},
    ):
        with pytest.raises(ValueError):
            optimization.register_input(workspace=catalog, data=data | change)
    with workspace.connect(workspace=catalog) as db:
        assert db.execute("SELECT count(*) FROM jobs").fetchone()[0] == 0
        row = db.execute(
            "SELECT parameters_json FROM geometries WHERE id=?",
            (optimized["geometry_id"],),
        ).fetchone()
        assert json.loads(row[0])["converged"] is True
    for boundary in (0, True, 12):
        with (
            workspace.connect(workspace=catalog, write=True) as db,
            pytest.raises((ValueError, sqlite3.IntegrityError)),
        ):
            scientific.insert_geometry(
                db=db,
                molecule_id=int(str(host["molecule_id"])),
                secondary_molecule_id=int(str(guest["molecule_id"])),
                xyz=str(data["xyz"]),
                fragment_boundary=boundary,
            )


def test_extract_fragment_geometry_provenance(catalog: Path) -> None:
    host = embedding.generate(workspace=catalog, value="[NH4+]")
    guest = embedding.generate(workspace=catalog, value="O")
    combined = complexes.combine_geometries(
        workspace=catalog,
        host=str(host["geometry_id"]),
        guest=str(guest["geometry_id"]),
    )
    assert combined["charge"] == 1
    extracted = complexes.extract_fragments(
        workspace=catalog, geometry_id=str(combined["geometry_id"])
    )
    assert [item["molecule_id"] for item in extracted] == [
        host["molecule_id"],
        guest["molecule_id"],
    ]
    assert [item["charge"] for item in extracted] == [1, 0]
    assert all(
        item["parent_geometry_id"] == combined["geometry_id"] for item in extracted
    )
    assert all(item["created_by"] == "extract" for item in extracted)
    assert (
        complexes.extract_fragments(
            workspace=catalog, geometry_id=str(combined["geometry_id"])
        )
        == extracted
    )

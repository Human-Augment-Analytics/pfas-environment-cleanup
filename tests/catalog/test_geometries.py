"""Synthetic, unlinked water fixtures do not assert candidate chemistry."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from pfas.core import geometries, workspace

WATER_XYZ = b"3\nsynthetic water fixture\nO 0 0 0\nH 0 0 1\nH 1 0 0\n"


@pytest.fixture
def geometry_workspace(tmp_path: Path) -> tuple[Path, Path]:
    root = tmp_path / "workspace"
    workspace.initialize(workspace=root, seed=False)
    xyz = tmp_path / "water.xyz"
    xyz.write_bytes(WATER_XYZ)
    return root, xyz


def test_exact_export_and_parent_lineage(geometry_workspace: tuple[Path, Path]) -> None:
    root, xyz = geometry_workspace
    first = geometries.add(
        workspace=root,
        xyz=xyz,
        system="synthetic fixture",
        provenance={"source": "test"},
    )
    identifier = str(first["id"])
    assert geometries.export(workspace=root, identifier=identifier) == WATER_XYZ
    child = geometries.add(
        workspace=root,
        xyz=xyz,
        system="synthetic fixture",
        provenance={"method": "test copy"},
        parent=identifier,
    )
    assert child["parent_geometry_id"] == identifier
    assert child["xyz_sha256"] == first["xyz_sha256"]
    assert workspace.verify(workspace=root)["artifacts_verified"] == 1


def test_ordered_ensemble(geometry_workspace: tuple[Path, Path]) -> None:
    root, xyz = geometry_workspace
    first = geometries.add(
        workspace=root,
        xyz=xyz,
        system="synthetic fixture",
        provenance={"source": "test"},
    )
    second = geometries.add(
        workspace=root,
        xyz=xyz,
        system="synthetic fixture",
        provenance={"source": "test"},
    )
    ids = [str(second["id"]), str(first["id"])]
    group = geometries.add_ensemble(
        workspace=root, geometry_ids=ids, provenance={"source": "ordered fixture"}
    )
    assert group["members"] == [
        {"position": position, "geometry_id": identifier}
        for position, identifier in enumerate(ids)
    ]
    xyz.write_text("3\nreordered fixture\nH 0 0 1\nO 0 0 0\nH 1 0 0\n")
    reordered = geometries.add(
        workspace=root,
        xyz=xyz,
        system="synthetic fixture",
        provenance={"source": "test"},
    )
    with pytest.raises(ValueError, match="ordered atoms"):
        geometries.add_ensemble(
            workspace=root,
            geometry_ids=[ids[0], str(reordered["id"])],
            provenance={"source": "test"},
        )


def test_periodic_cell(geometry_workspace: tuple[Path, Path]) -> None:
    root, xyz = geometry_workspace
    cell = [[8.0, 0.0, 0.0], [0.0, 9.0, 0.0], [0.0, 0.0, 10.0]]
    record = geometries.add(
        workspace=root,
        xyz=xyz,
        system="synthetic periodic fixture",
        provenance={"source": "test"},
        cell=cell,
        periodicity=[True, True, True],
    )
    assert record["cell"] == cell
    assert record["periodicity"] == [True, True, True]
    with pytest.raises(ValueError, match="requires lattice"):
        geometries.add(
            workspace=root,
            xyz=xyz,
            system="test",
            provenance={"source": "test"},
            periodicity=[True, False, False],
        )
    with pytest.raises(ValueError, match="linearly independent"):
        geometries.validate_cell(cell=[[0.0] * 3] * 3, periodicity=[True] * 3)


def test_invalid_xyz_rolls_back(geometry_workspace: tuple[Path, Path]) -> None:
    root, xyz = geometry_workspace
    xyz.write_text("1\ninvalid synthetic fixture\nH nan 0 0\n")
    with pytest.raises(ValueError, match="finite"):
        geometries.add(
            workspace=root, xyz=xyz, system="test", provenance={"source": "test"}
        )
    with workspace.connect(workspace=root) as db:
        assert db.execute("SELECT count(*) FROM geometries").fetchone()[0] == 0
        assert db.execute("SELECT count(*) FROM artifacts").fetchone()[0] == 0


def test_cli_export_is_native_xyz(
    geometry_workspace: tuple[Path, Path], tmp_path: Path
) -> None:
    root, xyz = geometry_workspace
    provenance = tmp_path / "provenance.json"
    provenance.write_text(json.dumps({"source": "synthetic fixture"}))
    prefix = [sys.executable, "-m", "pfas", "--workspace", str(root)]
    added = subprocess.run(
        [
            *prefix,
            "geometries",
            "add",
            "--xyz",
            str(xyz),
            "--system",
            "test",
            "--provenance",
            str(provenance),
        ],
        capture_output=True,
        check=True,
    )
    identifier = json.loads(added.stdout)["id"]
    exported = subprocess.run(
        [*prefix, "geometries", "export", identifier], capture_output=True, check=True
    )
    assert exported.stdout == WATER_XYZ
    assert exported.stderr == b""

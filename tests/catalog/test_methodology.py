"""Independent scientific operations and catalog integration, without real engines."""

import json
from pathlib import Path

import numpy as np
import pytest

from dashboard.core.chemistry.engine_adapters import base, orca
from dashboard.core.chemistry.engine_models import Operation
from engines import xtb
from engines.core import command_builders
from pfas.core import (
    complexes,
    conformers,
    docking,
    embedding,
    migration,
    optimization,
    pose_geometry,
    pose_validation,
    protonation,
    rdkit_geometry,
    scientific,
    workspace,
)

REFERENCE = Path(__file__).parents[1] / "fixtures/molecular/upstream-docking.json"


@pytest.fixture
def catalog(tmp_path: Path) -> Path:
    workspace.initialize(workspace=tmp_path)
    migration.migrate(workspace=tmp_path)
    return tmp_path


def test_upstream_docking_parity_and_rigid_geometry() -> None:
    reference = json.loads(REFERENCE.read_text())
    host, guest = reference["host"], reference["guest"]
    hs, hp = pose_geometry.read(host["xyz"])
    gs, gp = pose_geometry.read(guest["xyz"])
    kwargs = {
        "host_mol": pose_geometry.ordered_molecule(
            **{k: host[k] for k in ("smiles", "xyz")}
        ),
        "guest_mol": pose_geometry.ordered_molecule(
            **{k: guest[k] for k in ("smiles", "xyz")}
        ),
        "host_syms": hs,
        "host_xyz": hp,
        "guest_syms": gs,
        "guest_xyz": gp,
    }
    poses = docking.generate_poses(**kwargs)
    assert len(poses) == len(reference["poses"]) > 0
    before = np.linalg.norm(gp[:, None] - gp[None, :], axis=-1)
    for (points, info), expected in zip(poses, reference["poses"], strict=True):
        assert np.allclose(points, expected["points"], atol=1e-10)
        assert all(info[k] == v for k, v in expected["site"].items())
        assert np.allclose(
            np.linalg.norm(points[:, None] - points[None, :], axis=-1), before
        )
        assert not docking._clash(hs, hp, gs, points, 0.65)
    assert np.array_equal(hp, pose_geometry.read(host["xyz"])[1])
    assert all(
        np.array_equal(a[0], b[0])
        for a, b in zip(poses, docking.generate_poses(**kwargs), strict=True)
    )
    assert not np.allclose(
        poses[0][0],
        docking.generate_poses(**kwargs, config=docking.DockingConfig(random_seed=8))[
            0
        ][0],
    )


def test_atom_correspondence_uses_graph_not_element_counts() -> None:
    data = rdkit_geometry.smiles_to_geometry(smiles="CCO")
    symbols, points = pose_geometry.read(data["xyz"])
    permutation = list(reversed(range(len(symbols))))
    shuffled = pose_geometry.write(
        tuple(symbols[i] for i in permutation), points[permutation]
    )
    mapped = pose_geometry.ordered_molecule(smiles="CCO", xyz=shuffled)
    assert tuple(a.GetSymbol() for a in mapped.GetAtoms()) == tuple(
        symbols[i] for i in permutation
    )
    assert np.allclose(mapped.GetConformer().GetPositions(), points[permutation])
    # Dimethyl ether has exactly the same composition but different connectivity.
    with pytest.raises(ValueError, match="connectivity"):
        pose_geometry.ordered_molecule(smiles="COC", xyz=data["xyz"])


def test_docking_catalog_cache_boundaries_and_no_save(catalog: Path) -> None:
    host = embedding.generate(workspace=catalog, value="[NH4+]")
    guest = embedding.generate(workspace=catalog, value="[O-]C(=O)C(F)(F)F")
    kwargs = {
        "workspace": catalog,
        "host": host["geometry_id"],
        "guest": guest["geometry_id"],
        "config": docking.DockingConfig(max_poses=4),
    }
    poses = complexes.dock_geometries(**kwargs)
    assert len(poses) == len({p["geometry_id"] for p in poses}) == 4
    assert complexes.dock_geometries(**kwargs) == poses
    for row in poses:
        assert row["fragment_boundary"] == 5
        assert row["parent_geometry_id"] == host["geometry_id"]
        assert row["secondary_parent_geometry_id"] == guest["geometry_id"]
        assert row["parameters"]["placement"]["direction"]
        assert np.array_equal(
            pose_geometry.read(row["xyz"])[1][:5], pose_geometry.read(host["xyz"])[1]
        )
    unsaved = complexes.dock_geometries(**kwargs, no_save=True)
    assert all("geometry_id" not in row for row in unsaved)
    neutral = embedding.generate(workspace=catalog, value="O")
    with pytest.raises(ValueError, match="anionic"):
        complexes.dock_geometries(**(kwargs | {"guest": neutral["geometry_id"]}))
    with pytest.raises(ValueError, match="clash-free"):
        complexes.dock_geometries(
            **(kwargs | {"config": docking.DockingConfig(clash_scale=100)})
        )


def test_validation_connectivity_dissociation_and_contacts() -> None:
    reference = "4\n\nO 0 0 0\nH .96 0 0\nO 3 0 0\nH 3.96 0 0\n"
    assert pose_geometry.validate_pose(
        xyz=reference, reference_xyz=reference, boundary=2
    )["valid"]
    symbols, points = pose_geometry.read(reference)
    points[1] = [2.1, 0, 0]
    reacted = pose_geometry.validate_pose(
        xyz=pose_geometry.write(symbols, points), reference_xyz=reference, boundary=2
    )
    assert "reacted_or_proton_transfer" in reacted["rejection_reasons"]
    assert reacted["checks"]["connectivity"]["added_bonds"]
    points = pose_geometry.read(reference)[1]
    points[2:] += [10, 0, 0]
    detached = pose_geometry.validate_pose(
        xyz=pose_geometry.write(symbols, points), reference_xyz=reference, boundary=2
    )
    assert detached["checks"]["dissociation"]["minimum_distance"] > 4
    assert "dissociated" in detached["rejection_reasons"]
    points[2:] -= [11, 0, 0]
    close = pose_geometry.validate_pose(
        xyz=pose_geometry.write(symbols, points), reference_xyz=reference, boundary=2
    )
    assert close["checks"]["close_contacts"]["scale"] == 0.78
    assert close["checks"]["close_contacts"]["contacts"][0][
        "threshold"
    ] == pytest.approx(0.78 * 3.04)


def test_protonation_rules_and_limitations(catalog: Path) -> None:
    neutral = embedding.generate(workspace=catalog, value="O=C(O)C(F)(F)F")
    selector = f"molecule:{neutral['molecule_id']}"
    result = protonation.validate_molecule(workspace=catalog, identifier=selector)
    assert (
        result["requires_change"]
        and result["original_charge"] == 0
        and result["predicted_charge"] == -1
    )
    derived = protonation.derive(workspace=catalog, identifier=selector)
    assert derived["molecule_id"] != neutral["molecule_id"]
    assert derived["charge"] == -1 and derived["multiplicity"] == 1
    assert (
        protonation.derive(workspace=catalog, identifier=selector)["molecule_id"]
        == derived["molecule_id"]
    )
    assert (
        embedding.generate(workspace=catalog, value=derived["selector"])["molecule_id"]
        == derived["molecule_id"]
    )
    with workspace.connect(workspace=catalog) as db:
        assert db.execute("SELECT count(*) FROM molecular_lineage").fetchone()[0] == 1
        assert (
            db.execute(
                "SELECT smiles FROM molecules WHERE id=?", (neutral["molecule_id"],)
            ).fetchone()[0]
            == neutral["smiles"]
        )
    assert protonation.predict(smiles="c1ccncc1")["ambiguous"]
    assert protonation.predict(smiles="C[N+](C)(C)C")["predicted_charge"] == 1
    assert not protonation.predict(smiles="bad")["structurally_valid"]
    assert protonation.predict(smiles="[Na+].[Cl-]")["unsupported"]
    with pytest.raises(ValueError, match="pH 7 only"):
        protonation.predict(smiles="CCN", ph=5)
    with pytest.raises(ValueError, match="molecules protonate"):
        protonation.require_aqueous_species(
            data=neutral, solvation="alpb", solvent="water", ph=7
        )
    protonation.require_aqueous_species(
        data=neutral, solvation="gas", solvent=None, ph=None
    )


def test_multiple_conformers_are_geometrically_pruned_and_cached(catalog: Path) -> None:
    config = conformers.ConformerConfig(count=10, keep=4, rmsd_prune=0.1, seed=7)
    kwargs = {"workspace": catalog, "value": "CCCCCC", "config": config}
    generated = conformers.generate_geometries(**kwargs)
    assert 1 < len(generated) <= 4
    assert len({row["geometry_id"] for row in generated}) == len(generated)
    assert conformers.generate_geometries(**kwargs) == generated
    assert [
        r["xyz"] for r in conformers.generate_geometries(**kwargs, no_save=True)
    ] == [r["xyz"] for r in generated]
    energies = [r["parameters"]["conformer"]["energy_kcal_mol"] for r in generated]
    assert energies == sorted(energies)
    with pytest.raises(ValueError):
        conformers.ConformerConfig(count=0)


def test_solvation_commands_cache_keys_and_orca_decks() -> None:
    gas = command_builders.XTBCommandBuilder(input_file=Path("m.xyz"), optimize=True)
    alpb = command_builders.XTBCommandBuilder(
        input_file=Path("m.xyz"),
        optimize=True,
        solvation="alpb",
        solvent="water",
        opt_level="tight",
    )
    assert "--alpb" not in gas.get_command()
    assert alpb.get_command()[2:7] == ["--opt", "tight", "--alpb", "water", "--gfn"]
    assert scientific.computation_hash(
        {"argv": gas.get_command()}
    ) != scientific.computation_hash({"argv": alpb.get_command()})
    assert "--gbsa" in xtb.XTBAdapter.get_command(
        input_file="g.xyz", solvation="gbsa", solvent="water"
    )
    with pytest.raises(ValueError):
        xtb.XTBAdapter.get_command(input_file="g.xyz", solvation="gas", solvent="water")
    crest = command_builders.CRESTCommandBuilder(
        input_file=Path("m.xyz"), solvation="alpb", solvent="water"
    )
    assert "--alpb" in crest.get_command()
    frame = pose_geometry.coordinates.ensemble("1\n\nHe 0 0 0\n")[0]
    opt = base.Calculation(
        Operation.OPTIMIZATION, (frame,), 0, 1, 1, solvation="cpcm", solvent="water"
    )
    assert "! r2SCAN-3c TightSCF Opt" in orca.input_text(opt, frame)
    assert "! CPCM(water)" in orca.input_text(opt, frame)
    sp = base.Calculation(
        Operation.SINGLE_POINT,
        (frame,),
        0,
        1,
        1,
        method="wB97M-V",
        basis="def2-TZVPD",
        solvation="smd",
        solvent="water",
    )
    deck = orca.input_text(sp, frame)
    assert "! wB97M-V TightSCF SP def2-TZVPD" in deck
    assert "smd true" in deck and 'SMDsolvent "water"' in deck


def fake_xtb(path: Path, *, output_xyz: str | None = None) -> Path:
    executable = path / "xtb-fixture"
    replacement = (
        "cp geometry.xyz xtbopt.xyz"
        if output_xyz is None
        else "cat > xtbopt.xyz <<'XYZ'\n" + output_xyz + "XYZ"
    )
    executable.write_text(
        "#!/bin/sh\nif [ \"$1\" = '--version' ]; then echo 'xtb version 6.7.1'; exit 0; fi\n"
        + replacement
        + "\nprintf '| TOTAL ENERGY -5.0 Eh\\nconvergence criteria satisfied\\nGEOMETRY OPTIMIZATION CONVERGED\\nnormal termination of xtb\\n'\n"
    )
    executable.chmod(0o755)
    return executable


def test_optimized_reactions_preserve_evidence_without_species_geometry(
    catalog: Path,
) -> None:
    host = embedding.generate(workspace=catalog, value="O")
    guest = embedding.generate(workspace=catalog, value="O")
    initial = complexes.combine_geometries(
        workspace=catalog, host=host["geometry_id"], guest=guest["geometry_id"]
    )
    symbols, points = pose_geometry.read(initial["xyz"])
    points[1] += [4, 0, 0]
    executable = fake_xtb(catalog, output_xyz=pose_geometry.write(symbols, points))
    rejected = optimization.optimize(
        workspace=catalog, data=initial, executable=str(executable)
    )
    assert rejected["converged"] is True
    assert (
        "reacted_or_proton_transfer" in rejected["pose_validation"]["rejection_reasons"]
    )
    assert "geometry_id" not in rejected
    with workspace.connect(workspace=catalog) as db:
        assert (
            db.execute(
                "SELECT count(*) FROM geometries WHERE created_by='xtb'"
            ).fetchone()[0]
            == 0
        )
        job = db.execute(
            "SELECT * FROM jobs WHERE id=?", (rejected["job_id"],)
        ).fetchone()
        assert job["status"] == scientific.FAILED and job["output_geometry_id"] is None
        assert len(rejected["artifacts"]) == 3
    assert workspace.verify(workspace=catalog)["integrity"] == "ok"


def test_optimized_cache_solvation_and_valid_pose_ranking(catalog: Path) -> None:
    from pfas.core import pose_ranking

    host = embedding.generate(workspace=catalog, value="O")
    guest = embedding.generate(workspace=catalog, value="O")
    initial = complexes.combine_geometries(
        workspace=catalog, host=host["geometry_id"], guest=guest["geometry_id"]
    )
    executable = fake_xtb(catalog)
    kwargs = {"workspace": catalog, "data": initial, "executable": str(executable)}
    gas = optimization.optimize(**kwargs)
    assert gas["geometry_id"] == optimization.optimize(**kwargs)["geometry_id"]
    aqueous = optimization.optimize(
        **kwargs, solvation="alpb", solvent="water", opt_level="tight"
    )
    assert aqueous["geometry_id"] != gas["geometry_id"]
    assert (
        aqueous["geometry_id"]
        == optimization.optimize(
            **kwargs, solvation="alpb", solvent="water", opt_level="tight"
        )["geometry_id"]
    )
    assert pose_validation.validate_geometry(
        workspace=catalog, identifier=gas["geometry_id"]
    )["valid"]
    ranked = pose_ranking.rank(
        workspace=catalog, identifiers=[gas["geometry_id"], initial["geometry_id"]]
    )
    assert len(ranked["ranked"]) == len(ranked["rejected"]) == 1
    assert ranked["ranked"][0]["relative_energy_kcal_mol"] == 0
    with pytest.raises(ValueError, match="protocols"):
        pose_ranking.rank(
            workspace=catalog, identifiers=[gas["geometry_id"], aqueous["geometry_id"]]
        )


def test_ph_check_happens_before_executable_probe(
    catalog: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    acid = embedding.generate(workspace=catalog, value="CC(=O)O")

    def forbidden(**kwargs: object) -> None:
        pytest.fail("Expensive operation started before protonation validation")

    monkeypatch.setattr(optimization, "_require_available", forbidden)
    with pytest.raises(ValueError, match="molecules protonate"):
        optimization.optimize(
            workspace=catalog, data=acid, solvation="alpb", solvent="water", ph=7
        )


def test_force_conformers_does_not_duplicate_cached_ensemble(catalog: Path) -> None:
    kwargs = {
        "workspace": catalog,
        "value": "CCCC",
        "config": conformers.ConformerConfig(count=4, keep=2),
    }
    first = conformers.generate_geometries(**kwargs)
    second = conformers.generate_geometries(**kwargs, force=True)
    assert first[0]["geometry_id"] != second[0]["geometry_id"]
    assert conformers.generate_geometries(**kwargs) == second


def test_initial_clashes_and_dirty_policy(
    catalog: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    host = embedding.generate(workspace=catalog, value="[Cl-]")
    guest = embedding.generate(workspace=catalog, value="[Na+]")
    data = {
        "smiles": "[Cl-]",
        "secondary_smiles": "[Na+]",
        "fragment_boundary": 1,
        "xyz": "2\n\nCl 0 0 0\nNa 1.1 0 0\n",
        "charge": 0,
        "multiplicity": 1,
    }
    with pytest.raises(ValueError, match="steric clash"):
        optimization.validate_input(data=data)
    monkeypatch.setattr(
        scientific.metadata,
        "repository_state",
        lambda **kwargs: {"revision": "b" * 40, "dirty": True},
    )
    kwargs = {
        "workspace": catalog,
        "host": guest["geometry_id"],
        "guest": host["geometry_id"],
        "config": docking.DockingConfig(max_poses=2),
    }
    with pytest.raises(ValueError, match="dirty"):
        complexes.dock_geometries(**kwargs)
    result = complexes.dock_geometries(**kwargs, force=True)
    assert all("geometry_id" not in row for row in result)


def test_self_reference_cannot_hide_wrong_molecular_identity() -> None:
    data = rdkit_geometry.smiles_to_geometry(smiles="CCO")
    result = pose_geometry.validate_pose(
        xyz=data["xyz"], reference_xyz=data["xyz"], smiles="COC"
    )
    assert not result["valid"]
    assert result["checks"]["connectivity"]["passed"]
    assert not result["checks"]["molecular_identity"]["passed"]
    assert "molecular_identity_mismatch" in result["rejection_reasons"]

"""Exercise catalog contention with independent Python interpreters."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from pfas.core import migration, scientific, workspace

PERSIST_WORKER = """
import json
import sys
from pathlib import Path
from pfas.core import embedding, rdkit_geometry, workspace
root = Path(sys.argv[1])
arguments = rdkit_geometry.effective_arguments(smiles='O', seed=42, charge=0, multiplicity=1)
arguments.update(git_commit='a' * 40, git_dirty=False)
with workspace.connect(workspace=root) as db:
    assert embedding._cached_geometry(db=db, arguments=arguments) is None
print('ready', flush=True)
sys.stdin.readline()
print('persisting', flush=True)
result = embedding._persist(workspace=root, molecule_id=int(sys.argv[2]), arguments=arguments,
    result={'data': {'smiles': 'O', 'xyz': '3\\nwater\\nO 0 0 0\\nH 0 0 1\\nH 1 0 0\\n',
                     'charge': 0, 'multiplicity': 1}})
print(json.dumps(result), flush=True)
"""


@pytest.fixture
def catalog(tmp_path: Path) -> tuple[Path, int]:
    root = tmp_path / "catalog"
    workspace.initialize(workspace=root)
    migration.migrate(workspace=root)
    with workspace.connect(workspace=root, write=True) as db:
        molecule_id, _, _ = scientific.resolve(db=db, value="O")
    return root, molecule_id


@pytest.mark.timeout(30)
def test_processes_recheck_cache_and_wait_for_writer(catalog: tuple[Path, int]) -> None:
    root, molecule_id = catalog
    processes = [
        subprocess.Popen(
            [sys.executable, "-c", PERSIST_WORKER, str(root), str(molecule_id)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for _ in range(4)
    ]
    try:
        for process in processes:
            assert process.stdout is not None
            assert process.stdout.readline().strip() == "ready"
        with workspace.connect(workspace=root, write=True) as db:
            assert db.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
            assert (
                db.execute("PRAGMA busy_timeout").fetchone()[0]
                == workspace.BUSY_TIMEOUT_MS
            )
            for process in processes:
                assert process.stdin is not None
                process.stdin.write("persist\n")
                process.stdin.flush()
            for process in processes:
                assert process.stdout is not None
                assert process.stdout.readline().strip() == "persisting"
                assert process.poll() is None
            # WAL readers can query while another process owns the write lock.
            with workspace.connect(workspace=root) as reader:
                assert (
                    reader.execute("SELECT count(*) FROM geometries").fetchone()[0] >= 0
                )
        results = []
        for process in processes:
            stdout, stderr = process.communicate(timeout=15)
            assert process.returncode == 0, stderr
            results.append(json.loads(stdout))
        assert len({result["geometry_id"] for result in results}) == 1
        with workspace.connect(workspace=root) as db:
            assert (
                db.execute(
                    "SELECT count(*) FROM geometries WHERE created_by='rdkit'"
                ).fetchone()[0]
                == 1
            )
        assert workspace.verify(workspace=root)["integrity"] == "ok"
    finally:
        for process in processes:
            if process.poll() is None:
                process.kill()
                process.communicate()


@pytest.mark.timeout(15)
def test_process_failure_rolls_back_related_results(catalog: tuple[Path, int]) -> None:
    root, molecule_id = catalog
    script = """
import sys
from pathlib import Path
from pfas.core import scientific, workspace
with workspace.connect(workspace=Path(sys.argv[1]), write=True) as db:
    db.execute('UPDATE molecules SET charge=99 WHERE id=?', (int(sys.argv[2]),))
    scientific.insert_geometry(db=db, molecule_id=int(sys.argv[2]), xyz='1\\nfixture\\nO 0 0 0\\n')
    raise ValueError('fixture failure before commit')
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(root), str(molecule_id)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0 and "fixture failure" in result.stderr
    with workspace.connect(workspace=root) as db:
        assert (
            db.execute(
                "SELECT charge FROM molecules WHERE id=?", (molecule_id,)
            ).fetchone()[0]
            != 99
        )
        assert (
            db.execute(
                "SELECT count(*) FROM geometries WHERE molecule_id=?", (molecule_id,)
            ).fetchone()[0]
            == 0
        )

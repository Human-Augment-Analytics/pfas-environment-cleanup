# Scientific preparation validation — 2026-12-08

Real RDKit and SQLite demonstrations used `/tmp/pfas-v4-final`, copied from the
complete shipped catalog and explicitly migrated to v4. The shipped database,
original dataset artifact and dashboard task database were not modified. Only a
four-candidate subset was processed in parallel; the full dataset was not run.

## RDKit timings

Single local measurements with RDKit 2026.03.6; embedding-only measurements used
an already imported interpreter. CLI timing includes startup and catalog writes.
These are smoke benchmarks, not statistical performance estimates.

| Input | Atoms | Embedding (seconds) | CLI (seconds) |
| --- | ---: | ---: | ---: |
| `CCO` | 9 | 0.0185 | 0.2858 |
| `500` | 126 | 0.2820 | 0.5727 |
| `501` | 21 | 0.0047 | 0.2875 |

A two-worker request for candidates 500–503 completed two new embeddings and
reused two compatible geometries in **0.289 seconds**.
Repeating it reused all four and completed zero embeddings in
**0.010 seconds**. All four candidate states were resolved;
996 candidate geometries remained incomplete. No preparation jobs were created.
`catalog verify` confirmed SQLite/FK/inline hash integrity and the one original
dataset artifact. Failure/radical behavior is covered separately by tests.

## Actual example database rows

The following rows are from that review database. The complete XYZ is in each
SQLite row; it is omitted here in favor of its byte count and exact hash.
Parameters below are selected fields; the database also stores effective settings
and implementation identity.

```json
[
  {
    "id": "9fa51cd133bf419c8853bf4646dfc29a",
    "molecule_id": 1002,
    "secondary_molecule_id": null,
    "fragment_boundary": null,
    "created_by": "rdkit",
    "program_version": "2026.03.6",
    "parent_geometry_id": null,
    "secondary_parent_geometry_id": null,
    "xyz_hash": "b4468d102ff390fbcedb634348d70409763d376952986c6ed40110ee7374aaec",
    "xyz_bytes": 363,
    "parameters": {
      "method": "ETKDGv3",
      "seed": 42,
      "charge": 0,
      "multiplicity": 1,
      "input_hash": "94e8343b634674a897412dc53c0bfe39bc746d72b396eb562e0c79efe9e1d789"
    }
  },
  {
    "id": "954f72d022174d2a9f11d43583ebce6a",
    "molecule_id": 502,
    "secondary_molecule_id": 1,
    "fragment_boundary": 126,
    "created_by": "combine",
    "program_version": null,
    "parent_geometry_id": "d8df92f8ee204d0b9bf0e5ff8db39c79",
    "secondary_parent_geometry_id": "0c4bee2d1e9d4c98b79f44585d7044b0",
    "xyz_hash": "e81ed1378b65597d4d257d60260a05c312c148f7c93d9f44a81eb51463c5755d",
    "xyz_bytes": 7115,
    "parameters": {
      "method": "exterior-z-extent",
      "gap": 2.5,
      "charge": 0,
      "multiplicity": 1,
      "input_hash": "2010bb7deb7385acbd3d3911497b6654af2f319c523e62c763d36251d85ffa6b"
    }
  },
  {
    "id": "a3620c1a5cba44a6b4982af009953ac2",
    "molecule_id": 502,
    "secondary_molecule_id": null,
    "fragment_boundary": null,
    "created_by": "xtb",
    "program_version": "6.7.1",
    "parent_geometry_id": "d8df92f8ee204d0b9bf0e5ff8db39c79",
    "secondary_parent_geometry_id": null,
    "xyz_hash": "a3422fa28666afaee1224dba2593ff56ece176efa1e70b46f14694a0be74ebec",
    "xyz_bytes": 5045,
    "parameters": {
      "method": "GFN2-xTB",
      "charge": 0,
      "multiplicity": 1,
      "converged": true,
      "input_hash": "3d9e71c6b684190f1d517969dec933db34be972cc7371f85877c9aa2f157ea00"
    }
  }
]
```

Candidate 500 retained molecule ID 502 and PubChem CID 5361; candidate 501 retained
molecule ID 503 and CID 3018074. The combined example is candidate 500 plus existing
neutral TFA (molecule ID 1), with zero-based boundary 126, total charge 0 and
multiplicity 1. The two source geometry IDs are preserved on the combined row.

## xTB execution status

No native xTB executable or built container image was available. **No real xTB
optimization was performed.** An executable fixture copied input coordinates and
emitted synthetic convergence/energy markers solely to test software behavior.
Its numerical energy is not a scientific result.

The actual subprocess pipe `rdkit 500 | xtb --optimize --executable FIXTURE`
passed. The output was a separate geometry linked to the candidate's initial
geometry, with zero jobs created. Tests also pipe ethanol through the CLI, check
complex pre-optimization and fragment preservation, reject mismatched identifiers
and unconverged output, and preserve working-directory logs on failure.
Native/Apptainer scientific execution remains unverified until a real engine is
installed. No ORCA calculations, container builds or HPC submissions ran.

## Automated validation

- Full regression outside the sandbox: **472 passed, 8 deselected**, 8 existing
  warnings, 74.30 seconds with 30-second per-test and 180-second session limits.
- Catalog suite: 32 passed, covering real embedding, v2/v3 migration, historical
  evidence, immutable records, exact XYZ, forced distinct provenance, compatible
  cache reuse/seed invalidation, formal charge/radicals, state overrides, parallel
  resume/single writer, structured failure summaries and CLI exit status, exterior
  placement, overlap rejection, complex lineage/state and fragment extraction.
- Targeted Ruff lint/format and ty checks pass for `pfas`, catalog tests, the shared
  placement helper, `engines` and `engine_cli`.
- The legacy QE script still has two preexisting Ruff findings outside the moved
  helper: missing explicit `check=False` and a broad fallback exception. Its change
  only imports/reuses the extracted placement function; no unrelated cleanup was
  performed.
- `git diff --check` passes.

Commands:

```bash
.venv/bin/pytest tests/catalog -q -o timeout=30 -o session_timeout=180
.venv/bin/pytest -q -m 'not slow' -o timeout=30 -o session_timeout=180
.venv/bin/ruff check pfas tests/catalog qespresso_pipeline/molecular_placement.py
.venv/bin/ruff format --check pfas tests/catalog qespresso_pipeline/molecular_placement.py
.venv/bin/ty check pfas tests/catalog qespresso_pipeline/molecular_placement.py engines engine_cli
```

The original two-second per-test limit caused unrelated dashboard snapshot timeouts
in an earlier run. An earlier pre-addendum regression run passed 467 tests with the
30-second limit. A sandboxed post-addendum run stalled in dashboard lifecycle tests
and was interrupted; the final full regression passed outside the sandbox, as the
repository's validation guidance permits for API lifecycle tests.

## Remaining limits

The full dataset is user-launched after review:

```bash
python -m pfas rdkit --all --workers 15
```

Initial conformers/one exterior pose are not optimized docking poses or measured
electronic ground states. Same-element atom mapping cannot be proved by the XYZ
parser. Native parameter-directory/library changes are not fully fingerprinted.
Scientific energy/interaction/derived-result CLIs, further engines, docking and
dashboard integration are deferred. Routine preparation never creates scientific
energy records or silently promotes pre-optimization energies into comparisons.

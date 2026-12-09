-- Application v2. Prototype v1 databases require a future explicit migration.
CREATE TABLE data_sources (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    artifact_sha256 TEXT NOT NULL REFERENCES artifacts(sha256),
    revision TEXT,
    imported_at TEXT NOT NULL
);
CREATE TABLE artifacts (
    sha256 TEXT PRIMARY KEY CHECK(length(sha256) = 64),
    relative_path TEXT NOT NULL UNIQUE,
    size_bytes INTEGER NOT NULL CHECK(size_bytes >= 0)
);
CREATE TABLE molecules (
    id INTEGER PRIMARY KEY,
    pubchem_cid TEXT NOT NULL,
    smiles TEXT NOT NULL,
    UNIQUE(pubchem_cid, smiles)
);
-- Reference identities are not clustering candidates.
CREATE TABLE reference_molecules (
    id TEXT PRIMARY KEY,
    molecule_id INTEGER NOT NULL REFERENCES molecules(id),
    fields_json TEXT NOT NULL CHECK(json_valid(fields_json))
);
INSERT INTO molecules(pubchem_cid, smiles) VALUES ('8442', 'O=C(O)C(F)(F)F');
INSERT INTO reference_molecules VALUES (
    'tfa', last_insert_rowid(),
    '{"name":"Neutral trifluoroacetic acid","formula":"C2HF3O2"}'
);
CREATE TABLE candidates (
    id TEXT PRIMARY KEY,
    molecule_id INTEGER NOT NULL REFERENCES molecules(id),
    source_id TEXT NOT NULL REFERENCES data_sources(id),
    cluster_size INTEGER NOT NULL CHECK(cluster_size >= 0),
    cluster_features_json TEXT NOT NULL CHECK(json_valid(cluster_features_json)),
    source_row_json TEXT NOT NULL CHECK(json_valid(source_row_json))
);
-- A geometry is an exact ordered coordinate artifact, not just a SMILES.
-- candidate_id is context, not a claim that every atom is in the medoid.
CREATE TABLE geometries (
    id TEXT PRIMARY KEY,
    molecule_id INTEGER REFERENCES molecules(id),
    candidate_id TEXT REFERENCES candidates(id),
    system_label TEXT NOT NULL,
    xyz_sha256 TEXT NOT NULL REFERENCES artifacts(sha256),
    original_filename TEXT NOT NULL,
    parent_geometry_id TEXT REFERENCES geometries(id),
    produced_by_attempt_id TEXT REFERENCES execution_attempts(id),
    cell_json TEXT CHECK(cell_json IS NULL OR json_valid(cell_json)),
    periodicity_json TEXT NOT NULL CHECK(json_valid(periodicity_json)),
    provenance_json TEXT NOT NULL CHECK(json_valid(provenance_json)),
    created_at TEXT NOT NULL
);
CREATE INDEX geometries_candidate ON geometries(candidate_id);
CREATE INDEX geometries_molecule ON geometries(molecule_id);
-- Ordered conformers refer to existing individual geometries.
CREATE TABLE ensembles (
    id TEXT PRIMARY KEY,
    candidate_id TEXT REFERENCES candidates(id),
    system_label TEXT NOT NULL,
    provenance_json TEXT NOT NULL CHECK(json_valid(provenance_json)),
    created_at TEXT NOT NULL
);
CREATE TABLE ensemble_members (
    ensemble_id TEXT NOT NULL REFERENCES ensembles(id),
    position INTEGER NOT NULL CHECK(position >= 0),
    geometry_id TEXT NOT NULL REFERENCES geometries(id),
    PRIMARY KEY(ensemble_id, position)
);
CREATE TABLE calculations (
    id TEXT PRIMARY KEY,
    geometry_id TEXT REFERENCES geometries(id),
    ensemble_id TEXT REFERENCES ensembles(id),
    engine TEXT NOT NULL,
    operation TEXT NOT NULL,
    charge INTEGER NOT NULL,
    multiplicity INTEGER NOT NULL CHECK(multiplicity > 0),
    parameters_json TEXT NOT NULL CHECK(json_valid(parameters_json)),
    specification_sha256 TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL,
    CHECK((geometry_id IS NULL) <> (ensemble_id IS NULL))
);
CREATE INDEX calculations_geometry ON calculations(geometry_id);
CREATE INDEX calculations_ensemble ON calculations(ensemble_id);
CREATE INDEX ensembles_candidate ON ensembles(candidate_id);
CREATE TABLE calculation_inputs (
    calculation_id TEXT NOT NULL REFERENCES calculations(id),
    name TEXT NOT NULL,
    artifact_sha256 TEXT NOT NULL REFERENCES artifacts(sha256),
    PRIMARY KEY(calculation_id, name)
);
CREATE TABLE execution_attempts (
    id TEXT PRIMARY KEY,
    calculation_id TEXT NOT NULL REFERENCES calculations(id),
    status TEXT NOT NULL CHECK(status IN ('planned','succeeded','failed','canceled','unknown')),
    argv_json TEXT NOT NULL CHECK(json_valid(argv_json)),
    planned_json TEXT NOT NULL CHECK(json_valid(planned_json)),
    observed_json TEXT CHECK(observed_json IS NULL OR json_valid(observed_json)),
    created_at TEXT NOT NULL,
    recorded_finished_at TEXT
);
CREATE INDEX attempts_calculation ON execution_attempts(calculation_id);
CREATE TABLE attempt_artifacts (
    attempt_id TEXT NOT NULL REFERENCES execution_attempts(id),
    name TEXT NOT NULL,
    artifact_sha256 TEXT NOT NULL REFERENCES artifacts(sha256),
    PRIMARY KEY(attempt_id, name)
);
CREATE TABLE results (
    attempt_id TEXT PRIMARY KEY REFERENCES execution_attempts(id),
    accepted INTEGER CHECK(accepted IN (0,1)),
    converged INTEGER CHECK(converged IN (0,1)),
    energy REAL,
    energy_unit TEXT,
    output_geometry_id TEXT REFERENCES geometries(id),
    output_ensemble_id TEXT REFERENCES ensembles(id),
    details_json TEXT NOT NULL CHECK(json_valid(details_json)),
    CHECK((energy IS NULL) = (energy_unit IS NULL)),
    CHECK(output_geometry_id IS NULL OR output_ensemble_id IS NULL)
);
PRAGMA user_version = 2;

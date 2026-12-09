-- Reference snapshot; create catalogs through catalog init/migrate.
CREATE TABLE artifacts (
    sha256 TEXT PRIMARY KEY CHECK(length(sha256) = 64),
    relative_path TEXT NOT NULL UNIQUE,
    size_bytes INTEGER NOT NULL CHECK(size_bytes >= 0)
);

CREATE TABLE attempt_artifacts (
    attempt_id TEXT NOT NULL REFERENCES execution_attempts(id),
    name TEXT NOT NULL,
    artifact_sha256 TEXT NOT NULL REFERENCES artifacts(sha256),
    PRIMARY KEY(attempt_id, name)
);

CREATE TABLE calculation_inputs (
    calculation_id TEXT NOT NULL REFERENCES calculations(id),
    name TEXT NOT NULL,
    artifact_sha256 TEXT NOT NULL REFERENCES artifacts(sha256),
    PRIMARY KEY(calculation_id, name)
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

CREATE TABLE candidates (
    id TEXT PRIMARY KEY,
    molecule_id INTEGER NOT NULL REFERENCES molecules(id),
    source_id TEXT NOT NULL REFERENCES data_sources(id),
    cluster_size INTEGER NOT NULL CHECK(cluster_size >= 0),
    cluster_features_json TEXT NOT NULL CHECK(json_valid(cluster_features_json)),
    source_row_json TEXT NOT NULL CHECK(json_valid(source_row_json))
);

CREATE TABLE data_sources (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    artifact_sha256 TEXT NOT NULL REFERENCES artifacts(sha256),
    revision TEXT,
    imported_at TEXT NOT NULL
);

CREATE TABLE ensemble_members (
    ensemble_id TEXT NOT NULL REFERENCES ensembles(id),
    position INTEGER NOT NULL CHECK(position >= 0),
    geometry_id TEXT NOT NULL REFERENCES geometries(id),
    PRIMARY KEY(ensemble_id, position)
);

CREATE TABLE ensembles (
    id TEXT PRIMARY KEY,
    candidate_id TEXT REFERENCES candidates(id),
    system_label TEXT NOT NULL,
    provenance_json TEXT NOT NULL CHECK(json_valid(provenance_json)),
    created_at TEXT NOT NULL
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

CREATE TABLE "geometries" (
    id TEXT PRIMARY KEY,
    molecule_id INTEGER REFERENCES molecules(id),
    candidate_id TEXT REFERENCES candidates(id),
    system_label TEXT NOT NULL,
    xyz_sha256 TEXT REFERENCES artifacts(sha256),
    parent_geometry_id TEXT REFERENCES geometries(id),
    produced_by_attempt_id TEXT REFERENCES execution_attempts(id),
    cell_json TEXT CHECK(cell_json IS NULL OR json_valid(cell_json)),
    periodicity_json TEXT NOT NULL CHECK(json_valid(periodicity_json)),
    provenance_json TEXT NOT NULL CHECK(json_valid(provenance_json)),
    created_at TEXT NOT NULL
, original_filename TEXT NOT NULL, xyz TEXT, xyz_hash TEXT, secondary_molecule_id INTEGER REFERENCES molecules(id), fragment_boundary INTEGER CHECK(fragment_boundary > 0), created_by TEXT NOT NULL DEFAULT 'manual', program_version TEXT, secondary_parent_geometry_id TEXT REFERENCES geometries(id), parameters_json TEXT CHECK(parameters_json IS NULL OR json_valid(parameters_json)));

CREATE TABLE jobs (
 id INTEGER PRIMARY KEY,
 molecule_id INTEGER REFERENCES molecules(id),
 input_geometry_id TEXT REFERENCES geometries(id),
 output_geometry_id TEXT REFERENCES geometries(id),
 program TEXT NOT NULL, program_version TEXT, operation TEXT NOT NULL,
 arguments_json TEXT NOT NULL CHECK(json_valid(arguments_json)),
 outputs_json TEXT CHECK(outputs_json IS NULL OR json_valid(outputs_json)),
 input_hash TEXT NOT NULL, executable TEXT,
 argv_json TEXT CHECK(argv_json IS NULL OR json_valid(argv_json)),
 environment_json TEXT CHECK(environment_json IS NULL OR json_valid(environment_json)),
 git_commit TEXT, git_dirty INTEGER CHECK(git_dirty IN (0,1)),
 status TEXT NOT NULL, username TEXT, started_at TEXT NOT NULL, finished_at TEXT
);

CREATE TABLE "molecules" (
    id INTEGER PRIMARY KEY,
    pubchem_cid TEXT,
    smiles TEXT NOT NULL, charge INTEGER, multiplicity INTEGER CHECK(multiplicity > 0),
    UNIQUE(pubchem_cid, smiles)
);

CREATE TABLE reference_molecules (
    id TEXT PRIMARY KEY,
    molecule_id INTEGER NOT NULL REFERENCES molecules(id),
    fields_json TEXT NOT NULL CHECK(json_valid(fields_json))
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

CREATE INDEX attempts_calculation ON execution_attempts(calculation_id);

CREATE INDEX calculations_ensemble ON calculations(ensemble_id);

CREATE INDEX calculations_geometry ON calculations(geometry_id);

CREATE INDEX ensembles_candidate ON ensembles(candidate_id);

CREATE INDEX geometries_candidate ON geometries(candidate_id);

CREATE INDEX geometries_generation ON geometries(created_by,json_extract(parameters_json,'$.input_hash'));

CREATE INDEX geometries_molecule ON geometries(molecule_id);

CREATE INDEX geometries_parent ON geometries(parent_geometry_id);

CREATE INDEX geometries_secondary_molecule ON geometries(secondary_molecule_id);

CREATE INDEX geometries_secondary_parent ON geometries(secondary_parent_geometry_id);

CREATE INDEX geometries_xyz_hash ON geometries(xyz_hash);

CREATE INDEX jobs_input_geometry ON jobs(input_geometry_id);

CREATE INDEX jobs_input_hash ON jobs(input_hash);

CREATE INDEX jobs_output_geometry ON jobs(output_geometry_id);

CREATE UNIQUE INDEX molecules_smiles ON molecules(smiles);

CREATE TRIGGER geometries_complex_insert BEFORE INSERT ON geometries BEGIN
 SELECT CASE WHEN
 NEW.id=NEW.parent_geometry_id OR NEW.id=NEW.secondary_parent_geometry_id
 OR (NEW.fragment_boundary IS NOT NULL AND typeof(NEW.fragment_boundary)<>'integer')
 OR (NEW.secondary_molecule_id IS NULL) <> (NEW.fragment_boundary IS NULL)
 OR (NEW.fragment_boundary IS NOT NULL AND NEW.fragment_boundary >= CAST(substr(NEW.xyz,1,instr(NEW.xyz,char(10))-1) AS INTEGER))
 OR (NEW.secondary_parent_geometry_id IS NOT NULL AND NEW.parent_geometry_id IS NULL)
 THEN RAISE(ABORT, 'Invalid two-component geometry metadata') END;
END;

CREATE TRIGGER geometries_immutable BEFORE UPDATE ON geometries
BEGIN SELECT RAISE(ABORT, 'Stored geometries are immutable'); END;

CREATE TRIGGER geometries_inline_insert BEFORE INSERT ON geometries
WHEN NEW.molecule_id IS NULL OR NEW.xyz IS NULL OR NEW.xyz_hash IS NULL OR length(NEW.xyz_hash) <> 64 OR trim(NEW.created_by)=''
BEGIN SELECT RAISE(ABORT, 'New geometry requires molecule identity, inline XYZ, hash and creator'); END;

CREATE TRIGGER geometries_no_delete BEFORE DELETE ON geometries
BEGIN SELECT RAISE(ABORT, 'Stored geometries are immutable'); END;

CREATE TRIGGER jobs_components_insert BEFORE INSERT ON jobs
WHEN NEW.input_geometry_id IS NOT NULL AND NEW.output_geometry_id IS NOT NULL BEGIN
 SELECT CASE WHEN
 (SELECT secondary_molecule_id FROM geometries WHERE id=NEW.input_geometry_id) IS NOT
 (SELECT secondary_molecule_id FROM geometries WHERE id=NEW.output_geometry_id)
 OR (SELECT fragment_boundary FROM geometries WHERE id=NEW.input_geometry_id) IS NOT
 (SELECT fragment_boundary FROM geometries WHERE id=NEW.output_geometry_id)
 THEN RAISE(ABORT, 'Job component identity mismatch') END;
END;

CREATE TRIGGER jobs_components_update BEFORE UPDATE ON jobs
WHEN NEW.input_geometry_id IS NOT NULL AND NEW.output_geometry_id IS NOT NULL BEGIN
 SELECT CASE WHEN
 (SELECT secondary_molecule_id FROM geometries WHERE id=NEW.input_geometry_id) IS NOT
 (SELECT secondary_molecule_id FROM geometries WHERE id=NEW.output_geometry_id)
 OR (SELECT fragment_boundary FROM geometries WHERE id=NEW.input_geometry_id) IS NOT
 (SELECT fragment_boundary FROM geometries WHERE id=NEW.output_geometry_id)
 THEN RAISE(ABORT, 'Job component identity mismatch') END;
END;

CREATE TRIGGER jobs_identity_insert BEFORE INSERT ON jobs BEGIN
 SELECT CASE WHEN
 (NEW.input_geometry_id IS NOT NULL AND NEW.molecule_id IS NOT NULL AND
 (SELECT molecule_id FROM geometries WHERE id=NEW.input_geometry_id) IS NOT NEW.molecule_id)
 OR (NEW.output_geometry_id IS NOT NULL AND NEW.molecule_id IS NOT NULL AND
 (SELECT molecule_id FROM geometries WHERE id=NEW.output_geometry_id) IS NOT NEW.molecule_id)
 OR (NEW.input_geometry_id IS NOT NULL AND NEW.output_geometry_id IS NOT NULL AND
 (SELECT molecule_id FROM geometries WHERE id=NEW.input_geometry_id) IS NOT
 (SELECT molecule_id FROM geometries WHERE id=NEW.output_geometry_id))
 THEN RAISE(ABORT, 'Job geometry identity mismatch') END;
END;

CREATE TRIGGER jobs_identity_update BEFORE UPDATE ON jobs BEGIN
 SELECT CASE WHEN
 (NEW.input_geometry_id IS NOT NULL AND NEW.molecule_id IS NOT NULL AND
 (SELECT molecule_id FROM geometries WHERE id=NEW.input_geometry_id) IS NOT NEW.molecule_id)
 OR (NEW.output_geometry_id IS NOT NULL AND NEW.molecule_id IS NOT NULL AND
 (SELECT molecule_id FROM geometries WHERE id=NEW.output_geometry_id) IS NOT NEW.molecule_id)
 OR (NEW.input_geometry_id IS NOT NULL AND NEW.output_geometry_id IS NOT NULL AND
 (SELECT molecule_id FROM geometries WHERE id=NEW.input_geometry_id) IS NOT
 (SELECT molecule_id FROM geometries WHERE id=NEW.output_geometry_id))
 THEN RAISE(ABORT, 'Job geometry identity mismatch') END;
END;
PRAGMA user_version=4;

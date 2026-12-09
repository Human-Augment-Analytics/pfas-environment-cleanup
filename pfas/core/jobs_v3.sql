CREATE INDEX geometries_molecule ON geometries(molecule_id)
-- statement
CREATE INDEX geometries_candidate ON geometries(candidate_id)
-- statement
CREATE UNIQUE INDEX geometries_identity_hash ON geometries(molecule_id, xyz_hash) WHERE xyz_sha256 IS NULL
-- statement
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
)
-- statement
CREATE INDEX jobs_input_hash ON jobs(input_hash)
-- statement
CREATE INDEX jobs_input_geometry ON jobs(input_geometry_id)
-- statement
CREATE INDEX jobs_output_geometry ON jobs(output_geometry_id)
-- statement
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
END
-- statement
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
END

-- statement
CREATE TRIGGER geometries_identity_update BEFORE UPDATE OF molecule_id ON geometries
WHEN NEW.molecule_id IS NOT OLD.molecule_id AND EXISTS
 (SELECT 1 FROM jobs WHERE input_geometry_id=OLD.id OR output_geometry_id=OLD.id)
BEGIN SELECT RAISE(ABORT, 'Geometry identity is referenced by scientific jobs'); END
-- statement
CREATE TRIGGER geometries_inline_insert BEFORE INSERT ON geometries
WHEN NEW.xyz_sha256 IS NULL AND (NEW.xyz IS NULL OR NEW.xyz_hash IS NULL)
BEGIN SELECT RAISE(ABORT, 'Inline geometry requires XYZ and hash'); END

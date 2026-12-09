DROP INDEX geometries_identity_hash
-- statement
DROP TRIGGER geometries_identity_update
-- statement
ALTER TABLE geometries ADD COLUMN secondary_molecule_id INTEGER REFERENCES molecules(id)
-- statement
ALTER TABLE geometries ADD COLUMN fragment_boundary INTEGER CHECK(fragment_boundary > 0)
-- statement
ALTER TABLE geometries ADD COLUMN created_by TEXT NOT NULL DEFAULT 'manual'
-- statement
ALTER TABLE geometries ADD COLUMN program_version TEXT
-- statement
ALTER TABLE geometries ADD COLUMN secondary_parent_geometry_id TEXT REFERENCES geometries(id)
-- statement
ALTER TABLE geometries ADD COLUMN parameters_json TEXT CHECK(parameters_json IS NULL OR json_valid(parameters_json))
-- statement
CREATE INDEX geometries_secondary_molecule ON geometries(secondary_molecule_id)
-- statement
CREATE INDEX geometries_parent ON geometries(parent_geometry_id)
-- statement
CREATE INDEX geometries_secondary_parent ON geometries(secondary_parent_geometry_id)
-- statement
CREATE INDEX geometries_generation ON geometries(created_by,json_extract(parameters_json,'$.input_hash'))

-- statement
CREATE INDEX geometries_xyz_hash ON geometries(xyz_hash)

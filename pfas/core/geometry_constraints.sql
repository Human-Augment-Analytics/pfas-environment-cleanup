DROP TRIGGER geometries_inline_insert
-- statement
CREATE TRIGGER geometries_inline_insert BEFORE INSERT ON geometries
WHEN NEW.molecule_id IS NULL OR NEW.xyz IS NULL OR NEW.xyz_hash IS NULL OR length(NEW.xyz_hash) <> 64 OR trim(NEW.created_by)=''
BEGIN SELECT RAISE(ABORT, 'New geometry requires molecule identity, inline XYZ, hash and creator'); END
-- statement
CREATE TRIGGER geometries_immutable BEFORE UPDATE ON geometries
BEGIN SELECT RAISE(ABORT, 'Stored geometries are immutable'); END
-- statement
CREATE TRIGGER geometries_no_delete BEFORE DELETE ON geometries
BEGIN SELECT RAISE(ABORT, 'Stored geometries are immutable'); END
-- statement
CREATE TRIGGER geometries_complex_insert BEFORE INSERT ON geometries BEGIN
 SELECT CASE WHEN
 NEW.id=NEW.parent_geometry_id OR NEW.id=NEW.secondary_parent_geometry_id
 OR (NEW.fragment_boundary IS NOT NULL AND typeof(NEW.fragment_boundary)<>'integer')
 OR (NEW.secondary_molecule_id IS NULL) <> (NEW.fragment_boundary IS NULL)
 OR (NEW.fragment_boundary IS NOT NULL AND NEW.fragment_boundary >= CAST(substr(NEW.xyz,1,instr(NEW.xyz,char(10))-1) AS INTEGER))
 OR (NEW.secondary_parent_geometry_id IS NOT NULL AND NEW.parent_geometry_id IS NULL)
 THEN RAISE(ABORT, 'Invalid two-component geometry metadata') END;
END

-- statement
CREATE TRIGGER jobs_components_insert BEFORE INSERT ON jobs
WHEN NEW.input_geometry_id IS NOT NULL AND NEW.output_geometry_id IS NOT NULL BEGIN
 SELECT CASE WHEN
 (SELECT secondary_molecule_id FROM geometries WHERE id=NEW.input_geometry_id) IS NOT
 (SELECT secondary_molecule_id FROM geometries WHERE id=NEW.output_geometry_id)
 OR (SELECT fragment_boundary FROM geometries WHERE id=NEW.input_geometry_id) IS NOT
 (SELECT fragment_boundary FROM geometries WHERE id=NEW.output_geometry_id)
 THEN RAISE(ABORT, 'Job component identity mismatch') END;
END
-- statement
CREATE TRIGGER jobs_components_update BEFORE UPDATE ON jobs
WHEN NEW.input_geometry_id IS NOT NULL AND NEW.output_geometry_id IS NOT NULL BEGIN
 SELECT CASE WHEN
 (SELECT secondary_molecule_id FROM geometries WHERE id=NEW.input_geometry_id) IS NOT
 (SELECT secondary_molecule_id FROM geometries WHERE id=NEW.output_geometry_id)
 OR (SELECT fragment_boundary FROM geometries WHERE id=NEW.input_geometry_id) IS NOT
 (SELECT fragment_boundary FROM geometries WHERE id=NEW.output_geometry_id)
 THEN RAISE(ABORT, 'Job component identity mismatch') END;
END

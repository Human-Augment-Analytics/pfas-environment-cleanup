CREATE TABLE molecular_lineage (
    original_molecule_id INTEGER NOT NULL REFERENCES molecules(id),
    derived_molecule_id INTEGER NOT NULL REFERENCES molecules(id),
    target_ph REAL NOT NULL,
    method TEXT NOT NULL,
    method_version TEXT NOT NULL,
    changes_json TEXT NOT NULL CHECK(json_valid(changes_json)),
    created_at TEXT NOT NULL,
    PRIMARY KEY(original_molecule_id,derived_molecule_id,target_ph,method,method_version)
)

#!/usr/bin/env python3
"""
PySCF PFAS adsorption screening — v2.0.0

Updated version of the `pyscf_screening/pyscf_pfas_screening.py` script in
this repository. The calculation pipeline (RDKit 3D generation -> complex
assembly -> PySCF single-point SCFs -> E_ads) keeps the same structure; what
changed is how the two fragments are placed relative to each other, what gets
recorded, and what gets rejected.

CHANGES vs the original script
  1. build_complex: surface-to-surface placement. The original placed the
     PFAS probe at a fixed offset from the adsorbent's CENTROID, which puts
     the probe inside the molecular body for any adsorbent larger than ~7 A
     and yields sub-bond-length contacts. Now the PFAS bounding-box min-z
     sits at the adsorbent bounding-box max-z + gap (default 3.0 A), with
     lateral (x,y) centroid alignment. Placement (pure geometry) is split
     from the guarded MMFF/UFF pre-relax; the pre-relax is kept and wrapped
     in try/except, so its worst-case failure mode is "no pre-relax", never
     a crash.
  2. Gates that gate:
     - run_pyscf_scf returns (energy, converged); the PFAS reference leg
       must converge or the run aborts (prevents inconsistent reference
       energies across a table);
     - inter-fragment distance gate on the placed geometry (>= 2.5 A
       default) before any SCF is run;
     - completeness gate: e_complex must not sit above e_adsorbent + e_pfas
       by more than eps (default 0.05 Ha; atom-loss defects show up as
       hundreds of Ha);
     - failures are TYPED REJECTIONS appended to <output>_rejected.csv —
       never silent drops — and rejected rows never enter the results CSV.
  3. Schema/resume safeguards:
     - new columns: converged, min_fragment_distance_a, completeness_ok,
       n_atoms_adsorbent, n_atoms_pfas, n_atoms_complex;
      - resume support: an existing output CSV is detected, completed
        (adsorbent, PFAS) pairs are skipped before any geometry generation
        or SCF, and new rows are appended one molecule at a time;
      - resume refuses a results file without a 'converged' column so
        legacy rows cannot be silently carried forward.
"""

import argparse
import os
import sys
import time
import logging
from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem
import pyscf
from pyscf import gto, scf, dft, lib

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)

PFAS_DATABASE = {
    "TFA": {"smiles": "FC(F)(F)C(=O)O", "description": "Trifluoroacetic acid"},
    "PFOA": {
        "smiles": "FC(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(=O)O",
        "description": "Perfluorooctanoic acid",
    },
}

HARTREE_TO_KCAL = 627.509469
HARTREE_TO_KJ = 2625.499639

# v2 gate constants (all overridable from the CLI)
DEFAULT_GAP_A = (
    3.0  # surface-to-surface placement gap (v1's offset was centroid semantics)
)
MIN_FRAGMENT_DIST_A = 2.5  # placed-geometry sanity gate before any SCF
COMPLETENESS_EPS_HA = (
    0.05  # supermolecule may not sit above fragments by more than this
)


def generate_3d_mol(smiles: str, seed: int = 42) -> Chem.Mol:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Failed to parse SMILES string: {smiles}")

    mol = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = seed

    embed_status = AllChem.EmbedMolecule(mol, params)
    if embed_status != 0:
        embed_status = AllChem.EmbedMolecule(mol, useRandomCoords=True)
        if embed_status != 0:
            raise RuntimeError(f"Could not generate 3D embedding for SMILES: {smiles}")

    if AllChem.MMFFHasAllMoleculeParams(mol):
        AllChem.MMFFOptimizeMolecule(mol, maxIters=500)
    elif AllChem.UFFHasAllMoleculeParams(mol):
        AllChem.UFFOptimizeMolecule(mol, maxIters=500)

    return mol


def surface_to_surface_translation(
    coords_ads, coords_pfas, gap: float = DEFAULT_GAP_A
) -> np.ndarray:
    """Surface-to-surface placement: bounding boxes, not centroids.

    Returns the translation that puts the PFAS fragment's min-z at the
    adsorbent's max-z + gap, with lateral (x,y) centroids aligned. Pure
    function on (N,3) coordinate arrays — unit-testable without chemistry.
    """
    coords_ads = np.asarray(coords_ads, dtype=float)
    coords_pfas = np.asarray(coords_pfas, dtype=float)
    dz = coords_ads[:, 2].max() + float(gap) - coords_pfas[:, 2].min()
    dxy = coords_ads[:, :2].mean(axis=0) - coords_pfas[:, :2].mean(axis=0)
    return np.array([dxy[0], dxy[1], dz])


def _conformer_coords(mol: Chem.Mol) -> np.ndarray:
    conf = mol.GetConformer()
    return np.array([list(conf.GetAtomPosition(i)) for i in range(mol.GetNumAtoms())])


def place_complex(
    mol_adsorbent: Chem.Mol, mol_pfas: Chem.Mol, gap: float = DEFAULT_GAP_A
) -> tuple[Chem.Mol, int]:
    """Assemble the complex with surface-to-surface placement (NO force-field
    relax here — placement is pure geometry so the distance gate can act on
    exactly what we built). Returns (combo, n_adsorbent_atoms)."""
    n_ads = mol_adsorbent.GetNumAtoms()
    combo = Chem.CombineMols(mol_adsorbent, mol_pfas)

    coords_ads = _conformer_coords(mol_adsorbent)
    coords_pfas = _conformer_coords(mol_pfas)
    translation = surface_to_surface_translation(coords_ads, coords_pfas, gap)

    conf_ads = mol_adsorbent.GetConformer()
    conf_pfas = mol_pfas.GetConformer()

    combo_conf = Chem.Conformer(combo.GetNumAtoms())
    for i in range(n_ads):
        combo_conf.SetAtomPosition(i, conf_ads.GetAtomPosition(i))
    for j in range(mol_pfas.GetNumAtoms()):
        p_pos = np.array(list(conf_pfas.GetAtomPosition(j))) + translation
        combo_conf.SetAtomPosition(n_ads + j, p_pos)
    combo.RemoveAllConformers()
    combo.AddConformer(combo_conf)
    return combo, n_ads


def relax_complex_inplace(combo: Chem.Mol, max_iters: int = 500) -> bool:
    """Guarded MMFF/UFF pre-relax of the PLACED complex (kept from v1).

    In-process RDKit force field with parameter-coverage checks, guarded by
    try/except. Worst case: returns False, geometry stays
    at the placed (already sane) positions. Returns True if a FF was applied.
    """
    applied = False
    try:
        if AllChem.MMFFHasAllMoleculeParams(combo):
            ff = AllChem.MMFFGetMoleculeForceField(
                combo, AllChem.MMFFGetMoleculeProperties(combo)
            )
            ff.Initialize()
            ff.Minimize(max_iters)
            applied = True
        elif AllChem.UFFHasAllMoleculeParams(combo):
            ff = AllChem.UFFGetMoleculeForceField(combo)
            ff.Initialize()
            ff.Minimize(max_iters)
            applied = True
    except Exception as e:
        logging.warning(
            f"Complex force field relaxation skipped ({type(e).__name__}: {e})"
        )
    return applied


def build_complex(
    mol_adsorbent: Chem.Mol, mol_pfas: Chem.Mol, gap: float = DEFAULT_GAP_A
) -> Chem.Mol:
    """v1-compatible entry point: place (surface-to-surface) then guarded relax."""
    combo, _ = place_complex(mol_adsorbent, mol_pfas, gap=gap)
    relax_complex_inplace(combo)
    return combo


def min_interfragment_distance(mol_combo: Chem.Mol, n_ads: int) -> float:
    """Minimum cross-fragment atom-pair distance (A) of the current conformer."""
    pos = _conformer_coords(mol_combo)
    a, b = pos[:n_ads], pos[n_ads:]
    d = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=-1)
    return float(d.min())


def completeness_ok(
    e_complex: float, e_fragment_sum: float, eps: float = COMPLETENESS_EPS_HA
) -> bool:
    """Completeness check: the supermolecule contains every fragment atom, so its total
    energy may not sit more than eps ABOVE the isolated-fragment sum. Atom-loss
    defects (v1's 78% class) violate this by hundreds of Hartree."""
    return bool(e_complex < e_fragment_sum + eps)


def rdkit_to_pyscf_atoms(mol: Chem.Mol) -> list:
    conf = mol.GetConformer()
    pyscf_atoms = []
    for i, atom in enumerate(mol.GetAtoms()):
        symbol = atom.GetSymbol()
        pos = conf.GetAtomPosition(i)
        pyscf_atoms.append((symbol, (pos.x, pos.y, pos.z)))
    return pyscf_atoms


def get_formal_charge_and_spin(mol: Chem.Mol) -> tuple[int, int]:
    charge = Chem.GetFormalCharge(mol)
    total_electrons = sum(atom.GetAtomicNum() for atom in mol.GetAtoms()) - charge
    spin = total_electrons % 2
    return charge, spin


def run_pyscf_scf(
    mol_rdkit: Chem.Mol,
    basis: str = "3-21g",
    method: str = "dft",
    xc: str = "pbe",
    grid_level: int = 1,
    conv_thr: float = 1e-5,
    use_density_fitting: bool = True,
    nthreads: int = 4,
    verbose: int = 0,
) -> tuple[float, bool]:
    """v2: returns (energy, converged). The original logged non-convergence
    but let the row into the table anyway — that both poisoned the results
    and allowed the reference energy to drift across a run."""
    lib.num_threads(nthreads)

    pyscf_atoms = rdkit_to_pyscf_atoms(mol_rdkit)
    charge, spin = get_formal_charge_and_spin(mol_rdkit)
    pyscf_mol = gto.Mole()
    pyscf_mol.atom = pyscf_atoms
    pyscf_mol.basis = basis
    pyscf_mol.charge = charge
    pyscf_mol.spin = spin
    pyscf_mol.unit = "Angstrom"
    pyscf_mol.verbose = verbose
    pyscf_mol.build()

    if method.lower() == "hf":
        mf = scf.RHF(pyscf_mol) if spin == 0 else scf.UHF(pyscf_mol)
    elif method.lower() == "dft":
        mf = dft.RKS(pyscf_mol) if spin == 0 else dft.UKS(pyscf_mol)
        mf.xc = xc
        mf.grids.level = grid_level
    else:
        raise ValueError(f"Unsupported method: {method}")

    if use_density_fitting:
        mf = mf.density_fit()

    mf.conv_thr = conv_thr
    energy = mf.kernel()

    return float(energy), bool(mf.converged)


def _reject_path(output_csv: str) -> str:
    return str(Path(output_csv).with_suffix("")) + "_rejected.csv"


def _append_rejection(rej_path: str, entry: dict) -> None:
    """Typed rejection ledger — never a silent drop."""
    df = pd.DataFrame([entry])
    header = not os.path.exists(rej_path)
    df.to_csv(rej_path, mode="a", header=header, index=False)


def screen_adsorption(
    df_adsorbents: pd.DataFrame,
    smiles_col: str = "medoid_SMILES",
    id_col: str = "cluster",
    pfas_targets: list[str] = None,
    basis: str = "def2-svp",
    method: str = "dft",
    xc: str = "wb97x",
    nthreads: int = 4,
    output_csv: str = "pyscf_adsorption_results.csv",
    limit: int = None,
    gap: float = DEFAULT_GAP_A,
    min_dist: float = MIN_FRAGMENT_DIST_A,
    completeness_eps: float = COMPLETENESS_EPS_HA,
):
    if pfas_targets is None or "all" in pfas_targets:
        pfas_targets = list(PFAS_DATABASE.keys())

    # --- fail fast: resume guard BEFORE any compute (v2) -------------------------
    rej_path = _reject_path(output_csv)
    results = []
    if os.path.exists(output_csv):
        logging.info(f"Existing results file found at '{output_csv}'. Resuming...")
        existing_df = pd.read_csv(output_csv)
        if "converged" not in existing_df.columns:
            raise SystemExit(
                f"[FATAL] {output_csv} predates the v2 gates (no 'converged' "
                "column). Move it aside or choose a fresh --output: defective "
                "legacy rows must never be resumed into a v2 table."
            )
        processed_pairs = set(
            zip(existing_df[id_col].astype(str), existing_df["pfas_name"])
        )
    else:
        existing_df = None
        processed_pairs = set()

    # Pre-compute energies for requested PFAS targets — the reference leg must
    # be converged or the whole run aborts (prevents reference drift).
    pfas_mols = {}
    pfas_energies = {}
    logging.info("=== Pre-calculating PFAS energies ===")
    for pfas_key in pfas_targets:
        pfas_info = PFAS_DATABASE[pfas_key]
        logging.info(
            f"Generating 3D structure and running PySCF for PFAS: {pfas_key} ({pfas_info['description']})"
        )
        mol_pfas = generate_3d_mol(pfas_info["smiles"])
        e_pfas, conv = run_pyscf_scf(
            mol_pfas, basis=basis, method=method, xc=xc, nthreads=nthreads
        )
        if not conv:
            raise RuntimeError(
                f"PFAS reference SCF for {pfas_key} did not converge — aborting "
                "before any results are written (a non-reproducible reference "
                "poisons every E_ads built on it)."
            )
        pfas_mols[pfas_key] = mol_pfas
        pfas_energies[pfas_key] = e_pfas
        logging.info(f"PFAS [{pfas_key}] E = {e_pfas:.6f} Hartree (converged)")

    data_rows = df_adsorbents.to_dict("records")
    if limit is not None:
        data_rows = data_rows[:limit]

    logging.info(
        f"=== Beginning Adsorption Screening ({len(data_rows)} adsorbents x {len(pfas_targets)} PFAS) ==="
    )
    logging.info(
        f"=== v2 gates: gap={gap} A, min_frag_dist={min_dist} A, completeness_eps={completeness_eps} Ha ==="
    )

    for idx, row in enumerate(data_rows, 1):
        ads_id = str(row.get(id_col, f"index_{idx}"))
        smiles = row.get(smiles_col)

        if pd.isna(smiles) or not str(smiles).strip():
            logging.warning(f"Row {idx} (ID: {ads_id}): Empty SMILES string. Skipping.")
            _append_rejection(
                rej_path,
                {
                    id_col: ads_id,
                    "adsorbent_smiles": smiles,
                    "pfas_name": "N/A",
                    "reject_reason": "empty_smiles",
                },
            )
            continue

        logging.info(f"Processing Adsorbent [{idx}/{len(data_rows)}] ID: {ads_id}")

        # --- v2.1 resume fast-path: skip adsorbents whose PFAS pairs are all banked ---
        # (previously the duplicate check sat AFTER generate_3d_mol + a full adsorbent
        #  SCF, so every resume re-burned ~2 min/molecule on already-done rows)
        if pfas_targets and all((ads_id, k) in processed_pairs for k in pfas_targets):
            logging.info(f"Skipping completed adsorbent: {ads_id}")
            continue

        try:
            mol_ads = generate_3d_mol(smiles)
            e_ads, conv_ads = run_pyscf_scf(
                mol_ads, basis=basis, method=method, xc=xc, nthreads=nthreads
            )
        except Exception as err:
            logging.error(f"Failed PySCF calculation for Adsorbent ID {ads_id}: {err}")
            _append_rejection(
                rej_path,
                {
                    id_col: ads_id,
                    "adsorbent_smiles": smiles,
                    "pfas_name": "N/A",
                    "reject_reason": f"adsorbent_setup_failed:{type(err).__name__}",
                },
            )
            continue
        if not conv_ads:
            _append_rejection(
                rej_path,
                {
                    id_col: ads_id,
                    "adsorbent_smiles": smiles,
                    "pfas_name": "N/A",
                    "reject_reason": "adsorbent_scf_unconverged",
                },
            )
            continue

        for pfas_key in pfas_targets:
            if (ads_id, pfas_key) in processed_pairs:
                logging.info(
                    f"Skipping already calculated pair: ({ads_id}, {pfas_key})"
                )
                continue

            try:
                mol_pfas = pfas_mols[pfas_key]
                e_pfas = pfas_energies[pfas_key]

                # --- gate 1: placed geometry (no SCF burned on an overlap) ---
                complex_mol, n_ads_atoms = place_complex(mol_ads, mol_pfas, gap=gap)
                placed_dist = min_interfragment_distance(complex_mol, n_ads_atoms)
                if placed_dist < min_dist:
                    _append_rejection(
                        rej_path,
                        {
                            id_col: ads_id,
                            "adsorbent_smiles": smiles,
                            "pfas_name": pfas_key,
                            "reject_reason": "placed_geometry_overlap",
                            "min_fragment_distance_a": placed_dist,
                        },
                    )
                    continue

                # --- guarded pre-relax, then record the actual SCF geometry ---
                relax_complex_inplace(complex_mol)
                scf_dist = min_interfragment_distance(complex_mol, n_ads_atoms)

                # --- gate 2: SCF convergence ---
                e_complex, conv_c = run_pyscf_scf(
                    complex_mol, basis=basis, method=method, xc=xc, nthreads=nthreads
                )
                if not conv_c:
                    _append_rejection(
                        rej_path,
                        {
                            id_col: ads_id,
                            "adsorbent_smiles": smiles,
                            "pfas_name": pfas_key,
                            "reject_reason": "complex_scf_unconverged",
                            "min_fragment_distance_a": scf_dist,
                        },
                    )
                    continue

                # --- gate 3: completeness (atom-loss / nonsense detection) ---
                frag_sum = e_ads + e_pfas
                if not completeness_ok(e_complex, frag_sum, eps=completeness_eps):
                    _append_rejection(
                        rej_path,
                        {
                            id_col: ads_id,
                            "adsorbent_smiles": smiles,
                            "pfas_name": pfas_key,
                            "reject_reason": "completeness_violation",
                            "e_complex_hartree": e_complex,
                            "fragment_sum_hartree": frag_sum,
                        },
                    )
                    continue

                delta_e_hartree = e_complex - frag_sum
                delta_e_kcal = delta_e_hartree * HARTREE_TO_KCAL
                delta_e_kj = delta_e_hartree * HARTREE_TO_KJ

                res_entry = {
                    id_col: ads_id,
                    "adsorbent_smiles": smiles,
                    "pfas_name": pfas_key,
                    "e_adsorbent_hartree": e_ads,
                    "e_pfas_hartree": e_pfas,
                    "e_complex_hartree": e_complex,
                    "e_adsorption_hartree": delta_e_hartree,
                    "e_adsorption_kcal_mol": delta_e_kcal,
                    "e_adsorption_kj_mol": delta_e_kj,
                    "basis_set": basis,
                    "method": method,
                    "xc_functional": xc if method == "dft" else "N/A",
                    # --- v2 gate/provenance columns ---
                    "converged": True,
                    "min_fragment_distance_a": scf_dist,
                    "completeness_ok": True,
                    "n_atoms_adsorbent": mol_ads.GetNumAtoms(),
                    "n_atoms_pfas": mol_pfas.GetNumAtoms(),
                    "n_atoms_complex": complex_mol.GetNumAtoms(),
                }

                results.append(res_entry)
                logging.info(
                    f" -> Adsorbent {ads_id} + {pfas_key}: E_ads = {delta_e_kcal:.2f} kcal/mol ({delta_e_kj:.2f} kJ/mol)"
                )

                res_df = pd.DataFrame(results)
                if existing_df is not None:
                    res_df = pd.concat(
                        [existing_df, res_df], ignore_index=True
                    ).drop_duplicates(subset=[id_col, "pfas_name"])
                res_df.to_csv(output_csv, index=False)

            except Exception as err:
                logging.error(
                    f"Failed calculation for complex ({ads_id} + {pfas_key}): {err}"
                )
                _append_rejection(
                    rej_path,
                    {
                        id_col: ads_id,
                        "adsorbent_smiles": smiles,
                        "pfas_name": pfas_key,
                        "reject_reason": f"complex_failed:{type(err).__name__}",
                    },
                )
                continue

    logging.info(
        f"=== Screening Complete. Results saved to '{output_csv}' (rejections: '{rej_path}') ==="
    )


def main():
    parser = argparse.ArgumentParser(
        description="PySCF PFAS Adsorption Energy Screening (v2 — gated)"
    )
    parser.add_argument(
        "--csv", type=str, default="cluster_centers(1).csv", help="Input CSV file path"
    )
    parser.add_argument(
        "--smiles-col",
        type=str,
        default="medoid_SMILES",
        help="SMILES column name in CSV",
    )
    parser.add_argument(
        "--id-col", type=str, default="cluster", help="ID/Cluster column name in CSV"
    )
    parser.add_argument(
        "--pfas",
        type=str,
        nargs="+",
        default=["TFA", "PFOA"],
        choices=["TFA", "PFOA", "all"],
        help="PFAS target(s)",
    )
    parser.add_argument(
        "--basis",
        type=str,
        default="def2-svp",
        help="PySCF GTO basis set (e.g. def2-svp, 6-31g*, def2-tzvp)",
    )
    parser.add_argument(
        "--method",
        type=str,
        default="dft",
        choices=["dft", "hf"],
        help="Quantum chemistry method",
    )
    parser.add_argument(
        "--xc",
        type=str,
        default="wb97x",
        help="DFT exchange-correlation functional (e.g. wb97x, b3lyp, pbe)",
    )
    parser.add_argument(
        "--nthreads", type=int, default=4, help="Number of CPU threads for PySCF"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="pyscf_adsorption_results.csv",
        help="Output CSV results file",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit number of adsorbents to process (for testing)",
    )
    parser.add_argument(
        "--gap",
        type=float,
        default=DEFAULT_GAP_A,
        help="Surface-to-surface placement gap in Angstrom (v2)",
    )
    parser.add_argument(
        "--min-dist",
        type=float,
        default=MIN_FRAGMENT_DIST_A,
        help="Min inter-fragment distance gate in Angstrom (v2)",
    )
    parser.add_argument(
        "--completeness-eps",
        type=float,
        default=COMPLETENESS_EPS_HA,
        help="Completeness gate epsilon in Hartree (v2)",
    )

    args = parser.parse_args()

    if not os.path.exists(args.csv):
        print(f"Error: Input CSV file '{args.csv}' not found.", file=sys.stderr)
        sys.exit(1)

    df = pd.read_csv(args.csv)
    screen_adsorption(
        df_adsorbents=df,
        smiles_col=args.smiles_col,
        id_col=args.id_col,
        pfas_targets=args.pfas,
        basis=args.basis,
        method=args.method,
        xc=args.xc,
        nthreads=args.nthreads,
        output_csv=args.output,
        limit=args.limit,
        gap=args.gap,
        min_dist=args.min_dist,
        completeness_eps=args.completeness_eps,
    )


if __name__ == "__main__":
    main()

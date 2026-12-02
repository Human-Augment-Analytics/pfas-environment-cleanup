# Wacławek benchmark and molecular engine pilot

## Five-guest literature benchmark

The [reference CSV](../../data/benchmarks/waclawek.csv) transcribes Figure 2 calculated totals and Table 1 ITC values and 95% confidence interval half-widths. The [benchmark figure](../../data/benchmarks/waclawek-binding.png) shows calculated versus experimental binding free energy and the carbon chain-length trend. [Wacławek et al., Figures 2 and 4 and Table 1](https://doi.org/10.1002/cplu.70228)

| Guest | Calculated ΔG (kcal/mol) | Experimental ΔG (kcal/mol) | Experimental source |
| --- | ---: | ---: | --- |
| PF4 | −4.84 | −3.359 | NMR |
| PF5 | −5.76 | −4.71 ± 0.06 | ITC |
| PF6 | −6.50 | −5.94 ± 0.06 | ITC |
| PF7 | −6.39 | −6.72 ± 0.06 | ITC |
| PF8 | −6.44 | −7.35 ± 0.06 | ITC |

For PF4, Table 1 gives an ITC upper bound of 1,000 M⁻¹ and leaves the fitted values unavailable. The CLI derives the reference at 298.15 K as `−RT ln(Ka × 1 M)` using `Ka = 290 ± 24 M⁻¹` from earlier NMR work. It transforms the reported endpoints for the PF4 error bars. [Weiss-Errico and O’Shea](https://pubmed.ncbi.nlm.nih.gov/28122278/)

| Metric | Recomputed from rounded inputs | Published |
| --- | ---: | ---: |
| MAE (kcal/mol) | 0.866 | 0.86 |
| RMSE (kcal/mol) | 0.953 | 0.95 |
| Pearson r | 0.926 | 0.927 |

Run the report from the repository root with Python 3.12 and Matplotlib, available in the repository preparation environment.

```sh
MPLBACKEND=Agg .venv/bin/python -m dashboard.app.benchmark --output data/benchmarks
```

### Replay status

The user supplied `../literature/waclawek_data.zip`. It passes its archive integrity check and contains five XLS files, PF4 through PF8. All five contain time and corrected heat-rate labels. The ZIP has SHA-256 `cf3d7e8ac2f43c462ab762109b40df96b9613f7f1222c26a6e9f9a1f9758ba61`. The separate publisher supporting PDF, `cplu70228-sup-0001-SuppData-S1.pdf`, is still outstanding. It is needed to verify Table S1 and the coordinate blocks before computational replay. [Publisher article](https://onlinelibrary.wiley.com/doi/10.1002/cplu.70228) · [ITC dataset](https://doi.org/10.48700/datst.a20md-19613) · [Implementation overview and LLM handoff](20261201_molecular_handoff.md)

The article describes bare perfluorocarboxylate anions, r²SCAN-3c, SMD, and mRRHO corrections. Jameel and Stein give context for the multilevel strategy. PFAS stage selection, ensemble settings, standard-state corrections, and monomer coordinate provenance remain open. [Wacławek et al.](https://doi.org/10.1002/cplu.70228) · [Jameel and Stein](https://pubs.rsc.org/en/content/articlehtml/2024/cp/d4cp01529k)

PF4 replay requires the source geometries and a completed ORCA smoke. Check the β-cyclodextrin complex, host, and bare PF4 carboxylate for composition, fragment contacts and singlet electron counts at charges −1, 0, and −1. Matched r²SCAN-3c single points on complex-extracted fragments give a frozen-geometry interaction energy. The full binding free energy additionally requires the solvation and thermostatistical terms under the paper’s convention. Keep subsequent xTB, PySCF, and CP2K energies under their own protocols.

## Dashboard engine inventory

| Engine | Pilot operation | Local verification | PACE ICE |
| --- | --- | --- | --- |
| PySCF 2.15.1 | Fixed-geometry PBE/3-21G single point | Dashboard queue and converged water result | Pending |
| xTB 6.7.1 | GFN2-xTB single point and optimization | Both operations completed in the dashboard | Pending |
| CREST 3.0.2 | GFN2-xTB conformer search | Water completed normally with one conformer | Pending |
| CP2K 2024.1 | Nonperiodic Quickstep PBE GPW energy and optimization | Serial `cp2k.ssmp` water ENERGY accepted in the dashboard. GEO_OPT reached its 95-second pilot timeout | Pending module and batch verification |
| ORCA 6.0.1 | r²SCAN-3c single point and optimization | Pending licensed runtime | Pending module and batch verification |
| CENSO 3.0.8 | Bounded refinement of a supplied ensemble | CLI version verified. Refinement requires ORCA and a validated ensemble | Pending |

Use the dashboard **Molecular calculation** panel to attach an explicit XYZ geometry to a candidate. It uses the same preview and task endpoints as QE. The user supplies charge, multiplicity and manual resources. The pilot uses one CPU for ORCA and CP2K. CENSO accepts 2–20 conformers with the same ordered atoms and runs with an explicit per-attempt INI and core limit.

Runtime availability is per target. Point `PFAS_ENGINE_RUNTIMES` at a trusted TOML file and add an entry after that runtime completes its smoke. The entry records the absolute executable, version and evidence. Set `operations` to a list such as `["single_point"]` to enable only verified operations in a partially tested runtime. An example using the local smoke installations follows.

```toml
[local.pyscf]
executable = "/tmp/pfas-pyscf-pilot/bin/python"
version = "2.15.1"
smoke_evidence = "c3648fc9ceaf42ac8c9fd3aa6314cdab"
```

On the pilot workstation, `/tmp/pfas-engines.toml` enables the completed local operations while those temporary environments exist.

For CP2K, set `basis` and `potential` to the absolute paths of matching `BASIS_MOLOPT` and `GTH_POTENTIALS`. For CENSO, set `config` to a per-run INI with absolute `orca` and `xtb` entries in `[paths]`. The queue captures copies of these input files. For a verified `[slurm.<engine>]` runtime, `module_init` and `modules` can initialize and load the exact compute-node module stack. ORCA’s executable should be the absolute driver path. [ORCA launch guidance](https://www.faccts.de/docs/orca/6.0/tutorials/first_steps/trouble_install.html) · [CP2K water example](https://manual.cp2k.org/trunk/getting-started/first-calculation.html) · [CENSO CLI](https://github.com/grimme-lab/CENSO)

Scientific acceptance, SCF convergence and energy are recorded alongside the task and Slurm states. A successful subprocess exit can still have rejected scientific evidence. Local memory usage is sampled process-tree RSS. A molecular Slurm attempt can report GNU time launcher maximum RSS when installed on the compute node. The usage field records the measurement scope.

### Local smoke evidence

All dashboard water attempts used neutral singlet water, one CPU and a manual 4 GiB request. The files include task IDs, logs and usage. [Water geometry](molecular-evidence/water.xyz)

| Attempt | Energy (Hartree) | Evidence |
| --- | ---: | --- |
| PySCF fixed point | −75.870108595399 | [Dashboard log](molecular-evidence/pyscf-single_point.txt) |
| xTB fixed point | −5.065772968305 | [Dashboard log](molecular-evidence/xtb-single_point.txt) |
| xTB optimization | −5.070544409100 | [Dashboard log](molecular-evidence/xtb-optimization.txt) |
| CREST search | −5.07054445 | [Dashboard log](molecular-evidence/crest-ensemble_search.txt) |
| CP2K ENERGY | −17.211878588733 | [Dashboard log](molecular-evidence/cp2k-single_point.txt) |

The local CP2K build uses OpenMP with no MPI launcher. Its water input used PBE, DZVP-MOLOPT-SR-GTH and GTH-PBE in a centered nonperiodic Quickstep cell. CP2K GEO_OPT produced finite SCF energies and a trajectory before timing out. The pilot runtime exposes only ENERGY. [Bounded CP2K optimization log](molecular-evidence/cp2k-optimization.txt)

PySCF used a CPython 3.12.3 isolated environment with the binary wheel and NumPy 2.5.5, SciPy 1.18.1, h5py 3.16.0 and setuptools 84.2.1. A zero-cycle calculation emitted an unconverged raw energy, which the parser keeps as diagnostic evidence. xTB, CREST and CENSO were installed together in a separate CPython 3.12.16 environment. CENSO resolution included Dask and distributed 2026.11.0. [Forced PySCF nonconvergence](molecular-evidence/pyscf-forced-nonconvergence.txt) · [Resolved package inventories](molecular-evidence/resolved-environments.txt)

## QE baseline

Compared separate archives of `21d28a3` and `a5317e0` with the same Python 3.12.3 repository environment and installed frontend lock. The revisions share the same Python and frontend lockfiles. Both versions built the frontend and passed its two tests on local Node 18.19.1.

| Check | First parent `21d28a3` | Merge `a5317e0` |
| --- | --- | --- |
| Fast dashboard tests, host | 258 passed | 258 passed |
| Isolated Slurm API test, host | Passed | Passed |
| Isolated Slurm API test, restricted sandbox | Timed out | Timed out |
| Wider dashboard suite, restricted sandbox | Stalled in TestClient POST | Stalled in TestClient POST |
| Native QE smoke, host | Timed out at 1 and 2 ranks | Timed out at 1 and 2 ranks |
| Apptainer QE smoke, host | Memory-isolation preflight failed | Memory-isolation preflight failed |

The isolated API checks used a 25-second outer bound and stack dumps after 10 seconds. The wider sandbox runs stalled during `test_api_cancel_running_batch` even with the isolated test deselected. Host results show the harness can complete on both revisions. The 38 DFT tests and syntax checks for the three changed shell scripts also passed on the merge descendant.

The local runtime was QE 7.6 with Open MPI 4.1.6 and Apptainer 1.5.4. The same explicit QE 7.6 SIF was used on both revisions. The final host comparison used an OpenMP and BLAS thread each, separate artifact directories, and an outer timeout. Native attempts exceeded their 45-second limits before a QE result. Apptainer reported missing `cpuset.cpus` while applying the workstation memory isolation. [Local QE smoke evidence](molecular-evidence/qe-baseline.txt)

### PACE acceptance

The SSH endpoint rejected the available noninteractive credentials. The existing `176b87b` checkout was never accessed. The separate PACE checkout, shared QE SIF verification, live frontend on Python 3.12.12 and Node 24.22.1, one candidate preparation, QE submission and result recovery after restart, grouped RAM and cancellation, and all live engine smoke jobs remain pending. There are no PACE job IDs for this iteration. [PACE acceptance runbook](../pace-dashboard.md)

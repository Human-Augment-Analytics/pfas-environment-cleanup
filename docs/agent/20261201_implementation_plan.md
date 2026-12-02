# PFAS simulation platform — implementation brief for local coding agent

**Date:** 2026-12-01 | **Demo:** 2026-12-02 morning

## Mission and scope
Extend the existing PFAS orchestration dashboard without breaking its QE functionality. Deliver a reproducible literature benchmark and an engine-independent execution foundation. Implement working minimal adapters for xTB/CREST, ORCA, CENSO and CP2K in this iteration; keep PySCF as the next adapter. Do not attempt a full-scale seed campaign, production MD, or a major rewrite tonight. A runnable, evidenced pilot is preferable to broad incomplete functionality.

## 0. Inspect before changing anything
- Inspect repository, existing eight-ish job types, execution environments, job models, scheduler, dashboard visualizations, resource estimator, tests and current git status. Preserve uncommitted work; use a new branch if safe. Map old job types to engine + operation + workflow preset before consolidating; retain backward-compatible aliases and existing run records.
- Inspect the supplied `codex-fall-2026-status-and-reproduction.md` and the Wacławek paper. Locate Noah's existing CREST/ORCA scripts and Mohammad's geometry/charge validators in the repository or authorized shared storage, if available. Reuse them rather than inventing parallel implementations. Do not modify teammates' artifacts.
- Inspect actual local/WSL and PACE ICE environments, using the existing authenticated connection if available. Record capabilities, versions, executable paths, module names, MPI compatibility, basis/potential data paths, and container availability. Use `module spider <package>` (also try case variations), `module avail`, `command -v`, package-specific version probes, `sinfo`, and read-only `sacct` where available. Check xTB, CREST, CENSO, ORCA, CP2K, QE, Python, MPI and Apptainer. Do not assume any installed version or partition limit. Avoid expensive work on login nodes. Respect site policies, quotas and the user's allocation. Do not expose credentials or copy proprietary binaries into the repository.
- Produce a machine-readable capability inventory plus a short human-readable status report. If software is missing, provide a pinned environment recipe and an explicit unavailable state. ORCA is free for qualifying academic users but requires an authorized installation and compatible MPI; do not automate license acceptance, obtain credentials or redistribute ORCA. Prefer existing installations; use a separate user environment for open-source dependencies rather than changing the existing QE environment.

## 1. Architecture
Keep scientific experiments as versioned CLI workflows within the current repo (e.g., `experiments/waclawek_2026/` and `experiments/cp2k_pilot/`), not embedded in the web UI. Reuse the dashboard's execution service. Adapt names to the actual repository rather than force this layout.

- Job spec: `engine`, `operation`, `environment`, `structure_ref`, `charge`, `multiplicity`, `method`, `basis`, `dispersion`, `solvent`, `boundary_conditions`, `resources`, `dependencies`, `protocol_id`, `input_hash`, and engine-specific options. Support a native-input mode for advanced jobs, with preview and explicit submission.
- Engine registry: capabilities, configuration schema, preflight, input rendering, launch plan, output parsing, convergence validation, and artifact collection. Do not force all engines to share a single launch command or restart semantics. Reuse existing QE adapter and estimator.
- Executors: local and existing Slurm executor, with isolated working directories, stable job IDs, stdout/stderr, cancellation and existing dashboard polling. Workflows are DAGs of jobs, not nested submissions from compute nodes. CENSO can be a single allocation with internal concurrency initially; respect total CPU/memory and avoid oversubscription. No universal automatic restart.
- Unified result manifest: structure hash/identity, engine/version, raw and normalized energies with explicit units, reference state, pose, convergence (SCF and geometry separately), final coordinates, exit status, failure reason, resource request/usage, timings and raw logs. Preserve engine-specific quantities (do not conflate electronic energy, solution energy and free energy). Use existing schema and LEG/CASE JSONL if compatible; export benchmark data separately rather than insert unvalidated rows into production ML database.
- Validate atom inventory, connectivity where applicable, stereochemistry, charge conservation, electron-count/multiplicity consistency, interfragment contacts and convergence. Compare only compatible protocols/references. Keep rejected/unconverged attempts visible but exclude them from accepted labels. Never treat exit code 0 alone as convergence.

### Job types / presets
| Engine | Operations for this iteration | Later |
|---|---|---|
| QE | Preserve current SCF, relax, continuation and campaign jobs | Surface/solvent protocols |
| xTB | Energy, geometry optimization | Hessian/advanced solvation as separate presets |
| CREST | Conformer/noncovalent pose search, ensemble output | Larger campaigns, constraints UI |
| ORCA | Single point, optimization; CENSO backend configuration; raw input | General frequency, high-level benchmarks, additional properties |
| CENSO | Ensemble refinement workflow, staged output, mRRHO if enabled by chosen protocol | More advanced workflow choices |
| CP2K | ENERGY, GEO_OPT configuration; execute ENERGY smoke test first | Periodic slab, explicit water, MD, QM/MM |
| PySCF | Registry design/documented future adapter, no new implementation tonight | Validated screening, placement fix integration |

Prefer a single engine selector and operation selector with engine-dependent fields and named presets over one separate bespoke UI page per combination. Do not delete existing job types until compatibility tests pass.

## 2. Scientific benchmark A — Wacławek et al. (2026)
Paper: https://doi.org/10.1002/cplu.70228
Open article: https://pmc.ncbi.nlm.nih.gov/articles/PMC13569949/
Supporting information is linked on the article page (`CPLU-91-e70228-s001.pdf` / `cplu70228-sup-0001-SuppData-S1.pdf`). Research data: https://doi.org/10.48700/datst.a20md-19613 (paper identifies ITC data here). Methodological predecessor: Jameel & Stein, PCCP 26 (2024), 21197–21203. Read the supplement and original protocol before committing numerical settings. Record source URL, checksum, license, exact coordinates, settings, versions and any missing information. Do not assume the repository contains raw quantum chemistry jobs; do not fabricate missing inputs.

Scientific target: neutral native beta-cyclodextrin host + PF4–PF8 carboxylate guests (bare anions, no explicit counterion), 1:1 complexes. Host charge 0, guest and complex charge -1; verify closed-shell singlet and atom counts. 298.15 K; confirm standard-state convention from source. The paper reports r2SCAN-3c, SMD solvation and mRRHO corrections; exact stage choices, xTB variant, thresholds, ensemble aggregation and standard-state handling must come from supplement/protocol or be explicitly recorded as assumptions. Do not call an assumed protocol exact reproduction.

### A0 — reference benchmark (mandatory, fast, no QM needed)
Transcribe Figure 2 and Table 1 / Figure 4 into reference CSV. Use Table S1 for exact components when available. Preserve PF4 provenance: the paper used earlier NMR literature Ka=(290 ±24) M^-1, not a successful ITC fit. At 298.15 K, ΔG° = -RT ln(Ka × 1 M), about -3.36 kcal/mol. Other references are the paper's own ITC data. Published values:

| guest | calculated ΔG (kcal/mol) | experimental ΔG (kcal/mol) |
|---|---:|---:|
| PF4 | -4.84 | approximately -3.36 |
| PF5 | -5.76 | -4.71 |
| PF6 | -6.50 | -5.94 |
| PF7 | -6.39 | -6.72 |
| PF8 | -6.44 | -7.35 |

Published MAE 0.86 kcal/mol, RMSE 0.95, Pearson r=0.927; electronic energy vs experimental free energy r=0.999 (five related guests, not proof of generalization). Recompute metrics using published values; preserve rounding differences. Plot published predicted vs measured (identity line) and chain-length trend. Label these as literature data, never as generated results.

### A1 — fixed-geometry replay (priority for tonight)
1. Obtain authors' PF4 and PF8 complex coordinates (choose PF4 first if time constrained) and independent monomer structures if available. Verify composition, stereochemistry, orientation and charges. If monomers are extracted from the complex instead of optimized independently, label resulting quantity frozen-geometry interaction energy, not relaxed binding energy. Record coordinate provenance. If supplement access fails, smoke-test with a small verified system and mark publication replay blocked.
2. Run ORCA smoke test on water or TFA using documented settings, first serial then small parallel allocation if available. Use actual ORCA executable path and the matching MPI; the ORCA driver handles its own MPI launch. Do not wrap driver in generic mpirun. Map `%pal nprocs` and `%maxcore` to allocation; maxcore is per process, not job total or hard peak limit. Keep safety headroom.
3. Run three compatible xTB single points for complex/host/guest (optionally in gas and ALPB water as distinct protocols). Compute difference in Hartree and kcal/mol. Run corresponding ORCA r2SCAN-3c single points on fixed geometries, using source-consistent gas and/or solvent settings as separately named calculations. Check basis/dispersion defined by composite method; do not add duplicate dispersion or arbitrary basis substitutions. Do not compare electronic-only or xTB solution-energy differences as if they were experimental ΔG.
4. If actual source component energies/settings are available, compare like-for-like. Store computed and literature values side by side. Keep a residual plot or table. A successful fixed-geometry replay is partial reproduction, not recovery of the paper's full ensemble free energy.

### A2 — conformer ensemble workflow (implement wiring tonight, launch only bounded pilot)
- Generate/check CREST inputs for host, guest and complex; use appropriate noncovalent complex search with charge, solvent, constraints and wall-time from documented version and source. Preserve independent host and guest ensemble references and sample both primary/secondary rim orientations when supported. No arbitrary centroid insertion; check initial contacts. First smoke-test on a small molecule or pair; beta-CD is much larger than the team's prior TFA candidates.
- Connect `crest_conformers.xyz` (or actual version-specific output) to CENSO configured with ORCA backend. Pin compatible versions, use per-run config, store input ensembles and stage filters, avoid relying on mutable home-directory config. Validate stage completion and selected conformers. Capture gas-phase, solvation and mRRHO terms with explicit convention. Confirm CENSO aggregation and degeneracy treatment; use ensemble free energies, not the average of conformer energies or just the minimum unless the source does so. Use consistent standard states for all three legs and do not double count solvation or thermal corrections.
- Compute ΔG_bind = G_complex - G_host - G_guest using source convention. Also report ΔE, ΔG_solv, ΔG_mRRHO, any standard-state term and their sum. Source Figure 2 reports large favorable electronic energies opposed by large positive solvation and thermostatistical contributions. Reproduce the full PF4–PF8 panel later; no guarantee all converge overnight.
- Save outputs, manifests, ranked conformer XYZ files, per-stage timings, plots and reproducible commands. The full paper reports MAE ~0.86; treat this as a reproduction target, not a pass/fail for an incomplete or different protocol.

### A3 — project-specific extension (next iteration)
Extend to trifluoroacetate (TFA, PF2), not covered by this paper; compare host series or team candidates 329 and 313, then a diverse small sample. Validate across-candidate xTB vs ORCA ranks and top-k recall, separately from within-candidate pose ranking. Include random/chemically diverse candidates to avoid only sampling strong xTB predictions. Later add PySCF after fixing overlap placement and rejection of nonconverged SCF, and compare controlled matching geometries/charge/solvent/protocol. Do not train on the existing 1,000-row CSV without validation.

## 3. Scientific benchmark B — CP2K (independent experiment)
CP2K Quickstep GPW is useful as a bridge to extended material-water interfaces, not a requirement of Wacławek reproduction. Do not substitute CP2K for CENSO's ORCA backend. Official starting point: https://manual.cp2k.org/trunk/getting-started/first-calculation.html ; https://manual.cp2k.org/trunk/methods/dft/electrostatics/index.html

- B0: run official isolated-water ENERGY example (GPW, GTH pseudopotentials and matching basis). Record code version, basis/potential paths, cutoff, relative cutoff, cell, XC, SCF convergence and final Hartree energy. Then test small TFA anion with nonperiodic cell and compatible nonperiodic Poisson solver (e.g. MT where appropriate, adequate padding; validate convergence with cell size). No implicit claim of aqueous environment in a vacuum run. Verify charge and spin. Add GEO_OPT input generation and parser, run a tiny optimization if resources allow.
- B1: if time permits, run a fixed-geometry three-leg binding calculation on the same small pair as ORCA using matched XC/dispersion, appropriate basis and pseudopotentials, boundary conditions and reference definitions. Compare energy differences, not absolute total energies across all-electron and pseudopotential methods. Report basis/grid/cell convergence still needed. Do not claim equivalence to r2SCAN-3c unless all composite corrections implemented and verified.
- B2 (later): neutral periodic material example, then functionalized magnetite/CTAB surface with collaborators' structural and magnetic-state guidance. Explicit aqueous interface, counterions, protonation, surface termination, charge compensation, spin/DFT+U, lateral size, surface coverage and water equilibration all require a protocol. Charged periodic slabs require careful electrostatics, not just a net charge in a periodic vacuum. Classical MD/free-energy sampling and QM/MM are separate future studies. No production MD or unvalidated force field tonight.

## 4. Resource estimates and telemetry
- Keep existing QE estimates. Add a resource profile record keyed by engine/version, operation, method, basis, number of atoms/electrons/basis functions when known, charge, ensemble size, grid/cell/cutoff for CP2K, ranks/threads, node type, solvent and steps. Use empirical measurements, not a fabricated universal scaling law.
- Start with conservative user-configurable pilot requests, not promised estimates. For ORCA total memory budget must include per-process maxcore and overhead; for CP2K distinguish MPI tasks and OMP threads; for CREST/CENSO account for internal workers and concurrent child processes. Measure peak memory for entire job/process tree where possible (Slurm MaxRSS may be per task); label uncertainty. Use explicit scratch/disk bounds. Collect actual walltime, queue wait, allocated CPU-hours, optional CPU efficiency, MaxRSS, number of SCF/ionic steps, conformers retained. Store `sacct` raw fields (ElapsedRaw, AllocCPUS, State, ExitCode, MaxRSS, ReqMem, TotalCPU, etc. where supported) and per-stage timings. Local Linux use process-tree/cgroup measurements where practical; `/usr/bin/time -v` alone may not capture aggregate concurrent peak memory.
- Use Noah's 3–27 min CREST and 0.5–3.5 h ORCA per candidate only as historical context; not beta-CD forecasts. CENSO stage cost depends on survivors and concurrent jobs. Show estimate source (measured / historical / heuristic / unknown), sample count, range and hardware. Unknown is acceptable. Fit simple empirical estimates after enough observations; include timeout and OOM results as censored/failed data, not successful durations.
- Display requested vs actual memory/time and CPU-hours per accepted label. Forecast campaign makespan based on actual concurrency, dependencies and queue assumptions; separate queue delay. Never launch an unbounded campaign; require preview, user approval for larger workloads, max parallel jobs and resource caps. Start with one or two small jobs and verify allocation before scaling.

## 5. Dashboard demo features (prioritized)
1. Environment/capability panel: local vs PACE with available/unavailable engines, executable/version, readiness, license or module blocker. Dry-run commands and generated input preview.
2. Unified job configuration: engine, operation, structure upload/ref, method, charge/spin, solvent, resources; conditional fields and presets. Retain existing QE job workflow and history.
3. Run details: stages, status, log tail, convergence, resources, artifact download, geometry viewer if existing (reuse viewer; otherwise downloadable XYZ and a simple coordinate view). Distinguish job success from accepted chemistry.
4. Experiment page or lightweight report: measured vs literature values, predicted-vs-measured scatter with identity line, chain-length plot, decomposed free energies if exact data available, pose energies/selected conformers, engine comparison and resource usage. Clearly mark published, computed, mocked, pending and failed separately. No simulated result masquerading as real. Reuse current plotting stack; skip elaborate new 3D UI if not needed.

## 6. Order of implementation and stop conditions
P0: inspect repo + environment + supplement; build reference CSV/plots and CLI benchmark; preserve tests. P1: adapter interface and actual local/Slurm ORCA, xTB/CREST, CENSO and CP2K launch/parse paths; validate with small smoke jobs and fixtures, beginning with ORCA and CP2K. P2: wire UI and telemetry, submit bounded PF4 fixed-geometry pilot if eligible; optionally start PF8 or full ensemble pilot only if resources allow. P3: demo report and documentation. If a dependency or license blocks a run, implement/test input rendering and parsing with explicitly labeled fixtures and surface blocker. Do not substitute a mock for real evidence. Stop optional work rather than destabilize the existing dashboard.

Tests: regression for QE; schemas, charge/spin checks, units, three-leg arithmetic, missing/failed/nonconverged legs; parser fixtures for each engine (including nonzero exit and unconverged SCF); job command generation, path quoting, isolated output, Slurm resource mapping, cancellation, and no oversubscription. Test UI selectors and status display with existing framework. Report tests actually run and outcomes. Avoid broad refactors and irreversible migrations.

## 7. Deliverables for tomorrow
- A small reviewed diff with backward-compatible dashboard, capability inventory and minimal engine adapters, preferably runnable on both environments where installed.
- A reproducible experiment CLI, literature reference dataset and report with Figure 2/4-style views; actual inputs/logs and completed or submitted pilot jobs with IDs where available.
- One ORCA and one CP2K real smoke result if software and resources permit; one xTB/CREST/CENSO smoke or explicitly documented blocker; partial PF4 replay if feasible. A job submitted is not a job completed. No requirement to finish the entire paper tonight.
- `STATUS.md` with what changed, exact commands, tests and evidence, measured runtime and memory, missing dependencies, assumptions, unfinished tasks, and next steps. Include a short demo script: choose environment, select engine/preset, preview job, show completed smoke logs/telemetry, show literature benchmark and clearly separated computed results. Explain how the new workflow complements team work and does not replace it without validation.

## References and caveats
- Wacławek et al. 2026, DOI 10.1002/cplu.70228, Figs 1–5, Table 1, SI (Table S1, structures, protocol if supplied). The paper's five homologous PFAS do not establish transferability to arbitrary adsorbents or macroscopic adsorption capacity.
- CENSO: https://github.com/grimme-lab/censo ; example config https://github.com/grimme-lab/CENSO/blob/main/example.censo2rc ; pin docs to installed version.
- CREST: https://github.com/crest-lab/crest ; xTB: https://github.com/xtb-org/xtb
- ORCA installation/parallel docs: https://www.faccts.de/docs/orca/6.1/tutorials/first_steps/install.html ; https://www.faccts.de/docs/orca/6.1/tutorials/first_steps/parallel.html . OPI optional only with compatible ORCA; not required for MVP.
- CP2K: https://www.cp2k.org/ ; https://github.com/cp2k/cp2k ; manual links in benchmark B.
- Team sources: Noah Weeks 11–13, Mohammad Nov 13/21, Ryan Nov 13, Shivani Nov 20, Asif Week 13, and supplied Dec 1 repository audit. Existing dashboard/cluster capabilities must be verified locally, not inferred from this brief.

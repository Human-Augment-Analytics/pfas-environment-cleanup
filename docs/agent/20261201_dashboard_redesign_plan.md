# PFAS dashboard redesign and performance overhaul

## 1. Handoff and current-state audit

Use this plan as the standalone handoff for the implementation agent. Save it as `docs/agent/20261201_dashboard_redesign_plan.md` when implementation begins. Plan Mode permits inspection and measurements and prevents writing the requested handoff file. No tracked files were changed. `web/snapshot/data.json` already had local changes at the start of the audit. The baseline revision was `fe59767`.

I inspected the production frontend served by the live FastAPI application in Chromium, using the actual 1,000-candidate library and a temporary copy of the local database with 5,657 historical tasks. I opened the tile and row views, selected a candidate, inspected its structure and simulation controls, and opened the queue and PF4 benchmark. This session used Local mode with worker startup disabled. The local history contained no persisted molecular workflows, so the workflow monitoring design also draws on the existing workflow API, tests, and prior release evidence. PACE execution was inspected in code and remains a release verification step. [Dashboard workflow documentation](/home/john/src/OMSCS/202609/8803_PFAS/pfas-environment-cleanup/dashboard/README.md:396) · [Molecular handoff](/home/john/src/OMSCS/202609/8803_PFAS/pfas-environment-cleanup/docs/agent/20261201_molecular_handoff.md)

| Area | Finding | Redesign decision |
| --- | --- | --- |
| Navigation | The candidate library is the landing page. Advanced Search, TFA, PF4, All Tasks, and Job Queue compete for space. Every page opens with an environment banner and full-width MPI preference. | Introduce a research Overview. Move search to Candidates, TFA to References within Candidates, PF4 to Benchmarks, and environment and RAM preferences to contextual settings. |
| Candidate browser | The five-column molecular grid and virtualized row view are worth preserving. Selecting one molecule inserts a large batch form above the grid. Rows emphasize QE preparation and submission. Changing filters can silently prune a selection. | Keep both views. Move submission into Simulations, put secondary actions in a menu, and keep selected IDs visible across filtering and view changes. |
| Candidate detail | Cluster averages dominate the first screen. The structure and its provenance sit in a separate column. For the inspected candidate, the chemistry workflow heading started roughly 2,155 px down, after two QE forms. Running a molecular calculation requires finding yet another form. | Lead with representative identity, molecular structure, selected properties, and **Configure simulation**. Give results, geometry, history, and artifacts their own sections. |
| Simulation controls | Workflow, standalone molecular, single QE, and batch QE forms expose overlapping controls and distinct review paths. The workflow form defaults to bundled PF4 and shows internal preset names beside unsupported options. | Create one objective-led configurator that delegates to the existing review and submission paths. Make candidate–TFA the ordinary starting system and give PF4 an explicit benchmark entry point. |
| Jobs and resources | The queue leads with budgets and Slurm chain controls. On the inspected page, the attempt list starts more than 4,000 px down. Task history, batch monitoring, and molecular workflow status are split across screens. Requested resources, estimates, and measurements need clearer labels. | Lead with workflows and active work. Show individual attempts on expansion. Put queue administration and allocation views one level down. Preserve scheduling and scientific outcomes as separately labeled fields. |
| Benchmarks | The current PF4 table already exposes measurements and provenance. It shares the global dashboard load, and the existing literature benchmark plot is outside the main comparison experience. | Keep the PF4 evidence, give literature references their own panel, and reuse the method comparison table for candidate results. |

[Live candidate tiles](/tmp/pfas-redesign-tiles.png) · [Row view](/tmp/pfas-redesign-rows.png) · [Selection](/tmp/pfas-redesign-selection.png) · [Candidate detail](/tmp/pfas-redesign-detail.png) · [Chemistry controls](/tmp/pfas-redesign-chemistry.png) · [Job queue](/tmp/pfas-redesign-jobs.png) · [PF4 benchmark](/tmp/pfas-redesign-benchmark.png)

## 2. Information architecture and wireframes

Use a compact top navigation with **Overview · Candidates · Simulations · Jobs · Benchmarks**. A right-aligned environment control opens runtime diagnostics and settings. Keep hash routes for static hosting and deep links. Use `#/` for Overview, `#/candidates`, `#/candidates/<id>`, `#/simulations/new`, `#/jobs`, and `#/benchmarks/pf4`. Map existing candidate, Advanced Search, TFA, queue, tasks, and PF4 hashes to their corresponding new views. Preserve browser Back behavior, candidate filter state, and the list scroll position.

```text
OVERVIEW
TFA adsorption research                                    [New simulation]
1,000 candidate clusters     Active workflows      Local / PACE status
Recent workflows                                   Engine availability
Recent accepted results                            PF4 benchmark →

CANDIDATES
Candidate library                                          1,000 matches
[Search cluster ID, range, or CID] [Filters] [Sort ↑]        [Tiles | Rows]
[Cluster · diagram · CID] [Cluster · diagram · CID] [Cluster · diagram · CID]
[Previous]                    Page 1 of 17                      [Next]
[3 selected · 1 outside filters]      [Configure simulation] [More] [Clear]

CANDIDATE DETAIL
Candidates / Cluster 1                              [Configure simulation]
[2D structure | 3D when available]    Representative CID · SMILES · properties
                                    Cluster averages available on disclosure
[Structure] [Results] [History]
Sources, prepared geometries, input versions, and downloads in context

SIMULATIONS
New simulation
[System] → [Objective & protocols] → [Execution] → [Review]
Candidate cluster(s) + neutral TFA     System and protocol summary
Starting geometry · charge · spin     Expected jobs · estimates and scope
[Advanced geometry and chemistry]     Reviewed inputs and provenance
                                                        [Submit reviewed run]

JOBS
[Workflows] [Other jobs] [Queue & allocations]           [Status] [Environment]
▾ Cluster 1 + TFA · Frozen interaction      3/6 finished · 2 accepted · Local
  ▸ GFN2-xTB                    complex · host · guest
  ▸ PBE/3-21G                   complex · host · guest
    Attempt details · convergence · queue/compute time · CPU/RAM · artifacts
    [Review retry] [Review next stage when available]

BENCHMARKS
[PF4–β-cyclodextrin] [Literature references]
Frozen gas-phase interaction      Energy · wall time · CPU-hours · scoped RSS
xTB / ORCA comparison             13.5155 kcal/mol spread · ≈3,200× CPU-hours
[Published quantities] [Experimental references] [Attempts & provenance]
```

- **Overview** fetches counts, up to five active or recent workflow summaries, up to five recent accepted results, and cached environment status. In an empty workspace, show a route to the configurator and the PF4 reference. It needs no candidate list, diagrams, raw inputs, or job history.
- **Candidates** keeps the existing responsive tile rhythm and row table. Tiles show representative identity, diagram, and a compact status where available. The toolbar supports existing advanced descriptor predicates, preparation state, cluster ID lists and ranges, CID search, and stable sorting. Keep row column preferences. The selection bar appears only with a selection. “Select all matching” captures the current matching IDs, including other tile pages. Keep the count of selected IDs outside the current filter, and show the exact set in the simulation draft.
- **Candidate detail** loads identity and the 2D structure first. Load prepared or optimized 3D geometry when selected, preserve zoom, rotation, XYZ downloads, and clearly distinguish inferred display bonds from stored coordinates. Results opens with accepted scientific results and links into the shared comparison view. History shows preparations, estimates, workflows, and individual attempts. Available methods and runtime explanations live beside **Configure simulation**.
- **Visual system** retains React, CSS, and the lazy AG Grid route. Use system sans, 14–15 px body text, tabular numerals for measurements, and monospace for SMILES, hashes, inputs, and logs. Use a 4/8 px spacing scale, 32–36 px desktop controls, larger touch targets, subtle borders, one teal action color, and text labels beside status colors. Share page headers, controls, tabs, disclosures, status indicators, metric cells, empty states, and skeletons. Use CSS tokens for light and dark themes and a light molecular drawing surface in both. Stack detail and review columns on small screens. Keep keyboard focus visible, use accessible labels and live updates, respect reduced motion, and contain horizontal scrolling within scientific tables.

## 3. Scientific workflow and compatibility design

**System preparation.** Default to the selected representative molecule as host and neutral TFA, CID 8442, as guest. Label both species and charges explicitly. Offer trifluoroacetate as a separate explicit state and accept alternate adsorbate SMILES or advanced custom XYZ with a one-based host/guest map. Derive formal charges from the representative molecular graph, with final review and editable multiplicities. Require a spin choice where a closed-shell default cannot be justified, and validate electron parity and total charge. The library scan found **71 charged representatives**, so a blanket neutral default would produce incorrect inputs. Cluster-average charge is descriptive data.

Extract the existing ordered Cartesian placement from `build_molecular_complex_cif` into a shared function used by both its QE CIF writer and the molecular preparation adapter. Use the existing isolated Open Babel preparation path for components, with the existing 2.5 Å starting gap, and construct fragment ranges from known host-then-guest atom order. Keep this step independent of `cif2cell`, pseudopotentials, and QE execution. Verify archived MOL inputs against their recorded identities and molecular composition before reuse, fingerprint the bytes used, and regenerate if provenance is insufficient. The audit confirmed readable candidate and TFA MOL files for three real preparation attempts. Validate coordinates, component identity, fragment partition, and obvious interfragment clashes before review. Record source, species, charge, multiplicity, units, placement settings, fragment indices, and geometry hashes. Label the result **starting pose**. Make preparation an explicit action on the System step, with progress and failure feedback, and retain the resolved coordinates for review and submission. [QE placement pipeline](/home/john/src/OMSCS/202609/8803_PFAS/pfas-environment-cleanup/qespresso_pipeline/run_adsorption_case.py:196) · [Fragment and spin validation](/home/john/src/OMSCS/202609/8803_PFAS/pfas-environment-cleanup/dashboard/core/chemistry/interaction.py:47)

| Objective | Operational exposure |
| --- | --- |
| Frozen interaction | Default objective for candidate–TFA. Select multiple verified local protocols in one review, initially GFN2-xTB and PySCF PBE/3-21G when available. Use identical frozen complex coordinates and extracted fragments for each protocol. |
| Relaxed electronic binding | Start the existing independent xTB optimizations for complex, host, and guest. Advance using accepted optimized geometries and a reviewed xTB or PySCF energy stage. |
| Binding-pose screening and refinement | Keep the existing local xTB screening of two to six supplied placements and reviewed refinement of up to three ranked accepted poses. Put placement import and mapping under Advanced. Label refinement as a reviewed next stage. |
| Single-point energy, geometry optimization, and ensemble work | Use existing standalone adapters and their verified target/operation combinations. Expose bounded local CREST only with bounded-search evidence. Expose standalone CENSO refinement only for verified runtimes with valid ensemble inputs. |
| Periodic QE | Offer isolated candidate, complex, and shared TFA preparation and calculation through the existing QE routes. Keep input version selection, grouped rank/system RAM estimates, native and Apptainer runtime choices, Slurm settings, continuation, and manual Slurm export. |

Use the server capability catalog before enabling a protocol. Name the method and settings, such as **ORCA r²SCAN-3c**, rather than inheriting accuracy claims from preset identifiers. Expose gas phase, applicable solvent models, and engine overrides only for verified operations. Put unverified combinations and the reason they are unavailable in runtime diagnostics. The historical ORCA frozen benchmark is separate evidence from an available ORCA frozen workflow. Keep current standalone ORCA and CP2K operations wherever the target, input, and runtime gates permit them.

**Review and bulk submission.** Use one draft and review experience over the existing workflow, task, and QE batch endpoints. Show available cost estimates and their basis, per-leg input and resource settings, and applicable sidecars, hashes, scheduler fields, and provenance. Edits invalidate the review. Preserve the token, stale-review validation, atomic publishing, submission receipts, and selective retry behavior. On restart or configuration drift, retain the draft and request a new review. Introduce an explicit candidate-system source on the new workflow contract. Keep the old API fallback and the ability to read and retry legacy PF4 and custom workflows. The redesigned candidate entry points always send an explicit system.

For bulk molecular work, support one shared frozen-interaction configuration for up to **20 candidates per reviewed submission** in the first release. Keep larger browser selections intact and let users explicitly choose a subset in the draft. Compute eligibility per candidate, show preparation failures and excluded IDs, and require confirmation of the eligible set before proceeding. Publish the reviewed group and its per-candidate workflows with one recoverable submission receipt, reusing existing leg staging and one database transaction. Expose the group in Jobs with independent per-candidate retry. Keep existing QE batch selection capacity.

**Jobs and scientific comparisons.** Show execution and scientific acceptance side by side. Expand workflow → stage or protocol → leg → attempts. Link to existing logs, optimization details, scientific failure evidence, inputs, and artifacts. Present queue wait, dashboard task duration, compute elapsed, CPU allocation, consumed CPU-hours, requested RAM, estimated RAM, and measured RSS with their source and scope. Missing accounting stays unavailable. Keep queue controls, ordering, recovery, continuation, cancellation, and Slurm allocation inspection in **Queue & allocations**. Additions to workflow grouping and provenance are optional persisted fields so existing records remain readable.

In candidate results, group accepted comparisons by molecular identity, objective, and compatible geometry, charge/spin, and solvent conditions. Label protocol and geometry differences explicitly. Reuse the table in Benchmarks and add one optional log-scale CPU-hours chart with the table as its accessible equivalent. Preserve PF4 xTB **−51.4113 kcal/mol**, ORCA **−64.9268 kcal/mol**, the **13.5155 kcal/mol** spread, and the **≈3,200×** observed CPU-hours ratio. Retain original wall/CPU/RSS scopes, Slurm IDs, missing provenance, and failed attempts. Give the published ensemble electronic contribution, published binding free energy, and experimental association-derived free energy distinct labels. Use the existing literature data and methodology. Method discrepancies remain descriptive evidence. [PF4 measurements](/home/john/src/OMSCS/202609/8803_PFAS/pfas-environment-cleanup/experiments/pf4/measurements.csv) · [Literature reference data](/home/john/src/OMSCS/202609/8803_PFAS/pfas-environment-cleanup/data/benchmarks/waclawek.csv)

## 4. Measured baseline and performance priorities

Chromium 149 headless, 1440 × 900, local loopback on an AMD Ryzen 7 7735HS. The five cold tile samples disabled browser cache. The machine’s filesystem cache was uncontrolled. Candidate interactivity was approximated by the first frame with a visible search control and candidate metadata. Timings for other pages, filter/sort, and scrolling are spot measurements.

| Measure | Current baseline | Release target on the same setup |
| --- | --- | --- |
| Cold candidate interaction and metadata | Median **4.28 s** across five runs, range **3.87–4.69 s** | Median ≤ **1.0 s** |
| First visible diagram | Median **4.44 s**, range **4.07–5.01 s** with existing diagrams | Median ≤ **1.3 s** |
| Initial data transfer | `/api/data` **62.17 MB** per route. Direct HTTP completed in **2.75–3.11 s**. Task records accounted for **61.64 MB**. | Overview JSON ≤ **32 KB** raw. Candidate index ≤ **750 KB** raw. Zero global history requests from new screens. |
| JS transfer | **240 KB** uncompressed entry bundle. Entering Rows loads an additional **789 KB** uncompressed lazy chunk. | Overview entry ≤ **200 KB** raw. Load AG Grid only when Rows opens, and keep its chunk at or below the baseline. |
| Navigation | Cold Detail **3.86 s**, Queue **3.91 s**, PF4 **3.44 s**. Warm candidate-to-detail was approximately **194 ms** in one sample. | Cold Overview, Detail, Jobs, and PF4 median ≤ **1.0 s** to usable content. Warm route transition median ≤ **150 ms**. |
| Diagrams, DOM, and memory | **60** initial diagram requests, **1.38 MB** of PNGs, **1,000** tile/image elements, about **8,065 DOM nodes** and **72 MB** reported JS heap. | At most **20** initial diagram requests including overscan and **6** concurrent fetches. At most **60** mounted tiles. No layout shift as diagrams arrive. JS heap ≤ **45 MB** under the same Chromium setup. |
| Jobs refresh | **5.69 MB** per `/api/queue` poll every **2 s**, including idle history. A selected workflow is independently polled every **1.5 s**. | No history polling. Poll visible active summaries every **3 s**, use a lightweight idle status check every **30 s**, and suspend polling in hidden tabs. Idle responses ≤ **5 KB** raw or `304`. |
| Input and scroll response | Synthetic filter **27–32 ms**, sort **24–27 ms**, and scroll frame interval p95 **17 ms** in an 80-frame sample. | Maintain ≤ **50 ms** filter/sort response and scroll frame interval p95 ≤ **20 ms** in both browsing modes. |

Server profiling identified **2,997 geometry reads/parses** and **11,314 log-tail checks** per `/api/data`. The browser then parsed the aggregate payload and mounted the candidate browser even on routes where it was hidden. A SQL projection of all 1,004 diagram attempts took **4.6 ms** in a spot check. The 1,000 CSV candidate records alone serialize to **515 KB** raw and **98 KB** gzip. Diagram generation was outside the measured browsing path because all 1,000 candidates had stored PNGs. Five representative native CLI renders took **247–336 ms** each, while warm in-process draws were **10–11 ms**. Keep RDKit isolated and remove offscreen retrieval before pursuing renderer changes. [Aggregate data assembly](/home/john/src/OMSCS/202609/8803_PFAS/pfas-environment-cleanup/dashboard/core/jobs/tasks.py:1303) · [Current frontend routing](/home/john/src/OMSCS/202609/8803_PFAS/pfas-environment-cleanup/web/frontend/src/main.tsx)

1. **Split data by purpose.** Add typed reads for Overview, the candidate index, candidate identity, candidate structure/history, simulation capabilities, benchmarks, and paginated job summaries and details. Use SQLite projections for summary fields before Python hydration. Read geometry, raw log tails, full inputs, and estimates on the screens that need them. Reuse the existing task and workflow result parsers. Keep `/api/data`, `/api/queue`, existing write endpoints, CLI entry points, and artifact URLs compatible. Enable conditional caching on stable responses and compress sizeable JSON where the server owns compression.
2. **Mount only the active view.** Use route-level lazy imports and a small shared fetch cache with request deduplication, cancellation, and invalidation by affected candidate, workflow, or queue after mutations. Cache the compact full-library index so filtering, sorting, and select-all work locally. Load optional RAM summaries by selected ranks and scope when the browser exposes those fields. Retain AG Grid virtualization. Use accessible **60-item tile pages** and stable tile dimensions, preserving view, selection, and page position on return.
3. **Load molecular previews by viewport.** Give visible thumbnails priority, then one adjacent row. Cap concurrent requests at six and reuse content-versioned cache URLs. Use fixed-aspect placeholders and asynchronous decoding. Provide a visible retry on failure. Keep missing-diagram generation as an explicit action through the existing queue and reuse generated artifacts. Benchmark a missing-diagram fixture separately from cache-hit browsing.
4. **Bound live traffic.** Poll active job and workflow summaries only on relevant screens. Fetch attempt details when expanded. Deduplicate by ID, avoid overlapping requests, and refresh on focus and relevant mutations. Keep terminal logs and artifacts on demand.

## 5. Implementation sequence and release verification

| Phase | Implementation and exit condition |
| --- | --- |
| **1. Read model and shell** | Add projected store queries and typed route-specific reads in `dashboard/app/server.py` and `dashboard/core/jobs`. Split the React shell and cache from page code under `web/frontend/src`; ship Overview and hash redirects. Record before/after traces and check that Overview and direct deep links can load without calling the aggregate API. |
| **2. Candidate browsing and detail** | Rework `CandidateBrowser`, `CandidateGrid`, `AdvancedSearch`, and `CandidateDetail` around shared primitives, paged tiles, stable selection, lazy `GeometryViewer`, and results/history tabs. Run the full-library performance gate before adding chemistry UI. |
| **3. TFA preparation and configurator** | Add the molecular preparation adapter around the existing placement and workflow planning code. Move behaviors from `WorkflowPanel`, `MolecularControls`, `RunControls`, `BatchControls`, and Slurm settings into the configurator. First verify a real candidate–TFA single and multi-protocol review, then grouped submission and alternate/custom systems. |
| **4. Jobs, results, and benchmark** | Consolidate `QueueView`, `TaskHistory`, workflow inspection, and comparison components. Preserve queue mutations and resource/accounting views. Move PF4 replay and literature references to Benchmarks. Retire duplicate React forms and navigation after their replacement paths pass the compatibility checks. |
| **5. Snapshot and release** | Extend static export with independently loadable sections and a versioned manifest. Support the existing single-file snapshot as a read-only fallback so already-published data stays usable. Preserve relative URLs, the export CLI, and the Pages build path. Check both modes before switching the default navigation. |

**Verification gates**

- **Functional:** Run frontend tests, format and TypeScript checks, production live and snapshot builds, and the Python dashboard and QE regressions. Exercise legacy routes, direct links, Back, saved row preferences, select-all across pages, selections outside filters, stale review, duplicate submission, cancellation, continuation, retries, and old histories. Use additive indexes or optional fields where needed and test startup against a copy of an existing database before using it for live work.
- **Scientific:** Test a neutral host, a charged host, neutral TFA, an explicit alternate charge state, and custom fragment maps. Verify same atom order and coordinate hashes across frozen protocols, charge conservation, electron parity, objective-specific solvent gates, provenance, and no aggregate result for an incomplete or scientifically rejected triplet. Verify independently optimized legs for relaxed binding, seeded pose bounds, and selective retry preserving accepted attempts. Recompute and assert the PF4 values from the checked-in data.
- **Operations:** Verify Local queue limits, safe restart, archived artifacts, and scope-aware resource reporting. On authorized PACE infrastructure, run the existing QE acceptance checklist against a dedicated artifact directory. Exercise reviewed QE execution, grouped estimates, Slurm job recovery after dashboard restart, continuation, cancellation, and artifact import. Use the existing direct Slurm submission path. Release engine/target options only with their required verification evidence. [PACE dashboard checklist](/home/john/src/OMSCS/202609/8803_PFAS/pfas-environment-cleanup/docs/pace-dashboard.md)
- **Browser usability and performance:** Test Chromium at desktop and narrow mobile sizes and navigate the main flows by keyboard in both themes. Repeat the baseline against the same full candidate library and history with at least ten cold and ten warm samples per key route. Record median and p95 using browser `performance.now()` marks, resource timing, long tasks, DOM counts, heap, and scroll frames. Run active and idle Jobs fixtures and capture request totals over 30 seconds. Add regression checks for zero hidden candidate grids or off-route history fetches, stable diagram layout, and preserved selection on navigation. Record the revision, dataset counts, browser version, and any environment differences with the measurements.


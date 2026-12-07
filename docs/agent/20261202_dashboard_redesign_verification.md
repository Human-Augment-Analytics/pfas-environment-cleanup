# Dashboard redesign verification

The implementation was tested on a working tree based on `fe59767`. The live fixture used a temporary SQLite copy with 1,000 candidate clusters and 5,657 historical tasks. Dashboard workers were disabled during the browser and submission checks. Chromium 149.0.7827.55 ran headless over loopback at 1440 × 900, with a 390 × 844 dark-mode navigation check.

## Live browser and API measurements

Each route had ten cold samples with the browser cache disabled and ten warm hash transitions. Times come from browser `performance.now()` at the first usable content selector. Values are median / p95 in milliseconds.

| Route | Cold | Warm |
| --- | ---: | ---: |
| Overview | 83 / 117 | 5 / 5 |
| Candidates | 177 / 274 | 10 / 12 |
| Cluster 1 detail | 84 / 328 | 4 / 6 |
| Jobs | 133 / 276 | 4 / 6 |
| PF4 benchmark | 64 / 72 | 5 / 6 |

The first candidate diagram appeared in 226 / 323 ms. The cold grid mounted 60 tiles with 607 DOM nodes, used 34.6 MB of reported JavaScript heap, and requested 15 diagrams. The browser checks found zero aggregate `/api/data` requests and zero AG Grid requests before switching to Rows. The live entry was about 148 KB raw. The lazy row bundle was about 789 KB raw.

Uncompressed responses on the idle fixture were 97 bytes for Overview, 554,446 bytes for the candidate index, 480 bytes for Cluster 1 identity, 859 bytes for its structure summary, and 8,238 bytes for PF4. Conditional repeats returned HTTP 304. The Jobs status endpoint exposes a revision and an active-attempt count. The page fetches new job summaries only when that revision changes while monitoring.

A separate 80-frame scroll sample gave 16.7 ms p95 in both Tiles and Rows. The tile filter and sort updated in 15.0 and 23.6 ms. Row sorting updated in 28.5 ms. Chromium made ten status requests in 31 seconds with 12 queued attempts and one status request in 31 seconds after stopping them. Neither sample requested aggregate job history or the queue administration payload.

A separate temporary fixture omitted the Cluster 1 diagram. Browsing left generation idle. The explicit action completed a native diagram job in 855 ms, and the diagram appeared within another 320 ms after the candidate status was refreshed.

## Scientific and operational checks

- Prepared real neutral and charged candidate representatives against neutral TFA and prepared the charged representative against trifluoroacetate. The observed complex charges were 0, −1, and −2. The neutral candidate reused a recorded and graph-verified archived host MOL.
- Reviewed GFN2-xTB and PySCF PBE/3-21G for the same candidate pose. The review returned six legs and the prepared complex geometry hash.
- Staged two candidate workflows in one reviewed group. Repeating the submission returned the same receipt. Pending triplets had unavailable aggregate energies.
- Tested failed group publication and verified that the staged workflow, task records, and receipt rolled back. Retried successfully and reopened the database to verify receipt recovery.
- Recomputed the historical PF4 results through the existing benchmark regression. GFN2-xTB gave −51.4113 kcal/mol and ORCA gave −64.9268 kcal/mol. The absolute spread was 13.5155 kcal/mol and the CPU-hour ratio was about 3,200.

PACE acceptance requires a Slurm environment with the configured QE runtime and a dedicated artifact directory. The local fixture did not have the Slurm commands. [PACE acceptance checklist](../pace-dashboard.md)


## Builds and regression tests

- The production live build and the production snapshot build passed TypeScript and Vite. Chromium loaded the versioned snapshot sections without requesting the aggregate snapshot. Blocking the manifest exercised the published single-file fallback.
- The browser exercised legacy hashes, direct detail links, Back with a selected candidate, switching to Rows, and a narrow dark-mode viewport.
- The combined dashboard and QE regression run reported 325 passed and eight skipped. Both frontend test files passed. Ruff, Python type checks, and frontend formatting checks passed.

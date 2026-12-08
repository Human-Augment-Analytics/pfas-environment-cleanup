# Dashboard modernization verification

The comparison uses frontend commit `11de6738593102e3990c5a105143c85743b09d14`
and the modernized workspace. Both live builds used the same local API
fixture, backed by a temporary SQLite copy with workers disabled. Snapshot
builds were served under a nested path alongside the published export.
See the [redesign verification baseline](20261202_dashboard_redesign_verification.md)
for the earlier performance and scientific checks.

## Source and dependencies

| Physical lines under `web/frontend/src` | Before | After | Change |
|---|---:|---:|---:|
| Handwritten TypeScript and TSX | 7,909 | 8,365 | +456 |
| Handwritten CSS | 840 | 937 | +97 |
| Total handwritten | 8,749 | 9,302 | +553 |
| Generated OpenAPI types | 0 | 3,019 | +3,019 |

Counting includes blank and comment lines. It excludes tests, configuration,
lockfiles, and backend source. The Environment document, capability
disclosures, and theme controls added presentation code. The total handwritten
source grew even though several infrastructure implementations were removed.

- Runtime additions are `@tanstack/react-query` 5.108.6 and
  `@tanstack/react-router` 1.171.0. The development-only addition is
  `openapi-typescript` 7.13.0. React, TypeScript, Vite, and AG Grid versions
  are unchanged.
- Removed the custom read cache, pending-request registry, subscriber counting,
  abort bookkeeping, snapshot promises, and the duplicate workflow GET helper.
- Removed hand-managed Jobs and workflow polling, queue focus refresh, the
  shell’s hash dispatch, and workflow and candidate direct hash writes.
- Removed the Environment dependency on `WorkflowPanel` and the hand-written
  capability DTOs replaced by generated ones. The read adapter, published
  snapshot fallback, legacy URL mapping, and some legacy mutation and DTO
  code remain.

## Production assets

Sizes are bytes, shown as raw / gzip. Gzip was computed with the same compressor
for all builds. The entry size excludes route chunks and entry CSS.

| Asset | Before | After |
|---|---:|---:|
| Live entry JavaScript | 147,564 / 47,900 | 269,014 / 88,393 |
| Snapshot entry JavaScript | 146,734 / 47,517 | 258,847 / 85,224 |
| Live lazy Rows JavaScript | 788,874 / 222,184 | 789,035 / 222,231 |
| Snapshot lazy Rows JavaScript | 788,879 / 222,196 | 789,099 / 222,265 |
| Entry CSS | 11,245 / 3,240 | 13,051 / 3,443 |

Both TypeScript and Vite builds passed. Vite warns about the large lazy Rows
chunk and ignores client-only directives from the TanStack libraries in this
client-side build.

## Visual review and checks

- [28 screenshots across seven routes](20261207_dashboard_screenshots/README.md)
  at 1440 × 900 and 390 × 844, in Light and Dark.
- Chromium exercised canonical and legacy hash links, Back with selected
  candidates, the lazy Rows view, an unavailable-method explanation and its
  focused Environment heading via keyboard and touch, System theme selection,
  and nested snapshot hosting with a blocked
  manifest to exercise aggregate fallback. Candidate browsing made zero
  aggregate API requests and loaded the grid chunk only after switching to Rows.
- A browser check supplied a simulated active jobs status. In roughly 12 seconds
  it observed four status requests and two list requests, including exactly
  one list refresh after changing the revision.
- The two frontend test files passed. The workflow and molecular engine suites
  passed 30 tests, including the capability reason regression. Ruff, Python
  type checking, frontend formatting, and the generated-schema drift check
  passed.
- The full non-slow dashboard suite passed 288 tests, with eight slow tests
  deselected. The initial sandboxed run stalled on subprocess cancellation.
  A subsequent run timed out while setting up the 999-candidate fixture.
  Running the suite outside the sandbox with an isolated in-memory fixture
  directory completed in 42.57 seconds.
- Live chemistry execution and the PACE Slurm acceptance checklist were not
  run. The remaining legacy periodic and batch controls retain their existing
  availability behavior. Backend-driven disclosures cover the molecular
  workflow, grouped workflow, and standalone molecular editors.

## Live browser timings

Chromium 149 at 1440 × 900. Ten samples per route and build, alternating the
build order. Cold samples use a new browser context with the HTTP cache
disabled and record the first usable DOM marker in the browser. Warm samples
time a hash transition back to the same route from another dashboard page.
Values are median / p95 in milliseconds. With ten samples, p95 uses the
nearest-rank maximum.

| Route | Before cold | Before warm | After cold | After warm |
|---|---:|---:|---:|---:|
| Overview | 194.2 / 318.9 | 6.5 / 12.7 | 236.0 / 348.0 | 12.6 / 16.4 |
| Candidates | 456.2 / 584.5 | 28.1 / 53.1 | 412.9 / 661.2 | 35.3 / 64.9 |
| Candidate detail | 178.5 / 215.2 | 6.5 / 15.4 | 187.1 / 294.1 | 9.6 / 17.4 |
| Jobs | 284.7 / 346.3 | 12.4 / 18.2 | 265.2 / 361.9 | 12.2 / 17.2 |
| PF4 benchmark | 170.4 / 287.8 | 13.3 / 17.9 | 209.5 / 343.2 | 16.3 / 21.8 |

The live entry increased by 40,493 gzip bytes. Cold medians rose by roughly
40 ms for Overview and PF4 and improved for Candidates and Jobs. The
Candidates p95 and warm median were higher. The current run uses its own
unchanged build as the comparison because workstation load and browser
timing methodology differ from the earlier redesign verification.

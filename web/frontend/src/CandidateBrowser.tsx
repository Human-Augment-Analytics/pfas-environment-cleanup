import { useRead } from "./readModel";
import * as execution from "./execution";
import { DiagramPreview } from "./DiagramPreview";
import {
  lazy,
  Suspense,
  useMemo,
  useState,
  useEffect,
  useLayoutEffect,
} from "react";
import { Action, Candidate, Data, Task } from "./data";
import { PubChemLink } from "./PubChemLink";
import {
  Filter,
  matchesFilters,
  describeFilters,
  parseClusterIDs,
  matchesClusterIDs,
  sortCandidates,
} from "./filters";
import {
  ramFields,
  matchesPreparation,
  preparationLabel,
  withTaskFields,
} from "./candidateResults";
const CandidateGrid = lazy(() =>
  import("./CandidateGrid").then((module) => ({
    default: module.CandidateGrid,
  })),
);
import { readView, saveView } from "./viewStorage";

const TILE_PAGE_SIZE = 60;
let candidateScrollY = 0;
const browserViewKey = "pfas.candidate-browser.v1";
type BrowserView = {
  page?: number;
  processes?: number;
  ramTotal?: boolean;
  view: string;
  search: string;
  sort: string;
  direction: string;
  preparationFilter: string;
};

function taskIndex(tasks: Task[]) {
  const diagrams = new Map<string, Task>();
  const prepared = new Map<string, Task>();
  const active = new Set<string>();
  const latestDiagram = new Map<string, Task>();
  for (const task of tasks) {
    if (task.kind === "diagram" && !latestDiagram.has(task.candidate))
      latestDiagram.set(task.candidate, task);
    if (
      task.kind === "diagram" &&
      task.status === "succeeded" &&
      task.artifacts["diagram.png"] &&
      !diagrams.has(task.candidate)
    )
      diagrams.set(task.candidate, task);
    if (
      task.kind === "prepare" &&
      task.status === "succeeded" &&
      !prepared.has(task.candidate)
    )
      prepared.set(task.candidate, task);
    if (["queued", "running"].includes(task.status))
      active.add(`${task.candidate}/${task.kind}/${task.system}`);
  }
  return { diagrams, prepared, active, latestDiagram };
}

export function CandidateBrowser({
  data,
  busy,
  action,
  filters,
  clearFilters,
  selected,
  setSelected,
}: {
  filters: Filter[];
  clearFilters: () => void;
  selected: Set<string>;
  setSelected: React.Dispatch<React.SetStateAction<Set<string>>>;
  data: Data;
  busy: boolean;
  action: (path: string, body?: Action) => Promise<void>;
}) {
  useLayoutEffect(() => {
    window.scrollTo(0, candidateScrollY);
    const saveScroll = () => {
      candidateScrollY = window.scrollY;
    };
    window.addEventListener("scroll", saveScroll, { passive: true });
    return () => window.removeEventListener("scroll", saveScroll);
  }, []);
  const [savedView] = useState(() => readView<BrowserView>(browserViewKey));
  const [view, setView] = useState(
      savedView.view === "rows" ? "rows" : "tiles",
    ),
    [search, setSearch] = useState(
      typeof savedView.search === "string" ? savedView.search : "",
    );
  const [sort, setSort] = useState(
      typeof savedView.sort === "string" ? savedView.sort : "",
    ),
    [direction, setDirection] = useState(
      savedView.direction === "desc" ? "desc" : "asc",
    );
  const [preparationFilter, setPreparationFilter] = useState(
    ["prepared", "not_prepared"].includes(savedView.preparationFilter || "")
      ? savedView.preparationFilter!
      : "all",
  );
  const [processes, setProcesses] = useState(
    savedView.processes ?? execution.DEFAULT_LOCAL_PROCESSES,
  );
  const [ramTotal, setRamTotal] = useState(savedView.ramTotal ?? false);
  const showRAM = view === "rows" || sort in ramFields;
  const ram = useRead<Task[]>(
    data.mode === "live" && showRAM
      ? `candidates/ram?processes=${processes}`
      : null,
  );
  const candidatesWithRAM = useMemo(
    () =>
      withTaskFields(
        data.candidates,
        [...data.tasks, ...(ram.value ?? [])],
        processes,
        ramTotal,
      ),
    [data.candidates, data.tasks, ram.value, processes, ramTotal],
  );
  const index = useMemo(() => taskIndex(data.tasks), [data.tasks]);
  const idFilter = useMemo(
    () =>
      parseClusterIDs(search.toLowerCase().startsWith("cid:") ? "" : search),
    [search],
  );
  const candidates = useMemo(
    () =>
      sortCandidates(
        candidatesWithRAM.filter(
          (c) =>
            !idFilter.error &&
            matchesPreparation(c, preparationFilter) &&
            matchesClusterIDs(c.id, idFilter.ranges) &&
            (!search.toLowerCase().startsWith("cid:") ||
              String(c.cid) === search.slice(4).trim()) &&
            matchesFilters(c, filters),
        ),
        sort,
        direction,
      ),
    [
      candidatesWithRAM,
      search,
      idFilter,
      sort,
      direction,
      filters,
      preparationFilter,
    ],
  );
  const selectedIDs = [...selected];
  const outside =
    selected.size -
    candidates.filter((candidate) => selected.has(candidate.id)).length;
  const [page, setPage] = useState(savedView.page ?? 0);
  const lastPage = Math.max(
    0,
    Math.ceil(candidates.length / TILE_PAGE_SIZE) - 1,
  );
  const visiblePage = Math.min(page, lastPage);
  useEffect(() => {
    saveView(browserViewKey, {
      page,
      processes,
      ramTotal,
      view,
      search,
      sort,
      direction,
      preparationFilter,
    });
  }, [
    page,
    processes,
    ramTotal,
    view,
    search,
    sort,
    direction,
    preparationFilter,
  ]);
  const toggle = (id: string) =>
    setSelected((previous) => {
      const next = new Set(previous);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  const live = data.mode === "live";
  const diagramContent = (c: Candidate, tile: boolean) => {
    const diagram = index.diagrams.get(c.id);
    const attempt = index.latestDiagram.get(c.id);
    return diagram ? (
      <DiagramPreview
        tile={tile}
        key={diagram.id}
        url={diagram.artifacts["diagram.png"]}
        label={`Representative molecule for cluster ${c.id}`}
      />
    ) : (
      <div
        className={tile ? "tile-placeholder" : "diagram-status"}
        title={attempt?.error || attempt?.stderr_tail}
      >
        {attempt ? `Diagram ${attempt.status}` : "Diagram not generated"}
      </div>
    );
  };
  return (
    <>
      <h1>Candidate library</h1>
      <p className="browser-summary">
        Cluster descriptors and representative molecules.
      </p>
      <div className="controls browser-controls">
        <div className="view-switch" role="group" aria-label="Candidate view">
          <button
            aria-pressed={view === "tiles"}
            onClick={() => setView("tiles")}
          >
            Tiles
          </button>
          <button
            aria-pressed={view === "rows"}
            onClick={() => setView("rows")}
          >
            Rows
          </button>
        </div>
        <label>
          Search cluster ID, range, or CID{" "}
          <input
            type="search"
            value={search}
            onChange={(e) => {
              setPage(0);
              setSearch(e.target.value);
            }}
            placeholder="20–50, 1,3,5, or CID:8442"
            aria-invalid={Boolean(idFilter.error)}
            aria-describedby="cluster-filter-help"
            aria-label="Filter cluster ID"
          />
        </label>
        <label>
          Preparation{" "}
          <select
            aria-label="Filter preparation"
            value={preparationFilter}
            onChange={(e) => setPreparationFilter(e.target.value)}
          >
            <option value="all">All candidates</option>
            <option value="prepared">Prepared successfully</option>
            <option value="not_prepared">No successful preparation</option>
          </select>
        </label>
        <label>
          Sort by{" "}
          <select
            aria-label="Sort by"
            value={sort}
            onChange={(e) => setSort(e.target.value)}
          >
            <option value="">CSV order</option>
            {Object.keys(data.candidates[0]?.fields || {})
              .filter((field) => !field.endsWith("_ram_total_gib"))
              .map((field) => (
                <option key={field} value={field}>
                  {(field === "candidate_ram_per_process_gib"
                    ? "Est RAM · Candidate"
                    : field === "complex_ram_per_process_gib"
                      ? "Est RAM · Complex"
                      : ramFields[field]) ||
                    (field === "cluster"
                      ? "Cluster ID"
                      : field === "n_points"
                        ? "Points"
                        : field === "medoid_CID"
                          ? "Representative CID"
                          : field === "medoid_SMILES"
                            ? "Representative SMILES"
                            : `Average ${field}`)}
                </option>
              ))}
          </select>
        </label>
        <label>
          Sort direction{" "}
          <select
            aria-label="Sort direction"
            value={direction}
            disabled={!sort}
            onChange={(e) => setDirection(e.target.value)}
          >
            <option value="asc">Ascending</option>
            <option value="desc">Descending</option>
          </select>
        </label>
      </div>
      {showRAM && (
        <details>
          <summary>RAM display</summary>
          <label>
            MPI ranks{" "}
            <select
              value={processes}
              onChange={(event) => setProcesses(Number(event.target.value))}
            >
              {execution.ESTIMATION_PROCESS_COUNTS.map((ranks) => (
                <option key={ranks}>{ranks}</option>
              ))}
            </select>
          </label>
          <label>
            <input
              type="checkbox"
              checked={ramTotal}
              onChange={(event) => setRamTotal(event.target.checked)}
            />{" "}
            Total job estimate
          </label>
          {ram.error && <p role="alert">{ram.error}</p>}
        </details>
      )}
      {idFilter.error && (
        <p
          id="cluster-filter-help"
          className={idFilter.error ? "error" : "filter-help"}
          role={idFilter.error ? "alert" : undefined}
        >
          {idFilter.error}
        </p>
      )}
      {filters.length > 0 && (
        <p className="banner">
          Advanced filters: {describeFilters(filters)}.{" "}
          <a href="#advanced-search">Edit filters</a>{" "}
          <button onClick={clearFilters}>Clear advanced filters</button>
        </p>
      )}
      <p role="status">
        Showing {candidates.length} of {data.candidates.length} clusters.
      </p>
      {!candidates.length && <p>No clusters match your search.</p>}
      {live && (
        <>
          <div className="controls selection-controls">
            <button
              disabled={!candidates.length || busy}
              onClick={() =>
                setSelected(
                  new Set([...selected, ...candidates.map((c) => c.id)]),
                )
              }
            >
              Select all matching ({candidates.length})
            </button>
            {selectedIDs.length > 0 && (
              <button
                disabled={!selectedIDs.length}
                onClick={() => setSelected(new Set())}
              >
                Clear selection
              </button>
            )}
            {selectedIDs.length > 0 && (
              <span role="status">
                {selectedIDs.length} selected
                {outside > 0 && ` · ${outside} outside filters`}
              </span>
            )}
          </div>
          {selectedIDs.length > 0 && (
            <a className="primary-link" href="#/simulations/new?selection=1">
              Configure simulation
            </a>
          )}
        </>
      )}
      {view === "tiles" ? (
        <>
          <div className="candidate-grid">
            {candidates
              .slice(
                visiblePage * TILE_PAGE_SIZE,
                (visiblePage + 1) * TILE_PAGE_SIZE,
              )
              .map((c) => (
                <div
                  className={`candidate-tile ${selected.has(c.id) ? "selected" : ""}`}
                  key={c.id}
                >
                  {live && (
                    <label
                      className="tile-selection"
                      title={`Select cluster ${c.id}`}
                    >
                      <input
                        type="checkbox"
                        aria-label={`Select cluster ${c.id}`}
                        checked={selected.has(c.id)}
                        onChange={() => toggle(c.id)}
                      />
                    </label>
                  )}
                  <a
                    className="tile-entry"
                    href={`#/candidates/${c.id}`}
                    aria-label={`Open cluster ${c.id}`}
                  >
                    <strong className="tile-cluster">Cluster {c.id}</strong>
                  </a>
                  {diagramContent(c, true)}
                  {live && !index.diagrams.has(c.id) && (
                    <button
                      disabled={
                        busy || index.active.has(`${c.id}/diagram/candidate`)
                      }
                      onClick={() =>
                        action("tasks", { kind: "diagram", candidate: c.id })
                      }
                    >
                      Generate diagram
                    </button>
                  )}
                  <span className="tile-representative">
                    Representative CID <PubChemLink cid={c.cid} />
                  </span>
                  {c.task_summary?.latestPreparation && (
                    <span className="tile-status">{preparationLabel(c)}</span>
                  )}
                </div>
              ))}
          </div>
          {candidates.length > 0 && (
            <nav className="controls" aria-label="Candidate pages">
              <button
                disabled={visiblePage === 0}
                onClick={() => {
                  setPage(visiblePage - 1);
                  window.scrollTo(0, 0);
                }}
              >
                Previous
              </button>
              <span role="status">
                Page {visiblePage + 1} of {lastPage + 1}
              </span>
              <button
                disabled={visiblePage === lastPage}
                onClick={() => {
                  setPage(visiblePage + 1);
                  window.scrollTo(0, 0);
                }}
              >
                Next
              </button>
            </nav>
          )}
        </>
      ) : (
        <>
          <Suspense fallback={<p role="status">Loading rows…</p>}>
            <CandidateGrid
              candidates={candidates}
              data={data}
              busy={busy}
              action={action}
              selected={selected}
              onSelection={(visibleSelection) =>
                setSelected((previous) => {
                  const currentMatches = new Set(
                    candidates.map((candidate) => candidate.id),
                  );
                  return new Set(
                    [...previous]
                      .filter((id) => !currentMatches.has(id))
                      .concat([...visibleSelection]),
                  );
                })
              }
              sort={sort}
              direction={direction}
              onSort={(field, nextDirection) => {
                setPage(0);
                setSort(field);
                setDirection(nextDirection);
              }}
              diagrams={index.diagrams}
              latestDiagram={index.latestDiagram}
              prepared={index.prepared}
              active={index.active}
              onRun={(candidate, system) => {
                location.hash = `/simulations/new?candidate=${candidate}&system=${system}`;
              }}
            />
          </Suspense>
        </>
      )}
    </>
  );
}

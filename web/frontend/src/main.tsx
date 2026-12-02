import type { ReactElement } from "react";
import * as execution from "./execution";
import React, { useState, useEffect, useMemo } from "react";
import { createRoot } from "react-dom/client";
import { read, post, Data, Action, Task } from "./data";
import { withTaskFields } from "./candidateResults";
import { AdvancedSearch } from "./AdvancedSearch";
import { Filter } from "./filters";
import { CandidateBrowser } from "./CandidateBrowser";
import { CandidateDetail } from "./CandidateDetail";
import { QueueView } from "./QueueView";
import { BenchmarkComparison } from "./WorkflowComparison";
import { TaskHistory } from "./TaskHistory";
import "./style.css";
function App(): ReactElement {
  const [ramProcesses, setRamProcesses] = useState<number | null>(null);
  const [data, setData] = useState<Data | null>(null),
    [error, setError] = useState(""),
    [notice, setNotice] = useState(""),
    [hash, setHash] = useState(location.hash.slice(1)),
    [busy, setBusy] = useState(false),
    [filters, setFilters] = useState<Filter[]>([]);
  const refresh = async () => {
    try {
      setData(await read());
      setError("");
    } catch (e) {
      setError(String(e));
    }
  };
  useEffect(() => {
    void refresh();
    const update = () => setHash(location.hash.slice(1));
    window.addEventListener("hashchange", update);
    return () => window.removeEventListener("hashchange", update);
  }, []);
  const action = async (path: string, body?: Action) => {
    setBusy(true);
    setNotice("");
    try {
      const result = await post<Task | Task[] | null>(path, body);
      if (Array.isArray(result)) {
        setNotice(
          `${result.length} diagram tasks queued. Open All tasks to view progress; use Refresh to update.`,
        );
      } else if (result?.kind) {
        setNotice(
          `${result.kind === "diagram" ? "Diagram" : result.kind === "prepare" ? "Preparation" : "QE"} task ${result.status}. Use Refresh to update progress.`,
        );
      } else {
        setNotice("Stop requested. Use Refresh to update task status.");
      }
      await refresh();
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(false);
    }
  };
  const browsingData = useMemo(
    () =>
      data
        ? {
            ...data,
            candidates: withTaskFields(
              data.candidates,
              data.tasks,
              ramProcesses ??
                (data.queue?.runtimes.execution?.mode === execution.SLURM_MODE
                  ? execution.DEFAULT_SLURM_PROCESSES
                  : execution.DEFAULT_LOCAL_PROCESSES),
              data.queue?.runtimes.execution?.mode === execution.SLURM_MODE,
            ),
          }
        : null,
    [data, ramProcesses],
  );
  const candidate =
    data &&
    (hash === "tfa"
      ? data.reference
      : data.candidates.find((c) => `candidate/${c.id}` === hash));
  return (
    <>
      <header>
        <a href="#">PFAS / Candidate dashboard</a>
        <nav>
          <a href="#">Candidates</a>
          <a href="#advanced-search">Advanced search</a>
          <a href="#tfa">TFA reference</a>
          {data?.pf4_reference && <a href="#pf4">PF4 benchmark</a>}
          <a href="#tasks">All tasks</a>
          {data?.mode === "live" && <a href="#queue">Job queue</a>}
          <button disabled={busy} onClick={refresh}>
            Refresh
          </button>
        </nav>
      </header>
      <main
        aria-busy={busy}
        className={
          candidate
            ? "candidate-detail-page"
            : !["tasks", "advanced-search", "queue"].includes(hash)
              ? "candidate-page"
              : undefined
        }
      >
        {error && (
          <p role="alert" className="error">
            {error}
          </p>
        )}
        {notice && (
          <p role="status" className="banner">
            {notice}
          </p>
        )}
        {!data ? (
          <p>Loading candidates…</p>
        ) : (
          <>
            <p className="banner">
              {data.mode === "live"
                ? data.queue?.runtimes.execution?.mode === execution.SLURM_MODE
                  ? "PACE / Slurm · Preparation uses this allocation; QE uses separate jobs"
                  : "Local live dashboard · Native jobs serial; container jobs follow queue limits"
                : `Read-only snapshot · Exported ${data.timestamp}`}
            </p>
            <label>
              RAM display ·{" "}
              {data.queue?.runtimes.execution?.mode === execution.SLURM_MODE
                ? "total job estimate"
                : "maximum per process"}{" "}
              <select
                aria-label="RAM process count"
                value={
                  ramProcesses ??
                  (data.queue?.runtimes.execution?.mode === execution.SLURM_MODE
                    ? execution.DEFAULT_SLURM_PROCESSES
                    : execution.DEFAULT_LOCAL_PROCESSES)
                }
                onChange={(e) => setRamProcesses(Number(e.target.value))}
              >
                {execution.ESTIMATION_PROCESS_COUNTS.map((n) => (
                  <option key={n} value={n}>
                    {n} MPI processes
                  </option>
                ))}
              </select>
              {data.queue?.runtimes.execution?.mode === execution.SLURM_MODE &&
                " · ≤ marks a bound derived from maximum per-process RAM × process count"}
            </label>
            {data.mode === "snapshot" && (
              <p>
                To generate diagrams, prepare inputs, or run QE locally:{" "}
                <code>
                  uv run --no-default-groups --group web --group preparation
                  python -m dashboard
                </code>{" "}
                from the repository. See{" "}
                <a href="https://github.com/Human-Augment-Analytics/pfas-environment-cleanup">
                  repository documentation
                </a>
                .
              </p>
            )}
            {candidate ? (
              <CandidateDetail
                key={candidate.id}
                candidate={candidate}
                tasks={data.tasks.filter(
                  (t) =>
                    t.candidate === candidate.id ||
                    (candidate.id === "tfa" &&
                      t.kind === "prepare" &&
                      t.status === "succeeded" &&
                      Boolean(t.artifacts["tfa.in"])),
                )}
                live={data.mode === "live"}
                runtimes={data.queue?.runtimes}
                engines={data.queue?.engines}
                versions={data.input_versions}
                presets={data.calculation_presets}
                catalog={data.calculation_catalog}
                action={action}
              />
            ) : hash === "pf4" && data.pf4_reference ? (
              <BenchmarkComparison benchmark={data.pf4_reference} />
            ) : hash === "queue" && data.mode === "live" ? (
              <QueueView />
            ) : hash === "tasks" ? (
              <TaskHistory
                tasks={data.tasks}
                live={data.mode === "live"}
                action={action}
              />
            ) : hash === "advanced-search" ? (
              <AdvancedSearch
                candidates={browsingData!.candidates}
                filters={filters}
                apply={(next) => {
                  setFilters(next);
                  location.hash = "";
                }}
              />
            ) : null}
            <div
              hidden={
                Boolean(candidate) ||
                hash === "tasks" ||
                hash === "pf4" ||
                (hash === "queue" && data.mode === "live") ||
                hash === "advanced-search"
              }
            >
              <CandidateBrowser
                data={browsingData!}
                busy={busy}
                action={action}
                filters={filters}
                clearFilters={() => setFilters([])}
                refresh={refresh}
              />
            </div>
          </>
        )}
      </main>
    </>
  );
}
createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>,
);

import { lazy, Suspense, useEffect, useState } from "react";
import type { Data, Task } from "./data";
import { JOB_PAGE_SIZE, live, useRead } from "./readModel";
import type { JobPage } from "./readModel";
import { WorkflowComparison } from "./WorkflowComparison";
import type { Workflow } from "./workflowData";
import { TaskHistory } from "./TaskHistory";
import { post } from "./data";

const Queue = lazy(() =>
  import("./QueueView").then((module) => ({ default: module.QueueView })),
);
const WorkflowActions = lazy(() =>
  import("./WorkflowPanel").then((module) => ({
    default: module.WorkflowPanel,
  })),
);
const ACTIVE_POLL_MS = 3_000;
const IDLE_POLL_MS = 30_000;

export function WorkflowRecord({
  id,
  deferred = false,
  monitor = false,
}: {
  id: string;
  deferred?: boolean;
  monitor?: boolean;
}) {
  const [open, setOpen] = useState(!deferred);
  const [revision, setRevision] = useState(0);
  const [problem, setProblem] = useState("");
  const capabilities = useRead<Data>(
    open && monitor ? "simulations/capabilities" : null,
  );
  const { value, error } = useRead<Workflow>(
    open && !monitor ? "workflows/" + id : null,
    revision,
  );
  if (!open)
    return <button onClick={() => setOpen(true)}>Load comparison</button>;
  if (monitor) {
    const catalog = capabilities.value?.calculation_catalog;
    const presets = capabilities.value?.calculation_presets;
    return catalog && presets ? (
      <Suspense fallback={<p>Loading workflow actions…</p>}>
        <WorkflowActions
          candidate=""
          presets={presets}
          catalog={catalog}
          monitor
          initialWorkflow={id}
        />
      </Suspense>
    ) : (
      <p>{capabilities.error ?? "Loading workflow actions…"}</p>
    );
  }
  return value ? (
    <>
      {problem && <p role="alert">{problem}</p>}
      <WorkflowComparison
        result={value}
        cancel={(task) => {
          void post(`tasks/${task}/stop`).then(
            () => setRevision((previous) => previous + 1),
            (failure) => setProblem(String(failure)),
          );
        }}
      />
    </>
  ) : (
    <p role={error ? "alert" : "status"}>{error ?? "Loading workflow…"}</p>
  );
}

function Attempt({ id }: { id: string }) {
  const [revision, setRevision] = useState(0);
  const [error, setError] = useState("");
  const task = useRead<Task>("tasks/" + id, revision);
  return task.value ? (
    <>
      {error && <p role="alert">{error}</p>}
      <TaskHistory
        tasks={[task.value]}
        live={live}
        action={async (path, body) => {
          try {
            await post(path, body);
            setRevision((previous) => previous + 1);
          } catch (failure) {
            setError(String(failure));
          }
        }}
      />
    </>
  ) : (
    <p>{task.error ?? "Loading attempt…"}</p>
  );
}

function WorkflowGroup({
  id,
  rows,
}: {
  id: string;
  rows: JobPage["workflows"];
}) {
  const { value, error } = useRead<{ workflows: string[] }>(
    `workflow-groups/${id}`,
  );
  const [selected, select] = useState<string | null>(null);
  return (
    <section className="detail-section">
      <h2>Workflow group {id.slice(0, 8)}</h2>
      {error && <p role="alert">{error}</p>}
      {value?.workflows.map((identifier) => {
        const row = rows.find((item) => item.id === identifier);
        return (
          <section key={identifier}>
            <button
              aria-expanded={selected === identifier}
              onClick={() =>
                select(selected === identifier ? null : identifier)
              }
            >
              {row
                ? `Cluster ${row.candidate} · ${row.finished}/${row.total} finished · ${row.accepted} accepted`
                : `Workflow ${identifier.slice(0, 8)}`}
            </button>
            {selected === identifier && (
              <WorkflowRecord id={identifier} monitor />
            )}
          </section>
        );
      })}
    </section>
  );
}

export default function JobsPage({
  tab,
  workflow,
  task,
  group,
}: {
  task?: string | null;
  group?: string | null;
  tab: string | null;
  workflow: string | null;
}) {
  const [offset, setOffset] = useState(0);
  const [poll, setPoll] = useState(0);
  const [expanded, setExpanded] = useState<string | null>(
    workflow ?? task ?? null,
  );
  const [activeOnly, setActiveOnly] = useState(live && tab !== "other");
  const monitor = live && tab !== "queue" && activeOnly;
  const status = useRead<{ active: number; revision: string }>(
    monitor ? "jobs/status" : null,
    poll,
  );
  const { value, error } = useRead<JobPage>(
    tab === "queue" && live
      ? null
      : `jobs?offset=${offset}&active=${activeOnly}`,
    status.value?.revision,
  );
  const isActive = Boolean(status.value?.active);
  useEffect(() => {
    if (!monitor) return;
    const refresh = () => {
      if (!document.hidden) setPoll((previous) => previous + 1);
    };
    const timer = window.setInterval(
      refresh,
      isActive ? ACTIVE_POLL_MS : IDLE_POLL_MS,
    );
    document.addEventListener("visibilitychange", refresh);
    window.addEventListener("focus", refresh);
    return () => {
      window.clearInterval(timer);
      document.removeEventListener("visibilitychange", refresh);
      window.removeEventListener("focus", refresh);
    };
  }, [monitor, isActive]);
  const workflows = tab !== "other";
  const count = workflows ? value?.workflows.length : value?.tasks.length;
  return (
    <>
      <h1>Jobs</h1>
      <nav className="controls" aria-label="Job sections">
        <a href="#/jobs">Workflows</a>
        <a href="#/jobs?tab=other">Other jobs</a>
        {live && <a href="#/jobs?tab=queue">Queue &amp; allocations</a>}
      </nav>
      {tab === "queue" && live ? (
        <Suspense fallback={<p>Loading queue controls…</p>}>
          <Queue />
        </Suspense>
      ) : (
        <>
          {live && (
            <label>
              <input
                type="checkbox"
                checked={activeOnly}
                onChange={(event) => {
                  setOffset(0);
                  setActiveOnly(event.target.checked);
                }}
              />{" "}
              Monitor active attempts
            </label>
          )}
          {monitor && status.value && (
            <p role="status">{status.value.active} active attempts</p>
          )}
          {error && <p role="alert">{error}</p>}
          {!value && !error && <p role="status">Loading jobs…</p>}
          {group && live && (
            <WorkflowGroup id={group} rows={value?.workflows ?? []} />
          )}
          {task &&
            expanded === task &&
            !value?.tasks.some((item) => item.id === task) && (
              <Attempt id={task} />
            )}
          {workflow &&
            !value?.workflows.some((item) => item.id === workflow) && (
              <WorkflowRecord id={workflow} monitor={live} />
            )}
          {value && (
            <>
              {!count && (
                <p>No {workflows ? "workflows" : "attempts"} on this page.</p>
              )}
              {workflows
                ? value.workflows.map((item) => (
                    <section className="detail-section" key={item.id}>
                      <button
                        aria-expanded={expanded === item.id}
                        onClick={() =>
                          setExpanded(expanded === item.id ? null : item.id)
                        }
                      >
                        Cluster {item.candidate} ·{" "}
                        {item.objective.replace(/_/g, " ")} · {item.finished}/
                        {item.total} finished · {item.accepted} accepted
                        {item.target && ` · ${item.target}`}
                        {item.group_id &&
                          ` · Group ${item.group_id.slice(0, 8)}`}
                      </button>
                      {item.group_id && (
                        <a href={`#/jobs?group=${item.group_id}`}>Open group</a>
                      )}
                      {expanded === item.id && (
                        <WorkflowRecord id={item.id} monitor={live} />
                      )}
                    </section>
                  ))
                : value.tasks.map((task) => (
                    <section className="detail-section" key={task.id}>
                      <button
                        aria-expanded={expanded === task.id}
                        onClick={() =>
                          setExpanded(expanded === task.id ? null : task.id)
                        }
                      >
                        {task.candidate} · {task.kind} · {task.system} ·{" "}
                        {task.status}
                        {task.accepted != null &&
                          (task.accepted
                            ? " · Scientifically accepted"
                            : " · Scientifically rejected")}
                      </button>
                      {expanded === task.id && <Attempt id={task.id} />}
                    </section>
                  ))}
              <nav className="controls" aria-label="Job pages">
                <button
                  disabled={!offset}
                  onClick={() => setOffset(offset - JOB_PAGE_SIZE)}
                >
                  Previous
                </button>
                <span>Page {offset / JOB_PAGE_SIZE + 1}</span>
                <button
                  disabled={count !== JOB_PAGE_SIZE}
                  onClick={() => setOffset(offset + JOB_PAGE_SIZE)}
                >
                  Next
                </button>
              </nav>
            </>
          )}
        </>
      )}
    </>
  );
}

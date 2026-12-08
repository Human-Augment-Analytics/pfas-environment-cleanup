import { lazy, Suspense, useState } from "react";
import type { Action, Candidate, Task } from "./data";
import { post } from "./api/transport";
import { PubChemLink } from "./PubChemLink";
import { live, useRead } from "./readModel";
import { ComparisonTable } from "./WorkflowComparison";
import type { ComparisonRow } from "./WorkflowComparison";
import * as workflow from "./workflowData";

type ResultGroup = {
  key: string;
  source?: string;
  system: string;
  objective: workflow.Objective;
  geometry_hash: string;
  spins: Record<string, workflow.Spin>;
  pose?: string;
  rows: (Omit<ComparisonRow, "label"> & { workflow: string; preset: string })[];
};

const Geometry = lazy(() =>
  import("./GeometryViewer").then((module) => ({
    default: module.GeometryViewer,
  })),
);
const History = lazy(() =>
  import("./TaskHistory").then((module) => ({ default: module.TaskHistory })),
);

export default function DetailPage({ id }: { id: string }) {
  const [tab, setTab] = useState("Structure");
  const [geometry, setGeometry] = useState<"prepared" | "optimized" | null>(
    null,
  );
  const [revision, setRevision] = useState(0);
  const [message, setMessage] = useState("");
  const path = "candidates/" + encodeURIComponent(id);
  const identity = useRead<Candidate>(path);
  const history = useRead<Task[]>(
    tab === "History" ? path + "/history" : null,
    revision,
  );
  const assets = useRead<Task[]>(path + "/structure", revision);
  const results = useRead<ResultGroup[]>(
    live && tab === "Results" ? path + "/results" : null,
  );
  const tasks = history.value ?? [];
  const diagram = assets.value?.find((task) => task.artifacts["diagram.png"])
    ?.artifacts["diagram.png"];
  const prepared = assets.value?.find(
    (task) => task.kind === "prepare" && task.status === "succeeded",
  );
  const optimized = assets.value?.find((task) => task.kind === "optimized");
  const selectedAttempt = geometry === "optimized" ? optimized : prepared;
  const structure = useRead<Task>(
    geometry && selectedAttempt ? `tasks/${selectedAttempt.id}` : null,
  );
  const candidate = identity.value;
  async function action(endpoint: string, body?: Action) {
    try {
      await post(endpoint, body);
      setRevision((previous) => previous + 1);
      setMessage("Request accepted. Follow progress in Jobs.");
    } catch (failure) {
      setMessage(String(failure));
    }
  }
  if (!candidate)
    return (
      <p role={identity.error ? "alert" : "status"}>
        {identity.error ?? "Loading representative…"}
      </p>
    );
  return (
    <>
      <a href="#/candidates">Candidates</a>
      <div className="page-heading">
        <h1>
          {id === "tfa" ? "Shared neutral TFA reference" : `Cluster ${id}`}
        </h1>
        {live && (
          <a
            className="primary-link"
            href={`#/simulations/new?candidate=${id}`}
          >
            Configure simulation
          </a>
        )}
      </div>
      <div className="overview-panels">
        <section className="detail-section">
          {diagram ? (
            <img
              className="diagram"
              src={diagram}
              alt={`Representative molecule for ${id}`}
            />
          ) : (
            <p>
              {assets.value
                ? "Diagram has not been generated."
                : "Loading diagram…"}
            </p>
          )}
          {live && !diagram && (
            <button
              onClick={() =>
                action("tasks", { kind: "diagram", candidate: id })
              }
            >
              Generate diagram
            </button>
          )}
        </section>
        <section className="detail-section">
          <h2>Representative</h2>
          <p>
            CID <PubChemLink cid={candidate.cid} />
          </p>
          <p>
            <code>{candidate.smiles}</code>
          </p>
          <details>
            <summary>Cluster averages and descriptors</summary>
            <dl>
              {Object.entries(candidate.fields)
                .filter(([key]) => !key.startsWith("medoid_"))
                .map(([key, value]) => (
                  <div key={key}>
                    <dt>{key}</dt>
                    <dd>{value}</dd>
                  </div>
                ))}
            </dl>
          </details>
        </section>
      </div>
      {message && <p role="status">{message}</p>}
      {assets.error && <p role="alert">{assets.error}</p>}
      {history.error && <p role="alert">{history.error}</p>}
      <div className="controls" aria-label="Candidate sections">
        {["Structure", "Results", "History"].map((name) => (
          <button
            key={name}
            aria-pressed={tab === name}
            onClick={() => setTab(name)}
          >
            {name}
          </button>
        ))}
      </div>
      {tab === "Structure" && (prepared || optimized) && (
        <section>
          {prepared && (
            <button
              onClick={() =>
                setGeometry(geometry === "prepared" ? null : "prepared")
              }
              aria-expanded={geometry === "prepared"}
            >
              Prepared 3D geometry
            </button>
          )}
          {optimized && (
            <button
              onClick={() =>
                setGeometry(geometry === "optimized" ? null : "optimized")
              }
              aria-expanded={geometry === "optimized"}
            >
              Accepted optimized geometry
            </button>
          )}
          {geometry && (
            <Suspense fallback={<p>Loading viewer…</p>}>
              {structure.value?.geometries ? (
                <Geometry
                  key={geometry}
                  optimization={geometry === "optimized"}
                  geometries={
                    id === "tfa"
                      ? Object.fromEntries(
                          Object.entries(structure.value.geometries).filter(
                            ([name]) => name === "tfa",
                          ),
                        )
                      : structure.value.geometries
                  }
                />
              ) : (
                <p>{structure.error ?? "Loading geometry…"}</p>
              )}
            </Suspense>
          )}
          <ul>
            {Object.entries(
              (selectedAttempt ?? prepared ?? optimized)?.artifacts ?? {},
            )
              .filter(([name]) => name.endsWith(".in") || name.endsWith(".xyz"))
              .map(([name, url]) => (
                <li key={name}>
                  <a href={url} download>
                    {name}
                  </a>
                </li>
              ))}
          </ul>
        </section>
      )}
      {tab === "Results" && (
        <section>
          <h2>Scientific results</h2>
          {results.value?.map((group) => (
            <section className="detail-section" key={group.key}>
              <h3>
                {workflow.objectives[group.objective]} · {group.system}
                {group.pose && ` · ${group.pose}`}
              </h3>
              <ComparisonTable
                rows={group.rows.map((row) => ({
                  ...row,
                  label: workflow.protocolName(row.preset),
                  href: `#/jobs?workflow=${row.workflow}`,
                }))}
              />
              <details>
                <summary>Geometry and charge conditions</summary>
                <p>
                  Gas phase · <code>{group.geometry_hash}</code>
                </p>
                {Object.entries(group.spins).map(([leg, spin]) => (
                  <p key={leg}>
                    {leg} · charge {spin.charge} · multiplicity{" "}
                    {spin.multiplicity}
                  </p>
                ))}
              </details>
            </section>
          ))}
          {results.error && <p role="alert">{results.error}</p>}
          {!results.error && !results.value?.length && (
            <p>
              {live && !results.value
                ? "Loading comparisons…"
                : "No accepted molecular comparisons available."}
            </p>
          )}
        </section>
      )}
      {tab === "History" && (
        <Suspense fallback={<p>Loading history…</p>}>
          <History tasks={tasks} live={live} action={action} />
        </Suspense>
      )}
    </>
  );
}

import { useEffect, useRef, useState } from "react";
import type { Data } from "../../data";
import { live, useRead } from "../../readModel";
import type { Catalog } from "../../workflowData";
import { environmentLink } from "./CapabilityHelp";
import styles from "./EnvironmentPage.module.css";

const sections = [
  ["targets", "Execution targets"],
  ["engines", "Engines and operations"],
  ["configuration", "Configuration"],
  ["verification", "Verification evidence"],
] as const;
const configuration =
  '[local.xtb]\nexecutable = "/absolute/path/to/xtb"\nversion = "installed version"\noperations = ["single_point", "optimization"]\nsmoke_evidence = "Record the completed smoke test here"';

function ConfigurationExample(): JSX.Element {
  const [feedback, setFeedback] = useState("");
  async function copy(): Promise<void> {
    try {
      await navigator.clipboard.writeText(configuration);
      setFeedback("Configuration copied.");
    } catch {
      setFeedback(
        "Clipboard unavailable. Select the configuration text to copy it.",
      );
    }
  }
  return (
    <>
      <p>
        Set <code>PFAS_ENGINE_RUNTIMES</code> to the path of your runtime TOML
        file. Set the executable path, installed version, and operations
        verified on each target.
      </p>
      <pre>
        <code>{configuration}</code>
      </pre>
      <button type="button" onClick={() => void copy()}>
        Copy configuration example
      </button>
      <span className={styles.feedback} role="status">
        {feedback}
      </span>
    </>
  );
}

function RuntimeTable({
  target,
  entries,
}: {
  target: string;
  entries: Catalog[string];
}): JSX.Element {
  return (
    <div className={styles.tableScroll}>
      <table>
        <caption>Calculation engines on {target}</caption>
        <thead>
          <tr>
            <th scope="col">Engine</th>
            <th scope="col">Status</th>
            <th scope="col">Operations</th>
          </tr>
        </thead>
        <tbody>
          {Object.entries(entries).map(([engine, runtime]) => (
            <tr key={engine}>
              <th scope="row">
                <a href={environmentLink(target, engine)}>
                  <code>{engine}</code>
                </a>
              </th>
              <td>
                {runtime.available ? "Available" : "Unavailable"}
                {runtime.version && (
                  <>
                    {" "}
                    · configured version <code>{runtime.version}</code>
                  </>
                )}
              </td>
              <td>
                {runtime.implemented_operations.map((operation) => (
                  <div key={operation}>
                    <code>{operation}</code>
                    {runtime.operation_status?.[operation]?.available &&
                      " · Verified"}
                  </div>
                ))}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function RuntimeDiagnostics({ catalog }: { catalog: Catalog }): JSX.Element {
  return (
    <>
      {Object.entries(catalog).map(([target, entries]) => (
        <section key={target}>
          <h3 id={target} tabIndex={-1}>
            <code>{target}</code>
          </h3>
          <RuntimeTable target={target} entries={entries} />
          {Object.entries(entries).map(([engine, runtime]) => (
            <div key={engine} className={styles.runtime}>
              <h4 id={target + "-" + engine} tabIndex={-1}>
                <code>{engine}</code>
              </h4>
              <p>
                {runtime.message ??
                  (runtime.available
                    ? "Runtime available."
                    : "Runtime unavailable on this target.")}
              </p>
              <details>
                <summary>Diagnostics and recorded evidence</summary>
                <ul>
                  {Object.entries(runtime.operation_status ?? {}).map(
                    ([operation, status]) => (
                      <li key={operation}>
                        <code>{operation}</code> ·{" "}
                        {status.available
                          ? "Verified"
                          : (status.message ?? "Unavailable")}
                      </li>
                    ),
                  )}
                </ul>
                {runtime.bounded_search_status?.message && (
                  <p>{runtime.bounded_search_status.message}</p>
                )}
                <p>
                  {runtime.smoke_evidence ??
                    "No engine smoke evidence was reported."}
                </p>
                {runtime.bounded_search_smoke_evidence && (
                  <p>{runtime.bounded_search_smoke_evidence}</p>
                )}
                <a href="#/environment?section=configuration">
                  Configuration example
                </a>
              </details>
            </div>
          ))}
        </section>
      ))}
    </>
  );
}

export default function EnvironmentPage({
  search,
}: {
  search: string;
}): JSX.Element {
  const { value, error } = useRead<Data>(
    live ? "simulations/capabilities" : null,
  );
  const documentContent = useRef<HTMLDivElement>(null);
  const params = new URLSearchParams(search);
  const target = params.get("target");
  const engine = params.get("engine");
  const section = target
    ? engine
      ? target + "-" + engine
      : target
    : params.get("section");

  useEffect(() => {
    if (!section) return;
    const heading = document.getElementById(section);
    if (!heading || !documentContent.current?.contains(heading)) return;
    heading.focus({ preventScroll: true });
    heading.scrollIntoView({ block: "start" });
  }, [section, value]);

  return (
    <div className={styles.layout}>
      <nav className={styles.sidebar} aria-label="Environment sections">
        {sections.map(([id, label]) => (
          <a
            key={id}
            aria-current={section === id ? "location" : undefined}
            href={`#/environment?section=${id}`}
          >
            {label}
          </a>
        ))}
      </nav>
      <div className={styles.content} ref={documentContent}>
        <h1>Environment</h1>
        <p>
          Computational targets, calculation engines, and the evidence used to
          verify their runtimes. Configured versions are operator declarations;
          observed versions are available in job reproducibility metadata. A
          missing login-node executable does not establish compute-node absence.
          This page never allocates compute resources.
        </p>
        {!live && (
          <p role="status">
            Read-only snapshot. Runtime diagnostics were not recorded in this
            export.
          </p>
        )}
        {error && <p role="alert">{error}</p>}
        {live && !value && !error && (
          <p role="status">Loading runtime diagnostics…</p>
        )}
        <section>
          <h2 id="targets" tabIndex={-1}>
            Execution targets
          </h2>
          {value?.queue && (
            <p>
              Active mode{" "}
              <strong>
                {value.queue.runtimes.execution?.mode === "slurm"
                  ? "PACE / Slurm"
                  : "Local"}
              </strong>
            </p>
          )}
          {value?.calculation_catalog && (
            <ul>
              {Object.keys(value.calculation_catalog).map((name) => (
                <li key={name}>
                  <a href={environmentLink(name)}>
                    <code>{name}</code>
                  </a>
                </li>
              ))}
            </ul>
          )}
        </section>
        <section>
          <h2 id="engines" tabIndex={-1}>
            Engines and operations
          </h2>
          {value?.calculation_catalog && (
            <RuntimeDiagnostics catalog={value.calculation_catalog} />
          )}
        </section>
        <section>
          <h2 id="configuration" tabIndex={-1}>
            Configuration
          </h2>
          <ConfigurationExample />
        </section>
        <section>
          <h2 id="verification" tabIndex={-1}>
            Verification evidence
          </h2>
          <p>
            Expand an engine’s diagnostics to inspect its recorded smoke tests
            and verified operations. Record evidence for the same executable,
            version, and execution target that the dashboard will use.
          </p>
        </section>
      </div>
    </div>
  );
}

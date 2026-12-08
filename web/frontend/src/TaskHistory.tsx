import { RecipeDetails } from "./features/jobs/RecipeDetails";
import { Task, Action } from "./data";
import { OptimizationDetails } from "./OptimizationDetails";
export function TaskHistory({
  tasks,
  live,
  action,
}: {
  tasks: Task[];
  live: boolean;
  action: (path: string, body?: Action) => Promise<void>;
}) {
  return (
    <section>
      <h2>Task history</h2>
      {!tasks.length && <p>No attempts yet.</p>}
      {tasks.map((t) => (
        <article key={t.id} className="attempt">
          <a
            href={t.candidate === "tfa" ? "#tfa" : `#candidate/${t.candidate}`}
          >
            {t.candidate === "tfa" ? "TFA" : `Cluster ${t.candidate}`}
          </a>
          {" · "}
          <strong>
            {t.kind} · {t.system} · {t.status}
          </strong>
          <p>
            Task ID: <code>{t.id}</code>
          </p>
          <p>
            {t.created}{" "}
            {t.elapsed_seconds !== undefined &&
              `· ${t.elapsed_seconds.toFixed(1)} seconds`}{" "}
            {t.exit_code !== undefined && `· exit ${t.exit_code}`}
          </p>
          {t.version && (
            <p>
              {t.version} · {t.processes} processes
            </p>
          )}
          {t.ram_estimate && (
            <p>
              Est RAM:{" "}
              {t.ram_estimate.per_process
                ? `${t.ram_estimate.per_process.value} ${t.ram_estimate.per_process.unit} max per process (${t.processes} processes)${t.ram_estimate.total ? ` · ${t.ram_estimate.total.value} ${t.ram_estimate.total.unit} total` : " · total unavailable"}`
                : "unavailable"}
            </p>
          )}
          {t.runtime && (
            <p>
              {t.runtime} ·{" "}
              {t.resources?.hard_memory_limit
                ? `${((t.resources?.memory_bytes || 0) / 1024 ** 3).toFixed(2)} GiB hard cap`
                : t.target === "slurm"
                  ? "Slurm job reservation"
                  : "No separate task memory cap"}
              {t.usage &&
                ` · ${(t.usage.peak_memory_bytes / 1024 ** 2).toFixed(1)} MiB measured peak (${t.usage.measurement})`}
            </p>
          )}
          {t.scheduler && (
            <p>
              Slurm {t.scheduler.job_id || "submission unresolved"} ·{" "}
              {t.stop_requested
                ? "Canceling"
                : t.scheduler.state === "PENDING"
                  ? "Waiting for resources"
                  : t.scheduler.state}{" "}
              · {t.scheduler.reason}
            </p>
          )}
          {t.error && <p className="error">{t.error}</p>}
          {t.command && <code>{JSON.stringify(t.command)}</code>}
          {live && <RecipeDetails id={t.id} />}
          {t.evidence && (
            <p>
              Energy: {t.evidence.energy_ry ?? "unavailable"} Ry (
              {t.evidence.provisional ? "provisional" : "confirmed"}). JOB DONE:{" "}
              {String(t.evidence.job_done)} · SCF convergence:{" "}
              {String(t.evidence.scf_converged)} · Relaxation complete:{" "}
              {String(t.evidence.relaxation_completed)}
            </p>
          )}
          {t.chemistry && (
            <p>
              {t.chemistry.engine} {t.chemistry.version} ·{" "}
              {t.chemistry.operation} · {t.chemistry.protocol}
            </p>
          )}
          {t.scientific_result && (
            <p>
              Scientific result{" "}
              {t.scientific_result.accepted ? "accepted" : "unconfirmed"}
              {t.scientific_result.energy !== null &&
                ` · ${t.scientific_result.energy} ${t.scientific_result.energy_units}`}
              {t.scientific_result.reason && ` · ${t.scientific_result.reason}`}
            </p>
          )}
          {live && t.kind === "qe" && <OptimizationDetails task={t} />}
          {live && ["queued", "running"].includes(t.status) && (
            <button onClick={() => action(`tasks/${t.id}/stop`)}>Stop</button>
          )}
          {live &&
            ["failed", "canceled", "interrupted"].includes(t.status) &&
            !["qe", "estimate_ram", "chemistry"].includes(t.kind) && (
              <button
                onClick={() =>
                  action("tasks", {
                    kind: t.kind,
                    candidate: t.candidate,
                    system: t.system,
                    runtime: t.runtime || "native",
                    memory_gib:
                      (t.resources?.memory_bytes || 4 * 1024 ** 3) / 1024 ** 3,
                    timeout: t.resources?.timeout,
                  })
                }
              >
                Retry
              </button>
            )}
          {live &&
            ["qe", "estimate_ram", "chemistry"].includes(t.kind) &&
            !["queued", "running"].includes(t.status) && (
              <p>
                To retry, preview the current input and submit a new run below.
              </p>
            )}
          {Object.entries(t.artifacts).map(([name, url]) => (
            <a className="download" key={name} href={url} download>
              {name}
            </a>
          ))}
          {live && (
            <details>
              <summary>Bounded log tail</summary>
              <h3>stdout</h3>
              <pre>{t.stdout_tail || "No output yet."}</pre>
              <h3>stderr</h3>
              <pre>{t.stderr_tail || "No errors reported."}</pre>
            </details>
          )}
        </article>
      ))}
    </section>
  );
}

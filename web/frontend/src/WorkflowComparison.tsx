import * as workflow from "./workflowData";

const kibPerMib = 1024;
function amount(value: number | null | undefined, decimals = 3): string {
  return value == null ? "Unavailable" : value.toFixed(decimals);
}

export function BenchmarkComparison({
  benchmark,
}: {
  benchmark: workflow.Benchmark;
}) {
  return (
    <section className="detail-section">
      <h2>{benchmark.system} benchmark</h2>
      <p>
        Frozen gas-phase interaction energy. Predictive accuracy{" "}
        {benchmark.predictive_validation}.
      </p>
      <table>
        <thead>
          <tr>
            <th>Method</th>
            <th>kcal/mol</th>
            <th>Summed wall time (s)</th>
            <th>CPU-hours</th>
            <th>Peak RSS (MiB)</th>
          </tr>
        </thead>
        <tbody>
          {benchmark.triplets.map((method) => (
            <tr key={method.id}>
              <td>{method.method}</td>
              <td>{amount(method.energy_kcal_mol, 4)}</td>
              <td>{method.wall_seconds}</td>
              <td>{amount(method.cpu_hours, 6)}</td>
              <td>
                {amount(method.peak_rss_kib / kibPerMib, 2)} (
                {method.memory_scope})
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      <p>
        Spread {amount(benchmark.spread_kcal_mol, 4)} kcal/mol · ORCA used about{" "}
        {Math.round(benchmark.cpu_cost_ratio).toLocaleString()}× the xTB
        CPU-hours.
      </p>
      <h3>Published ensemble results</h3>
      <p>
        {benchmark.published.electronic_kcal_mol} kcal/mol electronic
        contribution · {benchmark.published.binding_free_energy_kcal_mol}{" "}
        kcal/mol binding free energy.
      </p>
      <p>
        {benchmark.published.methodology}.{" "}
        <a href={benchmark.published.doi}>Article and supporting information</a>
      </p>
      <p>
        Relaxed electronic binding energy is a separate quantity based on
        independently optimized geometries.
      </p>
      <details>
        <summary>Provenance</summary>
        <p>
          Starting coordinates SHA-256 <code>{benchmark.geometry_hash}</code>
        </p>
        {Object.entries(
          benchmark.geometry_hashes ?? { complex: benchmark.geometry_hash },
        ).map(([leg, digest]) => (
          <p key={leg}>
            {leg} SHA-256 <code>{digest}</code>
          </p>
        ))}
        <p>
          Sources <code>{benchmark.measurements}</code> and{" "}
          <code>{benchmark.provenance}</code>.
        </p>
        {benchmark.provenance_gaps?.map((gap) => (
          <p key={gap}>{gap}</p>
        ))}
      </details>
      <details>
        <summary>Historical attempts</summary>
        <table>
          <thead>
            <tr>
              <th>Method and leg</th>
              <th>Outcome</th>
              <th>Energy (Eh)</th>
              <th>Wall (s)</th>
              <th>CPU (s)</th>
              <th>Peak RSS (MiB)</th>
              <th>Slurm job</th>
            </tr>
          </thead>
          <tbody>
            {benchmark.attempts.map((attempt) => (
              <tr key={attempt.id}>
                <td>
                  {attempt.method} · {attempt.leg}
                </td>
                <td>{attempt.status}</td>
                <td>{amount(attempt.energy_eh, 8)}</td>
                <td>{amount(attempt.wall_s)}</td>
                <td>{amount(attempt.cpu_s)}</td>
                <td>
                  {attempt.peak_rss_kib == null
                    ? "Unavailable"
                    : `${amount(attempt.peak_rss_kib / kibPerMib)} (${attempt.measurement_scope})`}
                </td>
                <td>{attempt.job_id || "—"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </details>
    </section>
  );
}

function LegRow({
  name,
  leg,
  cancel,
}: {
  name: string;
  leg: workflow.Leg;
  cancel: (id: string) => void;
}) {
  const observed = leg.measurement;
  return (
    <tr>
      <th>{name}</th>
      <td>
        {leg.status} ·{" "}
        {leg.accepted
          ? "Accepted"
          : workflow.isActive(leg)
            ? "Pending"
            : "Rejected"}
        {leg.result?.converged === false && " · unconverged"}
        <div>{leg.result?.reason || leg.error}</div>
      </td>
      <td>
        {leg.result?.energy != null
          ? `${leg.result.energy} ${leg.result.energy_units}`
          : "Unavailable"}
      </td>
      <td>
        {amount(observed?.wall_seconds)}
        {observed?.wall_scope && <div>{observed.wall_scope}</div>}
        {observed?.scheduler_wait_seconds != null && (
          <div>Scheduler wait {amount(observed.scheduler_wait_seconds)} s</div>
        )}
      </td>
      <td>
        {amount(observed?.cpu_hours, 6)}
        {observed?.cpu_scope && <div>{observed.cpu_scope}</div>}
      </td>
      <td>
        {observed?.peak_rss_kib == null
          ? "Unavailable"
          : `${amount(observed.peak_rss_kib / kibPerMib)} (${observed.memory_scope})`}
      </td>
      <td>
        <a href={leg.artifacts["input.in"]}>Input</a>{" "}
        <a href={leg.artifacts["stdout.log"]}>Output</a>{" "}
        {leg.result?.coordinates && leg.artifacts[leg.result.coordinates] && (
          <a href={leg.artifacts[leg.result.coordinates]}>Coordinates</a>
        )}
        {workflow.isActive(leg) && (
          <button onClick={() => cancel(leg.task_id)}>Stop</button>
        )}
        <details>
          <summary>Provenance</summary>Task {leg.task_id} ·{" "}
          {leg.chemistry.version} · {leg.chemistry.protocol}
          <div>
            <code>{leg.chemistry.protocol_hash}</code>
          </div>
          <div>Attempts {leg.attempt_ids.join(", ")}</div>
          {leg.previous_attempts?.map((attempt) => (
            <div key={attempt.task_id}>
              <a href={attempt.artifacts["stdout.log"]}>{attempt.task_id}</a> ·{" "}
              {attempt.status} · {attempt.result?.reason || attempt.error}
              {attempt.measurement && (
                <div>
                  {amount(attempt.measurement.wall_seconds)} s ·{" "}
                  {amount(attempt.measurement.cpu_hours, 6)} CPU-hours
                </div>
              )}
            </div>
          ))}
          {leg.runtime_evidence && <div>{leg.runtime_evidence}</div>}
        </details>
      </td>
    </tr>
  );
}

function LegTable({
  legs,
  cancel,
}: {
  legs: Record<string, workflow.Leg>;
  cancel: (id: string) => void;
}) {
  return (
    <div className="workflow-table">
      <table>
        <thead>
          <tr>
            <th>Leg</th>
            <th>Acceptance</th>
            <th>Raw energy</th>
            <th>Wall (s)</th>
            <th>CPU-hours</th>
            <th>Peak RSS (MiB)</th>
            <th>Task</th>
          </tr>
        </thead>
        <tbody>
          {Object.entries(legs).map(([name, leg]) => (
            <LegRow key={name} name={name} leg={leg} cancel={cancel} />
          ))}
        </tbody>
      </table>
    </div>
  );
}

function MethodResults({
  methods,
  cancel,
}: {
  methods: workflow.MethodResult[];
  cancel: (id: string) => void;
}) {
  return methods.map((method) => (
    <div key={method.preset}>
      <h5>
        {method.preset} · {method.target}
      </h5>
      <p>
        {amount(method.energy_kcal_mol, 4)} kcal/mol ·{" "}
        {amount(method.wall_seconds)} s summed wall time ·{" "}
        {amount(method.cpu_hours, 6)} CPU-hours
      </p>
      <LegTable legs={method.legs} cancel={cancel} />
    </div>
  ));
}

export function WorkflowComparison({
  result,
  cancel,
}: {
  result: workflow.Workflow;
  cancel: (id: string) => void;
}) {
  const preparation = Object.values(result.preparation);
  const label = workflow.objectives[result.objective];
  return (
    <section className="detail-section">
      <h4>
        {label} {result.phase === "preparation" ? "preparation" : "results"}
      </h4>
      <p>
        {result.system} · Predictive accuracy {result.predictive_validation} ·
        elapsed workflow time {amount(result.elapsed_seconds)} s
      </p>
      {(result.total_wall_seconds != null ||
        result.total_cpu_hours != null) && (
        <p>
          All attempts · {amount(result.total_wall_seconds)} s summed wall time
          · {amount(result.total_cpu_hours, 6)} CPU-hours
        </p>
      )}
      {result.objective === workflow.poseScreen &&
        result.phase !== "preparation" && (
          <p>Poses ranked by frozen interaction energy in kcal/mol.</p>
        )}
      {result.spread_kcal_mol != null && (
        <p>
          Method spread {amount(result.spread_kcal_mol, 4)} kcal/mol
          {result.review_spread && " · review the protocol differences"}
        </p>
      )}
      {preparation.length > 0 && (
        <LegTable legs={result.preparation} cancel={cancel} />
      )}
      <MethodResults methods={result.methods} cancel={cancel} />
      {result.ranked_poses.length > 0 && (
        <ol>
          {result.ranked_poses.map(({ pose, energy_kcal_mol }) => (
            <li key={pose}>
              {pose} · {amount(energy_kcal_mol, 4)} kcal/mol
            </li>
          ))}
        </ol>
      )}
      {Object.entries(result.pose_groups).map(([pose, rows]) => (
        <div key={pose}>
          <h5>{pose}</h5>
          <MethodResults methods={rows} cancel={cancel} />
        </div>
      ))}
      <details>
        <summary>Starting geometry</summary>
        <code>{result.geometry_hash}</code>
      </details>
    </section>
  );
}

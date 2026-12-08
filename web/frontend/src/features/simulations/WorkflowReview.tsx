import * as workflow from "../../workflowData";

export function WorkflowReview({
  preview,
  submit,
}: {
  preview: workflow.Review;
  submit?: () => void;
}) {
  return (
    <section>
      <h4>Reviewed inputs</h4>
      {preview.system && (
        <p>
          {preview.system} · {preview.legs.length} jobs
        </p>
      )}
      {preview.geometry_hash && (
        <details>
          <summary>Starting pose and spin</summary>
          <p>
            SHA-256 <code>{preview.geometry_hash}</code>
          </p>
          {Object.entries(preview.spins ?? {}).map(([leg, spin]) => (
            <p key={leg}>
              {leg} · charge {spin.charge} · multiplicity {spin.multiplicity}
            </p>
          ))}
          {preview.starting_pose && (
            <pre>{JSON.stringify(preview.starting_pose, null, 2)}</pre>
          )}
        </details>
      )}
      {preview.energy_methods?.length > 0 && (
        <p>
          Energy protocols ·{" "}
          {preview.energy_methods
            .map((method) => workflow.protocolName(method.preset))
            .join(", ")}
        </p>
      )}
      {preview.estimated_compute_seconds != null && (
        <p>
          Estimated compute elapsed{" "}
          {preview.estimated_compute_seconds.toFixed(2)} s · concurrency{" "}
          {preview.concurrency}
        </p>
      )}
      {preview.legs.map((leg) => (
        <details key={leg.key}>
          <summary>
            {leg.label ?? leg.key} · {leg.target} · {leg.estimate.status}
          </summary>
          <p>
            {leg.resources.cpus} CPU ·{" "}
            {(leg.resources.memory_bytes / 1024 ** 3).toFixed(2)} GiB reserved ·{" "}
            {leg.resources.timeout ?? "No"} timeout (s)
            {!leg.resources.hard_memory_limit &&
              " · native RAM reservation is advisory"}
          </p>
          {Object.entries(leg.estimate).map(
            ([name, value]) =>
              value &&
              typeof value === "object" && (
                <p key={name}>
                  {name} median {value.median.toPrecision(4)} · range{" "}
                  {value.minimum.toPrecision(4)}–{value.maximum.toPrecision(4)}{" "}
                  · {value.count} attempts
                </p>
              ),
          )}
          {leg.estimate.memory_scope && (
            <p>Memory scope {leg.estimate.memory_scope}</p>
          )}
          <pre>{JSON.stringify(leg.resolved_settings, null, 2)}</pre>
          <pre>{leg.command.join(" ")}</pre>
          <pre>{leg.input}</pre>
          <p>
            Settings SHA-256 <code>{leg.settings_hash}</code>
          </p>
          {leg.input_hash && (
            <p>
              Input SHA-256 <code>{leg.input_hash}</code>
            </p>
          )}
          {leg.runtime_evidence && <p>{leg.runtime_evidence}</p>}
          {Object.entries(leg.engine_inputs ?? {}).map(([name, text]) => (
            <details key={name}>
              <summary>{name}</summary>
              <pre>{text}</pre>
            </details>
          ))}
        </details>
      ))}
      {submit && <button onClick={submit}>Submit reviewed workflow</button>}
    </section>
  );
}

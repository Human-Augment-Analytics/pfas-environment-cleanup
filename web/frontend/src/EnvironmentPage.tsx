import { CapabilityCatalog } from "./WorkflowPanel";
import type { Data } from "./data";
import { live, useRead } from "./readModel";

export default function EnvironmentPage() {
  const { value, error } = useRead<Data>(
    live ? "simulations/capabilities" : null,
  );
  return (
    <>
      <h1>Environment</h1>
      {!live && <p>Read-only snapshot</p>}
      {error && <p role="alert">{error}</p>}
      {live && !value && !error && (
        <p role="status">Loading runtime diagnostics…</p>
      )}
      {value?.queue && (
        <p>
          {value.queue.runtimes.execution?.mode === "slurm"
            ? "PACE / Slurm"
            : "Local"}
        </p>
      )}
      {value?.calculation_catalog && (
        <CapabilityCatalog catalog={value.calculation_catalog} />
      )}
    </>
  );
}

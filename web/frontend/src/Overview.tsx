import { live, useRead } from "./readModel";
import type { Overview as OverviewData } from "./readModel";

export default function Overview() {
  const { value, error } = useRead<OverviewData>("overview");
  return (
    <>
      <div className="page-heading">
        <h1>TFA adsorption research</h1>
        {live && (
          <a className="primary-link" href="#/simulations/new">
            New simulation
          </a>
        )}
      </div>
      {error && <p role="alert">{error}</p>}
      {!value && !error && <p role="status">Loading research overview…</p>}
      {value && (
        <div className="overview-panels">
          <section>
            <h2>Candidate library</h2>
            <a href="#/candidates">
              {value.candidate_count.toLocaleString()} candidate clusters
            </a>
          </section>
          <section>
            <h2>Environment</h2>
            <p>{value.environment}</p>
          </section>
          <section>
            <h2>Recent workflows</h2>
            {value.workflows.length ? (
              <ul>
                {value.workflows.map((workflow) => (
                  <li key={workflow.id}>
                    <a href={`#/jobs?workflow=${workflow.id}`}>
                      Cluster {workflow.candidate} ·{" "}
                      {workflow.objective.replace(/_/g, " ")}
                    </a>
                  </li>
                ))}
              </ul>
            ) : (
              <p>No workflows recorded.</p>
            )}
          </section>
          <section>
            <h2>Recent accepted results</h2>
            {value.accepted_results?.length ? (
              <ul>
                {value.accepted_results.map((result) => (
                  <li key={result.id}>
                    <a href={`#/jobs?tab=other&task=${result.id}`}>
                      Cluster {result.candidate} ·{" "}
                      {result.operation.replace(/_/g, " ")}
                      {result.energy != null &&
                        ` · ${result.energy.toPrecision(7)} ${result.units ?? ""}`}
                    </a>
                  </li>
                ))}
              </ul>
            ) : (
              <p>No accepted attempts recorded.</p>
            )}
          </section>
          <section>
            <h2>Benchmarks</h2>
            <a href="#/benchmarks/pf4">PF4–β-cyclodextrin</a>
          </section>
        </div>
      )}
    </>
  );
}

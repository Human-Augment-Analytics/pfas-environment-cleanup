import { BenchmarkComparison } from "./WorkflowComparison";
import type { Benchmark } from "./workflowData";
import { live, useRead } from "./readModel";

export default function BenchmarksPage({
  literature,
}: {
  literature: boolean;
}) {
  const { value, error } = useRead<Benchmark>(
    literature ? null : "benchmarks/pf4",
  );
  return (
    <>
      <h1>Benchmarks</h1>
      <nav className="controls" aria-label="Benchmark sections">
        <a href="#/benchmarks/pf4">PF4–β-cyclodextrin</a>
        <a href="#/benchmarks/literature">Literature references</a>
      </nav>
      {literature ? (
        <section className="detail-section">
          <h2>Experimental association-derived binding free energies</h2>
          <img
            className="benchmark-plot"
            src={
              new URL(
                "../../../data/benchmarks/waclawek-binding.png",
                import.meta.url,
              ).href
            }
            alt="Experimental association-derived binding free energies from the literature dataset"
          />
          <p>
            <a
              href={
                new URL(
                  "../../../data/benchmarks/waclawek.csv",
                  import.meta.url,
                ).href
              }
              download
            >
              Download literature reference data
            </a>
          </p>
        </section>
      ) : value ? (
        <>
          <BenchmarkComparison benchmark={value} />
          {live && (
            <a href="#/simulations/new?benchmark=pf4">Configure PF4 replay</a>
          )}
        </>
      ) : (
        <p role={error ? "alert" : "status"}>{error ?? "Loading benchmark…"}</p>
      )}
    </>
  );
}

import React, { lazy, Suspense, useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import type { Filter } from "./filters";
import { live } from "./readModel";
import "./style.css";

const Overview = lazy(() => import("./Overview"));
const Candidates = lazy(() => import("./CandidatesPage"));
const Detail = lazy(() => import("./DetailPage"));
const Simulations = lazy(() => import("./SimulationsPage"));
const Jobs = lazy(() => import("./JobsPage"));
const Benchmarks = lazy(() => import("./BenchmarksPage"));
const Environment = lazy(() => import("./EnvironmentPage"));

function route(hash: string): string {
  const path = hash.replace(/^#\/?/, "");
  if (path.startsWith("candidate/"))
    return path.replace("candidate/", "candidates/");
  const aliases: Record<string, string> = {
    "advanced-search": "candidates/filters",
    tfa: "candidates/tfa",
    queue: "jobs?tab=queue",
    tasks: "jobs?tab=other",
    pf4: "benchmarks/pf4",
  };
  return aliases[path] ?? path;
}

function App() {
  const [locationRoute, setRoute] = useState(() => route(location.hash));
  const [filters, setFilters] = useState<Filter[]>([]);
  const [selected, setSelected] = useState<Set<string>>(new Set());
  const [path, query] = locationRoute.split("?");
  const params = new URLSearchParams(query);
  useEffect(() => {
    const update = () => setRoute(route(location.hash));
    window.addEventListener("hashchange", update);
    return () => window.removeEventListener("hashchange", update);
  }, []);
  const navigation = [
    ["", "Overview"],
    ["candidates", "Candidates"],
    ["simulations/new", "Simulations"],
    ["jobs", "Jobs"],
    ["benchmarks/pf4", "Benchmarks"],
  ];
  return (
    <>
      <header>
        <a href="#/">PFAS research</a>
        <nav aria-label="Primary">
          {navigation
            .filter(([href]) => live || href !== "simulations/new")
            .map(([href, label]) => (
              <a
                key={href}
                href={`#/${href}`}
                aria-current={
                  path === href ||
                  (href && path.startsWith(href.split("/")[0] + "/"))
                    ? "page"
                    : undefined
                }
              >
                {label}
              </a>
            ))}
        </nav>
        <a href="#/environment">Environment</a>
      </header>
      <main
        className={path.startsWith("candidates") ? "candidate-page" : undefined}
      >
        <Suspense fallback={<p role="status">Loading page…</p>}>
          {path === "candidates" || path === "candidates/filters" ? (
            <Candidates
              filters={filters}
              setFilters={setFilters}
              advanced={path.endsWith("/filters")}
              selected={selected}
              setSelected={setSelected}
            />
          ) : path.startsWith("candidates/") ? (
            <Detail key={path} id={path.slice("candidates/".length)} />
          ) : path === "simulations/new" && live ? (
            <Simulations key={query} params={params} selected={selected} />
          ) : path === "jobs" ? (
            <Jobs
              key={query}
              tab={params.get("tab")}
              workflow={params.get("workflow")}
              task={params.get("task")}
              group={params.get("group")}
            />
          ) : path.startsWith("benchmarks/") ? (
            <Benchmarks literature={path.endsWith("/literature")} />
          ) : path === "environment" ? (
            <Environment />
          ) : (
            <Overview />
          )}
        </Suspense>
      </main>
    </>
  );
}
createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>,
);

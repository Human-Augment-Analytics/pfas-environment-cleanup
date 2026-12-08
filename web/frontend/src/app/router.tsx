import {
  Link,
  Outlet,
  createHashHistory,
  createRootRoute,
  createRoute,
  createRouter,
  useLocation,
} from "@tanstack/react-router";
import { createContext, lazy, Suspense, useContext, useState } from "react";
import type { Dispatch, SetStateAction } from "react";
import type { Filter } from "../filters";
import { live } from "../readModel";
import { ThemeControl } from "./theme";

const Overview = lazy(() => import("../Overview"));
const Candidates = lazy(() => import("../CandidatesPage"));
const Detail = lazy(() => import("../DetailPage"));
const Simulations = lazy(() => import("../SimulationsPage"));
const Jobs = lazy(() => import("../JobsPage"));
const Benchmarks = lazy(() => import("../BenchmarksPage"));
const Environment = lazy(
  () => import("../features/environment/EnvironmentPage"),
);

type CandidateSession = {
  filters: Filter[];
  setFilters: Dispatch<SetStateAction<Filter[]>>;
  selected: Set<string>;
  setSelected: Dispatch<SetStateAction<Set<string>>>;
};

const CandidateContext = createContext<CandidateSession | null>(null);

function useCandidateSession(): CandidateSession {
  const session = useContext(CandidateContext);
  if (!session) throw new Error("Candidate state requires the dashboard shell");
  return session;
}

const legacyPaths: Record<string, string> = {
  "advanced-search": "/candidates/filters",
  tfa: "/candidates/tfa",
  queue: "/jobs?tab=queue",
  tasks: "/jobs?tab=other",
  pf4: "/benchmarks/pf4",
};

function legacyDestination({ url }: { url: URL }): URL | undefined {
  const path = url.pathname.slice(1);
  const candidatePrefix = "candidate/";
  const destination = path.startsWith(candidatePrefix)
    ? "/candidates/" + path.slice(candidatePrefix.length)
    : Object.prototype.hasOwnProperty.call(legacyPaths, path)
      ? legacyPaths[path]
      : undefined;
  if (!destination) return;
  const rewritten = new URL(destination, url.origin);
  url.searchParams.forEach((value, name) => {
    if (!rewritten.searchParams.has(name))
      rewritten.searchParams.append(name, value);
  });
  rewritten.hash = url.hash;
  return rewritten;
}

const navigation = [
  ["/", "Overview"],
  ["/candidates", "Candidates"],
  ["/simulations/new", "Simulations"],
  ["/jobs", "Jobs"],
  ["/benchmarks/$section", "Benchmarks"],
  ["/environment", "Environment"],
] as const;

function Shell(): JSX.Element {
  const pathname = useLocation({ select: (location) => location.pathname });
  const [filters, setFilters] = useState<Filter[]>([]);
  const [selected, setSelected] = useState<Set<string>>(new Set());

  return (
    <>
      <header>
        <Link to="/">PFAS research</Link>
        <nav aria-label="Primary">
          {navigation
            .filter(([path]) => live || path !== "/simulations/new")
            .map(([path, label]) => (
              <Link
                key={path}
                to={path}
                params={
                  path === "/benchmarks/$section" ? { section: "pf4" } : {}
                }
                activeOptions={{ exact: path === "/" }}
                aria-current={
                  path === "/benchmarks/$section" &&
                  pathname.startsWith("/benchmarks/")
                    ? "page"
                    : undefined
                }
              >
                {label}
              </Link>
            ))}
        </nav>
        <ThemeControl />
      </header>
      <main
        className={
          pathname.startsWith("/candidates") ? "candidate-page" : undefined
        }
      >
        <CandidateContext.Provider
          value={{ filters, setFilters, selected, setSelected }}
        >
          <Suspense fallback={<p role="status">Loading page…</p>}>
            <Outlet />
          </Suspense>
        </CandidateContext.Provider>
      </main>
    </>
  );
}

const root = createRootRoute({ component: Shell });
const overview = createRoute({
  getParentRoute: () => root,
  path: "/",
  component: Overview,
});
const candidates = createRoute({
  getParentRoute: () => root,
  path: "/candidates",
  component: () => <Candidates {...useCandidateSession()} advanced={false} />,
});
const filters = createRoute({
  getParentRoute: () => root,
  path: "/candidates/filters",
  component: () => <Candidates {...useCandidateSession()} advanced />,
});
const detail = createRoute({
  getParentRoute: () => root,
  path: "/candidates/$id",
  component: function CandidateDetail(): JSX.Element {
    const { id } = detail.useParams();
    return <Detail key={id} id={id} />;
  },
});
const simulations = createRoute({
  getParentRoute: () => root,
  path: "/simulations/new",
  component: function SimulationRoute(): JSX.Element {
    const search = useLocation({ select: (location) => location.searchStr });
    const { selected } = useCandidateSession();
    return live ? (
      <Simulations
        key={search}
        params={new URLSearchParams(search)}
        selected={selected}
      />
    ) : (
      <Overview />
    );
  },
});
function searchValue(value: unknown): string | undefined {
  if (typeof value === "string" || typeof value === "number")
    return String(value);
  return undefined;
}

type JobsSearch = {
  tab?: string;
  workflow?: string;
  task?: string;
  group?: string;
};

const jobs = createRoute({
  getParentRoute: () => root,
  path: "/jobs",
  validateSearch: (search: Record<string, unknown>): JobsSearch => ({
    tab: searchValue(search.tab),
    workflow: searchValue(search.workflow),
    task: searchValue(search.task),
    group: searchValue(search.group),
  }),
  component: function JobsRoute(): JSX.Element {
    const { tab, workflow, task, group } = jobs.useSearch();
    const key = useLocation({ select: (location) => location.searchStr });
    return (
      <Jobs
        key={key}
        tab={tab ?? null}
        workflow={workflow ?? null}
        task={task}
        group={group}
      />
    );
  },
});
const benchmark = createRoute({
  getParentRoute: () => root,
  path: "/benchmarks/$section",
  component: () => (
    <Benchmarks literature={benchmark.useParams().section === "literature"} />
  ),
});
const environment = createRoute({
  getParentRoute: () => root,
  path: "/environment",
  component: function EnvironmentRoute(): JSX.Element {
    const search = useLocation({ select: (location) => location.searchStr });
    return <Environment search={search} />;
  },
});
const fallback = createRoute({
  getParentRoute: () => root,
  path: "$",
  component: Overview,
});

export const router = createRouter({
  history: createHashHistory(),
  rewrite: { input: legacyDestination },
  routeTree: root.addChildren([
    overview,
    candidates,
    filters,
    detail,
    simulations,
    jobs,
    benchmark,
    environment,
    fallback,
  ]),
});

declare module "@tanstack/react-router" {
  interface Register {
    router: typeof router;
  }
}

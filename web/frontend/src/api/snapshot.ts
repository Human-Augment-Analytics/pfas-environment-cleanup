import type { QueryClient } from "@tanstack/react-query";
import type { Data } from "../data";

export const JOB_PAGE_SIZE = 25;

async function readAggregate(): Promise<Data> {
  const response = await fetch(new URL("snapshot/data.json", document.baseURI));
  if (!response.ok) throw new Error("Cannot load exported snapshot");
  return response.json();
}

type Manifest = { version: number; directory: string; task_count: number };

export async function readSnapshotSection(
  path: string,
  client: QueryClient,
  signal: AbortSignal,
): Promise<unknown> {
  // These shared reads can finish even if a single section is abandoned.
  const index = await client.fetchQuery({
    queryKey: ["snapshot", "manifest"],
    staleTime: Infinity,
    queryFn: async (): Promise<Manifest | null> => {
      try {
        const response = await fetch(
          new URL("snapshot/manifest.json", document.baseURI),
        );
        return response.ok ? await response.json() : null;
      } catch {
        return null;
      }
    },
  });
  signal.throwIfAborted();
  if (index?.version === 1) {
    const jobs = path.startsWith("jobs?");
    const offset = jobs
      ? Number(new URLSearchParams(path.split("?")[1]).get("offset"))
      : 0;
    if (jobs && offset >= index.task_count) return { workflows: [], tasks: [] };
    const section = jobs ? `jobs/${offset}` : path;
    const response = await fetch(
      new URL(`snapshot/${index.directory}/${section}.json`, document.baseURI),
      { signal },
    );
    if (!response.ok)
      throw new Error(`Snapshot section unavailable (${response.status})`);
    return response.json();
  }
  const data = await client.fetchQuery({
    queryKey: ["snapshot", "aggregate"],
    staleTime: Infinity,
    queryFn: readAggregate,
  });
  if (path === "overview") {
    return {
      candidate_count: data.candidates.length,
      environment: "Read-only snapshot",
      workflows: [],
    };
  }
  if (path === "candidates") return data;
  if (path === "benchmarks/pf4") return data.pf4_reference;
  if (path.startsWith("jobs"))
    return {
      workflows: [],
      tasks: data.tasks.slice(
        Number(path.split("=")[1]) || 0,
        (Number(path.split("=")[1]) || 0) + JOB_PAGE_SIZE,
      ),
    };
  if (path.startsWith("tasks/"))
    return data.tasks.find((task) => task.id === path.split("/")[1]);
  const [, id, sectionName] = path.split("/");
  if (sectionName === "history" || sectionName === "structure")
    return data.tasks.filter((task) => task.candidate === id);
  return id === data.reference.id
    ? data.reference
    : data.candidates.find((candidate) => candidate.id === id);
}

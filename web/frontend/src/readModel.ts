import { useEffect, useState } from "react";
import { readSnapshot } from "./data";
import type { Data, Task } from "./data";

export const JOB_PAGE_SIZE = 25;

declare const __DATA_MODE__: Data["mode"];
export const live = __DATA_MODE__ === "live";

export type WorkflowSummary = {
  id: string;
  candidate: string;
  objective: string;
  group_id?: string;
  total: number;
  finished: number;
  accepted: number;
  target?: string;
};
export type Overview = {
  candidate_count: number;
  environment: string;
  workflows: WorkflowSummary[];
  accepted_results?: {
    id: string;
    candidate: string;
    operation: string;
    energy: number | null;
    units: string | null;
  }[];
};
export type JobPage = {
  workflows: WorkflowSummary[];
  tasks: (Pick<
    Task,
    "id" | "candidate" | "kind" | "system" | "status" | "target"
  > & { accepted: boolean | null })[];
};

let manifest:
  | Promise<{ version: number; directory: string; task_count: number } | null>
  | undefined;
let legacy: ReturnType<typeof readSnapshot> | undefined;

async function snapshot(path: string): Promise<unknown> {
  manifest ??= fetch(new URL("snapshot/manifest.json", document.baseURI))
    .then((response) => (response.ok ? response.json() : null))
    .catch(() => null);
  const index = await manifest;
  if (index?.version === 1) {
    const jobs = path.startsWith("jobs?");
    const offset = jobs
      ? Number(new URLSearchParams(path.split("?")[1]).get("offset"))
      : 0;
    if (jobs && offset >= index.task_count) return { workflows: [], tasks: [] };
    const section = jobs ? `jobs/${offset}` : path;
    const response = await fetch(
      new URL(`snapshot/${index.directory}/${section}.json`, document.baseURI),
    );
    if (!response.ok)
      throw new Error(`Snapshot section unavailable (${response.status})`);
    return response.json();
  }
  const data = await (legacy ??= readSnapshot());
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

type PendingRead = {
  controller: AbortController;
  promise: Promise<unknown>;
  users: number;
};
const pending = new Map<string, PendingRead>();
const cache = new Map<string, unknown>();
const CACHE_LIMIT = 64;

function read(path: string): PendingRead {
  const existing = pending.get(path);
  if (existing) return existing;
  const controller = new AbortController();
  const promise = live
    ? fetch("/api/" + path, { signal: controller.signal }).then((response) => {
        if (!response.ok)
          throw new Error(`Unable to load ${path} (${response.status})`);
        return response.json();
      })
    : snapshot(path);
  const request = { controller, promise, users: 0 };
  pending.set(path, request);
  void promise
    .then(
      (value) => {
        if (controller.signal.aborted) return;
        if (cache.size >= CACHE_LIMIT) cache.delete(cache.keys().next().value!);
        cache.set(path, value);
      },
      () => {},
    )
    .finally(() => {
      if (pending.get(path) === request) pending.delete(path);
    });
  return request;
}

export function useRead<T>(path: string | null, refresh: number | string = 0) {
  const [result, setResult] = useState<{
    path: string | null;
    value?: T;
    error?: string;
  }>({ path: null });
  useEffect(() => {
    if (!path) return;
    let listening = true;
    const request = read(path);
    request.users++;
    void request.promise.then(
      (value) => {
        if (listening) setResult({ path, value: value as T });
      },
      (error) => {
        if (listening) setResult({ path, error: String(error) });
      },
    );
    return () => {
      listening = false;
      request.users--;
      // Allow React's development remount to acquire the same request.
      queueMicrotask(() => {
        if (!request.users && pending.get(path) === request) {
          pending.delete(path);
          request.controller.abort();
        }
      });
    };
  }, [path, refresh]);
  if (result.path === path) return result;
  return {
    value: path ? (cache.get(path) as T | undefined) : undefined,
    error: undefined,
  };
}

import { useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect, useRef } from "react";
import type { components } from "./api/generated";
import { get } from "./api/transport";
import { readSnapshotSection } from "./api/snapshot";
import type { Data, Task } from "./data";

export { JOB_PAGE_SIZE } from "./api/snapshot";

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
type PublishedOverview = Pick<
  components["schemas"]["Overview"],
  "candidate_count" | "environment"
> & {
  workflows: WorkflowSummary[];
  accepted_results?: components["schemas"]["AcceptedResult"][];
};
export type Overview = components["schemas"]["Overview"] | PublishedOverview;
export type JobPage = {
  workflows: WorkflowSummary[];
  tasks: (Pick<
    Task,
    "id" | "candidate" | "kind" | "system" | "status" | "target"
  > & { accepted: boolean | null })[];
};

export function liveReadKey(path: string): readonly [string, string, string] {
  return ["read", "live", path];
}

export function useRead<T>(
  path: string | null,
  refresh: number | string = 0,
  interval?: (data: T | undefined) => number | false,
) {
  const client = useQueryClient();
  const mode = live ? "live" : "snapshot";
  const query = useQuery<T>({
    queryKey: ["read", mode, path],
    enabled: path !== null,
    staleTime: live ? 0 : Infinity,
    refetchOnWindowFocus: live && interval !== undefined,
    refetchOnReconnect: live && interval !== undefined,
    retry: false,
    refetchInterval:
      interval && live ? (query) => interval(query.state.data) : false,
    queryFn: async ({ signal }): Promise<T> => {
      if (!path) throw new Error("Missing resource path");
      if (!live) return (await readSnapshotSection(path, client, signal)) as T;
      return get<T>(path, signal);
    },
  });

  // Existing callers use refresh for mutation and revision-driven invalidation.
  const previous = useRef({ path, refresh });
  useEffect(() => {
    const last = previous.current;
    previous.current = { path, refresh };
    if (live && path && last.path === path && last.refresh !== refresh)
      void client.invalidateQueries({ queryKey: ["read", mode, path] });
  }, [client, mode, path, refresh]);
  return {
    value: query.data,
    error: query.error ? String(query.error) : undefined,
  };
}

import { useMemo } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { useNavigate } from "@tanstack/react-router";
import { post } from "./api/transport";
import type { Action, Data, Task } from "./data";
import type { Filter } from "./filters";
import { liveReadKey, useRead } from "./readModel";
import { AdvancedSearch } from "./AdvancedSearch";
import { CandidateBrowser } from "./CandidateBrowser";
import { withTaskFields } from "./candidateResults";

type CandidateStatus = [string, string, string, string, string, string | null];
type CandidateIndex =
  | Data
  | (Omit<Data, "tasks"> & { statuses: CandidateStatus[] });

function expandIndex(index: CandidateIndex): Data {
  if ("tasks" in index) return index;
  const tasks: Task[] = index.statuses.map<Task>(
    ([candidate, kind, system, status, id, diagram], order) => ({
      candidate,
      kind,
      system,
      status,
      id,
      processes: 0,
      // The projection is already newest first. Keep this order for the shared task index.
      created: String(index.statuses.length - order).padStart(8, "0"),
      artifacts: Object.fromEntries(
        diagram === null
          ? []
          : [["diagram.png", diagram || `/api/artifacts/${id}-diagram.png`]],
      ),
    }),
  );
  const candidates = index.candidates.map((candidate) => ({
    ...candidate,
    fields: {
      cluster: candidate.id,
      medoid_CID: candidate.cid,
      medoid_SMILES: candidate.smiles,
      ...candidate.fields,
    },
  }));
  return { ...index, candidates, tasks };
}

export default function CandidatesPage({
  filters,
  setFilters,
  selected,
  setSelected,
  advanced,
}: {
  filters: Filter[];
  setFilters: (filters: Filter[]) => void;
  selected: Set<string>;
  setSelected: (
    selected: Set<string> | ((previous: Set<string>) => Set<string>),
  ) => void;
  advanced: boolean;
}) {
  const client = useQueryClient();
  const navigate = useNavigate();
  const resource = "candidates";
  const { value: index, error } = useRead<CandidateIndex>(resource);
  const value = useMemo(() => index && expandIndex(index), [index]);
  const refresh = (): Promise<void> =>
    client.invalidateQueries({ queryKey: liveReadKey(resource) });
  const mutation = useMutation({
    mutationFn: ({ path, body }: { path: string; body?: Action }) =>
      post(path, body),
    onSuccess: refresh,
    retry: false,
  });
  const message =
    mutation.error?.message ??
    (mutation.isSuccess ? "Request accepted. Follow progress in Jobs." : "");
  async function action(path: string, body?: Action): Promise<void> {
    try {
      await mutation.mutateAsync({ path, body });
    } catch {
      // The browser shows the mutation error beside its controls.
    }
  }
  if (!value)
    return (
      <p role={error ? "alert" : "status"}>
        {error ?? "Loading candidate library…"}
      </p>
    );
  if (advanced)
    return (
      <AdvancedSearch
        candidates={withTaskFields(value.candidates, value.tasks)}
        filters={filters}
        apply={(next) => {
          setFilters(next);
          void navigate({ to: "/candidates" });
        }}
      />
    );
  return (
    <>
      <nav aria-label="Candidate tools">
        <a href="#/candidates/filters">Filters</a>
        {" · "}
        <a href="#/candidates/tfa">TFA reference</a>
        {" · "}
        {value.mode === "live" && (
          <button onClick={() => void refresh()}>
            Refresh candidate status
          </button>
        )}
      </nav>
      {message && <p role="status">{message}</p>}
      <CandidateBrowser
        data={value}
        busy={mutation.isPending}
        action={action}
        filters={filters}
        clearFilters={() => setFilters([])}
        selected={selected}
        setSelected={setSelected}
      />
    </>
  );
}

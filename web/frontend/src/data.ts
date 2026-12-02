import type { Benchmark, Catalog, Preset } from "./workflowData";
export type Candidate = {
  task_summary?: {
    prepared?: Task;
    latestPreparation?: Task;
    ram: Record<string, Task>;
    ram_total?: boolean;
  };
  id: string;
  cid: string;
  smiles: string;
  fields: Record<string, string>;
};
export type Geometry = {
  atoms?: { element: string; position: number[] }[];
  units?: string;
  input_hash?: string;
  error?: string;
};
export type InputVersion = {
  input_id: string;
  candidate: string;
  system: string;
  label: string;
};
export type RAMValue = { value: string; unit: string; bytes: number };
export type SchedulerRecord = {
  job_id: string | null;
  state: string;
  reason: string;
  token: string;
};
export type ChainEvent = {
  timestamp: string;
  action: string;
  error: string;
  detail: string;
  outcome: string;
  enabled?: boolean;
  paused?: boolean;
  active_task_id?: string | null;
  dispatcher?: SchedulerRecord | null;
};
export type ComputeChainState = {
  events: ChainEvent[];
  enabled: boolean;
  paused: boolean;
  active_task_id: string | null;
  dispatcher: SchedulerRecord | null;
  last_attempt: string | null;
  error: string;
};
export type EngineCapability = {
  available: boolean;
  operations: string[];
  version?: string;
  message?: string;
};
export type EngineInventory = Record<string, Record<string, EngineCapability>>;
export type MolecularInput = {
  engine: string;
  operation: string;
  xyz: string;
  charge: number;
  multiplicity: number;
};

export type Task = {
  chemistry?: {
    engine: string;
    operation: string;
    version: string;
    protocol: string;
  };
  scientific_result?: {
    accepted: boolean;
    converged: boolean | null;
    energy: number | null;
    energy_units: string;
    reason: string;
  };
  continuation_policy?: { remaining: number; pipeline_hash: string };
  continuation_parent?: string;
  continuation_error?: string;
  owner?: string;
  scheduler_settings?: SchedulerSettings;
  target?: string;
  scheduler?: SchedulerRecord;
  chain_dispatchers?: SchedulerRecord[];
  version?: string;
  ram_estimate?: { per_process: RAMValue | null; total: RAMValue | null };
  runtime?: string;
  resources?: Resources;
  batch_id?: string;
  position?: number;
  usage?: {
    current_memory_bytes: number;
    peak_memory_bytes: number;
    measurement: string;
  };
  geometries?: Record<string, Geometry>;
  id: string;
  kind: string;
  candidate: string;
  system: string;
  processes: number;
  status: string;
  stop_requested?: boolean;
  created: string;
  started?: string;
  ended?: string;
  elapsed_seconds?: number;
  exit_code?: number;
  error?: string;
  command?: string[];
  artifacts: Record<string, string>;
  stdout_tail?: string;
  stderr_tail?: string;
  evidence?: {
    energy_ry: number | null;
    confirmed: boolean;
    provisional: boolean;
    job_done: boolean;
    scf_converged: boolean;
    relaxation_completed: boolean;
  };
};
export type Data = {
  pf4_reference?: Benchmark;
  calculation_presets?: Record<string, Preset>;
  calculation_catalog?: Catalog;
  input_versions?: InputVersion[];
  mode: "live" | "snapshot";
  queue?: {
    settings: QueueSettings;
    runtimes: RuntimeInfo;
    engines?: EngineInventory;
  };
  timestamp?: string;
  candidates: Candidate[];
  reference: Candidate;
  tasks: Task[];
};
export type Action = {
  chemistry?: MolecularInput;
  scheduler?: SchedulerSettings;
  input_id?: string;
  preview_id?: string;
  expected_pseudos?: Record<string, string>;
  kind: string;
  candidate: string;
  system?: string;
  processes?: number;
  target?: string;
  timeout?: number;
  expected_hash?: string;
  runtime?: string;
  memory_gib?: number;
};
export type Preview = {
  resources?: Resources;
  memory_estimate?: { basis: string; processes: number };
  command: string[];
  input: string;
  input_hash: string;
  preview_id: string;
  pseudopotentials: Record<string, string>;
  geometry: Geometry;
};
declare const __DATA_MODE__: Data["mode"];

export async function readLive(): Promise<Data> {
  const response = await fetch("/api/data");
  if (!response.ok) throw new Error("Cannot load dashboard data");
  return response.json();
}

export async function readSnapshot(): Promise<Data> {
  const response = await fetch(new URL("snapshot/data.json", document.baseURI));
  if (!response.ok) throw new Error("Cannot load exported snapshot");
  return response.json();
}

export async function read(): Promise<Data> {
  return __DATA_MODE__ === "snapshot" ? readSnapshot() : readLive();
}
export async function post<T>(path: string, body?: unknown): Promise<T> {
  const response = await fetch("/api/" + path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: body ? JSON.stringify(body) : undefined,
  });
  if (!response.ok) {
    const error: { detail?: string | { loc: string[]; msg: string }[] } =
      await response.json();
    const message = Array.isArray(error.detail)
      ? error.detail
          .map((entry) => `${entry.loc?.slice(1).join(".")}: ${entry.msg}`)
          .join("; ")
      : error.detail;
    throw new Error(message || response.statusText);
  }
  return response.json();
}

export type Resources = {
  cpus: number;
  memory_bytes: number;
  timeout?: number;
  hard_memory_limit: boolean;
};
export type RuntimeInfo = Record<
  "native" | "apptainer",
  {
    available: boolean;
    parallel: boolean;
    hard_memory_limit: boolean;
    message?: string;
  }
> & { execution?: { mode: string; allocation?: string | null } };
export type SchedulerSettings = {
  partition?: string;
  account?: string;
  qos?: string;
  walltime_hours?: number;
  memory_mode?: "manual" | "estimate";
  headroom_percent?: number;
};
export type QueueSettings = {
  paused: boolean;
  concurrency: number;
  memory_bytes: number;
  cpus: number;
};
export type BatchRequest = {
  target?: string;
  scheduler?: SchedulerSettings;
  estimate_processes?: number[];
  estimate_systems?: string[];
  candidates: string[];
  kind: string;
  system: string;
  runtime: string;
  processes: number;
  memory_gib: number;
  timeout?: number;
  retry?: boolean;
  rerun_completed?: boolean;
};
export type BatchEntry = {
  system?: string;
  processes?: number;
  resources?: Resources;
  scheduler_settings?: SchedulerSettings;
  memory_estimate?: { basis: string; processes: number };
  source_hash?: string;
  preview_id?: string;
  candidate: string;
  status: string;
  reason?: string;
  task_id?: string;
  input?: string;
  input_hash?: string;
  pseudopotentials?: Record<string, string>;
  command?: string[];
};
export type BatchPreview = {
  entries: BatchEntry[];
  resources: Resources;
  image_hash: string | null;
  runtime: string;
};
export type Batch = BatchRequest & {
  id: string;
  created: string;
  resources: Resources;
  entries: BatchEntry[];
  task_ids: string[];
};
export type QueueData = {
  chain: ComputeChainState;
  ordered_ids: string[];
  cpu_capacity: number;
  settings: QueueSettings;
  runtimes: RuntimeInfo;
  batches: Batch[];
  tasks: Task[];
  running_count: number;
};

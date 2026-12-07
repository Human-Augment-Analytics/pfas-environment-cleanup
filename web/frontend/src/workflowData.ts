export const workflowPath = "workflows";
export const pollMilliseconds = 3000;
export const frozen = "frozen_interaction";
export const relaxed = "relaxed_electronic_binding";
export const poseScreen = "binding_pose_screen";
export const conformerSearch = "bounded_conformer_search";
export const localTarget = "local";
export const xtbPreset = "semiempirical-v1";
export const crestPreset = "conformer-v1";
export const pyscfPreset = "molecular-dft-v1";
export const maxAdditionalPoses = 5;
export const maxRefinementPoses = 3;
export const objectives = {
  [frozen]: "Frozen interaction",
  [relaxed]: "Relaxed electronic binding",
  [poseScreen]: "Seeded pose screen",
  [conformerSearch]: "Bounded CREST conformer search",
};
export type Objective = keyof typeof objectives;
export const legs = ["complex", "host", "guest"] as const;
export type LegName = (typeof legs)[number];
export type Spin = { charge: number; multiplicity: number };
export type StartingPose = {
  xyz: string;
  host: number[];
  guest: number[];
  spins: Record<LegName, { charge: number; multiplicity: number | null }>;
  provenance: Record<string, unknown>;
};
export type Method = {
  preset: string;
  target: string;
  cpus: number;
  memory_gib: number;
  timeout: number | null;
  settings: Record<string, number>;
};
export type Preset = {
  engine: string;
  operation: string;
  settings: Record<string, string | number>;
  frozen_targets: string[];
  implemented: boolean;
};
export type Catalog = Record<
  string,
  Record<
    string,
    {
      available: boolean;
      implemented_operations: string[];
      operations?: string[];
      smoke_evidence?: string;
      bounded_search_smoke_evidence?: string;
      message?: string;
    }
  >
>;
type Range = {
  count: number;
  median: number;
  minimum: number;
  maximum: number;
};
export type Estimate = {
  status: string;
  wall_seconds: Range | null;
  cpu_hours: Range | null;
  peak_rss_kib: Range | null;
  memory_scope: string | null;
  wall_scope: string | null;
  cpu_scope: string | null;
};
export type Review = {
  preview_id: string;
  geometry_hash?: string;
  system?: string;
  starting_pose?: Record<string, unknown> | null;
  spins?: Record<string, Spin>;
  estimated_compute_seconds: number | null;
  concurrency: number;
  energy_methods: Method[];
  legs: {
    key: string;
    label: string;
    input: string;
    input_hash?: string;
    engine_inputs?: Record<string, string>;
    runtime_evidence?: string;
    command: string[];
    target: string;
    resources: {
      cpus: number;
      memory_bytes: number;
      timeout?: number;
      hard_memory_limit: boolean;
    };
    resolved_settings: Preset["settings"];
    settings_hash: string;
    estimate: Estimate;
  }[];
};
export type Leg = {
  task_id: string;
  resources?: { cpus: number; memory_bytes: number };
  dashboard_seconds?: number | null;
  queue_seconds?: number | null;
  scheduler?: { job_id?: string | null; state?: string };
  attempt_ids: string[];
  previous_attempts: Omit<Leg, "attempt_ids" | "previous_attempts">[];
  status: string;
  error: string | null;
  result: {
    energy: number | null;
    energy_units: string;
    converged: boolean | null;
    coordinates: string | null;
    reason: string;
  } | null;
  measurement: {
    wall_seconds: number | null;
    wall_scope?: string | null;
    cpu_hours: number | null;
    cpu_scope?: string | null;
    peak_rss_kib: number | null;
    memory_scope: string | null;
    scheduler_wait_seconds: number | null;
  } | null;
  energy_eh: number | null;
  accepted: boolean;
  runtime_evidence?: string;
  artifacts: Record<string, string>;
  chemistry: { version: string; protocol: string; protocol_hash: string };
};
export type MethodResult = Method & {
  legs: Record<LegName, Leg>;
  energy_kcal_mol: number | null;
  wall_seconds: number | null;
  cpu_hours: number | null;
};
export type Workflow = {
  system_source?: string | null;
  starting_pose?: Record<string, unknown> | null;
  spins?: Record<string, Spin>;
  id: string;
  geometry_hash: string;
  system: string;
  objective: Objective;
  phase: "preparation" | "energy" | "refinement";
  parent: string | null;
  followups: string[];
  preparation: Record<string, Leg>;
  retry_methods: Method[];
  retry_preparation: Method | null;
  pose_groups: Record<string, MethodResult[]>;
  ranked_poses: { pose: string; energy_kcal_mol: number }[];
  predictive_validation: string;
  spread_kcal_mol: number | null;
  review_spread: boolean;
  elapsed_seconds: number | null;
  methods: MethodResult[];
  total_wall_seconds: number | null;
  total_cpu_hours: number | null;
};
export type HistoricalAttempt = {
  id: string;
  method: string;
  leg: string;
  status: string;
  energy_eh: number | null;
  wall_s: number | null;
  cpu_s: number | null;
  peak_rss_kib: number | null;
  measurement_scope: string;
  job_id: string;
};
export type Benchmark = {
  experimental?: {
    energy_kcal_mol: number;
    source: string;
    temperature_k: number;
    uncertainty_kcal_mol: [number, number];
  };
  system: string;
  predictive_validation: string;
  geometry_hash: string;
  spread_kcal_mol: number;
  cpu_cost_ratio: number;
  provenance: string;
  provenance_gaps?: string[];
  geometry_hashes?: Record<LegName, string>;
  measurements: string;
  attempts: HistoricalAttempt[];
  triplets: {
    id: string;
    method: string;
    energy_kcal_mol: number;
    wall_seconds: number;
    cpu_hours: number;
    peak_rss_kib: number;
    memory_scope: string;
  }[];
  published: {
    electronic_kcal_mol: number;
    binding_free_energy_kcal_mol: number;
    methodology: string;
    doi: string;
  };
};

export function isActive(leg: Leg): boolean {
  return leg.status === "queued" || leg.status === "running";
}

export function workflowLegs(result: Workflow): Leg[] {
  const methods = [
    ...result.methods,
    ...Object.values(result.pose_groups).flat(),
  ];
  return [
    ...Object.values(result.preparation),
    ...methods.flatMap((method) => Object.values(method.legs)),
  ];
}

export async function get<T>(path: string): Promise<T> {
  const response = await fetch("/api/" + path);
  if (!response.ok)
    throw new Error((await response.json()).detail || response.statusText);
  return response.json();
}

export function protocolName(id: string): string {
  if (id === xtbPreset) return "GFN2-xTB";
  if (id === pyscfPreset) return "PySCF PBE/3-21G";
  if (id === crestPreset) return "CREST";
  return id;
}

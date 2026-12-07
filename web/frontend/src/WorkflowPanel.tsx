import { useEffect, useState } from "react";
import { post } from "./data";
import { WorkflowComparison } from "./WorkflowComparison";
import * as workflow from "./workflowData";

function atomMap(value: string): number[] {
  return value
    .trim()
    .split(/[\s,]+/)
    .filter(Boolean)
    .map(Number);
}

export function WorkflowReview({
  preview,
  submit,
}: {
  preview: workflow.Review;
  submit?: () => void;
}) {
  return (
    <section>
      <h4>Reviewed inputs</h4>
      {preview.system && (
        <p>
          {preview.system} · {preview.legs.length} jobs
        </p>
      )}
      {preview.geometry_hash && (
        <details>
          <summary>Starting pose and spin</summary>
          <p>
            SHA-256 <code>{preview.geometry_hash}</code>
          </p>
          {Object.entries(preview.spins ?? {}).map(([leg, spin]) => (
            <p key={leg}>
              {leg} · charge {spin.charge} · multiplicity {spin.multiplicity}
            </p>
          ))}
          {preview.starting_pose && (
            <pre>{JSON.stringify(preview.starting_pose, null, 2)}</pre>
          )}
        </details>
      )}
      {preview.energy_methods?.length > 0 && (
        <p>
          Energy protocols ·{" "}
          {preview.energy_methods
            .map((method) => workflow.protocolName(method.preset))
            .join(", ")}
        </p>
      )}
      {preview.estimated_compute_seconds != null && (
        <p>
          Estimated compute elapsed{" "}
          {preview.estimated_compute_seconds.toFixed(2)} s · concurrency{" "}
          {preview.concurrency}
        </p>
      )}
      {preview.legs.map((leg) => (
        <details key={leg.key}>
          <summary>
            {leg.label ?? leg.key} · {leg.target} · {leg.estimate.status}
          </summary>
          <p>
            {leg.resources.cpus} CPU ·{" "}
            {(leg.resources.memory_bytes / 1024 ** 3).toFixed(2)} GiB reserved ·{" "}
            {leg.resources.timeout ?? "No"} timeout (s)
            {!leg.resources.hard_memory_limit &&
              " · native RAM reservation is advisory"}
          </p>
          {Object.entries(leg.estimate).map(
            ([name, value]) =>
              value &&
              typeof value === "object" && (
                <p key={name}>
                  {name} median {value.median.toPrecision(4)} · range{" "}
                  {value.minimum.toPrecision(4)}–{value.maximum.toPrecision(4)}{" "}
                  · {value.count} attempts
                </p>
              ),
          )}
          {leg.estimate.memory_scope && (
            <p>Memory scope {leg.estimate.memory_scope}</p>
          )}
          <pre>{JSON.stringify(leg.resolved_settings, null, 2)}</pre>
          <pre>{leg.command.join(" ")}</pre>
          <pre>{leg.input}</pre>
          <p>
            Settings SHA-256 <code>{leg.settings_hash}</code>
          </p>
          {leg.input_hash && (
            <p>
              Input SHA-256 <code>{leg.input_hash}</code>
            </p>
          )}
          {leg.runtime_evidence && <p>{leg.runtime_evidence}</p>}
          {Object.entries(leg.engine_inputs ?? {}).map(([name, text]) => (
            <details key={name}>
              <summary>{name}</summary>
              <pre>{text}</pre>
            </details>
          ))}
        </details>
      ))}
      {submit && <button onClick={submit}>Submit reviewed workflow</button>}
    </section>
  );
}

function defaultMethod(preset: string): workflow.Method {
  return {
    preset,
    target: workflow.localTarget,
    cpus: 1,
    memory_gib: 4,
    timeout: null,
    settings: {},
  };
}

function MethodFields({
  method,
  change,
  editProtocol = true,
}: {
  method: workflow.Method;
  change: (method: workflow.Method) => void;
  editProtocol?: boolean;
}) {
  return (
    <div>
      <label>
        CPUs{" "}
        <input
          type="number"
          min={1}
          value={method.cpus}
          onChange={(event) =>
            change({ ...method, cpus: Number(event.target.value) })
          }
        />
      </label>
      <label>
        RAM reservation (GiB){" "}
        <input
          type="number"
          min={0.01}
          step="any"
          value={method.memory_gib}
          onChange={(event) =>
            change({ ...method, memory_gib: Number(event.target.value) })
          }
        />
      </label>
      <label>
        Timeout (seconds){" "}
        <input
          type="number"
          min={1}
          value={method.timeout ?? ""}
          onChange={(event) =>
            change({
              ...method,
              timeout: event.target.value ? Number(event.target.value) : null,
            })
          }
        />
      </label>
      {editProtocol && method.preset === workflow.pyscfPreset && (
        <label>
          SCF cycle limit{" "}
          <input
            type="number"
            min={1}
            max={500}
            value={method.settings.max_cycles ?? ""}
            onChange={(event) =>
              change({
                ...method,
                settings: event.target.value
                  ? { max_cycles: Number(event.target.value) }
                  : {},
              })
            }
          />
        </label>
      )}
    </div>
  );
}

export function CapabilityCatalog({ catalog }: { catalog: workflow.Catalog }) {
  return (
    <details>
      <summary>Calculation capabilities</summary>
      {Object.entries(catalog).map(([target, entries]) => (
        <div key={target}>
          <h4>{target}</h4>
          <ul>
            {Object.entries(entries).map(([engine, info]) => (
              <li key={engine}>
                {engine} ·{" "}
                {info.available ? "Runtime available" : "Unavailable"} ·
                implemented {info.implemented_operations.join(", ")}
                {info.available && info.operations?.length
                  ? ` · verified ${info.operations.join(", ")}`
                  : ""}
                {info.bounded_search_smoke_evidence &&
                  ` · ${info.bounded_search_smoke_evidence}`}
                {info.smoke_evidence && ` · ${info.smoke_evidence}`}
                {!info.available && info.message && ` · ${info.message}`}
              </li>
            ))}
          </ul>
        </div>
      ))}
    </details>
  );
}

export function WorkflowPanel({
  candidate,
  presets,
  catalog,
  benchmark = false,
  monitor = false,
  initialWorkflow = "",
}: {
  benchmark?: boolean;
  monitor?: boolean;
  initialWorkflow?: string;
  candidate: string;
  presets: Record<string, workflow.Preset>;
  catalog: workflow.Catalog;
}) {
  const [objective, setObjective] = useState<workflow.Objective>(
    workflow.frozen,
  );
  const [custom, setCustom] = useState(false);
  const [anion, setAnion] = useState(false);
  const [adsorbate, setAdsorbate] = useState("");
  const [provenance, setProvenance] = useState<Record<string, unknown> | null>(
    null,
  );
  const [prepared, setPrepared] = useState(false);
  const [placements, setPlacements] = useState<string[]>([]);
  const [preparation, setPreparation] = useState<workflow.Method>(
    defaultMethod(workflow.xtbPreset),
  );
  const [xyz, setXyz] = useState("");
  const [host, setHost] = useState("");
  const [guest, setGuest] = useState("");
  const [spins, setSpins] = useState(
    Object.fromEntries(
      workflow.legs.map((leg) => [leg, { charge: 0, multiplicity: 1 }]),
    ) as Record<workflow.LegName, workflow.Spin>,
  );
  const [methods, setMethods] = useState<Record<string, workflow.Method>>({});
  const [preview, setPreview] = useState<workflow.Review | null>(null);
  const [ids, setIds] = useState<string[]>(
    initialWorkflow ? [initialWorkflow] : [],
  );
  const [selected, select] = useState(initialWorkflow);
  const [result, setResult] = useState<workflow.Workflow | null>(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    if (!monitor || initialWorkflow) return;
    let current = true;
    void workflow
      .get<string[]>(
        `${workflow.workflowPath}?candidate=${encodeURIComponent(candidate)}`,
      )
      .then((saved) => {
        if (current) {
          setIds(saved);
          select(saved[0] ?? "");
        }
      })
      .catch((failure) => {
        if (current) setError(String(failure));
      });
    return () => {
      current = false;
    };
  }, [candidate, monitor, initialWorkflow]);

  useEffect(() => {
    if (!selected || !monitor) return;
    let current = true;
    let loading = false;
    async function refresh() {
      if (document.hidden || loading) return;
      loading = true;
      try {
        const status = await workflow.get<workflow.Workflow>(
          `${workflow.workflowPath}/${selected}`,
        );
        if (current) setResult(status);
      } catch (failure) {
        if (current) setError(String(failure));
      } finally {
        loading = false;
      }
    }
    void refresh();
    const timer = window.setInterval(() => {
      if (result?.elapsed_seconds == null) void refresh();
    }, workflow.pollMilliseconds);
    document.addEventListener("visibilitychange", refresh);
    return () => {
      current = false;
      window.clearInterval(timer);
      document.removeEventListener("visibilitychange", refresh);
    };
  }, [selected, monitor, result?.elapsed_seconds]);

  async function run(action: () => Promise<void>) {
    setBusy(true);
    setError("");
    try {
      await action();
    } catch (failure) {
      setError(String(failure));
    } finally {
      setBusy(false);
    }
  }

  const pose = objective === workflow.poseScreen;
  const conformer = objective === workflow.conformerSearch;
  const useCustom = custom || pose || conformer;
  const candidateSystem = !benchmark && !useCustom;
  const optimize = pose || objective === workflow.relaxed;
  const local = catalog[workflow.localTarget];
  const canOptimize =
    local?.xtb?.available && local.xtb.operations?.includes("optimization");
  const canSearch =
    local?.crest?.available && local.crest.bounded_search_smoke_evidence;
  const energyPresets = Object.entries(presets)
    .filter(
      ([, preset]) =>
        preset.frozen_targets.includes(workflow.localTarget) &&
        local?.[preset.engine]?.available &&
        local[preset.engine].operations?.includes(preset.operation),
    )
    .map(([id]) => id);

  async function prepare() {
    const value = await post<workflow.StartingPose>(
      "simulations/starting-pose",
      { candidate, anion, guest: adsorbate.trim() || null },
    );
    setXyz(value.xyz);
    setHost(value.host.join(", "));
    setGuest(value.guest.join(", "));
    setSpins(
      Object.fromEntries(
        workflow.legs.map((leg) => [
          leg,
          {
            ...value.spins[leg],
            multiplicity: value.spins[leg].multiplicity ?? 0,
          },
        ]),
      ) as typeof spins,
    );
    setPrepared(true);
    setProvenance(value.provenance);
  }

  async function review() {
    const geometry =
      useCustom || candidateSystem
        ? { xyz, host: atomMap(host), guest: atomMap(guest), spins }
        : {};
    setPreview(
      await post<workflow.Review>(`${workflow.workflowPath}/preview`, {
        candidate,
        source: candidateSystem
          ? "candidate_tfa"
          : useCustom
            ? "custom"
            : "pf4",
        provenance: candidateSystem ? provenance : null,
        objective,
        methods: conformer ? [] : Object.values(methods),
        placements: pose ? placements : [],
        preparation: optimize || conformer ? preparation : null,
        ...geometry,
      }),
    );
  }

  async function advance(
    id: string,
    refinement?: workflow.Method,
    poses?: string[],
  ) {
    setPreview(
      await post<workflow.Review>(`${workflow.workflowPath}/${id}/advance`, {
        refinement,
        poses,
      }),
    );
  }

  async function submit() {
    const response = await post<workflow.Workflow>(workflow.workflowPath, {
      preview_id: preview?.preview_id,
    });
    setPreview(null);
    setIds((saved) => [
      response.id,
      ...saved.filter((id) => id !== response.id),
    ]);
    select(response.id);
    setResult(response);
    if (!monitor) location.hash = `/jobs?workflow=${response.id}`;
  }

  return (
    <section className="detail-section workflow-panel">
      <h3>{monitor ? "Workflow actions" : "Molecular workflow"}</h3>
      {error && (
        <p className="error" role="alert">
          {error}
        </p>
      )}
      {!monitor && (
        <fieldset disabled={busy} onChange={() => setPreview(null)}>
          <legend>Complex and methods</legend>
          <label>
            Objective{" "}
            <select
              value={objective}
              onChange={(event) => {
                const next = event.target.value as workflow.Objective;
                setObjective(next);
                setMethods({});
                setPreparation(
                  defaultMethod(
                    next === workflow.conformerSearch
                      ? workflow.crestPreset
                      : workflow.xtbPreset,
                  ),
                );
              }}
            >
              <option value={workflow.frozen}>
                {workflow.objectives[workflow.frozen]}
              </option>
              <option value={workflow.relaxed} disabled={!canOptimize}>
                {workflow.objectives[workflow.relaxed]}
              </option>
              <option value={workflow.poseScreen} disabled={!canOptimize}>
                {workflow.objectives[workflow.poseScreen]}
              </option>
              <option value={workflow.conformerSearch} disabled={!canSearch}>
                {workflow.objectives[workflow.conformerSearch]}
              </option>
            </select>
          </label>
          <label>
            Complex{" "}
            <select
              disabled={pose || conformer}
              value={useCustom ? "custom" : benchmark ? "pf4" : "candidate"}
              onChange={(event) => {
                setCustom(event.target.value === "custom");
                setPrepared(false);
              }}
            >
              {benchmark ? (
                <option value="pf4">Bundled PF4–β-cyclodextrin</option>
              ) : (
                <option value="candidate">
                  Candidate representative + TFA
                </option>
              )}
              <option value="custom">Custom XYZ</option>
            </select>
          </label>
          {candidateSystem && (
            <section>
              <h4>System · Cluster {candidate}</h4>
              <label>
                Guest{" "}
                <select
                  value={anion ? "anion" : "neutral"}
                  onChange={(event) => {
                    setAnion(event.target.value === "anion");
                    setPrepared(false);
                  }}
                >
                  <option value="neutral">Neutral TFA · CID 8442</option>
                  <option value="anion">Trifluoroacetate · charge −1</option>
                </select>
              </label>
              <label>
                Alternate adsorbate SMILES{" "}
                <input
                  value={adsorbate}
                  onChange={(event) => {
                    setAdsorbate(event.target.value);
                    setPrepared(false);
                  }}
                />
              </label>
              <button
                onClick={() => {
                  setPreview(null);
                  setPrepared(false);
                  void run(prepare);
                }}
              >
                {busy ? "Working…" : "Prepare starting pose"}
              </button>
              {prepared && (
                <p role="status">
                  Starting pose prepared. Review charges and choose any missing
                  multiplicity.
                </p>
              )}
            </section>
          )}
          {(useCustom || (candidateSystem && prepared)) && (
            <div>
              <label>
                Complex XYZ{" "}
                <textarea
                  rows={8}
                  readOnly={candidateSystem}
                  value={xyz}
                  onChange={(event) => setXyz(event.target.value)}
                />
              </label>
              {!conformer && (
                <>
                  <label>
                    Host atom indices (one-based){" "}
                    <input
                      readOnly={candidateSystem}
                      value={host}
                      onChange={(event) => setHost(event.target.value)}
                    />
                  </label>
                  <label>
                    Guest atom indices (one-based){" "}
                    <input
                      readOnly={candidateSystem}
                      value={guest}
                      onChange={(event) => setGuest(event.target.value)}
                    />
                  </label>
                </>
              )}
              {pose && (
                <div>
                  {placements.map((placement, index) => (
                    <label key={index}>
                      Pose {index + 2} XYZ
                      <textarea
                        rows={5}
                        value={placement}
                        onChange={(event) =>
                          setPlacements(
                            placements.map((value, position) =>
                              position === index ? event.target.value : value,
                            ),
                          )
                        }
                      />
                    </label>
                  ))}
                  <button
                    disabled={placements.length >= workflow.maxAdditionalPoses}
                    onClick={() => {
                      setPreview(null);
                      setPlacements([...placements, ""]);
                    }}
                  >
                    Add starting placement
                  </button>
                  {placements.length > 0 && (
                    <button
                      onClick={() => {
                        setPreview(null);
                        setPlacements(placements.slice(0, -1));
                      }}
                    >
                      Remove last placement
                    </button>
                  )}
                </div>
              )}
              {(conformer ? workflow.legs.slice(0, 1) : workflow.legs).map(
                (leg) => (
                  <div key={leg}>
                    {leg}
                    {(["charge", "multiplicity"] as const).map((field) => (
                      <label key={field}>
                        {field}
                        <input
                          type="number"
                          readOnly={candidateSystem && field === "charge"}
                          value={spins[leg][field]}
                          onChange={(event) =>
                            setSpins({
                              ...spins,
                              [leg]: {
                                ...spins[leg],
                                [field]: Number(event.target.value),
                              },
                            })
                          }
                        />
                      </label>
                    ))}
                  </div>
                ),
              )}
            </div>
          )}
          {(optimize || conformer) && (
            <div>
              <h4>
                {conformer ? "CREST search" : "xTB geometry optimization"}
              </h4>
              <MethodFields method={preparation} change={setPreparation} />
            </div>
          )}
          {!conformer &&
            Object.entries(presets).map(([id, preset]) => {
              const enabled = energyPresets.includes(id);
              if (!enabled) return null;
              return (
                <div key={id}>
                  <label>
                    <input
                      type="checkbox"
                      disabled={!enabled}
                      checked={Boolean(methods[id])}
                      onChange={(event) => {
                        const next = pose ? {} : { ...methods };
                        if (event.target.checked) next[id] = defaultMethod(id);
                        else delete next[id];
                        setMethods(next);
                      }}
                    />
                    {id === workflow.xtbPreset
                      ? "GFN2-xTB"
                      : id === workflow.pyscfPreset
                        ? "PySCF PBE/3-21G"
                        : preset.engine}
                  </label>
                  {methods[id] && (
                    <MethodFields
                      method={methods[id]}
                      change={(value) =>
                        setMethods({ ...methods, [id]: value })
                      }
                    />
                  )}
                </div>
              );
            })}
          <button
            disabled={
              (!conformer && !Object.keys(methods).length) ||
              (pose && placements.length === 0) ||
              (candidateSystem &&
                (!prepared ||
                  workflow.legs.some((leg) => spins[leg].multiplicity < 1)))
            }
            onClick={() => void run(review)}
          >
            Review workflow
          </button>
        </fieldset>
      )}
      {preview && (
        <fieldset disabled={busy}>
          <WorkflowReview preview={preview} submit={() => void run(submit)} />
        </fieldset>
      )}
      {monitor && ids.length > 0 && (
        <label>
          Saved workflow{" "}
          <select
            value={selected}
            onChange={(event) => {
              setPreview(null);
              setResult(null);
              select(event.target.value);
            }}
          >
            {ids.map((id) => (
              <option key={id}>{id}</option>
            ))}
          </select>
        </label>
      )}
      {monitor && result && (
        <>
          <WorkflowFollowup
            key={`followup-${result.id}`}
            result={result}
            energyPresets={energyPresets}
            busy={busy}
            select={(id) => {
              setPreview(null);
              setResult(null);
              select(id);
            }}
            advance={(method, poses) =>
              void run(() => advance(result.id, method, poses))
            }
            invalidate={() => setPreview(null)}
          />
          <RetryControls
            key={`retry-${result.id}`}
            result={result}
            busy={busy}
            invalidate={() => setPreview(null)}
            review={(body) =>
              void run(async () =>
                setPreview(
                  await post<workflow.Review>(
                    `${workflow.workflowPath}/${result.id}/retry`,
                    body,
                  ),
                ),
              )
            }
          />
          <WorkflowComparison
            result={result}
            cancel={(id) =>
              void run(() => post(`tasks/${id}/stop`).then(() => undefined))
            }
          />
        </>
      )}
    </section>
  );
}

function WorkflowFollowup({
  result,
  energyPresets,
  busy,
  select,
  advance,
  invalidate,
}: {
  result: workflow.Workflow;
  energyPresets: string[];
  busy: boolean;
  select: (id: string) => void;
  advance: (method?: workflow.Method, poses?: string[]) => void;
  invalidate: () => void;
}) {
  const [method, setMethod] = useState<workflow.Method | null>(null);
  const [excluded, setExcluded] = useState<string[]>([]);
  const firstMethod = Object.values(result.pose_groups)[0]?.[0]?.preset;
  const choices = energyPresets.filter((id) => id !== firstMethod);
  const top = result.ranked_poses.slice(0, workflow.maxRefinementPoses);
  const selected = top
    .filter(({ pose }) => !excluded.includes(pose))
    .map(({ pose }) => pose);
  const chosen = method ?? (choices.length ? defaultMethod(choices[0]) : null);
  const followup = result.followups[0];
  if (followup)
    return (
      <button onClick={() => select(followup)}>
        Open dependent calculations
      </button>
    );
  if (result.elapsed_seconds == null) return null;
  if (
    result.phase === "preparation" &&
    result.objective !== workflow.conformerSearch
  ) {
    const legs = Object.values(result.preparation);
    const ready =
      result.objective === workflow.relaxed
        ? legs.every((leg) => leg.accepted)
        : legs.some((leg) => leg.accepted);
    return (
      <button disabled={busy || !ready} onClick={() => advance()}>
        Review energies at optimized coordinates
      </button>
    );
  }
  if (
    result.objective !== workflow.poseScreen ||
    result.phase !== "energy" ||
    !chosen ||
    !top.length
  )
    return null;
  return (
    <fieldset disabled={busy} onChange={invalidate}>
      <legend>Refine accepted poses</legend>
      {top.map(({ pose, energy_kcal_mol }) => (
        <label key={pose}>
          <input
            type="checkbox"
            checked={!excluded.includes(pose)}
            onChange={(event) =>
              setExcluded(
                event.target.checked
                  ? excluded.filter((item) => item !== pose)
                  : [...excluded, pose],
              )
            }
          />
          {pose} · {energy_kcal_mol.toFixed(4)} kcal/mol
        </label>
      ))}
      <label>
        Second method{" "}
        <select
          value={chosen.preset}
          onChange={(event) => setMethod(defaultMethod(event.target.value))}
        >
          {choices.map((id) => (
            <option key={id}>{id}</option>
          ))}
        </select>
      </label>
      <MethodFields method={chosen} change={setMethod} />
      <button
        disabled={!selected.length}
        onClick={() => advance(chosen, selected)}
      >
        Review pose refinement
      </button>
    </fieldset>
  );
}

function RetryControls({
  result,
  busy,
  invalidate,
  review,
}: {
  result: workflow.Workflow;
  busy: boolean;
  invalidate: () => void;
  review: (body: {
    methods?: workflow.Method[];
    preparation?: workflow.Method;
  }) => void;
}) {
  const [overrides, setOverrides] = useState<Record<string, workflow.Method>>(
    {},
  );
  if (
    !workflow
      .workflowLegs(result)
      .some((leg) => !workflow.isActive(leg) && !leg.accepted)
  )
    return null;
  const methods = result.retry_preparation
    ? [result.retry_preparation]
    : (result.retry_methods ?? []);
  return (
    <details>
      <summary>Retry unsuccessful legs</summary>
      <fieldset disabled={busy} onChange={invalidate}>
        <legend>Retry reservations</legend>
        {methods.map((method) => (
          <div key={method.preset}>
            <h5>{method.preset}</h5>
            <MethodFields
              method={overrides[method.preset] ?? method}
              editProtocol={false}
              change={(next) =>
                setOverrides({ ...overrides, [method.preset]: next })
              }
            />
          </div>
        ))}
        <button
          onClick={() => {
            const reviewed = methods.map(
              (method) => overrides[method.preset] ?? method,
            );
            review(
              result.retry_preparation
                ? { preparation: reviewed[0] }
                : { methods: reviewed },
            );
          }}
        >
          Review unsuccessful legs for retry
        </button>
      </fieldset>
    </details>
  );
}

import { CapabilityHelp } from "./features/environment/CapabilityHelp";
import type { Catalog } from "./workflowData";
import { useState } from "react";
import { Action, EngineInventory, SchedulerSettings } from "./data";
import { post } from "./api/transport";
import { SlurmSettings } from "./SlurmSettings";
import * as execution from "./execution";

type MolecularPreview = {
  preview_id: string;
  input_hash: string;
  input: string;
  command: string[];
  chemistry: { protocol: string; version: string; protocol_hash: string };
  scheduler_settings?: { partition: string; walltime_hours: number };
};

export function MolecularControls({
  candidate,
  inventory,
  catalog,
  action,
}: {
  candidate: string;
  inventory: EngineInventory;
  catalog: Catalog;
  action: (path: string, body?: Action) => Promise<void>;
}) {
  const [target, setTarget] = useState("local");
  const [runtime, setRuntime] = useState("native");
  const [engineChoice, setEngine] = useState("");
  const [operationChoice, setOperation] = useState("");
  const [xyz, setXyz] = useState("");
  const [charge, setCharge] = useState("0");
  const [multiplicity, setMultiplicity] = useState("1");
  const [cpus, setCpus] = useState("1");
  const [memory, setMemory] = useState("4");
  const [scheduler, setScheduler] = useState<SchedulerSettings>({
    walltime_hours: 1,
    memory_mode: "manual",
  });
  const [timeout, setTimeout] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [review, setReview] = useState<{
    signature: string;
    preview: MolecularPreview;
  }>();
  const targetEntries = Object.entries(catalog[target] ?? {}).filter(
    ([, entry]) => !entry.runtimes,
  );
  const available = Object.entries(inventory[target] ?? {}).filter(
    ([, entry]) => entry.available,
  );
  const engine = available.some(([name]) => name === engineChoice)
    ? engineChoice
    : (available[0]?.[0] ?? "");
  const operations = inventory[target]?.[engine]?.operations ?? [];
  const operation = operations.includes(operationChoice)
    ? operationChoice
    : operations[0];

  const body: Action = {
    kind: execution.MOLECULAR_TASK,
    candidate,
    target,
    runtime,
    processes: Number(cpus),
    memory_gib: Number(memory),
    chemistry: {
      engine,
      operation,
      xyz,
      charge: Number(charge),
      multiplicity: Number(multiplicity),
    },
    ...(timeout && { timeout: Number(timeout) }),
    ...(target === execution.SLURM_MODE && { scheduler }),
  };
  const signature = JSON.stringify(body);
  const preview = review?.signature === signature ? review.preview : undefined;

  async function previewInput() {
    setBusy(true);
    setReview(undefined);
    setError("");
    try {
      const result = await post<MolecularPreview>("preview", body);
      setReview({ signature, preview: result });
    } catch (problem) {
      setError(String(problem));
    } finally {
      setBusy(false);
    }
  }

  async function submit() {
    if (!preview) return;
    setReview(undefined);
    await action("tasks", {
      ...body,
      preview_id: preview.preview_id,
      expected_hash: preview.input_hash,
    });
  }

  return (
    <article>
      <h3>Molecular calculation</h3>
      <div className="controls">
        <label>
          Target
          <select
            value={target}
            onChange={(event) => setTarget(event.target.value)}
          >
            {Object.keys(catalog).map((name) => (
              <option key={name} disabled={!inventory[name]}>
                {name}
              </option>
            ))}
          </select>
        </label>
        <label>
          Engine
          <select
            value={engine}
            onChange={(event) => setEngine(event.target.value)}
            disabled={!available.length}
          >
            {!available.length && <option value="">No verified engines</option>}
            {targetEntries.map(([name, entry]) => (
              <option key={name} value={name} disabled={!entry.available}>
                {name} {entry.version}
              </option>
            ))}
          </select>
        </label>
        <label>
          Operation
          <select
            value={operation ?? ""}
            onChange={(event) => setOperation(event.target.value)}
            disabled={!operation}
          >
            {catalog[target]?.[engine]?.implemented_operations.map((name) => (
              <option
                key={name}
                value={name}
                disabled={!operations.includes(name)}
              >
                {name.replace(/_/g, " ")}
              </option>
            ))}
          </select>
        </label>
      </div>
      {Object.entries(catalog)
        .filter(([name]) => !inventory[name])
        .map(([name, entries]) => (
          <CapabilityHelp
            key={name}
            target={name}
            status={entries.xtb}
            label={name}
          />
        ))}
      {targetEntries.map(([name, entry]) => (
        <CapabilityHelp
          key={name}
          target={target}
          engine={name}
          status={entry}
          label={name}
        />
      ))}
      {Object.entries(catalog[target]?.[engine]?.operation_status ?? {}).map(
        ([name, status]) => (
          <CapabilityHelp
            key={name}
            target={target}
            engine={engine}
            status={status}
            label={name.replace(/_/g, " ")}
          />
        ),
      )}
      {!!engine && (
        <>
          <label>
            XYZ coordinates (Å)
            <textarea
              rows={6}
              value={xyz}
              onChange={(event) => setXyz(event.target.value)}
            />
          </label>
          <div className="controls">
            <label>
              Software environment
              <select
                value={runtime}
                onChange={(event) => setRuntime(event.target.value)}
              >
                <option value="native">
                  Native installation / configured modules
                </option>
                <option value="apptainer">
                  Apptainer / optional host modules
                </option>
              </select>
            </label>
            <label>
              Charge{" "}
              <input
                type="number"
                value={charge}
                onChange={(event) => setCharge(event.target.value)}
              />
            </label>
            <label>
              Multiplicity{" "}
              <input
                type="number"
                min="1"
                value={multiplicity}
                onChange={(event) => setMultiplicity(event.target.value)}
              />
            </label>
            <label>
              CPU budget (threads / engine workers){" "}
              <input
                type="number"
                min="1"
                value={cpus}
                onChange={(event) => setCpus(event.target.value)}
              />
            </label>
            <label>
              Memory (GiB){" "}
              <input
                type="number"
                min="0.125"
                step="0.125"
                value={memory}
                onChange={(event) => setMemory(event.target.value)}
              />
            </label>
            <label>
              Timeout (seconds)
              <input
                type="number"
                min="1"
                value={timeout}
                onChange={(event) => setTimeout(event.target.value)}
              />
            </label>
            {target === execution.SLURM_MODE && (
              <SlurmSettings
                value={scheduler}
                kind={execution.MOLECULAR_TASK}
                onChange={setScheduler}
              />
            )}
            <button
              disabled={busy || !xyz.trim() || !charge || !multiplicity}
              onClick={previewInput}
            >
              Preview molecular input
            </button>
          </div>
        </>
      )}
      <p>
        One node and one scientific driver. CPU budget does not request multiple
        MPI ranks. The backend validates the selected environment; configure its
        executable, modules, and image on the Environment page.
      </p>
      {error && (
        <p role="alert" className="error">
          {error}
        </p>
      )}
      {preview && (
        <>
          <p>
            {preview.chemistry.protocol} · {preview.chemistry.version}
          </p>
          {preview.scheduler_settings && (
            <p>
              {preview.scheduler_settings.partition} ·{" "}
              {preview.scheduler_settings.walltime_hours} h
            </p>
          )}
          <pre>{preview.input}</pre>
          <code>{JSON.stringify(preview.command)}</code>
          <button onClick={submit}>Queue reviewed calculation</button>
        </>
      )}
    </article>
  );
}

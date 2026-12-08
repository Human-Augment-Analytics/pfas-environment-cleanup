import { useNavigate } from "@tanstack/react-router";
import { useState } from "react";
import type { Candidate, Data, InputVersion } from "./data";
import { post } from "./api/transport";
import { useRead } from "./readModel";
import { WorkflowPanel } from "./WorkflowPanel";
import { RunControls } from "./RunControls";
import { MolecularControls } from "./MolecularControls";
import { BatchControls } from "./BatchControls";
import { BulkWorkflow } from "./BulkWorkflow";

const MOLECULAR = "workflow";
const PERIODIC = "qe";
const STANDALONE = "standalone";

export default function SimulationsPage({
  params,
  selected,
}: {
  params: URLSearchParams;
  selected: Set<string>;
}) {
  const navigate = useNavigate();
  const requested = params.get("candidate") ?? "";
  const benchmark = params.get("benchmark") === "pf4";
  const selection = params.has("selection") ? [...selected] : [];
  const [candidate, setCandidate] = useState(
    requested || (selection.length === 1 ? selection[0] : ""),
  );
  const [type, setType] = useState(
    params.has("system") || requested === "tfa" ? PERIODIC : MOLECULAR,
  );
  const [system, setSystem] = useState(
    params.get("system") ?? (requested === "tfa" ? "tfa" : "candidate"),
  );
  const [notice, setNotice] = useState("");
  const [prepareRuntime, setPrepareRuntime] = useState("native");
  const [prepareMemory, setPrepareMemory] = useState(4);
  const [revision, setRevision] = useState(0);
  const capabilities = useRead<Data>("simulations/capabilities");
  const versions = useRead<InputVersion[]>(
    type === PERIODIC && candidate ? "simulations/input-versions" : null,
    revision,
  );
  const identity = useRead<Candidate>(
    candidate ? `candidates/${encodeURIComponent(candidate)}` : null,
  );
  const data = capabilities.value;
  const runtimes = data?.queue?.runtimes;
  const valid = Boolean(identity.value) || benchmark;
  return (
    <>
      <h1>New simulation</h1>
      {selection.length > 0 && (
        <details>
          <summary>{selection.length} selected candidates</summary>
          <p>{selection.join(", ")}</p>
        </details>
      )}
      <div className="controls">
        {benchmark ? (
          <p>PF4–β-cyclodextrin benchmark replay</p>
        ) : (
          <label>
            Candidate cluster ID{" "}
            <input
              value={candidate}
              onChange={(event) => setCandidate(event.target.value)}
            />
          </label>
        )}
        {!benchmark && (
          <label>
            Calculation{" "}
            <select
              value={type}
              onChange={(event) => setType(event.target.value)}
            >
              <option value={MOLECULAR}>Molecular workflow</option>
              <option value={STANDALONE}>
                Standalone molecular calculation
              </option>
              <option value={PERIODIC}>Periodic Quantum ESPRESSO</option>
            </select>
          </label>
        )}
      </div>
      {identity.value && (
        <p>
          Representative CID {identity.value.cid} ·{" "}
          <code>{identity.value.smiles}</code>
        </p>
      )}
      {identity.error && <p role="alert">{identity.error}</p>}
      {capabilities.error && <p role="alert">{capabilities.error}</p>}
      {notice && <p role="status">{notice}</p>}
      {type === MOLECULAR &&
        data?.calculation_presets &&
        data.calculation_catalog &&
        (!candidate && selection.length > 1 ? (
          <BulkWorkflow ids={selection} presets={data.calculation_presets} />
        ) : (
          valid && (
            <WorkflowPanel
              key={candidate}
              candidate={benchmark ? candidate || "tfa" : candidate}
              benchmark={benchmark}
              presets={data.calculation_presets}
              catalog={data.calculation_catalog}
            />
          )
        ))}
      {type === STANDALONE &&
        valid &&
        data?.queue?.engines &&
        data.calculation_catalog && (
          <MolecularControls
            key={candidate}
            candidate={candidate}
            inventory={data.queue.engines}
            catalog={data.calculation_catalog}
            action={action}
          />
        )}
      {type === PERIODIC &&
        (selection.length > 1 && !candidate ? (
          <BatchControls
            ids={selection}
            runtimes={runtimes}
            onQueued={() => {
              void navigate({ to: "/jobs", search: { tab: "queue" } });
            }}
          />
        ) : (
          valid &&
          candidate && (
            <>
              <label>
                Periodic system{" "}
                <select
                  value={system}
                  onChange={(event) => setSystem(event.target.value)}
                >
                  {candidate !== "tfa" && (
                    <>
                      <option value="candidate">Isolated candidate</option>
                      <option value="complex">Candidate–TFA complex</option>
                    </>
                  )}
                  <option value="tfa">Shared TFA</option>
                </select>
              </label>
              <details>
                <summary>Prepare periodic inputs</summary>
                <label>
                  Preparation runtime{" "}
                  <select
                    value={prepareRuntime}
                    onChange={(event) => setPrepareRuntime(event.target.value)}
                  >
                    <option value="native">Native</option>
                    <option
                      value="apptainer"
                      disabled={!runtimes?.apptainer.available}
                    >
                      Apptainer
                    </option>
                  </select>
                </label>
                {prepareRuntime === "apptainer" && (
                  <label>
                    Memory per job (GiB){" "}
                    <input
                      type="number"
                      min="0.125"
                      step="0.125"
                      value={prepareMemory}
                      onChange={(event) =>
                        setPrepareMemory(Number(event.target.value))
                      }
                    />
                  </label>
                )}
                <button
                  disabled={prepareMemory <= 0}
                  onClick={() =>
                    action("tasks", {
                      kind: "prepare",
                      candidate,
                      runtime: prepareRuntime,
                      memory_gib: prepareMemory,
                    })
                  }
                >
                  Prepare QE inputs
                </button>
              </details>
              <button onClick={() => setRevision((previous) => previous + 1)}>
                Refresh input versions
              </button>
              <RunControls
                key={candidate + system}
                candidate={candidate}
                system={system}
                runtimes={runtimes}
                versions={versions.value}
                action={action}
              />
            </>
          )
        ))}
    </>
  );
  async function action(path: string, body?: unknown) {
    try {
      await post(path, body);
      setRevision((previous) => previous + 1);
      setNotice("Request accepted. Follow progress in Jobs.");
    } catch (failure) {
      setNotice(String(failure));
    }
  }
}

import { useNavigate } from "@tanstack/react-router";
import { CapabilityHelp } from "./features/environment/CapabilityHelp";
import { useState } from "react";
import { post } from "./api/transport";
import { WorkflowReview } from "./features/simulations/WorkflowReview";
import * as workflow from "./workflowData";

const MAX_CANDIDATES = 20;
const GROUP_PATH = "workflow-groups";
type GroupReview = {
  preview_id: string;
  reviews: (workflow.Review & { candidate: string })[];
};

export function BulkWorkflow({
  ids,
  presets,
}: {
  ids: string[];
  presets: Record<string, workflow.Preset>;
}) {
  const navigate = useNavigate();
  const [included, setIncluded] = useState(
    ids.length <= MAX_CANDIDATES ? ids : [],
  );
  const [methods, setMethods] = useState<string[]>([]);
  const [prepared, setPrepared] = useState<
    { candidate: string; pose: workflow.StartingPose }[]
  >([]);
  const [failures, setFailures] = useState<Record<string, string>>({});
  const [confirmed, setConfirmed] = useState(false);
  const [review, setReview] = useState<GroupReview | null>(null);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState("");
  const protocols = [workflow.xtbPreset, workflow.pyscfPreset];

  async function run(operation: () => Promise<void>) {
    setBusy(true);
    setMessage("");
    try {
      await operation();
    } catch (error) {
      setMessage(String(error));
    } finally {
      setBusy(false);
    }
  }

  async function prepare() {
    const accepted: typeof prepared = [];
    const rejected: typeof failures = {};
    setReview(null);
    setConfirmed(false);
    for (const candidate of included) {
      setMessage(
        `Preparing cluster ${candidate} · ${accepted.length + Object.keys(rejected).length + 1} of ${included.length}`,
      );
      try {
        const pose = await post<workflow.StartingPose>(
          "simulations/starting-pose",
          { candidate },
        );
        if (
          Object.values(pose.spins).some((spin) => spin.multiplicity === null)
        )
          throw new Error(
            "Requires an explicit spin choice. Configure this candidate individually.",
          );
        accepted.push({ candidate, pose });
      } catch (error) {
        rejected[candidate] = String(error);
      }
    }
    setPrepared(accepted);
    setFailures(rejected);
    setMessage(`${accepted.length} eligible of ${included.length} candidates`);
  }

  async function reviewGroup() {
    setReview(
      await post<GroupReview>(GROUP_PATH + "/preview", {
        specifications: prepared.map(({ candidate, pose }) => ({
          candidate,
          ...pose,
          source: "candidate_tfa",
          objective: workflow.frozen,
          methods: methods.map((preset) => ({
            preset,
            target: workflow.localTarget,
          })),
        })),
      }),
    );
  }

  async function submit() {
    const receipt = await post<{ group_id: string; workflows: string[] }>(
      GROUP_PATH,
      {
        preview_id: review?.preview_id,
      },
    );
    await navigate({ to: "/jobs", search: { group: receipt.group_id } });
  }

  return (
    <section className="detail-section">
      <h2>Grouped frozen interaction · candidate + neutral TFA</h2>
      <fieldset disabled={busy}>
        <legend>
          Choose up to {MAX_CANDIDATES} candidates · {included.length} included
        </legend>
        <details>
          <summary>Candidate subset</summary>
          {ids.map((candidate) => (
            <label key={candidate}>
              <input
                type="checkbox"
                checked={included.includes(candidate)}
                disabled={
                  !included.includes(candidate) &&
                  included.length >= MAX_CANDIDATES
                }
                onChange={(event) => {
                  setIncluded(
                    event.target.checked
                      ? [...included, candidate]
                      : included.filter((id) => id !== candidate),
                  );
                  setPrepared([]);
                  setFailures({});
                  setConfirmed(false);
                  setReview(null);
                  setMessage("");
                }}
              />{" "}
              Cluster {candidate}
            </label>
          ))}
        </details>
        {protocols.map((preset) => (
          <div key={preset}>
            <label>
              <input
                type="checkbox"
                checked={methods.includes(preset)}
                disabled={
                  !presets[preset]?.availability?.[workflow.localTarget]
                    ?.available
                }
                onChange={(event) => {
                  setMethods(
                    event.target.checked
                      ? [...methods, preset]
                      : methods.filter((id) => id !== preset),
                  );
                  setReview(null);
                }}
              />{" "}
              {preset === workflow.xtbPreset ? "GFN2-xTB" : "PySCF PBE/3-21G"}
            </label>
            <CapabilityHelp
              target={workflow.localTarget}
              engine={presets[preset]?.engine}
              status={presets[preset]?.availability?.[workflow.localTarget]}
              label={workflow.protocolName(preset)}
            />
          </div>
        ))}
        <button disabled={!included.length} onClick={() => void run(prepare)}>
          Prepare starting poses
        </button>
        {Object.keys(failures).length > 0 && (
          <ul>
            {Object.entries(failures).map(([id, reason]) => (
              <li key={id}>
                Excluded cluster {id} · {reason}
              </li>
            ))}
          </ul>
        )}
        {prepared.length > 0 && (
          <label>
            <input
              type="checkbox"
              checked={confirmed}
              onChange={(event) => {
                setConfirmed(event.target.checked);
                setReview(null);
              }}
            />{" "}
            Confirm eligible candidates{" "}
            {prepared.map(({ candidate }) => candidate).join(", ")}
          </label>
        )}
        <button
          disabled={!confirmed || !methods.length}
          onClick={() => void run(reviewGroup)}
        >
          Review group
        </button>
        {review?.reviews.map((item) => (
          <details key={item.candidate}>
            <summary>
              Cluster {item.candidate} · {item.legs.length} jobs
            </summary>
            <WorkflowReview preview={item} />
          </details>
        ))}
        {review && (
          <button onClick={() => void run(submit)}>
            Submit reviewed group
          </button>
        )}
      </fieldset>
      {message && <p role="status">{message}</p>}
    </section>
  );
}

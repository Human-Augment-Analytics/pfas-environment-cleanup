import { useState } from "react";
import type { components } from "../../api/generated";
import { useRead } from "../../readModel";

type Recipe = components["schemas"]["Recipe"];

export function RecipeDetails({ id }: { id: string }): JSX.Element {
  const [open, setOpen] = useState(false);
  const [feedback, setFeedback] = useState("");
  const { value, error } = useRead<Recipe>(
    open ? `tasks/${encodeURIComponent(id)}/recipe` : null,
  );
  async function copy(text: string): Promise<void> {
    try {
      await navigator.clipboard.writeText(text);
      setFeedback("Copied.");
    } catch {
      setFeedback(
        "Select the text to copy it; clipboard access is unavailable.",
      );
    }
  }
  return (
    <details onToggle={(event) => setOpen(event.currentTarget.open)}>
      <summary>Commands, replay, and reproducibility</summary>
      {error && <p role="alert">{error}</p>}
      {value && (
        <>
          <p>
            Calculation directory: <code>{value.directory}</code>
          </p>
          <p>
            Replay is an archived recipe. Inspect it before running it from a
            terminal.
          </p>
          {value.replay ? (
            <>
              <pre>{value.replay}</pre>
              <button
                type="button"
                onClick={() => void copy(value.replay ?? "")}
              >
                Copy replay recipe
              </button>
            </>
          ) : (
            <p>No replay recipe was archived for this historical job.</p>
          )}
          <p>
            Configured software and submission-host observations are recorded
            separately from scientific launch observations. Unknown values
            remain unknown.
          </p>
          <pre>
            {JSON.stringify(
              {
                manifest: value.manifest,
                execution_observation: value.execution_observation,
              },
              null,
              2,
            )}
          </pre>
          <button
            type="button"
            onClick={() => void copy(JSON.stringify(value, null, 2))}
          >
            Copy reproducibility metadata
          </button>
        </>
      )}
      <span role="status">{feedback}</span>
    </details>
  );
}

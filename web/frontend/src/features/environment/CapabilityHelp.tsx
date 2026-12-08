import type { Availability } from "../../workflowData";

export function environmentLink(target: string, engine?: string): string {
  const params = new URLSearchParams({ target });
  if (engine) params.set("engine", engine);
  return "#/environment?" + params.toString();
}

export function CapabilityHelp({
  target,
  engine,
  status,
  label,
}: {
  target: string;
  engine?: string;
  status?: Availability;
  label: string;
}): JSX.Element | null {
  if (status?.available) return null;
  return (
    <details>
      <summary title={status?.message ?? undefined}>
        Why is {label} unavailable?
      </summary>
      <p>
        {status?.message ??
          "The dashboard has no capability report for this option."}
      </p>
      <a href={environmentLink(target, engine)}>
        View environment configuration
      </a>
    </details>
  );
}

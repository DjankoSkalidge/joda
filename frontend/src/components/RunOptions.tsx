import type { RunSummary } from "../api/client";
import { formatScore } from "../numbers";

/** A <select>'s options for Training runs: name, mAP50-95 and note, as Inspect and Export list them. */
export function RunOptions({ runs }: { runs: RunSummary[] }) {
  return (
    <>
      {runs.map((run) => (
        <option key={run.name} value={run.name}>
          {run.name}
          {run.scores ? ` · mAP50-95 ${formatScore(run.scores.map50_95)}` : ""}
          {run.note ? ` · ${run.note}` : ""}
        </option>
      ))}
    </>
  );
}

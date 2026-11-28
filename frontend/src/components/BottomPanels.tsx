import { useState } from "react";
import type { Command, LogEvent, ProjectSummary, RunSummary, Session } from "../api/client";
import { formatScore } from "../numbers";
import { ProjectLog } from "./ProjectLog";

/** Project details on the left, the Project log on the right; folds away under its tab. */
export function BottomPanels(props: {
  project?: ProjectSummary;
  runs?: RunSummary[];
  commands?: Command[];
  events?: LogEvent[];
  session?: Session;
}) {
  const [open, setOpen] = useState(true);
  return (
    <section className={`bottom ${open ? "is-open" : ""}`} aria-label="Project details and log">
      <button
        type="button"
        className="bottom-tab"
        onClick={() => setOpen(!open)}
        aria-expanded={open}
        title={open ? "Fold away" : "Show details and log"}
      >
        {open ? "▾" : "▴"}
      </button>
      {open && (
        <div className="bottom-grid">
          <ProjectDetails project={props.project} runs={props.runs} session={props.session} />
          <ProjectLog runs={props.runs ?? []} commands={props.commands ?? []} events={props.events ?? []} />
        </div>
      )}
    </section>
  );
}

function ProjectDetails(props: { project?: ProjectSummary; runs?: RunSummary[]; session?: Session }) {
  const { project, runs, session } = props;
  if (!project) return <div className="panel" />;
  const finished = (runs ?? []).filter((run) => run.state === "finished");
  const best = finished.reduce<RunSummary | null>(
    (top, run) => ((run.scores?.map50_95 ?? -1) > (top?.scores?.map50_95 ?? -1) ? run : top),
    null,
  );
  const rows: [string, string][] = [
    ["Folder", project.path],
    ["Labels", project.pool.labels.join(", ")],
    ["Training runs", `${(runs ?? []).length} (${finished.length} finished)`],
    ["Best run", best ? `${best.name}: mAP50-95 ${formatScore(best.scores?.map50_95)}` : "–"],
    ["jdas", session?.jdas_version ?? ""],
  ];
  return (
    <div className="panel">
      <h2>Project details</h2>
      <dl className="details">
        {rows.map(([term, value]) => (
          <div key={term}>
            <dt>{term}</dt>
            <dd>{value}</dd>
          </div>
        ))}
      </dl>
    </div>
  );
}

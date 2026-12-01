import { useState } from "react";
import type { Command, LogEvent, ProjectSummary, RunSummary, Session } from "../api/client";
import { formatScore } from "../numbers";
import { ProjectLog } from "./ProjectLog";
import { RenameProject } from "./RenameProject";

/** Project details on the left, the Project log on the right; folds away under its tab. */
export function BottomPanels(props: {
  project?: ProjectSummary;
  runs?: RunSummary[];
  commands?: Command[];
  events?: LogEvent[];
  session?: Session;
  onRenamed?: () => void;
  /** "Prefer Tk windows" (ADR 0047), and why windows cannot open here, if so. */
  preferWindows?: boolean;
  onPreferWindows?: (on: boolean) => void;
  windowsReason?: string | null;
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
          <ProjectDetails project={props.project} runs={props.runs} session={props.session}
            onRenamed={props.onRenamed ?? (() => {})} preferWindows={props.preferWindows ?? false}
            onPreferWindows={props.onPreferWindows ?? (() => {})} windowsReason={props.windowsReason ?? null} />
          <ProjectLog commands={props.commands ?? []} events={props.events ?? []} />
        </div>
      )}
    </section>
  );
}

function ProjectDetails(props: {
  project?: ProjectSummary; runs?: RunSummary[]; session?: Session; onRenamed: () => void;
  preferWindows: boolean; onPreferWindows: (on: boolean) => void; windowsReason: string | null;
}) {
  const { project, runs, session } = props;
  if (!project) return <div className="panel" />;
  const finished = (runs ?? []).filter((run) => run.state === "finished");
  const best = finished.reduce<RunSummary | null>(
    (top, run) => ((run.scores?.map50_95 ?? -1) > (top?.scores?.map50_95 ?? -1) ? run : top),
    null,
  );
  const rows: [string, string][] = [
    ["Name", project.name],
    ["Folder", project.path],
    ["Labels", project.pool.labels.join(", ")],
    ["Training runs", `${(runs ?? []).length} (${finished.length} finished)`],
    ["Best run", best ? `${best.name}: mAP50-95 ${formatScore(best.scores?.map50_95)}` : "–"],
    ["jdas", session?.jdas_version ?? ""],
  ];
  return (
    <div className="panel">
      <div className="panel-head">
        <h2>Project details</h2>
        <RenameProject project={project} onRenamed={props.onRenamed} />
      </div>
      <dl className="details">
        {rows.map(([term, value]) => (
          <div key={term}>
            <dt>{term}</dt>
            <dd>{value}</dd>
          </div>
        ))}
      </dl>
      <PreferWindows on={props.preferWindows} onChange={props.onPreferWindows} reason={props.windowsReason} />
    </div>
  );
}

/** "Prefer Tk windows" (ADR 0047): open the tools in their window on this computer instead of over the page. */
function PreferWindows(props: { on: boolean; onChange: (on: boolean) => void; reason: string | null }) {
  return (
    <div className="prefer-windows">
      <label className="check">
        <input type="checkbox" checked={props.on && props.reason === null} disabled={props.reason !== null}
          onChange={(e) => props.onChange(e.target.checked)} aria-describedby="prefer-windows-hint" />
        Prefer Tk windows
      </label>
      <p id="prefer-windows-hint" className="hint">
        {props.reason !== null
          ? `Windows cannot open: ${props.reason}.`
          : "Annotate, inspect and Sort Boxes open in their window on this computer, as from the terminal, " +
            "instead of over the page. Kept in this browser."}
      </p>
    </div>
  );
}

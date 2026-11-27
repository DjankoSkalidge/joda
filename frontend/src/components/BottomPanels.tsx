import { useState } from "react";
import type { Command, LogEvent, ProjectSummary, RunSummary, Session } from "../api/client";
import { formatDuration, formatScore, formatWhen } from "../numbers";
import { lastLines, useCommand } from "./CommandStatus";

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

type Entry = { when: string; key: string; node: React.ReactNode };

const COMMAND_WORDS: Record<Command["command"], string> = {
  "add-to-pool": "Added pictures to the Pool",
  annotate: "Annotated",
  inspect: "Inspected",
  train: "Started training",
  test: "Tested again on the current Test reserve",
  reshuffle: "Reshuffled the Test reserve",
};

/**
 * What happened in the Project, newest first: annotate sessions and add-to-pool runs from the
 * Project log (ADR 0016), the Training runs from their records, and the commands this server
 * started that are in neither: running, failed, or inspect (ADR 0015).
 */
function ProjectLog(props: { runs: RunSummary[]; commands: Command[]; events: LogEvent[] }) {
  const runNames = new Set(props.runs.map((run) => run.name));
  const entries: Entry[] = [];
  for (const run of props.runs) {
    if (!run.date) continue;
    entries.push({ when: run.ended ?? run.date, key: `run-${run.name}`, node: <RunLine run={run} /> });
  }
  props.events.forEach((event, index) => {
    const when = event.ended ?? event.started;
    if (when) entries.push({ when, key: `log-${index}`, node: <EventLine event={event} /> });
  });
  for (const command of props.commands) {
    const succeeded = command.exit_code === 0;
    if (command.command === "train" && command.run && runNames.has(command.run) && succeeded) continue;
    if ((command.command === "annotate" || command.command === "add-to-pool") && succeeded) continue; // in the log file
    entries.push({ when: command.ended ?? command.started, key: `cmd-${command.id}`, node: <CommandLine command={command} /> });
  }
  entries.sort((a, b) => b.when.localeCompare(a.when));

  return (
    <div className="panel">
      <h2>Project log</h2>
      {entries.length === 0 ? (
        <p className="muted">Nothing yet: Training runs and the commands started here show up in this log.</p>
      ) : (
        <ul className="log">
          {entries.map((entry) => (
            <li key={entry.key}>
              <time dateTime={entry.when}>{formatWhen(entry.when)}</time>
              <div>{entry.node}</div>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

function plural(count: number, word: string): string {
  return `${count.toLocaleString()} ${word}${count === 1 ? "" : "s"}`;
}

function EventLine({ event }: { event: LogEvent }) {
  if (event.event === "add-to-pool") {
    const written = event.written ?? 0;
    return (
      <>
        <span>
          Added <strong>{plural(written, "picture")}</strong> to the Pool
          {event.wanted !== null && written < event.wanted && <span className="muted"> (of {event.wanted} asked)</span>}
        </span>
        {event.source && <div className="muted small" title={event.seed !== null ? `seed ${event.seed}` : undefined}>from {event.source}</div>}
        {event.error && <div className="is-problem-text small">stopped: {event.error}</div>}
      </>
    );
  }
  const saved = (event.annotated ?? 0) + (event.negative ?? 0);
  const parts = [
    saved > 0 && plural(saved, "picture"),
    (event.negative ?? 0) > 0 && `${event.negative} of them Negative`,
    (event.discarded ?? 0) > 0 && `${event.discarded} Discarded`,
  ].filter(Boolean);
  return (
    <>
      {event.added_labels.length > 0 && (
        <div>
          Added the Label{event.added_labels.length === 1 ? "" : "s"} <strong>{event.added_labels.join(", ")}</strong>
        </div>
      )}
      {saved > 0 || (event.discarded ?? 0) > 0 ? (
        <span>
          Annotated <strong>{saved > 0 ? plural(saved, "picture") : "nothing new"}</strong>
          {event.checked_labels && <> for <strong>{event.checked_labels.join(", ")}</strong></>}
          {parts.length > 1 && <span className="muted"> · {parts.slice(1).join(", ")}</span>}
        </span>
      ) : null}
    </>
  );
}

function RunLine({ run }: { run: RunSummary }) {
  const verb: Record<RunSummary["state"], string> = {
    running: "Training",
    finished: "Trained",
    stopped: "Stopped",
    failed: "Failed to train",
    crashed: "Crashed while training",
  };
  return (
    <>
      <span>
        {verb[run.state]} <strong>{run.name}</strong>
        {run.state === "running" && <> · {formatDuration(run.date, null)} so far</>}
        {run.scores && <> · mAP50-95 {formatScore(run.scores.map50_95)}</>}
      </span>
      {run.note && <span className="muted"> — {run.note}</span>}
      {run.error && <div className="muted">{run.error}</div>}
    </>
  );
}

function CommandLine({ command }: { command: Command }) {
  const [open, setOpen] = useState(false);
  const running = command.exit_code === null;
  const failed = !running && command.exit_code !== 0;
  return (
    <>
      <button type="button" className="link" onClick={() => setOpen(!open)} aria-expanded={open}>
        {COMMAND_WORDS[command.command]}
        {command.command === "train" && command.run && <> <strong>{command.run}</strong></>}
      </button>
      {running && <span className="muted"> · running</span>}
      {failed && <span className="is-problem-text"> · failed</span>}
      {command.marked && command.marked.length > 0 && (
        <span className="muted"> · {command.marked.length} marked</span>
      )}
      {open && <CommandOutput id={command.id} />}
    </>
  );
}

function CommandOutput({ id }: { id: string }) {
  const detail = useCommand(id);
  if (!detail) return <p className="muted">…</p>;
  const text = lastLines(`${detail.stderr}${detail.stdout}`, 12);
  return (
    <>
      <code className="command-line">jdas {detail.command} {detail.args.join(" ")}</code>
      {text && <pre>{text}</pre>}
    </>
  );
}

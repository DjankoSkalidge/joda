import { useCallback, useRef, useState } from "react";
import type { Command, LogEvent, RunSummary } from "../api/client";
import { BRICK_HEIGHT, STACKS, brickPoints, columnsThatFit, hiveLayout, type Stack } from "../hive";
import { formatDuration, formatScore, formatWhen } from "../numbers";
import { lastLines, useCommand } from "./CommandStatus";

/** One thing that happened: which stack its brick goes on, and its line in the log. */
export type Entry = {
  when: string;
  key: string;
  stack: Stack;
  state: "done" | "running" | "failed";
  node: React.ReactNode;
};

const STACK_NAMES: Record<Stack, string> = { pool: "Pool", annotations: "Annotations", models: "Models" };

const COMMAND_STACKS: Record<Command["command"], Stack> = {
  "add-to-pool": "pool",
  reshuffle: "pool",
  annotate: "annotations",
  inspect: "models",
  train: "models",
  test: "models",
};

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
export function logEntries(runs: RunSummary[], commands: Command[], events: LogEvent[]): Entry[] {
  const runNames = new Set(runs.map((run) => run.name));
  const entries: Entry[] = [];
  for (const run of runs) {
    if (!run.date) continue;
    const state = run.state === "running" ? "running" : run.state === "finished" || run.state === "stopped" ? "done" : "failed";
    entries.push({ when: run.ended ?? run.date, key: `run-${run.name}`, stack: "models", state, node: <RunLine run={run} /> });
  }
  events.forEach((event, index) => {
    const when = event.ended ?? event.started;
    if (!when) return;
    const stack = event.event === "add-to-pool" ? "pool" : "annotations";
    const state = event.error ? "failed" : "done";
    entries.push({ when, key: `log-${index}`, stack, state, node: <EventLine event={event} /> });
  });
  for (const command of commands) {
    const succeeded = command.exit_code === 0;
    if (command.command === "train" && command.run && runNames.has(command.run) && succeeded) continue;
    if ((command.command === "annotate" || command.command === "add-to-pool") && succeeded) continue; // in the log file
    const state = command.exit_code === null ? "running" : succeeded ? "done" : "failed";
    entries.push({
      when: command.ended ?? command.started, key: `cmd-${command.id}`, stack: COMMAND_STACKS[command.command], state,
      node: <CommandLine command={command} />,
    });
  }
  return entries.sort((a, b) => b.when.localeCompare(a.when));
}

/** The Project log: a hive of bricks, one per thing that happened, or the same as a list. */
export function ProjectLog(props: { runs: RunSummary[]; commands: Command[]; events: LogEvent[] }) {
  const [view, setView] = useState<"bricks" | "list">("bricks");
  const entries = logEntries(props.runs, props.commands, props.events);
  return (
    <div className="panel">
      <div className="panel-head">
        <h2>Project log</h2>
        {entries.length > 0 && (
          <div className="view-switch" role="group" aria-label="Show the log as">
            {(["bricks", "list"] as const).map((v) => (
              <button key={v} type="button" aria-pressed={view === v} onClick={() => setView(v)}>
                {v === "bricks" ? "Bricks" : "List"}
              </button>
            ))}
          </div>
        )}
      </div>
      {entries.length === 0 ? (
        <p className="muted">Nothing yet: Training runs and the commands started here show up in this log.</p>
      ) : view === "bricks" ? (
        <Hive entries={entries} />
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

/** How much bigger than its layout units the hive is drawn; a narrow panel shrinks it. */
const SCALE = 1.6;

/**
 * A stack of bricks per step, oldest at the bottom, the newest on top glowing. The stacks are as
 * wide as the panel lets them be, so the hive fills it and stays low. Hovering over a brick, or
 * focusing it, shows its line; clicking it keeps the line under the hive, where a command's
 * output can be opened.
 */
function Hive({ entries }: { entries: Entry[] }) {
  const [over, setOver] = useState<string | null>(null);
  const [pinned, setPinned] = useState<string | null>(null);
  const [room, setRoom] = useState(0); // the panel's width, in pixels; 0 until measured
  const measure = useRef<ResizeObserver | null>(null);
  const hiveRef = useCallback((element: HTMLDivElement | null) => {
    measure.current?.disconnect();
    if (!element || typeof ResizeObserver === "undefined") return;
    measure.current = new ResizeObserver(([seen]) => setRoom(seen?.contentRect.width ?? 0));
    measure.current.observe(element);
  }, []);

  const byStack = Object.fromEntries(
    STACKS.map((stack) => [stack, entries.filter((e) => e.stack === stack).reverse()]), // oldest first
  ) as Record<Stack, Entry[]>;
  const layout = hiveLayout(byStack, undefined, columnsThatFit(room / SCALE));
  const newest = entries[0]?.key;

  const shown = STACKS.flatMap((stack) => layout.bricks[stack]).find((brick) => brick.item.key === over);
  const kept = entries.find((e) => e.key === pinned);
  const toggle = (key: string) => setPinned(pinned === key ? null : key);

  return (
    <div className="hive" ref={hiveRef}>
      <div className="hive-wall" style={{ width: `${layout.width * SCALE}px` }}>
        <svg
          viewBox={`0 0 ${layout.width} ${layout.height}`}
          role="group"
          aria-label="The Project log as bricks, a stack per step, the oldest at the bottom"
          onMouseLeave={() => setOver(null)}
        >
          {STACKS.map((stack) => (
            <g key={stack} className={`hive-stack tone-${stack}`}>
              {layout.bricks[stack].map(({ item: entry, at }) => (
                <g
                  key={entry.key}
                  className={`brick is-${entry.state}${entry.key === newest ? " is-newest" : ""}${entry.key === pinned ? " is-pinned" : ""}`}
                  role="button"
                  tabIndex={0}
                  aria-label={`${STACK_NAMES[stack]}, ${formatWhen(entry.when)}`}
                  aria-describedby={over === entry.key ? "hive-tip" : undefined}
                  aria-pressed={entry.key === pinned}
                  onMouseEnter={() => setOver(entry.key)}
                  onFocus={() => setOver(entry.key)}
                  onBlur={() => setOver(null)}
                  onClick={() => toggle(entry.key)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" || e.key === " ") {
                      e.preventDefault();
                      toggle(entry.key);
                    }
                  }}
                >
                  <polygon points={brickPoints(at)} />
                </g>
              ))}
              <text x={layout.middles[stack]} y={layout.height - 3} textAnchor="middle" className="hive-name">
                {STACK_NAMES[stack]}
              </text>
            </g>
          ))}
        </svg>
        {shown && (
          <div
            id="hive-tip"
            role="tooltip"
            className={`hive-tip tone-${shown.item.stack}`}
            style={{
              left: `${(shown.at.x / layout.width) * 100}%`,
              top: `${((shown.at.y - BRICK_HEIGHT / 2) / layout.height) * 100}%`,
              // near an edge the line grows inwards, so it stays in the panel
              ["--shift" as string]: shown.at.x / layout.width < 0.25 ? "-12%" : shown.at.x / layout.width > 0.75 ? "-88%" : "-50%",
            }}
          >
            <time dateTime={shown.item.when}>{formatWhen(shown.item.when)}</time>
            <div>{shown.item.node}</div>
          </div>
        )}
      </div>
      {kept && (
        <div className={`hive-kept tone-${kept.stack}`}>
          <time dateTime={kept.when}>{formatWhen(kept.when)}</time>
          <div>{kept.node}</div>
          <button type="button" className="link muted" onClick={() => setPinned(null)} aria-label="Close this line">
            ×
          </button>
        </div>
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

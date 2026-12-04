import { useCallback, useRef, useState } from "react";
import type { Command, LogEvent } from "../api/client";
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
  "sort-boxes": "annotations",
  inspect: "models",
  train: "models",
  test: "models",
  quantize: "models",
};

const COMMAND_WORDS: Record<Command["command"], string> = {
  "add-to-pool": "Added pictures to the Pool",
  annotate: "Annotated",
  inspect: "Inspected",
  train: "Started training",
  test: "Tested again on the current Test reserve",
  quantize: "Quantized a model",
  reshuffle: "Reshuffled the Test reserve",
  "sort-boxes": "Sorted Boxes",
};

const EVENT_STACKS: Record<LogEvent["event"], Stack> = {
  "add-to-pool": "pool",
  reshuffle: "pool",
  annotate: "annotations",
  attribute: "annotations",
  "sort-boxes": "annotations",
  train: "models",
  "delete-run": "models",
};

/** In the log file (ADR 0016, 0038), so a command that ended well is shown from there. */
const LOGGED_COMMANDS: Command["command"][] = ["annotate", "add-to-pool", "reshuffle", "sort-boxes"];

function eventState(event: LogEvent): Entry["state"] {
  if (event.event === "train") {
    return event.state === "running" ? "running" : event.state === "failed" || event.state === "crashed" ? "failed" : "done";
  }
  return event.error ? "failed" : "done";
}

/**
 * What happened in the Project, newest first: everything in the Project log (ADR 0016, 0038), and the
 * commands this server started that are not in it: running, failed, or inspect and test (ADR 0015).
 */
export function logEntries(commands: Command[], events: LogEvent[]): Entry[] {
  const trained = new Set(events.filter((event) => event.event === "train" && event.run).map((event) => event.run));
  const entries: Entry[] = [];
  events.forEach((event, index) => {
    const when = event.ended ?? event.started;
    if (!when) return;
    entries.push({ when, key: `log-${index}`, stack: EVENT_STACKS[event.event], state: eventState(event),
                   node: <EventLine event={event} /> });
  });
  for (const command of commands) {
    const succeeded = command.exit_code === 0;
    if (command.command === "train" && command.run && trained.has(command.run) && succeeded) continue;
    if (LOGGED_COMMANDS.includes(command.command) && succeeded) continue;
    const state = command.exit_code === null ? "running" : succeeded ? "done" : "failed";
    entries.push({
      when: command.ended ?? command.started, key: `cmd-${command.id}`, stack: COMMAND_STACKS[command.command], state,
      node: <CommandLine command={command} />,
    });
  }
  return entries.sort((a, b) => b.when.localeCompare(a.when));
}

/** The Project log: a hive of bricks, one per thing that happened, or the same as a list. */
export function ProjectLog(props: { commands: Command[]; events: LogEvent[] }) {
  const [view, setView] = useState<"bricks" | "list">("bricks");
  const entries = logEntries(props.commands, props.events);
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

function boxes(count: number, label?: string | null): string {
  return `${count.toLocaleString()} ${label ? `${label} ` : ""}${count === 1 ? "Box" : "Boxes"}`;
}

function plural(count: number, word: string): string {
  return `${count.toLocaleString()} ${word}${count === 1 ? "" : "s"}`;
}

function EventLine({ event }: { event: LogEvent }) {
  if (event.event === "train") return <RunLine event={event} />;
  if (event.event === "delete-run") return <DeletedLine event={event} />;
  if (event.event === "reshuffle") {
    return (
      <span>
        Reshuffled the Test reserve{event.draw !== null && <>: <strong>Reserve draw {event.draw}</strong></>}
        {event.into !== null && event.out_of !== null && (
          <span className="muted"> · {event.into} in, {event.out_of} out</span>
        )}
      </span>
    );
  }
  if (event.event === "attribute") return <AttributeLine event={event} />;
  if (event.event === "sort-boxes") return <SortLine event={event} />;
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
  const saved = (event.annotated ?? 0) + (event.background ?? 0);
  const parts = [
    saved > 0 && plural(saved, "picture"),
    (event.background ?? 0) > 0 && `${event.background} of them Background`,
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

/** A change to a Label's Attribute (ADR 0050). */
function AttributeLine({ event }: { event: LogEvent }) {
  const what = <><strong>{event.label}</strong>'s <strong>{event.attribute}</strong></>;
  const changed = (event.boxes ?? 0) > 0 ? <span className="muted"> · {boxes(event.boxes ?? 0)}</span> : null;
  switch (event.action) {
    case "add":
      return <span>Added the Attribute {what}: {(event.choices ?? []).join(", ")}</span>;
    case "rename":
      return <span>Renamed {what} to <strong>{event.to}</strong>{changed}</span>;
    case "add-choice":
      return <span>Added the Choice <strong>{event.choice}</strong> to {what}</span>;
    case "rename-choice":
      return <span>Renamed {what}'s Choice {event.choice} to <strong>{event.to}</strong>{changed}</span>;
    case "remove-choice":
      return <span>Removed the Choice <strong>{event.choice}</strong> from {what}{changed}</span>;
    default:
      return <span>Deleted the Attribute {what}{changed}</span>;
  }
}

/** A Sort Boxes session (ADR 0050). */
function SortLine({ event }: { event: LogEvent }) {
  const parts = [
    (event.deleted ?? 0) > 0 && `${event.deleted} deleted`,
    (event.skipped ?? 0) > 0 && `${event.skipped} skipped`,
    (event.left ?? 0) > 0 && `${event.left} still unset`,
  ].filter(Boolean);
  return (
    <span>
      Set <strong>{event.attribute}</strong> on <strong>{boxes(event.sorted ?? 0, event.label)}</strong>
      {parts.length > 0 && <span className="muted"> · {parts.join(", ")}</span>}
    </span>
  );
}

const RUN_VERBS: Record<NonNullable<LogEvent["state"]>, string> = {
  running: "Training",
  finished: "Trained",
  stopped: "Stopped",
  failed: "Failed to train",
  crashed: "Crashed while training",
};

/** A Training run from its lines in the Project log; its score is its own test's, as it ended (ADR 0038). */
function RunLine({ event }: { event: LogEvent }) {
  return (
    <>
      <span>
        {RUN_VERBS[event.state ?? "finished"]} <strong>{event.run}</strong>
        {event.state === "running" && event.started && <> · {formatDuration(event.started, null)} so far</>}
        {event.map50_95 !== null && <> · mAP50-95 {formatScore(event.map50_95)}</>}
      </span>
      {event.note && <span className="muted"> — {event.note}</span>}
      {event.error && <div className="muted">{event.error}</div>}
    </>
  );
}

function DeletedLine({ event }: { event: LogEvent }) {
  return (
    <>
      <span>
        Deleted the Training run <strong>{event.run}</strong>
        {event.map50_95 !== null && <span className="muted"> · it scored mAP50-95 {formatScore(event.map50_95)}</span>}
      </span>
      {(event.model || event.trained) && (
        <div className="muted small">
          {event.model}
          {event.model && event.trained && ", "}
          {event.trained && <>trained {formatWhen(event.trained)}</>}
        </div>
      )}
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

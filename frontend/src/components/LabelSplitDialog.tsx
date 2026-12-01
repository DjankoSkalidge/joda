import { useEffect, useState } from "react";
import { api, detailOf, started, type Config, type PoolSummary, type SplitState } from "../api/client";
import { lastLines, useCommand } from "./CommandStatus";
import { openHere, useWindows } from "../windows";
import { Modal } from "./Modal";

/** Where Boxes are sorted: over this page, or on a phone or tablet on this network (ADR 0046). */
const SPLIT_ON = "jdas-split-on";

function loadRemote(): boolean {
  try {
    return window.localStorage.getItem(SPLIT_ON) === "device";
  } catch {
    return false;
  }
}

function saveRemote(remote: boolean) {
  try {
    window.localStorage.setItem(SPLIT_ON, remote ? "device" : "here");
  } catch {
    // Private browsing: the choice lasts until the page is loaded again.
  }
}

/** The new Labels as typed: trimmed, the empty fields left out. */
export function newLabels(fields: string[]): string[] {
  return fields.map((field) => field.trim()).filter((field) => field !== "");
}

/** Why these new Labels cannot be a split of `old`, or null when they can (as split-label checks, ADR 0046). */
export function splitProblem(old: string, into: string[], labels: string[], min: number, max: number): string | null {
  if (!old) return "Choose the Label to split";
  if (into.length < min) return `Name at least ${min} new Labels`;
  if (into.length > max) return `At most ${max} new Labels`;
  if (into.some((label) => label.includes(","))) return "A Label has no commas";
  if (into.includes(old)) return `${old} is the Label being split; give the new ones names of their own`;
  const taken = into.filter((label) => labels.includes(label));
  if (taken.length > 0) return `Already in the Label set: ${taken.join(", ")}`;
  const twice = into.filter((label, i) => into.indexOf(label) !== i);
  if (twice.length > 0) return `The same new Label twice: ${twice[0]}`;
  return null;
}

function WhereSwitch(props: { remote: boolean; onChange: (remote: boolean) => void; id: string }) {
  const { inWindow } = useWindows();
  return (
    <label className={`remote-card ${props.remote ? "is-on" : ""}`}>
      <span className="remote-card-text">
        <strong id={`${props.id}-remote`}>Sort on a phone or tablet</strong>
        <span id={`${props.id}-remote-hint`} className="hint">
          {props.remote
            ? "A link and QR code to open on a phone, tablet or another computer on the same Wi-Fi."
            : inWindow
              ? "Off: Boxes are sorted in split-label's window on this computer (Prefer Tk windows)."
              : "Off: Boxes are sorted right here, over the Dashboard."}
        </span>
      </span>
      <input
        type="checkbox"
        role="switch"
        className="switch"
        aria-labelledby={`${props.id}-remote`}
        aria-describedby={`${props.id}-remote-hint`}
        checked={props.remote}
        onChange={(e) => props.onChange(e.target.checked)}
      />
    </label>
  );
}

/** Split Label (ADR 0046): the Label to split, its new Labels, and where to sort its Boxes. */
export function LabelSplitDialog(props: {
  open: boolean;
  pool?: PoolSummary;
  config?: Config;
  onClose: () => void;
  /** Sorting here: the view opens over the page with this state. */
  onOpened: (state: SplitState) => void;
  /** Sorting on a device: the split-label --remote command started. */
  onStarted: (id: string) => void;
}) {
  const windows = useWindows();
  const [old, setOld] = useState("");
  const [fields, setFields] = useState(["", ""]);
  const [remote, setRemote] = useState(loadRemote);
  const [problem, setProblem] = useState<string | null>(null);
  const [sending, setSending] = useState(false);
  const min = props.config?.label_split.min_into ?? 2;
  const max = props.config?.label_split.max_into ?? 6;
  const counts = props.pool?.label_counts.filter((count) => count.boxes > 0) ?? [];
  const labels = props.pool?.labels ?? [];
  const chosen = counts.some((count) => count.label === old) ? old : (counts[0]?.label ?? "");
  const into = newLabels(fields);
  const wrong = splitProblem(chosen, into, labels, min, max);

  const submit = async (event: React.FormEvent) => {
    event.preventDefault();
    if (wrong) return;
    setProblem(null);
    setSending(true);
    if (remote) {
      const result = await started(api.POST("/api/commands/split-label", { body: { action: "start", label: chosen, into, remote } }));
      setSending(false);
      if (!result.ok) return setProblem(result.detail);
      setFields(["", ""]);
      return props.onStarted(result.data.id);
    }
    const result = await openHere(windows.inWindow,
      () => api.POST("/api/label-split", { body: { action: "start", label: chosen, into } }),
      () => api.POST("/api/commands/split-label", { body: { action: "start", label: chosen, into, remote: false } }));
    setSending(false);
    if (!result.ok) return setProblem(result.detail);
    setFields(["", ""]);
    if ("window" in result.data) return windows.onWindow(result.data.window);
    props.onOpened(result.data.view);
  };

  return (
    <Modal open={props.open} className="annotate-dialog" labelledBy="split-title" onClose={props.onClose}>
      <form className="form" onSubmit={submit}>
        <header className="overlay-head">
          <h2 id="split-title">Split Label</h2>
          <button type="button" className="ghost" onClick={props.onClose} aria-label="Close">✕</button>
        </header>
        <p className="hint">
          Sort the Boxes of one Label into new ones, a Box at a time; every decision is saved at once, so it can take
          several sessions. The new Labels join the Label set right after it, and it leaves once its last Box is sorted.
        </p>
        <div className="field">
          <label htmlFor="split-old">Label to split</label>
          <select id="split-old" value={chosen} onChange={(e) => setOld(e.target.value)} disabled={counts.length === 0}>
            {counts.map((count) => (
              <option key={count.label} value={count.label}>
                {count.label} — {count.boxes.toLocaleString()} {count.boxes === 1 ? "Box" : "Boxes"}
              </option>
            ))}
          </select>
        </div>
        <fieldset className="field">
          <legend>Into</legend>
          <div className="split-fields">
            {fields.map((field, i) => (
              <span key={i} className="split-field">
                <span className="muted">{i + 1}</span>
                <input
                  aria-label={`New Label ${i + 1}`}
                  value={field}
                  placeholder={i === 0 ? "e.g. left_hand" : i === 1 ? "e.g. right_hand" : ""}
                  onChange={(e) => setFields(fields.map((f, j) => (j === i ? e.target.value : f)))}
                />
                {fields.length > min && (
                  <button type="button" className="ghost" aria-label={`Remove new Label ${i + 1}`}
                    onClick={() => setFields(fields.filter((_, j) => j !== i))}>✕</button>
                )}
              </span>
            ))}
          </div>
          {fields.length < max && (
            <button type="button" onClick={() => setFields([...fields, ""])}>+ another</button>
          )}
          <p className="hint">
            {min} to {max} new names. While the split runs, annotate draws the new Labels instead of {chosen || "it"},
            and Training runs leave them all out.
          </p>
        </fieldset>
        <WhereSwitch id="split" remote={remote} onChange={(on) => { setRemote(on); saveRemote(on); }} />
        {(problem ?? (into.length > 0 ? wrong : null)) && (
          <p className="hint is-problem" role="alert">{problem ?? wrong}</p>
        )}
        <div className="button-row end">
          <button type="button" className="ghost" onClick={props.onClose}>Cancel</button>
          <button type="submit" className="primary" disabled={sending || wrong !== null} title={wrong ?? undefined}>
            Start sorting
          </button>
        </div>
      </form>
    </Modal>
  );
}

/** Sort Boxes (ADR 0046): continue the Label split in progress, or cancel it. */
export function SortBoxesDialog(props: {
  open: boolean;
  pool?: PoolSummary;
  onClose: () => void;
  onOpened: (state: SplitState) => void;
  onStarted: (id: string) => void;
  onCancelled: (id: string) => void;
}) {
  const windows = useWindows();
  const [remote, setRemote] = useState(loadRemote);
  const [problem, setProblem] = useState<string | null>(null);
  const [sending, setSending] = useState(false);
  const [confirming, setConfirming] = useState(false);
  const split = props.pool?.label_split;
  useEffect(() => {
    if (!props.open) setConfirming(false);
  }, [props.open]);
  if (!split) return null;

  const go = async () => {
    setProblem(null);
    setSending(true);
    if (remote) {
      const result = await started(api.POST("/api/commands/split-label", { body: { action: "continue", into: [], remote } }));
      setSending(false);
      if (!result.ok) return setProblem(result.detail);
      return props.onStarted(result.data.id);
    }
    const result = await openHere(windows.inWindow,
      () => api.POST("/api/label-split", { body: { action: "continue", into: [] } }),
      () => api.POST("/api/commands/split-label", { body: { action: "continue", into: [], remote: false } }));
    setSending(false);
    if (!result.ok) return setProblem(result.detail);
    if ("window" in result.data) return windows.onWindow(result.data.window);
    props.onOpened(result.data.view);
  };
  const cancel = async () => {
    setProblem(null);
    setSending(true);
    const result = await started(api.POST("/api/commands/split-label", { body: { action: "cancel", into: [], remote: false } }));
    setSending(false);
    if (!result.ok) return setProblem(result.detail);
    setConfirming(false);
    props.onCancelled(result.data.id);
  };

  return (
    <Modal open={props.open} className="annotate-dialog" labelledBy="sort-title" onClose={props.onClose}>
      <div className="form">
        <header className="overlay-head">
          <h2 id="sort-title">Sort Boxes</h2>
          <button type="button" className="ghost" onClick={props.onClose} aria-label="Close">✕</button>
        </header>
        <p>
          Splitting <strong>{split.old}</strong> into <strong>{split.new.join(", ")}</strong>:{" "}
          {split.boxes_left.toLocaleString()} {split.boxes_left === 1 ? "Box" : "Boxes"} left to sort, in{" "}
          {split.images_left.toLocaleString()} {split.images_left === 1 ? "image" : "images"}.
        </p>
        <WhereSwitch id="sort" remote={remote} onChange={(on) => { setRemote(on); saveRemote(on); }} />
        {confirming ? (
          <div className="notice">
            <p>
              Every Box sorted into {split.new.join(", ")} goes back to <strong>{split.old}</strong>, and the new Labels
              leave the Label set. Boxes deleted while sorting stay deleted.
            </p>
            <div className="button-row end">
              <button type="button" className="ghost" onClick={() => setConfirming(false)}>Keep sorting</button>
              <button type="button" className="danger" onClick={cancel} disabled={sending}>Cancel the Label split</button>
            </div>
          </div>
        ) : null}
        {problem && <p className="hint is-problem" role="alert">{problem}</p>}
        <div className="button-row end">
          {!confirming && (
            <button type="button" className="danger" onClick={() => setConfirming(true)} disabled={sending}>
              Cancel the Label split…
            </button>
          )}
          <span className="spacer" />
          <button type="button" className="primary" onClick={go} disabled={sending}>Continue sorting</button>
        </div>
      </div>
    </Modal>
  );
}

/**
 * Sorting on a device, started here (split-label --remote): its QR code and link while it runs, a
 * Stop, and how it ended; or a cancel, while it runs and how it ended.
 */
export function SplitStatus(props: { id: string | null; onEnd?: () => void }) {
  const detail = useCommand(props.id);
  const ended = detail?.exit_code !== null && detail?.exit_code !== undefined;
  const [problem, setProblem] = useState<string | null>(null);
  const { onEnd } = props;
  const link = detail?.link ?? null;
  const cancelling = detail?.args.includes("--cancel") ?? false;
  useEffect(() => {
    if (ended) onEnd?.();
  }, [ended, onEnd]);

  if (props.id === null) return null;
  if (ended) {
    const failed = detail.exit_code !== 0;
    const output = lastLines(failed ? detail.stderr : detail.stdout);
    return (
      <div className={`status ${failed ? "is-failed" : "is-done"}`} role="status">
        <p>{failed ? `Failed (exit code ${detail.exit_code})` : cancelling ? "The Label split is cancelled." : "Sorting has ended."}</p>
        {output && <pre>{output}</pre>}
      </div>
    );
  }
  if (cancelling) {
    return <p className="status is-running" role="status"><span className="pulse" aria-hidden="true" /> Cancelling the Label split…</p>;
  }
  if (!link || !detail) {
    return <p className="status is-running" role="status"><span className="pulse" aria-hidden="true" /> Starting split-label…</p>;
  }
  const stop = async () => {
    setProblem(null);
    const { error, response } = await api.POST("/api/commands/{id}/stop", { params: { path: { id: detail.id } } });
    if (!response.ok) setProblem(detailOf(response, error));
  };
  return (
    <div className="remote-annotate" role="status">
      {detail.link_qr && <img src={detail.link_qr} alt="QR code of the link to sort Boxes on another device" />}
      <div className="remote-annotate-text">
        <p>
          <span className="pulse" aria-hidden="true" /> Scan the code with the phone or tablet's camera to sort Boxes there.
        </p>
        <p className="small muted">It must be on the same Wi-Fi as this computer. Anyone on that network with this link can sort, so share it with no one.</p>
        <div className="remote-annotate-actions">
          <a className="button" href={link} target="_blank" rel="noreferrer">Open the sorting page</a>
          <button type="button" className="danger" onClick={stop} title="End the session; every decision is saved already">Stop</button>
        </div>
        {problem && <p className="problem" role="alert">{problem}</p>}
      </div>
    </div>
  );
}

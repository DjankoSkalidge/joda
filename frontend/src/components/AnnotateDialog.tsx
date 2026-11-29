import { useState } from "react";
import { api, started, type RunSummary } from "../api/client";
import { Modal } from "./Modal";

/** Where annotate opens: a window on this computer, or a page on a phone, tablet or other computer (ADR 0036). */
export type AnnotateOn = "here" | "device";

const ANNOTATE_ON = "jdas-annotate-on";

function loadAnnotateOn(): AnnotateOn {
  try {
    return window.localStorage.getItem(ANNOTATE_ON) === "device" ? "device" : "here";
  } catch {
    return "here";
  }
}

function saveAnnotateOn(on: AnnotateOn) {
  try {
    window.localStorage.setItem(ANNOTATE_ON, on);
  } catch {
    // Private browsing: the choice lasts until the page is loaded again.
  }
}

/** The Labels to send as `only_labels`: empty when every Label is ticked, an ordinary session (ADR 0034). */
export function onlyLabels(labels: string[], off: ReadonlySet<string>): string[] {
  const ticked = labels.filter((label) => !off.has(label));
  return ticked.length === labels.length ? [] : ticked;
}

/**
 * The annotate config popup (ADR 0044): whether to annotate on a phone or tablet, with more than one
 * Label, the Labels to check the images for, and a run to suggest Boxes from (ADR 0045). It stays
 * mounted, so the choices last until the page is loaded again; where to annotate is kept in this browser.
 */
export function AnnotateDialog(props: {
  open: boolean;
  labels: string[];
  /** The Training runs; those with an ONNX model can suggest Boxes. */
  runs: RunSummary[];
  /** Why no window can open on this computer (no display), so only a device can be chosen. */
  hereReason: string | null;
  onClose: () => void;
  onStarted: (id: string, remote: boolean) => void;
}) {
  const [chosenOn, setChosenOn] = useState<AnnotateOn>(loadAnnotateOn);
  // The unticked Labels, so a Label added later starts ticked.
  const [off, setOff] = useState<Set<string>>(new Set());
  const [suggestFrom, setSuggestFrom] = useState("");
  const [problem, setProblem] = useState<string | null>(null);
  const [sending, setSending] = useState(false);
  const models = props.runs.filter((run) => run.onnx).reverse(); // newest first
  // A run deleted since it was chosen: no Suggestions.
  const suggesting = models.some((run) => run.name === suggestFrom) ? suggestFrom : "";
  const remote = chosenOn === "device" || props.hereReason !== null;
  const { labels } = props;
  const only = onlyLabels(labels, off);
  const none = labels.length > 0 && labels.every((label) => off.has(label));

  const chooseRemote = (on: boolean) => {
    const next = on ? "device" : "here";
    setChosenOn(next);
    saveAnnotateOn(next);
  };
  const toggleLabel = (label: string) =>
    setOff((now) => {
      const next = new Set(now);
      if (!next.delete(label)) next.add(label);
      return next;
    });

  const submit = async (event: React.FormEvent) => {
    event.preventDefault();
    setProblem(null);
    setSending(true);
    const result = await started(
      api.POST("/api/commands/annotate", {
        body: { add_labels: [], redo: [], only_labels: only, remote, suggest_from: suggesting || null },
      }),
    );
    setSending(false);
    if (!result.ok) return setProblem(result.detail);
    props.onStarted(result.data.id, remote);
  };

  return (
    <Modal open={props.open} className="annotate-dialog" labelledBy="annotate-title" onClose={props.onClose}>
      <form className="form" onSubmit={submit}>
        <header className="overlay-head">
          <h2 id="annotate-title">Annotate</h2>
          <button type="button" className="ghost" onClick={props.onClose} aria-label="Close">✕</button>
        </header>
        <p className="hint">Shows the Pool's Unannotated and Incomplete images, one at a time, to draw their Boxes.</p>
        <label className={`remote-card ${remote ? "is-on" : ""} ${props.hereReason ? "is-locked" : ""}`}>
          <span className="remote-card-text">
            <strong id="annotate-remote">Annotate on a phone or tablet</strong>
            <span id="annotate-remote-hint" className="hint">
              {props.hereReason
                ? `${props.hereReason}, so annotate runs as a page for a device on this network.`
                : remote
                  ? "A link and QR code to open on a phone, tablet or another computer on the same Wi-Fi."
                  : "Off: a window opens on the computer that runs jdas."}
            </span>
          </span>
          <input
            type="checkbox"
            role="switch"
            className="switch"
            aria-labelledby="annotate-remote"
            aria-describedby="annotate-remote-hint"
            checked={remote}
            disabled={props.hereReason !== null}
            onChange={(e) => chooseRemote(e.target.checked)}
          />
        </label>
        {labels.length > 1 && (
          <fieldset className="field">
            <legend>Check the images for</legend>
            <div className="label-rows">
              {labels.map((label) => (
                <label key={label} className="check">
                  <input type="checkbox" checked={!off.has(label)} onChange={() => toggleLabel(label)} />
                  {label}
                </label>
              ))}
            </div>
            <p className="hint">
              {only.length === 0
                ? "Every Label. Untick one to check the images for the others only; its Boxes stay as they are, locked."
                : "Shows the images not yet checked for the ticked Labels. Boxes of the others are locked."}
            </p>
          </fieldset>
        )}
        {models.length > 0 && (
          <div className="field">
            <label htmlFor="annotate-suggest">Suggest Boxes from</label>
            <select id="annotate-suggest" value={suggesting} onChange={(e) => setSuggestFrom(e.target.value)}>
              <option value="">No Suggestions</option>
              {models.map((model) => (
                <option key={model.name} value={model.name}>
                  {model.name}
                  {model.note ? ` — ${model.note}` : ""}
                </option>
              ))}
            </select>
            <p className="hint">
              {suggesting
                ? "Each image starts with this run's Boxes, each Label at its own Confidence threshold. Delete the wrong ones: Save & Next keeps the rest."
                : "Draw every Box by hand. Or choose a run, and each image starts with the Boxes its model draws."}
            </p>
          </div>
        )}
        {problem && <p className="hint is-problem" role="alert">{problem}</p>}
        <div className="button-row end">
          <button type="button" className="ghost" onClick={props.onClose}>Cancel</button>
          <button type="submit" className="primary" disabled={sending || none} title={none ? "Tick at least one Label" : undefined}>
            Start annotating
          </button>
        </div>
      </form>
    </Modal>
  );
}

import { useState } from "react";
import { api, started, type AnnotateState, type RunSummary } from "../api/client";
import { openHere, useWindows } from "../windows";
import { Modal } from "./Modal";

/** Where annotate opens: over the Dashboard (ADR 0047), or a page on a phone, tablet or other computer (ADR 0036). */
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
  onClose: () => void;
  /** Annotate opened over the Dashboard, held by jdas serve itself (ADR 0047). */
  onOpened: (state: AnnotateState) => void;
  /** annotate --remote started, for a phone or tablet (ADR 0036). */
  onStarted: (id: string) => void;
}) {
  const windows = useWindows();
  const [chosenOn, setChosenOn] = useState<AnnotateOn>(loadAnnotateOn);
  // The unticked Labels, so a Label added later starts ticked.
  const [off, setOff] = useState<Set<string>>(new Set());
  const [suggestFrom, setSuggestFrom] = useState("");
  const [problem, setProblem] = useState<string | null>(null);
  const [sending, setSending] = useState(false);
  const models = props.runs.filter((run) => run.onnx).reverse(); // newest first
  // A run deleted since it was chosen: no Suggestions.
  const suggesting = models.some((run) => run.name === suggestFrom) ? suggestFrom : "";
  const remote = chosenOn === "device";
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
    const body = { add_labels: [], redo: [], only_labels: only, suggest_from: suggesting || null };
    if (remote) {
      const result = await started(api.POST("/api/commands/annotate", { body: { ...body, remote: true } }));
      setSending(false);
      if (!result.ok) return setProblem(result.detail);
      return props.onStarted(result.data.id);
    }
    const result = await openHere(windows.inWindow, () => api.POST("/api/annotate", { body }),
      () => api.POST("/api/commands/annotate", { body: { ...body, remote: false } }));
    setSending(false);
    if (!result.ok) return setProblem(result.detail);
    if ("window" in result.data) return windows.onWindow(result.data.window);
    props.onOpened(result.data.view);
  };

  return (
    <Modal open={props.open} className="annotate-dialog" labelledBy="annotate-title" onClose={props.onClose}>
      <form className="form" onSubmit={submit}>
        <header className="overlay-head">
          <h2 id="annotate-title">Annotate</h2>
          <button type="button" className="ghost" onClick={props.onClose} aria-label="Close">✕</button>
        </header>
        <p className="hint">Shows the Pool's Unannotated and Incomplete images, one at a time, to draw their Boxes.</p>
        <label className={`remote-card ${remote ? "is-on" : ""}`}>
          <span className="remote-card-text">
            <strong id="annotate-remote">Annotate on a phone or tablet</strong>
            <span id="annotate-remote-hint" className="hint">
              {remote
                ? "A link and QR code to open on a phone, tablet or another computer on the same Wi-Fi."
                : windows.inWindow
                  ? "Off: images are annotated in annotate's window on this computer (Prefer Tk windows)."
                  : "Off: images are annotated right here, over the Dashboard."}
            </span>
          </span>
          <input
            type="checkbox"
            role="switch"
            className="switch"
            aria-labelledby="annotate-remote"
            aria-describedby="annotate-remote-hint"
            checked={remote}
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

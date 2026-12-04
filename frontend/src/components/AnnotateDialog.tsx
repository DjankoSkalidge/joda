import { useState } from "react";
import { api, started, type AnnotateState, type RunSummary } from "../api/client";
import { useSubmit } from "../useSubmit";
import { useOpenAnnotate } from "../windows";
import { exportedRuns } from "../numbers";
import { useRemoteChoice } from "../storage";
import { DialogForm } from "./Modal";
import { RemoteSwitch } from "./Remote";

/** Where annotate opens: over the Dashboard (ADR 0047), or a page on a phone, tablet or other computer (ADR 0036). */
const ANNOTATE_ON = "jdas-annotate-on";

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
  const openAnnotate = useOpenAnnotate();
  const { sending, problem, send } = useSubmit();
  const [remote, chooseRemote] = useRemoteChoice(ANNOTATE_ON);
  // The unticked Labels, so a Label added later starts ticked.
  const [off, setOff] = useState<Set<string>>(new Set());
  const [suggestFrom, setSuggestFrom] = useState("");
  const models = exportedRuns(props.runs);
  // A run deleted since it was chosen: no Suggestions.
  const suggesting = models.some((run) => run.name === suggestFrom) ? suggestFrom : "";
  const { labels } = props;
  const only = onlyLabels(labels, off);
  const none = labels.length > 0 && labels.every((label) => off.has(label));

  const toggleLabel = (label: string) =>
    setOff((now) => {
      const next = new Set(now);
      if (!next.delete(label)) next.add(label);
      return next;
    });

  const submit = async () => {
    const body = { add_labels: [], redo: [], only_labels: only, suggest_from: suggesting || null };
    if (remote) {
      const result = await send(() => started(api.POST("/api/commands/annotate", { body: { ...body, remote: true } })));
      if (result) props.onStarted(result.data.id);
      return;
    }
    const result = await send(() => openAnnotate(body));
    if (result?.data) props.onOpened(result.data);
  };

  return (
    <DialogForm
      open={props.open}
      className="annotate-dialog"
      titleId="annotate-title"
      title="Annotate"
      onClose={props.onClose}
      onSubmit={() => void submit()}
      problem={problem}
      actions={
        <button type="submit" className="primary" disabled={sending || none} title={none ? "Tick at least one Label" : undefined}>
          Start annotating
        </button>
      }
    >
      <p className="hint">Shows the Pool's Unannotated and Incomplete images, one at a time, to draw their Boxes.</p>
      <RemoteSwitch id="annotate" title="Annotate on a phone or tablet" doneHere="images are annotated" windowOf="annotate's"
        remote={remote} onChange={chooseRemote} />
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
    </DialogForm>
  );
}

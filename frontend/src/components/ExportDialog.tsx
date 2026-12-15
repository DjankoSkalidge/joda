import { useState } from "react";
import { api, started, type Precision, type RunSummary } from "../api/client";
import { exportedRuns } from "../numbers";
import { useSubmit } from "../useSubmit";
import { DialogForm } from "./Modal";
import { RunOptions } from "./RunOptions";
import { gpuInUse, PRECISIONS } from "./QuantizedModels";

/** What each precision is, in the dialog. */
const PRECISION_WORDS: Record<Precision, { title: string; text: string }> = {
  fp16: { title: "FP16", text: "Half the size of the export; scores about the same. Fastest on a GPU." },
  int8: {
    title: "INT8",
    text: "A quarter of the size; a little less accurate, with thresholds of its own. Fastest on a CPU. "
      + "Calibrating takes minutes. YOLO runs only.",
  },
};

/** Why nothing can be exported now; null when something can. */
export function exportReason(runs: RunSummary[] | undefined): string | null {
  return (runs ?? []).some((run) => run.onnx) ? gpuInUse(runs) : "No Training run has an ONNX export yet";
}

/**
 * The export config popup, as Train's (ADR 0044, 0048): a run with an ONNX export and the precision to
 * quantize it to; it starts joda quantize. It stays mounted, so the choices last until the page is loaded again.
 */
export function ExportDialog(props: {
  open: boolean;
  runs: RunSummary[];
  onClose: () => void;
  /** joda quantize started on `run`: its command's id. */
  onStarted: (run: string, id: string) => void;
}) {
  const exported = exportedRuns(props.runs);
  const [chosen, setChosen] = useState("");
  const [chosenPrecision, setChosenPrecision] = useState<Precision>(PRECISIONS[0] as Precision);
  const { sending, problem, send } = useSubmit();
  // A run deleted since it was chosen, or none chosen yet: the newest with an export.
  const run = exported.find((r) => r.name === chosen) ?? exported[0];
  // A precision the run cannot be quantized to (INT8 for a run that is not YOLO) falls back to the first it can.
  const allowed = (p: Precision) => run?.quantizable.includes(p) ?? false;
  const precision = allowed(chosenPrecision) ? chosenPrecision : (PRECISIONS.find(allowed) ?? chosenPrecision);
  const replaces = run?.quantized.includes(precision) ?? false;

  const submit = async () => {
    if (!run) return;
    const result = await send(() => started(api.POST("/api/commands/quantize", { body: { run: run.name, precision } })));
    if (result) props.onStarted(run.name, result.data.id);
  };

  return (
    <DialogForm
      open={props.open}
      className="train-dialog"
      titleId="export-title"
      title="Export a model"
      onClose={props.onClose}
      onSubmit={() => void submit()}
      problem={problem}
      actions={
        <button type="submit" className="primary" disabled={sending || !run}>
          {replaces ? `Make ${precision.toUpperCase()} again` : `Quantize to ${precision.toUpperCase()}`}
        </button>
      }
    >
      <p className="hint">
        Makes a Quantized model: a smaller copy of a run's ONNX export, to run elsewhere. It is scored next to the
        export on the run's test Split, so you see what it costs.
      </p>
      {exported.length === 0 ? (
        <p className="notice">No Training run has an ONNX export yet: train one, and let it export.</p>
      ) : (
        <>
          <div className="field">
            <label htmlFor="export-run">Training run</label>
            <select id="export-run" value={run?.name ?? ""} onChange={(e) => setChosen(e.target.value)}>
              <RunOptions runs={exported} />
            </select>
          </div>
          <fieldset className="field">
            <legend>Quantize to</legend>
            <div className="choice-cards">
              {PRECISIONS.map((p) => (
                <label key={p} className={`choice-card ${precision === p ? "is-chosen" : ""}`}
                  title={allowed(p) ? undefined : `${run?.name} is not a YOLO run: INT8 is for YOLO runs only`}>
                  <input type="radio" name="export-precision" value={p} checked={precision === p}
                    disabled={!allowed(p)} onChange={() => setChosenPrecision(p)} />
                  <strong>{PRECISION_WORDS[p].title}</strong>
                  <span className="muted">{PRECISION_WORDS[p].text}</span>
                </label>
              ))}
            </div>
          </fieldset>
          {replaces && run && (
            <p className="hint">{run.name} already has its {precision.toUpperCase()} model: this makes it again, replacing it.</p>
          )}
        </>
      )}
    </DialogForm>
  );
}

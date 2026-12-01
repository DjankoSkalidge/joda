import { useEffect, useRef, useState } from "react";
import { api, started, type Precision, type RunSummary } from "../api/client";
import { formatScore } from "../numbers";
import { gpuInUse, PRECISIONS } from "./QuantizedModels";

/** What each precision is, in the dialog. */
const PRECISION_WORDS: Record<Precision, { title: string; text: string }> = {
  fp16: { title: "FP16", text: "Half the size of the export; scores about the same. Fastest on a GPU." },
};

/** Why nothing can be exported now; null when something can. */
export function exportReason(runs: RunSummary[] | undefined): string | null {
  return (runs ?? []).some((run) => run.onnx) ? gpuInUse(runs) : "No Training run has an ONNX export yet";
}

/**
 * The export config popup, as Train's (ADR 0044, 0048): a run with an ONNX export and the precision to
 * quantize it to; it starts jdas quantize. It stays mounted, so the choices last until the page is loaded again.
 */
export function ExportDialog(props: {
  open: boolean;
  runs: RunSummary[];
  onClose: () => void;
  /** jdas quantize started on `run`: its command's id. */
  onStarted: (run: string, id: string) => void;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const exported = props.runs.filter((run) => run.onnx).reverse(); // newest first
  const [chosen, setChosen] = useState("");
  const [precision, setPrecision] = useState<Precision>(PRECISIONS[0] as Precision);
  const [problem, setProblem] = useState<string | null>(null);
  const [sending, setSending] = useState(false);
  // A run deleted since it was chosen, or none chosen yet: the newest with an export.
  const run = exported.find((r) => r.name === chosen) ?? exported[0];
  const replaces = run?.quantized.includes(precision) ?? false;

  useEffect(() => {
    const element = dialog.current;
    if (!element) return;
    if (props.open && !element.open) element.showModal();
    if (!props.open && element.open) element.close();
  }, [props.open]);

  const submit = async (event: React.FormEvent) => {
    event.preventDefault();
    if (!run) return;
    setProblem(null);
    setSending(true);
    const result = await started(api.POST("/api/commands/quantize", { body: { run: run.name, precision } }));
    setSending(false);
    if (!result.ok) return setProblem(result.detail);
    props.onStarted(run.name, result.data.id);
  };

  return (
    <dialog
      ref={dialog}
      className="train-dialog"
      onClose={props.onClose}
      onClick={(event) => {
        if (event.target === dialog.current) props.onClose(); // a click on the blur around it
      }}
      aria-labelledby="export-title"
    >
      <form className="form" onSubmit={submit}>
        <header className="overlay-head">
          <h2 id="export-title">Export a model</h2>
          <button type="button" className="ghost" onClick={props.onClose} aria-label="Close">✕</button>
        </header>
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
                {exported.map((r) => (
                  <option key={r.name} value={r.name}>
                    {r.name}
                    {r.scores ? ` · mAP50-95 ${formatScore(r.scores.map50_95)}` : ""}
                    {r.note ? ` · ${r.note}` : ""}
                  </option>
                ))}
              </select>
            </div>
            <fieldset className="field">
              <legend>Quantize to</legend>
              <div className="choice-cards">
                {PRECISIONS.map((p) => (
                  <label key={p} className={`choice-card ${precision === p ? "is-chosen" : ""}`}>
                    <input type="radio" name="export-precision" value={p} checked={precision === p}
                      onChange={() => setPrecision(p)} />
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
        {problem && <p className="hint is-problem" role="alert">{problem}</p>}
        <div className="button-row end">
          <button type="button" className="ghost" onClick={props.onClose}>Cancel</button>
          <button type="submit" className="primary" disabled={sending || !run}>
            {replaces ? `Make ${precision.toUpperCase()} again` : `Quantize to ${precision.toUpperCase()}`}
          </button>
        </div>
      </form>
    </dialog>
  );
}

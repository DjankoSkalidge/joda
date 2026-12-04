import { useEffect, useState } from "react";
import { api, type Config, type InspectionState, type Precision, type RunDetail, type RunSummary } from "../api/client";
import { floatOrNull, formatScore } from "../numbers";
import { openHere, useWindows } from "../windows";
import { FolderField } from "./FolderField";
import { Modal } from "./Modal";

/** What to inspect: the Test reserve, the Pool, or a folder. */
export type Target = "reserve" | "pool" | "folder";

/**
 * The request's `on` for the Test reserve: as it is now for a run trained from the Pool (ADR 0027);
 * otherwise the run's own test Split, the only test images it has.
 */
export function reserveOn(detail: RunDetail | undefined): "test_reserve" | "test" {
  return detail?.from_pool ? "test_reserve" : "test";
}

/**
 * The Inspect config popup, as Train's and Export's (ADR 0044): the one place every Inspection starts.
 * A model, what to go through, Only Mistakes, where to start, and the threshold to start with.
 * It stays mounted, so the choices last until the page is loaded again.
 */
export function InspectDialog(props: {
  open: boolean;
  runs: RunSummary[];
  config?: Config;
  onClose: () => void;
  /** Opened over the Dashboard (ADR 0041). */
  onOpened: (inspection: InspectionState) => void;
}) {
  const windows = useWindows();
  const models = props.runs.filter((run) => run.onnx).reverse(); // newest first
  const [chosen, setChosen] = useState("");
  const [target, setTarget] = useState<Target>("reserve");
  const [folder, setFolder] = useState("");
  const [mistakes, setMistakes] = useState(false);
  const [startFrom, setStartFrom] = useState("");
  const [confidence, setConfidence] = useState("");
  const [precision, setPrecision] = useState<Precision | "">(""); // "": the ONNX export itself
  const [detail, setDetail] = useState<RunDetail | undefined>(undefined);
  const [problem, setProblem] = useState<string | null>(null);
  const [opening, setOpening] = useState(false);
  // A run deleted since it was chosen, or none chosen yet: the newest with an export.
  const run = models.find((r) => r.name === chosen) ?? models[0];
  const name = run?.name;

  useEffect(() => {
    setDetail(undefined);
    if (!props.open || !name) return;
    let live = true;
    void api.GET("/api/runs/{name}", { params: { path: { name } } }).then(({ data }) => {
      if (live) setDetail(data ?? undefined);
    }, () => undefined);
    return () => {
      live = false;
    };
  }, [props.open, name]);

  const quantized = run?.quantized.includes(precision) ? (precision as Precision) : null;
  const inspect = props.config?.inspect;

  const submit = async (event: React.FormEvent) => {
    event.preventDefault();
    if (!run) return;
    setProblem(null);
    setOpening(true);
    const on = target === "reserve" ? reserveOn(detail) : target;
    const body = {
      run: run.name, on, folder: on === "folder" ? folder.trim() : null, status: [], mistakes,
      min_confidence: floatOrNull(confidence), start_from: startFrom.trim() || null, precision: quantized,
    };
    const result = await openHere(windows.inWindow, () => api.POST("/api/inspections", { body }),
      () => api.POST("/api/commands/inspect", { body }));
    setOpening(false);
    if (!result.ok) return setProblem(result.detail);
    props.onClose();
    if ("window" in result.data) return windows.onWindow(result.data.window);
    props.onOpened(result.data.view);
  };

  const targets: { value: Target; title: string; text: string }[] = [
    {
      value: "reserve",
      title: "Test reserve",
      text: detail && !detail.from_pool
        ? "Not trained from this Pool: its own test Split"
        : "The images every run is scored on, Boxes as they are now",
    },
    { value: "pool", title: "Pool", text: "Every image in the Pool" },
    { value: "folder", title: "Folder", text: "Any folder of images" },
  ];

  return (
    <Modal open={props.open} className="inspect-dialog" labelledBy="inspect-title" onClose={props.onClose}>
      <form className="form" onSubmit={submit}>
        <header className="overlay-head">
          <h2 id="inspect-title">Inspect</h2>
          <button type="button" className="ghost" onClick={props.onClose} aria-label="Close">✕</button>
        </header>
        <p className="hint">Go through images with a model's Predictions drawn on; mark images to fix later.</p>
        {!run ? (
          <p className="notice">No Training run is exported to ONNX yet: train one, and let it export.</p>
        ) : (
          <>
            <div className="field">
              <label htmlFor="inspect-run">Model</label>
              <select id="inspect-run" value={run.name} onChange={(e) => setChosen(e.target.value)}>
                {models.map((r) => (
                  <option key={r.name} value={r.name}>
                    {r.name}
                    {r.scores ? ` · mAP50-95 ${formatScore(r.scores.map50_95)}` : ""}
                    {r.note ? ` · ${r.note}` : ""}
                  </option>
                ))}
              </select>
            </div>
            {run.quantized.length > 0 && (
              <div className="field">
                <label htmlFor="inspect-precision">Inspect with</label>
                <select id="inspect-precision" value={quantized ?? ""} onChange={(e) => setPrecision(e.target.value as Precision | "")}>
                  <option value="">the ONNX export (FP32)</option>
                  {run.quantized.map((p) => (
                    <option key={p} value={p}>its {p.toUpperCase()} model</option>
                  ))}
                </select>
              </div>
            )}
            <fieldset className="field">
              <legend>Images</legend>
              <div className="choice-cards">
                {targets.map((t) => (
                  <label key={t.value} className={`choice-card ${target === t.value ? "is-chosen" : ""}`}>
                    <input type="radio" name="inspect-target" value={t.value} checked={target === t.value}
                      onChange={() => setTarget(t.value)} />
                    <strong>{t.title}</strong>
                    <span className="muted">{t.text}</span>
                  </label>
                ))}
              </div>
            </fieldset>
            {target === "folder" && (
              <FolderField
                id="inspect-folder"
                label="Folder of images"
                value={folder}
                onChange={setFolder}
                dialogTitle="Choose a folder of images to inspect"
                windowsReason={props.config?.windows.reason ?? null}
                required
              />
            )}
            <MistakesCheck checked={mistakes} onChange={setMistakes} />
            <div className="field">
              <label htmlFor="inspect-start-from">Start from</label>
              <input id="inspect-start-from" type="text" value={startFrom} onChange={(e) => setStartFrom(e.target.value)}
                placeholder="the first image" title="An image's file name, as shown when an earlier Inspection closed; the images before it stay reachable" />
            </div>
            <div className="field">
              <label htmlFor="inspect-confidence">Confidence threshold to start with</label>
              <input
                id="inspect-confidence"
                type="number"
                step="0.05"
                min={inspect?.min_confidence_lowest}
                max={inspect?.min_confidence_highest}
                value={confidence}
                onChange={(e) => setConfidence(e.target.value)}
                placeholder={`where the run's F1 was best${inspect ? `, or ${inspect.min_confidence}` : ""}`}
              />
            </div>
          </>
        )}
        {problem && <p className="hint is-problem" role="alert">{problem}</p>}
        <div className="button-row end">
          <button type="button" className="ghost" onClick={props.onClose}>Cancel</button>
          <button type="submit" className="primary" disabled={opening || !run}>
            {opening ? "Loading the model…" : "Inspect"}
          </button>
        </div>
      </form>
    </Modal>
  );
}

/** "Only Mistakes" for an Inspection: W toggles it while inspecting too (ADR 0025). */
export function MistakesCheck(props: { checked: boolean; onChange: (checked: boolean) => void }) {
  return (
    <div className="field">
      <label className="check" title="Annotated images and Background images where the Predictions miss a Ground Truth Box or add one, at the Confidence threshold">
        <input type="checkbox" checked={props.checked} onChange={(e) => props.onChange(e.target.checked)} /> Only Mistakes (W while inspecting)
      </label>
    </div>
  );
}

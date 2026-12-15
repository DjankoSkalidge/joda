import { useState } from "react";
import { api, started, type Precision, type QuantizedModel, type RunDetail, type RunProgress, type RunSummary } from "../api/client";
import { busyRun, formatScore, formatWhen } from "../numbers";
import { CommandStatus } from "./CommandStatus";
import { CopyButton } from "./CopyButton";
import { ProblemLine } from "./Modal";
import { useSubmit } from "../useSubmit";

/** What joda quantize makes, in the order the table shows them (ADR 0048, 0054). */
export const PRECISIONS: Precision[] = ["fp16", "int8"];

/** "111.6 MB" */
function formatSize(bytes: number | null | undefined): string {
  return bytes === null || bytes === undefined ? "–" : `${(bytes / 1e6).toFixed(1)} MB`;
}

/** "−50%": how much smaller than the export; empty when either size is unknown. */
export function sizeChange(model: QuantizedModel): string {
  if (!model.size_bytes || !model.export_size_bytes) return "";
  return `${Math.round((model.size_bytes / model.export_size_bytes - 1) * 100)}%`.replace("-", "−");
}

/** "−0.001": what quantizing cost in mAP50-95, against the export scored the same way; empty when not known. */
export function scoreChange(model: QuantizedModel): string {
  if (!model.scores || !model.baseline) return "";
  const change = model.scores.map50_95 - model.baseline.map50_95;
  return `${change >= 0 ? "+" : "−"}${Math.abs(change).toFixed(3)}`;
}

/** Why quantizing waits: a run trains, is tested or is quantized, and each uses the GPU; null when none does. */
export function gpuInUse(runs: RunSummary[] | undefined): string | null {
  const busy = busyRun(runs);
  if (!busy) return null;
  const doing = { training: "training", quantizing: "being quantized", testing: "being tested" }[busy.doing];
  return `${busy.run.name} is ${doing}, and uses the GPU; wait until it has finished`;
}

/** Why no Quantized model can be made now; null when one can. */
export function quantizeReason(summary: RunSummary, runs: RunSummary[] | undefined): string | null {
  return summary.onnx ? gpuInUse(runs) : "This run has no ONNX export to quantize";
}

/** The run's Quantized models, a row per precision, and a button per precision to make (or remake) one (ADR 0048). */
export function QuantizedModels(props: {
  summary: RunSummary; detail: RunDetail; runs?: RunSummary[]; onEnd: () => void;
}) {
  const { summary, detail } = props;
  const models = detail.quantized_models;
  const [commandId, setCommandId] = useState<string | null>(null);
  const { problem, send } = useSubmit();
  if (summary.state === "running") return null;
  const reason = quantizeReason(summary, props.runs);
  const newest = detail.tests.at(-1)?.test_fingerprint ?? null;
  const elsewhere = models.some((m) => m.test_fingerprint && newest && m.test_fingerprint !== newest);

  const quantize = async (precision: Precision) => {
    const result = await send(() => started(api.POST("/api/commands/quantize", { body: { run: summary.name, precision } })));
    if (!result) return;
    setCommandId(result.data.id);
    props.onEnd(); // the run shows "quantizing" at once
  };

  return (
    <div className="run-quantized">
      {models.length > 0 && (
        <table className="numbers">
          <caption>Quantized models: smaller copies of the ONNX export, scored once when made</caption>
          <thead>
            <tr>
              <th>Precision</th>
              <th className="number">Size</th>
              <th className="number" title="On the run's own test Split; in brackets, against the export scored the same way">mAP50-95</th>
              <th className="number" title="Its own Confidence threshold where F1 was best; inspect starts there">Threshold</th>
              <th>Made</th>
            </tr>
          </thead>
          <tbody>
            {models.map((model) => (
              <tr key={model.precision}>
                <td>{model.precision.toUpperCase()}</td>
                <td className="number">
                  {formatSize(model.size_bytes)} {sizeChange(model) && <span className="muted">({sizeChange(model)})</span>}
                </td>
                <td className="number">
                  {formatScore(model.scores?.map50_95)} {scoreChange(model) && <span className="muted">({scoreChange(model)})</span>}
                </td>
                <td className="number">{model.confidence === null ? "–" : model.confidence.toFixed(2)}</td>
                <td>{formatWhen(model.made)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
      {elsewhere && (
        <p className="hint">
          The run has been tested since on another Test reserve, so its newest scores and these were measured on
          different images. The difference to the export, in brackets, still holds.
        </p>
      )}
      {models.map((model) => <ModelPath key={model.precision} model={model} />)}
      <div className="button-row">
        {PRECISIONS.filter((p) => summary.quantizable.includes(p)).map((precision) => {
          const made = models.some((m) => m.precision === precision);
          return (
            <button
              key={precision}
              type="button"
              onClick={() => quantize(precision)}
              disabled={reason !== null}
              title={reason ?? (made
                ? `Make the ${precision.toUpperCase()} model again from the export, replacing this one`
                : `A copy of the export at ${precision.toUpperCase()}, scored next to it on the run's test Split`)}
            >
              {made ? `Make ${precision.toUpperCase()} again` : `Quantize to ${precision.toUpperCase()}`}
            </button>
          );
        })}
      </div>
      <ProblemLine problem={problem} />
      <CommandStatus id={commandId} running="Quantizing: converting, then scoring the export and the copy…" done="Quantized." onEnd={props.onEnd} />
      {detail.progress && <QuantizeProgress progress={detail.progress} />}
    </div>
  );
}

/** How far quantizing has got: one bar over all its image passes (ADR 0054). */
export function QuantizeProgress(props: { progress: RunProgress }) {
  const { step, done, total } = props.progress;
  return (
    <div className="progress">
      <span className="meter" role="meter" aria-valuemin={0} aria-valuemax={total} aria-valuenow={done}
        aria-label={`${step}: ${done} of ${total} images`}>
        <span className="meter-fill" style={{ width: `${Math.min(1, done / total) * 100}%` }} />
      </span>
      <span className="meter-value">{step}: {done} of {total} images</span>
    </div>
  );
}

/** "45%": how far quantizing has got, for the run's bar; empty when it is not quantizing. */
export function progressPercent(progress: RunProgress | null | undefined): string {
  return progress ? `${Math.floor(Math.min(1, progress.done / progress.total) * 100)}%` : "";
}

/** Where a Quantized model is, to copy it to where it runs; a Copy button where the browser allows it. */
function ModelPath(props: { model: QuantizedModel }) {
  const { model } = props;
  return (
    <div className="model-path">
      <label htmlFor={`model-path-${model.precision}`}>{model.precision.toUpperCase()}</label>
      <input id={`model-path-${model.precision}`} readOnly value={model.path} onFocus={(event) => event.target.select()} />
      <CopyButton text={model.path} label="Copy path" />
    </div>
  );
}

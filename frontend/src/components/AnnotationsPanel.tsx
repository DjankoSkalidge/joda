import { useState } from "react";
import { api, started, type Config, type PoolSummary, type RunSummary, type StatusName } from "../api/client";
import { floatOrNull, formatPercent, usableImages } from "../numbers";
import { CommandStatus, useCommand } from "./CommandStatus";

/** How far each Label is annotated, the Pool's annotation numbers, Add Label, and inspecting the Pool. */
export function AnnotationsPanel(props: {
  pool?: PoolSummary;
  runs?: RunSummary[];
  config?: Config;
  onStarted: () => void;
}) {
  const { pool, runs, config, onStarted } = props;
  if (!pool || !config) return <p className="muted">…</p>;
  return (
    <div className="panel-columns three">
      <section>
        <h3>Annotated per Label</h3>
        <LabelProgress pool={pool} />
        <AddLabel pool={pool} config={config} onStarted={onStarted} />
      </section>
      <section>
        <h3>Annotation numbers</h3>
        <AnnotationNumbers pool={pool} />
      </section>
      <section>
        <h3>Inspect the Pool</h3>
        <InspectPool runs={runs ?? []} config={config} onStarted={onStarted} />
      </section>
    </div>
  );
}

/** Per Label: the share of usable images checked for it. A meter per Label, its number beside it. */
function LabelProgress({ pool }: { pool: PoolSummary }) {
  const usable = usableImages(pool);
  return (
    <ul className="meters">
      {pool.label_counts.map((count) => {
        const share = usable === 0 ? 0 : count.checked / usable;
        return (
          <li key={count.label}>
            <span className="meter-label">{count.label}</span>
            <span
              className="meter"
              role="meter"
              aria-valuemin={0}
              aria-valuemax={usable}
              aria-valuenow={count.checked}
              aria-label={`${count.label}: ${count.checked} of ${usable} images checked`}
              title={`${count.checked.toLocaleString()} of ${usable.toLocaleString()} images checked for ${count.label}`}
            >
              <span className="meter-fill" style={{ width: `${share * 100}%` }} />
            </span>
            <span className="meter-value">{formatPercent(share)}</span>
          </li>
        );
      })}
    </ul>
  );
}

function AnnotationNumbers({ pool }: { pool: PoolSummary }) {
  const { images } = pool;
  return (
    <>
      <table className="numbers">
        <thead>
          <tr>
            <th>Label</th>
            <th className="number">Boxes</th>
            <th className="number">Images with it</th>
            <th className="number" title="Annotated images not checked for this Label yet: annotate for it with the ▾ beside Annotate">To check</th>
          </tr>
        </thead>
        <tbody>
          {pool.label_counts.map((count) => (
            <tr key={count.label}>
              <td>{count.label}</td>
              <td className="number">{count.boxes.toLocaleString()}</td>
              <td className="number">{count.images.toLocaleString()}</td>
              <td className="number">{count.to_check.toLocaleString()}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <dl className="stat-list">
        <div>
          <dt>Negative samples</dt>
          <dd>{images.negative.toLocaleString()}</dd>
        </div>
        <div>
          <dt>Incomplete</dt>
          <dd>{images.incomplete.toLocaleString()}</dd>
        </div>
        <div>
          <dt>Unannotated</dt>
          <dd>{images.unannotated.toLocaleString()}</dd>
        </div>
      </dl>
    </>
  );
}

function AddLabel(props: { pool: PoolSummary; config: Config; onStarted: () => void }) {
  const [adding, setAdding] = useState(false);
  const [label, setLabel] = useState("");
  const [problem, setProblem] = useState<string | null>(null);
  const [commandId, setCommandId] = useState<string | null>(null);
  const reason = props.config.windows.reason ?? (props.pool.open_in ? "The Pool is open in another command" : null);

  const submit = async (event: React.FormEvent) => {
    event.preventDefault();
    setProblem(null);
    const result = await started(api.POST("/api/commands/annotate", { body: { add_labels: [label.trim()], redo: [], only_labels: [], remote: false } }));
    if (!result.ok) {
      setProblem(result.detail);
      return;
    }
    setCommandId(result.data.id);
    setLabel("");
    setAdding(false);
    props.onStarted();
  };

  return (
    <div className="add-label">
      {adding ? (
        <form className="inline-form" onSubmit={submit}>
          <input
            autoFocus
            aria-label="The new Label"
            value={label}
            onChange={(e) => setLabel(e.target.value)}
            placeholder="e.g. bird"
            required
          />
          <button type="submit" className="primary" disabled={reason !== null} title={reason ?? undefined}>
            Add and annotate
          </button>
          <button type="button" className="ghost" onClick={() => setAdding(false)}>
            Cancel
          </button>
        </form>
      ) : (
        <button type="button" onClick={() => setAdding(true)} disabled={reason !== null} title={reason ?? undefined}>
          + Add Label
        </button>
      )}
      {adding && (
        <p className="hint">
          Annotate opens with the new Label; every image annotated so far becomes Incomplete until checked for it.
        </p>
      )}
      {problem && <p className="hint is-problem" role="alert">{problem}</p>}
      <CommandStatus id={commandId} running="Annotate is open…" done="Annotate closed." onEnd={props.onStarted} />
    </div>
  );
}

const STATUS_WORDS: Record<StatusName, string> = {
  annotated: "annotated",
  negative: "Negative samples",
  incomplete: "Incomplete",
  unannotated: "unannotated",
  discarded: "Discarded",
};

function InspectPool(props: { runs: RunSummary[]; config: Config; onStarted: () => void }) {
  const models = props.runs.filter((run) => run.onnx).reverse();
  const [run, setRun] = useState("");
  const [statuses, setStatuses] = useState<StatusName[]>(["unannotated"]);
  const [confidence, setConfidence] = useState("");
  const [mistakes, setMistakes] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);
  const [commandId, setCommandId] = useState<string | null>(null);
  const inspect = props.config.inspect;
  const chosen = run || models[0]?.name || "";
  const reason = props.config.windows.reason ?? (models.length === 0 ? "No Training run is exported to ONNX yet" : null);

  const toggle = (status: StatusName) =>
    setStatuses((now) => (now.includes(status) ? now.filter((s) => s !== status) : [...now, status]));

  const submit = async (event: React.FormEvent) => {
    event.preventDefault();
    setProblem(null);
    const result = await started(
      api.POST("/api/commands/inspect", {
        body: { run: chosen, on: "pool", status: statuses, min_confidence: floatOrNull(confidence), mistakes },
      }),
    );
    if (!result.ok) return setProblem(result.detail);
    setCommandId(result.data.id);
    props.onStarted();
  };

  return (
    <form className="form" onSubmit={submit}>
      <p className="hint">Go through the Pool with a model's Predictions drawn on; mark images to fix later.</p>
      <div className="field">
        <label htmlFor="inspect-run">Model</label>
        <select id="inspect-run" value={chosen} onChange={(e) => setRun(e.target.value)} disabled={models.length === 0}>
          {models.map((model) => (
            <option key={model.name} value={model.name}>
              {model.name}
              {model.note ? ` — ${model.note}` : ""}
            </option>
          ))}
        </select>
      </div>
      <fieldset className="field">
        <legend>Images to show</legend>
        <div className="checks">
          {inspect.statuses.map((status) => (
            <label key={status} className="check">
              <input type="checkbox" checked={statuses.includes(status)} onChange={() => toggle(status)} />
              {STATUS_WORDS[status]}
            </label>
          ))}
        </div>
        <p className="hint">None ticked: every image.</p>
      </fieldset>
      <MistakesCheck checked={mistakes} onChange={setMistakes} />
      <div className="field">
        <label htmlFor="confidence">Confidence threshold to start with</label>
        <input
          id="confidence"
          type="number"
          step="0.05"
          min={inspect.min_confidence_lowest}
          max={inspect.min_confidence_highest}
          value={confidence}
          onChange={(e) => setConfidence(e.target.value)}
          placeholder={`where the run's F1 was best, or ${inspect.min_confidence}`}
        />
      </div>
      {problem && <p className="hint is-problem" role="alert">{problem}</p>}
      <button type="submit" className="primary" disabled={reason !== null} title={reason ?? undefined}>
        Inspect
      </button>
      <CommandStatus id={commandId} running="Inspect is open…" done="Inspection closed." onEnd={props.onStarted} />
      <Marked id={commandId} windowsReason={props.config.windows.reason ?? null} onStarted={props.onStarted} />
    </form>
  );
}

/** "Only Mistakes" for an Inspection: W toggles it in the window too (ADR 0025). */
export function MistakesCheck(props: { checked: boolean; onChange: (checked: boolean) => void }) {
  return (
    <div className="field">
      <label className="check" title="Annotated images and Negative samples where the Predictions miss a Manual Box or add one, at the Confidence threshold">
        <input type="checkbox" checked={props.checked} onChange={(e) => props.onChange(e.target.checked)} /> Only Mistakes (W in the window)
      </label>
    </div>
  );
}

/** After an Inspection: its Marked images, and a button to re-annotate just those. */
export function Marked(props: { id: string | null; windowsReason: string | null; onStarted: () => void }) {
  const detail = useCommand(props.id);
  const [problem, setProblem] = useState<string | null>(null);
  const [redoId, setRedoId] = useState<string | null>(null);
  const marked = detail?.marked ?? [];
  if (marked.length === 0) return null;

  const redo = async () => {
    setProblem(null);
    const result = await started(api.POST("/api/commands/annotate", { body: { add_labels: [], redo: marked, only_labels: [], remote: false } }));
    if (!result.ok) return setProblem(result.detail);
    setRedoId(result.data.id);
    props.onStarted();
  };

  return (
    <div className="marked">
      <p>
        {marked.length} marked image{marked.length === 1 ? "" : "s"}: <span className="muted">{marked.slice(0, 8).join(", ")}{marked.length > 8 ? ", …" : ""}</span>
      </p>
      <button type="button" onClick={redo} disabled={props.windowsReason !== null} title={props.windowsReason ?? undefined}>
        Re-annotate the marked images
      </button>
      {problem && <p className="hint is-problem" role="alert">{problem}</p>}
      <CommandStatus id={redoId} running="Annotate is open…" done="Annotate closed." onEnd={props.onStarted} />
    </div>
  );
}

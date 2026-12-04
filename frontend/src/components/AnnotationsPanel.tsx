import { Fragment, useEffect, useState } from "react";
import { api, type AnnotateState, type AttributeCount, type Config, type InspectionState, type LabelSizes, type PoolSummary, type RunSummary, type StatusName } from "../api/client";
import { floatOrNull, formatPercent, usableImages } from "../numbers";
import { openHere, useWindows } from "../windows";
import { BoxStatsSection, px, SizeStrip, spreadRange } from "./BoxStats";

/**
 * How far each Label is annotated, the Pool's annotation numbers, Add Label, and inspecting the Pool;
 * pulled out, a Label's Box statistics along the bottom.
 */
export function AnnotationsPanel(props: {
  pool?: PoolSummary;
  runs?: RunSummary[];
  config?: Config;
  /** Pulled out over the whole screen: Box statistics of a Label show along the bottom. */
  expanded?: boolean;
  /** Annotate opened over the Dashboard (ADR 0047): Add Label's "Add and annotate". */
  onAnnotate: (state: AnnotateState) => void;
  onInspect: (inspection: InspectionState) => void;
  /** Open Add Attribute's dialog (ADR 0050). */
  onAddAttribute: () => void;
  /** Open Edit Attribute's dialog for a Label's Attribute. */
  onEditAttribute: (label: string, attribute: AttributeCount) => void;
}) {
  const { pool, runs, config } = props;
  if (!pool || !config) return <p className="muted">…</p>;
  return (
    <>
      <div className="panel-columns three">
        <section>
          <h3>Annotated per Label</h3>
          <LabelProgress pool={pool} />
          <AddLabel pool={pool} onAnnotate={props.onAnnotate} onAddAttribute={props.onAddAttribute} />
        </section>
        <section>
          <h3>Annotation numbers</h3>
          <AnnotationNumbers pool={pool} onEditAttribute={props.onEditAttribute} />
        </section>
        <section>
          <h3>Inspect the Pool</h3>
          <InspectPool runs={runs ?? []} config={config} onInspect={props.onInspect} />
        </section>
      </div>
      {props.expanded && <BoxStatsSection pool={pool} onAnnotate={props.onAnnotate} />}
    </>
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

function AnnotationNumbers({ pool, onEditAttribute }: {
  pool: PoolSummary;
  onEditAttribute: (label: string, attribute: AttributeCount) => void;
}) {
  const { images } = pool;
  const sizes = useBoxSizes(pool);
  const spreads = (sizes ?? []).flatMap((s) => (s.size ? [s.size] : []));
  const range = spreads.length > 0 ? spreadRange(spreads) : null;
  return (
    <>
      <table className="numbers">
        <thead>
          <tr>
            <th>Label</th>
            <th className="number">Boxes</th>
            <th className="number">Images with it</th>
            <th className="number" title="Annotated images not checked for this Label yet: annotate for it in the Annotate dialog">To check</th>
            <th className="number" title="The median Box size √(w·h), in the image's own pixels">Median size px</th>
            <th title={"Box size √(w·h): the line from p5 to p95, the box from p25 to p75, the mark at the median; " +
              (range ? `one log axis for every Label, ${range[0]} to ${range[1]} px` : "one log axis for every Label")}>
              Size p5 · p25–p75 · p95
            </th>
          </tr>
        </thead>
        <tbody>
          {pool.label_counts.map((count) => (
            <Fragment key={count.label}>
              <tr>
                <td>{count.label}</td>
                <td className="number">{count.boxes.toLocaleString()}</td>
                <td className="number">{count.images.toLocaleString()}</td>
                <td className="number">{count.to_check.toLocaleString()}</td>
                <td className="number">{medianOf(count.label, sizes)}</td>
                <td className="size-cell">
                  <BoxSize label={count.label} sizes={sizes} range={range} />
                </td>
              </tr>
              {count.attributes.map((attribute) => (
                <tr key={`${count.label}-${attribute.name}`} className="attribute-row">
                  <td colSpan={6}>
                    <AttributeBar label={count.label} attribute={attribute} onEdit={() => onEditAttribute(count.label, attribute)} />
                  </td>
                </tr>
              ))}
            </Fragment>
          ))}
        </tbody>
      </table>
      <dl className="stat-list">
        <div>
          <dt>Background images</dt>
          <dd>{images.background.toLocaleString()}</dd>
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

/** Every Label's Box sizes, asked for again when a Label's Boxes or images change. */
function useBoxSizes(pool: PoolSummary): LabelSizes[] | null {
  const [sizes, setSizes] = useState<LabelSizes[] | null>(null);
  const version = pool.label_counts.map((c) => `${c.label}:${c.boxes}:${c.images}`).join(",");
  useEffect(() => {
    let live = true;
    void api.GET("/api/pool/box-sizes").then(({ data }) => {
      if (live && data) setSizes(data);
    });
    return () => {
      live = false;
    };
  }, [version]);
  return sizes;
}

/** A Label's Box size strip: "…" while the image sizes are read, "–" without Boxes. */
function BoxSize(props: { label: string; sizes: LabelSizes[] | null; range: [number, number] | null }) {
  if (props.sizes === null) return <span className="muted">…</span>;
  const size = props.sizes.find((s) => s.label === props.label)?.size;
  if (!size || !props.range) return <span className="muted">–</span>;
  return <SizeStrip label={props.label} size={size} range={props.range} width={90} />;
}

function medianOf(label: string, sizes: LabelSizes[] | null): string {
  if (sizes === null) return "…";
  const size = sizes.find((s) => s.label === label)?.size;
  return size ? px(size.median) : "–";
}

/**
 * A Label's Attribute (ADR 0050): one bar of its Boxes, a segment per Choice and the unset ones last,
 * with the counts, and Edit.
 */
function AttributeBar(props: { label: string; attribute: AttributeCount; onEdit: () => void }) {
  const { attribute } = props;
  const total = attribute.choices.reduce((sum, c) => sum + c.boxes, attribute.unset);
  const set = total - attribute.unset;
  return (
    <div className="attribute">
      <span className="attribute-name">
        {attribute.name}
        <span className="muted small"> {total === 0 ? "no Boxes yet" : `${set.toLocaleString()} / ${total.toLocaleString()} set`}</span>
      </span>
      <span className="attribute-bar" role="img"
        aria-label={`${props.label} ${attribute.name}: ${attribute.choices.map((c) => `${c.choice} ${c.boxes}`).join(", ")}, unset ${attribute.unset}`}>
        {attribute.choices.map((c, i) => (
          <span key={c.choice} className={`attribute-segment shade-${i}`} style={{ flexGrow: c.boxes }}
            title={`${c.choice}: ${c.boxes.toLocaleString()}`} />
        ))}
        <span className="attribute-segment unset" style={{ flexGrow: attribute.unset }}
          title={`unset: ${attribute.unset.toLocaleString()}`} />
      </span>
      <span className="attribute-choices-line muted small">
        {attribute.choices.map((c) => `${c.choice} ${c.boxes.toLocaleString()}`).join(" · ")}
        {attribute.unset > 0 && ` · unset ${attribute.unset.toLocaleString()}`}
      </span>
      <button type="button" className="ghost small" onClick={props.onEdit} aria-label={`Edit ${props.label}'s ${attribute.name}`}>
        Edit
      </button>
    </div>
  );
}

function AddLabel(props: { pool: PoolSummary; onAnnotate: (state: AnnotateState) => void; onAddAttribute: () => void }) {
  const windows = useWindows();
  const [adding, setAdding] = useState(false);
  const [label, setLabel] = useState("");
  const [problem, setProblem] = useState<string | null>(null);
  const reason = props.pool.open_in ? "The Pool is open in another command" : null;

  const submit = async (event: React.FormEvent) => {
    event.preventDefault();
    setProblem(null);
    const body = { add_labels: [label.trim()], redo: [], only_labels: [] };
    const result = await openHere(windows.inWindow, () => api.POST("/api/annotate", { body }),
      () => api.POST("/api/commands/annotate", { body: { ...body, remote: false } }));
    if (!result.ok) {
      setProblem(result.detail);
      return;
    }
    setLabel("");
    setAdding(false);
    if ("window" in result.data) return windows.onWindow(result.data.window);
    props.onAnnotate(result.data.view);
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
        <div className="button-row">
          <button type="button" onClick={() => setAdding(true)} disabled={reason !== null} title={reason ?? undefined}>
            + Add Label
          </button>
          <button type="button" onClick={props.onAddAttribute} disabled={reason !== null}
            title={reason ?? "Describe a Label's Boxes, such as a hand's orientation: left or right; Sort Boxes sets it"}>
            + Add Attribute
          </button>
        </div>
      )}
      {adding && (
        <p className="hint">
          Annotate opens with the new Label; every image annotated so far becomes Incomplete until checked for it.
        </p>
      )}
      {problem && <p className="hint is-problem" role="alert">{problem}</p>}
    </div>
  );
}

const STATUS_WORDS: Record<StatusName, string> = {
  annotated: "annotated",
  background: "Background images",
  incomplete: "Incomplete",
  unannotated: "unannotated",
  discarded: "Discarded",
};

function InspectPool(props: { runs: RunSummary[]; config: Config; onInspect: (inspection: InspectionState) => void }) {
  const models = props.runs.filter((run) => run.onnx).reverse();
  const [run, setRun] = useState("");
  const windows = useWindows();
  const [statuses, setStatuses] = useState<StatusName[]>(["unannotated"]);
  const [confidence, setConfidence] = useState("");
  const [mistakes, setMistakes] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);
  const [opening, setOpening] = useState(false);
  const inspect = props.config.inspect;
  const chosen = run || models[0]?.name || "";
  const reason = models.length === 0 ? "No Training run is exported to ONNX yet" : null;

  const toggle = (status: StatusName) =>
    setStatuses((now) => (now.includes(status) ? now.filter((s) => s !== status) : [...now, status]));

  const submit = async (event: React.FormEvent) => {
    event.preventDefault();
    setProblem(null);
    setOpening(true);
    const body = { run: chosen, on: "pool" as const, status: statuses, min_confidence: floatOrNull(confidence), mistakes };
    const result = await openHere(windows.inWindow, () => api.POST("/api/inspections", { body }),
      () => api.POST("/api/commands/inspect", { body }));
    setOpening(false);
    if (!result.ok) return setProblem(result.detail);
    if ("window" in result.data) return windows.onWindow(result.data.window);
    props.onInspect(result.data.view);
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
      <button type="submit" className="primary" disabled={reason !== null || opening} title={reason ?? undefined}>
        {opening ? "Loading the model…" : "Inspect"}
      </button>
    </form>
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

/** After an Inspection: its Marked images, and a button to re-annotate just those. */
export function Marked(props: { marked: string[]; onAnnotate: (state: AnnotateState) => void }) {
  const windows = useWindows();
  const [problem, setProblem] = useState<string | null>(null);
  const { marked } = props;
  if (marked.length === 0) return null;

  const redo = async () => {
    setProblem(null);
    const body = { add_labels: [], redo: marked, only_labels: [] };
    const result = await openHere(windows.inWindow, () => api.POST("/api/annotate", { body }),
      () => api.POST("/api/commands/annotate", { body: { ...body, remote: false } }));
    if (!result.ok) return setProblem(result.detail);
    if ("window" in result.data) return windows.onWindow(result.data.window);
    props.onAnnotate(result.data.view); // over the Dashboard (ADR 0047)
  };

  return (
    <div className="marked">
      <p>
        {marked.length} marked image{marked.length === 1 ? "" : "s"}: <span className="muted">{marked.slice(0, 8).join(", ")}{marked.length > 8 ? ", …" : ""}</span>
      </p>
      <button type="button" onClick={redo}>
        Re-annotate the marked images
      </button>
      {problem && <p className="hint is-problem" role="alert">{problem}</p>}
    </div>
  );
}

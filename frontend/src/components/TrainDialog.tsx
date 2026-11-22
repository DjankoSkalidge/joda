import { useEffect, useRef, useState } from "react";
import { api, started, type Config, type TrainRequest } from "../api/client";
import { floatOrNull, formatPercent, intOrNull } from "../numbers";

/**
 * The train config popup: the Model family, model and note up front, the Pool options under
 * Advanced. Empty fields keep train's own defaults, shown as placeholders. Always runs with -y.
 */
export function TrainDialog(props: {
  open: boolean;
  config?: Config;
  labels?: string[];
  onClose: () => void;
  onStarted: (run: string | null) => void;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const { config } = props;
  const families = config?.train.families ?? [];
  const [family, setFamily] = useState("");
  const [model, setModel] = useState(""); // one of the family's models, OTHER, or "" for its default
  const [otherModel, setOtherModel] = useState(""); // typed when model is OTHER
  const [note, setNote] = useState("");
  const [val, setVal] = useState("");
  const [negatives, setNegatives] = useState("");
  const [count, setCount] = useState("");
  const [seed, setSeed] = useState("");
  const [name, setName] = useState("");
  const [epochs, setEpochs] = useState("");
  const [patience, setPatience] = useState("");
  const [imgsz, setImgsz] = useState("");
  const [batch, setBatch] = useState("");
  const [leftOut, setLeftOut] = useState<string[]>([]); // Labels not trained on (ADR 0017)
  const labels = props.labels ?? [];
  const trained = labels.filter((label) => !leftOut.includes(label));
  const toggleLabel = (label: string) =>
    setLeftOut((now) => (now.includes(label) ? now.filter((l) => l !== label) : [...now, label]));
  const [problem, setProblem] = useState<string | null>(null);
  const [sending, setSending] = useState(false);

  useEffect(() => {
    const element = dialog.current;
    if (!element) return;
    if (props.open && !element.open) element.showModal();
    if (!props.open && element.open) element.close();
  }, [props.open]);

  const chosen = families.find((f) => f.name === family) ?? families[0];
  const settings = config?.train.settings ?? {};
  const trainsWith = { ...settings, ...chosen?.settings }; // the defaults the four fields below change
  const fixed = Object.entries(settings).filter(([key]) => !(OPTIONS as readonly string[]).includes(key));

  const submit = async (event: React.FormEvent) => {
    event.preventDefault();
    if (!chosen) return;
    setProblem(null);
    const body: TrainRequest = {
      family: chosen.name,
      model: model === OTHER ? otherModel.trim() || null : model || null,
      note: note.trim() || null,
      name: name.trim() || null,
      val: floatOrNull(val),
      negatives: floatOrNull(negatives),
      count: intOrNull(count),
      seed: intOrNull(seed),
      only_labels: leftOut.length > 0 ? trained : null,
      epochs: intOrNull(epochs),
      patience: intOrNull(patience),
      imgsz: intOrNull(imgsz),
      batch: floatOrNull(batch),
    };
    setSending(true);
    const result = await started(api.POST("/api/commands/train", { body }));
    setSending(false);
    if (!result.ok) return setProblem(result.detail);
    setNote("");
    setName("");
    props.onStarted(result.data.run ?? null);
  };

  return (
    <dialog
      ref={dialog}
      className="train-dialog"
      onClose={props.onClose}
      onClick={(event) => {
        if (event.target === dialog.current) props.onClose(); // a click on the blur around it
      }}
      aria-labelledby="train-title"
    >
      <form className="form" onSubmit={submit}>
        <header className="overlay-head">
          <h2 id="train-title">New Training run</h2>
          <button type="button" className="ghost" onClick={props.onClose} aria-label="Close">✕</button>
        </header>
        <p className="hint">
          Trains on the Pool's annotated images; its Test reserve is the test Split, so the scores compare with
          earlier runs.
        </p>
        <fieldset className="field">
          <legend>Model family</legend>
          <div className="choice-cards">
            {families.map((f) => (
              <label key={f.name} className={`choice-card ${chosen?.name === f.name ? "is-chosen" : ""}`}>
                <input type="radio" name="family" value={f.name} checked={chosen?.name === f.name} onChange={() => { setFamily(f.name); setModel(""); }} />
                <strong>{f.title}</strong>
                <span className="muted">default {f.default_model}</span>
              </label>
            ))}
          </div>
        </fieldset>
        <div className="field">
          <label htmlFor="train-model">Model</label>
          <select id="train-model" value={model || chosen?.default_model || ""} onChange={(e) => setModel(e.target.value)}>
            {modelGroups(chosen?.models ?? [], chosen?.title ?? "").map(([group, names]) => (
              <optgroup key={group} label={group}>
                {names.map((name) => (
                  <option key={name} value={name}>
                    {name}
                    {name === chosen?.default_model ? " (default)" : ""}
                  </option>
                ))}
              </optgroup>
            ))}
            <option value={OTHER}>Other: a name or a .pt file…</option>
          </select>
          {model === OTHER && (
            <input
              aria-label="Other model"
              value={otherModel}
              onChange={(e) => setOtherModel(e.target.value)}
              placeholder="e.g. yolo26n, or /path/to/best.pt"
              spellCheck={false}
              autoFocus
            />
          )}
          <p className="hint">
            Larger models (n → s → m → l → x) find more but train and run slower. Downloaded once; a .pt file continues from
            that model.
          </p>
        </div>
        <div className="field">
          <label htmlFor="train-note">Why this run</label>
          <input id="train-note" value={note} onChange={(e) => setNote(e.target.value)} placeholder="e.g. fixed loose Boxes" />
        </div>
        <details className="advanced" open={leftOut.length > 0 || undefined}>
          <summary>Advanced</summary>
          {labels.length > 1 && (
            <fieldset className="field">
              <legend>Labels to train on</legend>
              <div className="checks">
                {labels.map((label) => (
                  <label key={label} className="check">
                    <input type="checkbox" checked={!leftOut.includes(label)} onChange={() => toggleLabel(label)} />
                    {label}
                  </label>
                ))}
              </div>
              <p className="hint">
                {leftOut.length === 0
                  ? "All of them. Untick one to leave its Boxes out: images with only those become Negative samples."
                  : "Boxes of unticked Labels are left out, and images need only be checked for the ticked ones. Scores compare only with runs on the same Labels."}
              </p>
            </fieldset>
          )}
          <div className="field-row">
            <div className="field">
              <label htmlFor="train-val">Share to val</label>
              <input id="train-val" type="number" step="0.05" min={0.01} max={0.99} value={val} onChange={(e) => setVal(e.target.value)} placeholder={String(config?.train.val ?? "")} />
            </div>
            <div className="field">
              <label htmlFor="train-negatives">Negative ratio</label>
              <input id="train-negatives" type="number" step="0.05" min={0} max={0.99} value={negatives} onChange={(e) => setNegatives(e.target.value)} placeholder={String(config?.train.negatives ?? "")} />
            </div>
          </div>
          <div className="field-row">
            <div className="field">
              <label htmlFor="train-count">Images for train and val</label>
              <input id="train-count" type="number" min={1} value={count} onChange={(e) => setCount(e.target.value)} placeholder="every usable image" />
            </div>
            <div className="field">
              <label htmlFor="train-seed">Seed</label>
              <input id="train-seed" type="number" value={seed} onChange={(e) => setSeed(e.target.value)} placeholder="random, recorded" />
            </div>
          </div>
          <h4>Training</h4>
          <div className="field-row">
            <div className="field">
              <label htmlFor="train-epochs">Epochs</label>
              <input id="train-epochs" type="number" min={1} value={epochs} onChange={(e) => setEpochs(e.target.value)} placeholder={String(trainsWith.epochs ?? "")} />
            </div>
            <div className="field">
              <label htmlFor="train-patience">Patience</label>
              <input id="train-patience" type="number" min={1} value={patience} onChange={(e) => setPatience(e.target.value)} placeholder={String(trainsWith.patience ?? "")} />
            </div>
          </div>
          <p className="hint">Patience: stop early after this many epochs in a row without improving on val.</p>
          <div className="field-row">
            <div className="field">
              <label htmlFor="train-imgsz">Image size</label>
              <input id="train-imgsz" type="number" min={32} step={32} value={imgsz} onChange={(e) => setImgsz(e.target.value)} placeholder={String(trainsWith.imgsz ?? "")} />
            </div>
            <div className="field">
              <label htmlFor="train-batch">Batch</label>
              <input id="train-batch" type="number" min={0.05} step="any" value={batch} onChange={(e) => setBatch(e.target.value)} placeholder={batchText(trainsWith.batch)} />
            </div>
          </div>
          <p className="hint">
            Image size, a multiple of 32: larger finds smaller objects, but needs more GPU memory and time; the run is
            tested and exported at this size too. Batch: a number of images, or below 1 the share of GPU memory to fill.
          </p>
          <div className="field">
            <label htmlFor="train-name">Run name</label>
            <input id="train-name" value={name} onChange={(e) => setName(e.target.value)} placeholder="numbered on from the last run" spellCheck={false} />
          </div>
          <p className="hint">
            Every run also trains with {fixed.map(([key, value]) => `${key} ${value}`).join(", ")}.
            {chosen && Object.keys(chosen.settings).length > 0 && (
              <> {chosen.title} also trains with {Object.entries(chosen.settings).map(([key, value]) => `${key} ${value}`).join(", ")}.</>
            )}
          </p>
        </details>
        {problem && <p className="hint is-problem" role="alert">{problem}</p>}
        <div className="button-row end">
          <button type="button" className="ghost" onClick={props.onClose}>Cancel</button>
          <button type="submit" className="primary" disabled={sending || !chosen || trained.length === 0} title={trained.length === 0 ? "Tick at least one Label" : undefined}>
            Start training
          </button>
        </div>
      </form>
    </dialog>
  );
}

/** Models by version, in their order: yolo26m and yolo26x under "YOLO26"; a family without versions under its title. */
function modelGroups(models: string[], title: string): [string, string[]][] {
  const groups = new Map<string, string[]>();
  for (const name of models) {
    const version = /^yolo(v?\d+)/.exec(name)?.[1];
    const group = version ? `YOLO${version}` : title;
    groups.set(group, [...(groups.get(group) ?? []), name]);
  }
  return [...groups];
}

/** The model choice that shows a field to type any model name or .pt file in. */
const OTHER = "other";

/** The settings a run may change here (OPTIONS in jdas.train; ADR 0024). */
const OPTIONS = ["epochs", "patience", "imgsz", "batch"] as const;

/** batch 0.85 is "85% of GPU memory"; 16 is "16". */
function batchText(value: unknown): string {
  if (typeof value !== "number") return "";
  return value < 1 ? `${formatPercent(value)} of GPU memory` : String(value);
}

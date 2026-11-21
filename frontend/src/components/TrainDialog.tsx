import { useEffect, useRef, useState } from "react";
import { api, started, type Config, type TrainRequest } from "../api/client";
import { floatOrNull, formatPercent, intOrNull } from "../numbers";

/**
 * The train config popup: the Model family, model and note up front, the Pool options under
 * Advanced. Empty fields keep train's own defaults, shown as placeholders. Always runs with -y.
 */
export function TrainDialog(props: { open: boolean; config?: Config; onClose: () => void; onStarted: (run: string | null) => void }) {
  const dialog = useRef<HTMLDialogElement>(null);
  const { config } = props;
  const families = config?.train.families ?? [];
  const [family, setFamily] = useState("");
  const [model, setModel] = useState("");
  const [note, setNote] = useState("");
  const [val, setVal] = useState("");
  const [negatives, setNegatives] = useState("");
  const [count, setCount] = useState("");
  const [seed, setSeed] = useState("");
  const [name, setName] = useState("");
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

  const submit = async (event: React.FormEvent) => {
    event.preventDefault();
    if (!chosen) return;
    setProblem(null);
    const body: TrainRequest = {
      family: chosen.name,
      model: model.trim() || null,
      note: note.trim() || null,
      name: name.trim() || null,
      val: floatOrNull(val),
      negatives: floatOrNull(negatives),
      count: intOrNull(count),
      seed: intOrNull(seed),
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
                <input type="radio" name="family" value={f.name} checked={chosen?.name === f.name} onChange={() => setFamily(f.name)} />
                <strong>{f.title}</strong>
                <span className="muted">default {f.default_model}</span>
              </label>
            ))}
          </div>
        </fieldset>
        <div className="field">
          <label htmlFor="train-model">Model</label>
          <input id="train-model" value={model} onChange={(e) => setModel(e.target.value)} placeholder={chosen?.default_model ?? ""} spellCheck={false} />
          <p className="hint">A model name (downloaded), or a .pt file to continue from.</p>
        </div>
        <div className="field">
          <label htmlFor="train-note">Why this run</label>
          <input id="train-note" value={note} onChange={(e) => setNote(e.target.value)} placeholder="e.g. fixed loose Boxes" />
        </div>
        <details className="advanced">
          <summary>Advanced</summary>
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
          <div className="field">
            <label htmlFor="train-name">Run name</label>
            <input id="train-name" value={name} onChange={(e) => setName(e.target.value)} placeholder="numbered on from the last run" spellCheck={false} />
          </div>
          <p className="hint">
            Every run trains with {Object.entries(settings).map(([key, value]) => `${key} ${typeof value === "number" && value < 1 && key === "batch" ? formatPercent(value) + " of GPU memory" : value}`).join(", ")}.
          </p>
        </details>
        {problem && <p className="hint is-problem" role="alert">{problem}</p>}
        <div className="button-row end">
          <button type="button" className="ghost" onClick={props.onClose}>Cancel</button>
          <button type="submit" className="primary" disabled={sending || !chosen}>Start training</button>
        </div>
      </form>
    </dialog>
  );
}

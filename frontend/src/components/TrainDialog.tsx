import { useEffect, useState } from "react";
import {
  api, started, type ClassMapPreview, type Config, type FamilyConfig, type OptionConfig, type TrainRequest,
} from "../api/client";
import { buildClassMap, CUSTOM, seedRows, type ClassRow, type LabelAttribute } from "../classMap";
import { floatOrNull, formatPercent, intOrNull } from "../numbers";
import { useSubmit } from "../useSubmit";
import { ClassMapEditor } from "./ClassMapEditor";
import { LabelTip, tipId } from "./LabelTip";
import { DialogForm } from "./Modal";

/**
 * The train config popup: the Model family, model and note up front, the Pool options under
 * Advanced. Empty fields keep train's own defaults, shown as placeholders. Always runs with -y.
 */
export function TrainDialog(props: {
  open: boolean;
  config?: Config;
  labels?: string[];
  attributes?: Record<string, LabelAttribute[]>; // each Label's Attributes, to train it by them (ADRs 0050, 0051)
  withoutFolders: string[] | null; // Source folders switched off in the Pool panel (ADR 0028)
  folderCount: number;
  onShowFolders: () => void;
  onClose: () => void;
  onStarted: (run: string | null) => void;
}) {
  const { config } = props;
  const families = config?.train.families ?? [];
  const [family, setFamily] = useState("");
  const [model, setModel] = useState(""); // one of the family's models, OTHER, or "" for its default
  const [otherModel, setOtherModel] = useState(""); // typed when model is OTHER
  const [note, setNote] = useState("");
  const [val, setVal] = useState("");
  const [backgrounds, setBackgrounds] = useState("");
  const [count, setCount] = useState("");
  const [seed, setSeed] = useState("");
  const [name, setName] = useState("");
  const [typed, setTyped] = useState<Record<string, string>>({}); // the training settings' fields, by key
  const [leftOut, setLeftOut] = useState<string[]>([]); // Labels not trained on (ADR 0017)
  const labels = props.labels ?? [];
  const trained = labels.filter((label) => !leftOut.includes(label));
  const narrowed = trained.length < labels.length;
  const toggleLabel = (label: string) =>
    setLeftOut((now) => (now.includes(label) ? now.filter((l) => l !== label) : [...now, label]));
  // Per Label: "" as itself, an Attribute (a class per Choice), or CUSTOM (classes of its own: a Class map).
  const [by, setBy] = useState<Record<string, string>>({});
  const [rows, setRows] = useState<Record<string, ClassRow[]>>({}); // each CUSTOM Label's classes
  const attributes = props.attributes ?? {};
  const byAttribute = Object.fromEntries(
    Object.entries(by).filter(([label, a]) => a && a !== CUSTOM && trained.includes(label)),
  );
  const sortable = trained.filter((label) => (attributes[label] ?? []).length > 0);
  const custom = trained.filter((label) => by[label] === CUSTOM);
  const classMap = custom.length > 0 ? buildClassMap(trained, by, rows, attributes) : null;
  const preview = useClassMapPreview(props.open && classMap && !classMap.problem ? classMap.map : null);
  const mapProblem = classMap?.problem ?? preview?.problem ?? null;
  const unheld = classMap ? (preview?.unheld ?? []) : [];
  const counts = preview ? Object.fromEntries(preview.classes.map((c) => [c.name, c.boxes])) : undefined;
  const chooseClasses = (label: string, how: string) => {
    if (how === CUSTOM && !rows[label]) {
      setRows((now) => ({ ...now, [label]: seedRows(label, attributes[label] ?? [], by[label]) }));
    }
    setBy((now) => ({ ...now, [label]: how }));
  };
  const { sending, problem, send } = useSubmit();

  const chosen = families.find((f) => f.name === family) ?? families[0];
  // Only the settings this family takes (RF-DETR has no Optimizer, ADR 0031), with its defaults.
  const options = (config?.train.options ?? []).filter((o) => chosen?.options.includes(o.key));
  const trainsWith = trainsWithFor(chosen, model);
  const fixed = Object.entries(chosen?.settings ?? {}).filter(([key]) => !options.some((o) => o.key === key));
  const optimizer = typed.optimizer || String(trainsWith.optimizer ?? "auto");
  const disabled = (option: OptionConfig) =>
    option.key === "lr0" && options.some((o) => o.key === "optimizer") && optimizer === "auto"; // auto ignores lr0

  const why = trained.length === 0 ? "Tick at least one Label" : mapProblem ?? (unheld.length > 0 ? "Some Boxes are in no class" : undefined);
  const blocked = sending || !chosen || !!why;

  const submit = async (queued: boolean) => {
    if (!chosen) return;
    const body: TrainRequest = {
      family: chosen.name,
      model: model === OTHER ? otherModel.trim() || null : model || null,
      note: note.trim() || null,
      name: name.trim() || null,
      val: floatOrNull(val),
      backgrounds: floatOrNull(backgrounds),
      count: intOrNull(count),
      seed: intOrNull(seed),
      only_labels: narrowed && !classMap ? trained : null, // a Class map names its Labels itself
      without_folders: props.withoutFolders,
      by_attribute: classMap ? {} : byAttribute,
      class_map: classMap ? classMap.map : null,
      options: Object.fromEntries(
        options
          .filter((o) => !disabled(o))
          .map((o) => [o.key, valueOf(o, typed[o.key] ?? "")] as const)
          .filter((entry): entry is readonly [string, number | string] => entry[1] !== null),
      ),
    };
    // Queued, it waits its turn; its name is chosen now (ADR 0052).
    const result = queued
      ? await send(() => started(api.POST("/api/queue", { body })))
      : await send(() => started(api.POST("/api/commands/train", { body })));
    if (!result) return;
    setNote("");
    setName("");
    props.onStarted("run" in result.data ? result.data.run ?? null : result.data.name);
  };

  return (
    <DialogForm
      open={props.open}
      className="train-dialog"
      titleId="train-title"
      title="New Training run"
      onClose={props.onClose}
      onSubmit={() => void submit(false)}
      problem={problem}
      actions={
        <>
          <button type="button" disabled={blocked} title={why ?? "Start it after the runs queued before it, one at a time"}
            onClick={() => void submit(true)}>
            Add to queue
          </button>
          <button type="submit" className="primary" disabled={blocked} title={why}>
            Start training
          </button>
        </>
      }
    >
      <p className="hint">
        Trains on the Pool's annotated images; its Test reserve is the test Split, so the scores compare with
        earlier runs.
      </p>
      {props.withoutFolders && (
        <p className="notice">
          Without {props.withoutFolders.length} of {props.folderCount} Source folders: their pictures stay out of train
          and val.{" "}
          <button type="button" className="link" onClick={props.onShowFolders}>Change in the Pool</button>
        </p>
      )}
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
          <option value={OTHER}>Other: a name or a {chosen?.suffix ?? ".pt"} file…</option>
        </select>
        {model === OTHER && (
          <input
            aria-label="Other model"
            value={otherModel}
            onChange={(e) => setOtherModel(e.target.value)}
            placeholder={`e.g. ${chosen?.models[0] ?? "a model name"}, or a run's ${chosen?.suffix ?? ".pt"} file`}
            spellCheck={false}
            autoFocus
          />
        )}
        <p className="hint">
          Larger models find more but train and run slower. Downloaded once; a {chosen?.suffix ?? ".pt"} file from a run
          continues from that model.
        </p>
      </div>
      <div className="field">
        <label htmlFor="train-note">Why this run</label>
        <input id="train-note" value={note} onChange={(e) => setNote(e.target.value)} placeholder="e.g. fixed loose Boxes" />
      </div>
      <details className="advanced" open={narrowed || Object.keys(byAttribute).length > 0 || !!classMap || undefined}>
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
              {!narrowed
                ? "All of them. Untick one to leave its Boxes out: images with only those become Background images."
                : "Boxes of unticked Labels are left out, and images need only be checked for the ticked ones. Scores compare only with runs on the same Labels."}
            </p>
          </fieldset>
        )}
        {sortable.length > 0 && (
          <fieldset className="field">
            <legend>Classes</legend>
            {sortable.map((label) => (
              <div key={label}>
                <div className="field-row by-attribute">
                  <span>{label}</span>
                  <select aria-label={`${label}'s classes`} value={by[label] ?? ""} onChange={(e) => chooseClasses(label, e.target.value)}>
                    <option value="">as {label}</option>
                    {(attributes[label] ?? []).map((attribute) => (
                      <option key={attribute.name} value={attribute.name}>by {attribute.name}</option>
                    ))}
                    <option value={CUSTOM}>custom classes…</option>
                  </select>
                </div>
                {by[label] === CUSTOM && (
                  <ClassMapEditor
                    label={label}
                    attributes={attributes[label] ?? []}
                    rows={rows[label] ?? []}
                    onChange={(next) => setRows((now) => ({ ...now, [label]: next }))}
                    counts={counts}
                    unheld={unheld.filter((group) => group.label === label)}
                  />
                )}
              </div>
            ))}
            {mapProblem && <p className="notice is-problem">{mapProblem}</p>}
            {classMap && (
              unheld.some((group) => !custom.includes(group.label)) && (
                <p className="notice">
                  {unheld.filter((group) => !custom.includes(group.label)).map((group) => `${group.boxes} ${group.label}`).join(", ")}{" "}
                  Boxes are in no class: set their values with Sort Boxes.
                </p>
              )
            )}
            <p className="hint">
              By an Attribute, each Choice is a class of its own, such as {sortable[0]}_left; every Box needs it set.
              Custom classes each take the Boxes with the Choices you pick (any: every Choice), and every Box must be
              in exactly one. Scores compare only with runs on the same classes.
            </p>
          </fieldset>
        )}
        <div className="field-row">
          <div className="field">
            <label htmlFor="train-val">Share to val</label>
            <input id="train-val" type="number" step="0.05" min={0.01} max={0.99} value={val} onChange={(e) => setVal(e.target.value)} placeholder={String(config?.train.val ?? "")} />
          </div>
          <div className="field">
            <label htmlFor="train-backgrounds">Background ratio</label>
            <input id="train-backgrounds" type="number" step="0.05" min={0} max={0.99} value={backgrounds} onChange={(e) => setBackgrounds(e.target.value)} placeholder={String(config?.train.backgrounds ?? "")} />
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
        {pairs(options).map((pair) => (
          <div key={pair.map((o) => o.key).join()} className="field-row">
            {pair.map((option) => (
              <OptionField
                key={option.key}
                option={option}
                value={typed[option.key] ?? ""}
                current={trainsWith[option.key] ?? option.default}
                batchShare={chosen?.batch_share ?? true}
                disabled={disabled(option)}
                onChange={(value) => setTyped((now) => ({ ...now, [option.key]: value }))}
              />
            ))}
          </div>
        ))}
        <div className="field">
          <label htmlFor="train-name">Run name</label>
          <input id="train-name" value={name} onChange={(e) => setName(e.target.value)} placeholder="numbered on from the last run" spellCheck={false} />
        </div>
        {chosen && fixed.length > 0 && (
          <p className="hint">
            {chosen.title} also trains with {fixed.map(([key, value]) => `${key} ${value}`).join(", ")}.
          </p>
        )}
      </details>
    </DialogForm>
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

/** The model choice that shows a field to type any model name or weights file in. */
const OTHER = "other";

/**
 * What a run of `family` from `model` trains with when no field is filled in: the family's settings,
 * at the model's own image size when its models each have one (RF-DETR's, ADR 0031).
 */
function trainsWithFor(family: FamilyConfig | undefined, model: string): Record<string, unknown> {
  const settings: Record<string, unknown> = { ...family?.settings };
  const sizes = family?.sizes ?? {};
  if (Object.keys(sizes).length > 0) {
    const size = model === OTHER ? undefined : sizes[model || family?.default_model || ""];
    settings.imgsz = size ?? "the model's own";
  }
  return settings;
}

/**
 * One training setting a run may change (OPTIONS in joda.train; ADR 0024, 0026); empty keeps `current`.
 * Its help shows over the field on hovering or focusing the ? beside its name, to keep the dialog short.
 */
function OptionField(props: {
  option: OptionConfig;
  value: string;
  current: unknown;
  batchShare: boolean; // a batch may be a share of GPU memory; else a whole number of images
  disabled: boolean;
  onChange: (value: string) => void;
}) {
  const { option, current } = props;
  const id = `train-${option.key}`;
  const placeholder = props.disabled
    ? "choose an Optimizer first"
    : option.kind === "batch"
      ? batchText(current)
      : current === null || current === undefined
        ? "picked by Ultralytics"
        : String(current);
  const help = `${capitalised(option.help)}.`;
  return (
    <div className="field has-tip">
      <LabelTip id={id} htmlFor={id} label={option.label} tip={help} />
      {option.kind === "choice" ? (
        <select id={id} value={props.value} onChange={(e) => props.onChange(e.target.value)} aria-describedby={tipId(id)}>
          <option value="">{String(current ?? "")} (default)</option>
          {option.choices.filter((choice) => choice !== current).map((choice) => (
            <option key={choice} value={choice}>{choice}</option>
          ))}
        </select>
      ) : (
        <input
          id={id}
          type="number"
          min={option.kind === "batch" && !props.batchShare ? 1 : option.low ?? undefined}
          max={option.high ?? undefined}
          step={option.step ?? (option.kind === "int" || (option.kind === "batch" && !props.batchShare) ? 1 : "any")}
          value={props.value}
          disabled={props.disabled}
          onChange={(e) => props.onChange(e.target.value)}
          placeholder={placeholder}
          aria-describedby={tipId(id)}
        />
      )}
    </div>
  );
}

/** What a setting's field sends: null when empty, so train keeps its default. */
function valueOf(option: OptionConfig, text: string): number | string | null {
  if (option.kind === "choice") return text || null;
  return option.kind === "int" ? intOrNull(text) : floatOrNull(text);
}

/** The settings two to a row, as the dialog lays them out. */
function pairs<T>(items: T[]): T[][] {
  const rows: T[][] = [];
  for (let i = 0; i < items.length; i += 2) rows.push(items.slice(i, i + 2));
  return rows;
}

function capitalised(text: string): string {
  return text.charAt(0).toUpperCase() + text.slice(1);
}

/** batch 0.85 is "85% of GPU memory"; 16 is "16"; auto is rfdetr's search for the largest that fits. */
function batchText(value: unknown): string {
  if (value === "auto") return "auto: the most that fits";
  if (typeof value !== "number") return "";
  return value < 1 ? `${formatPercent(value)} of GPU memory` : String(value);
}

/** What the Class map makes of the Pool now, asked for 300 ms after it last changed; null while there is none. */
function useClassMapPreview(map: TrainRequest["class_map"]): ClassMapPreview | null {
  const key = map ? JSON.stringify(map) : null;
  const [preview, setPreview] = useState<{ key: string; data: ClassMapPreview } | null>(null);
  useEffect(() => {
    if (key === null) return;
    let stale = false;
    const timer = window.setTimeout(async () => {
      const result = await started(api.POST("/api/class-map/preview", { body: { class_map: JSON.parse(key) } }));
      if (!stale && result.ok) setPreview({ key, data: result.data });
    }, 300);
    return () => {
      stale = true;
      window.clearTimeout(timer);
    };
  }, [key]);
  return preview && preview.key === key ? preview.data : null;
}

import { useEffect, useState } from "react";
import { api, detailOf, started, type AttributeCount, type AttributeRequest, type Config, type PoolSummary, type SortState } from "../api/client";
import { lastLines, useCommand } from "./CommandStatus";
import { openHere, useWindows } from "../windows";
import { Modal } from "./Modal";

/** Where Boxes are sorted: over this page, or on a phone or tablet on this network (ADR 0050). */
const SORT_ON = "jdas-sort-on";

function loadRemote(): boolean {
  try {
    return window.localStorage.getItem(SORT_ON) === "device";
  } catch {
    return false;
  }
}

function saveRemote(remote: boolean) {
  try {
    window.localStorage.setItem(SORT_ON, remote ? "device" : "here");
  } catch {
    // Private browsing: the choice lasts until the page is loaded again.
  }
}

/** The names as typed: trimmed, the empty fields left out. */
export function namesOf(fields: string[]): string[] {
  return fields.map((field) => field.trim()).filter((field) => field !== "");
}

/** Why `name` cannot name an Attribute or a Choice, or null (as jdas attribute checks, ADR 0050). */
function nameProblem(name: string, what: string): string | null {
  if (!name) return `Name the ${what}`;
  if (name.includes(",")) return `${what} names have no commas`;
  return null;
}

/** Why these Choices cannot be an Attribute's, or null. */
export function choicesProblem(choices: string[], min: number, max: number): string | null {
  if (choices.length < min) return `Give at least ${min} Choices`;
  if (choices.length > max) return `At most ${max} Choices`;
  for (const choice of choices) {
    const wrong = nameProblem(choice, "Choice");
    if (wrong) return wrong;
  }
  const twice = choices.filter((choice, i) => choices.indexOf(choice) !== i);
  if (twice.length > 0) return `The same Choice twice: ${twice[0]}`;
  return null;
}

/** Why `label` cannot get an Attribute `name` with these Choices, or null. */
export function attributeProblem(
  label: string, name: string, choices: string[], existing: string[], min: number, max: number,
): string | null {
  if (!label) return "Choose a Label";
  const wrong = nameProblem(name, "Attribute");
  if (wrong) return wrong;
  if (existing.includes(name)) return `${label} has an Attribute ${name} already`;
  return choicesProblem(choices, min, max);
}

/** Change an Attribute over the Dashboard; the Boxes it changed, or why not. */
async function change(body: AttributeRequest): Promise<{ ok: true; boxes: number } | { ok: false; detail: string }> {
  const result = await started(api.POST("/api/attributes", { body }));
  return result.ok ? { ok: true, boxes: result.data.boxes } : result;
}

function plural(count: number, one: string, many: string): string {
  return `${count.toLocaleString()} ${count === 1 ? one : many}`;
}

function WhereSwitch(props: { remote: boolean; onChange: (remote: boolean) => void; id: string }) {
  const { inWindow } = useWindows();
  return (
    <label className={`remote-card ${props.remote ? "is-on" : ""}`}>
      <span className="remote-card-text">
        <strong id={`${props.id}-remote`}>Sort on a phone or tablet</strong>
        <span id={`${props.id}-remote-hint`} className="hint">
          {props.remote
            ? "A link and QR code to open on a phone, tablet or another computer on the same Wi-Fi."
            : inWindow
              ? "Off: Boxes are sorted in sort-boxes' window on this computer (Prefer Tk windows)."
              : "Off: Boxes are sorted right here, over the Dashboard."}
        </span>
      </span>
      <input
        type="checkbox"
        role="switch"
        className="switch"
        aria-labelledby={`${props.id}-remote`}
        aria-describedby={`${props.id}-remote-hint`}
        checked={props.remote}
        onChange={(e) => props.onChange(e.target.checked)}
      />
    </label>
  );
}

/** Start sorting one Label's Attribute: over this page, in its window, or on a device. */
function useStartSorting(props: { onOpened: (state: SortState) => void; onStarted: (id: string) => void }) {
  const windows = useWindows();
  return async (label: string, attribute: string, remote: boolean): Promise<string | null> => {
    if (remote) {
      const result = await started(api.POST("/api/commands/sort-boxes", { body: { label, attribute, remote } }));
      if (!result.ok) return result.detail;
      props.onStarted(result.data.id);
      return null;
    }
    const result = await openHere(windows.inWindow,
      () => api.POST("/api/sort-boxes", { body: { label, attribute } }),
      () => api.POST("/api/commands/sort-boxes", { body: { label, attribute, remote: false } }));
    if (!result.ok) return result.detail;
    if ("window" in result.data) windows.onWindow(result.data.window);
    else props.onOpened(result.data.view);
    return null;
  };
}

function ChoiceFields(props: { fields: string[]; onChange: (fields: string[]) => void; min: number; max: number }) {
  const { fields, onChange, min, max } = props;
  return (
    <>
      <div className="split-fields">
        {fields.map((field, i) => (
          <span key={i} className="split-field">
            <span className="muted">{i + 1}</span>
            <input
              aria-label={`Choice ${i + 1}`}
              value={field}
              placeholder={i === 0 ? "e.g. left" : i === 1 ? "e.g. right" : ""}
              onChange={(e) => onChange(fields.map((f, j) => (j === i ? e.target.value : f)))}
            />
            {fields.length > min && (
              <button type="button" className="ghost" aria-label={`Remove Choice ${i + 1}`}
                onClick={() => onChange(fields.filter((_, j) => j !== i))}>✕</button>
            )}
          </span>
        ))}
      </div>
      {fields.length < max && <button type="button" onClick={() => onChange([...fields, ""])}>+ another</button>}
    </>
  );
}

/**
 * Add Attribute (ADR 0050): a Label, the Attribute's name and its Choices; then, at once or later,
 * Sort Boxes sets it on the Label's Boxes. A Box drawn later starts unset.
 */
export function AddAttributeDialog(props: {
  open: boolean;
  pool?: PoolSummary;
  config?: Config;
  onClose: () => void;
  onAdded: () => void;
  /** Sorting here: the view opens over the page with this state. */
  onOpened: (state: SortState) => void;
  /** Sorting on a device or in a window: the sort-boxes command started. */
  onStarted: (id: string) => void;
}) {
  const [label, setLabel] = useState("");
  const [name, setName] = useState("");
  const [fields, setFields] = useState(["", ""]);
  const [remote, setRemote] = useState(loadRemote);
  const [problem, setProblem] = useState<string | null>(null);
  const [sending, setSending] = useState(false);
  const startSorting = useStartSorting(props);
  const min = props.config?.attributes.min_choices ?? 2;
  const max = props.config?.attributes.max_choices ?? 6;
  const counts = props.pool?.label_counts ?? [];
  const chosen = counts.some((count) => count.label === label) ? label : (counts[0]?.label ?? "");
  const count = counts.find((c) => c.label === chosen);
  const choices = namesOf(fields);
  const wrong = attributeProblem(chosen, name.trim(), choices, (count?.attributes ?? []).map((a) => a.name), min, max);

  const add = async (sort: boolean) => {
    if (wrong) return;
    setProblem(null);
    setSending(true);
    const attribute = name.trim();
    const added = await change({ action: "add", label: chosen, attribute, choices });
    if (!added.ok) {
      setSending(false);
      return setProblem(added.detail);
    }
    setName("");
    setFields(["", ""]);
    props.onAdded();
    if (sort && count && count.boxes > 0) {
      const failed = await startSorting(chosen, attribute, remote);
      setSending(false);
      if (failed) return setProblem(failed);
      return;
    }
    setSending(false);
    props.onClose();
  };

  return (
    <Modal open={props.open} className="annotate-dialog" labelledBy="attribute-title" onClose={props.onClose}>
      <form className="form" onSubmit={(e) => { e.preventDefault(); void add(true); }}>
        <header className="overlay-head">
          <h2 id="attribute-title">Add Attribute</h2>
          <button type="button" className="ghost" onClick={props.onClose} aria-label="Close">✕</button>
        </header>
        <p className="hint">
          Describe a Label's Boxes after they are drawn, such as a hand's orientation: left or right. Sort Boxes sets it
          a Box at a time; a Training run can then train on each Choice as a class of its own.
        </p>
        <div className="field">
          <label htmlFor="attribute-label">Label</label>
          <select id="attribute-label" value={chosen} onChange={(e) => setLabel(e.target.value)} disabled={counts.length === 0}>
            {counts.map((c) => (
              <option key={c.label} value={c.label}>
                {c.label} — {plural(c.boxes, "Box", "Boxes")}
              </option>
            ))}
          </select>
        </div>
        <div className="field">
          <label htmlFor="attribute-name">Attribute</label>
          <input id="attribute-name" value={name} placeholder="e.g. orientation" onChange={(e) => setName(e.target.value)} />
        </div>
        <fieldset className="field">
          <legend>Choices</legend>
          <ChoiceFields fields={fields} onChange={setFields} min={min} max={max} />
          <p className="hint">{min} to {max} Choices; keys 1 to {max} pick them while sorting.</p>
        </fieldset>
        <WhereSwitch id="attribute" remote={remote} onChange={(on) => { setRemote(on); saveRemote(on); }} />
        {(problem ?? (name || choices.length > 0 ? wrong : null)) && (
          <p className="hint is-problem" role="alert">{problem ?? wrong}</p>
        )}
        <div className="button-row end">
          <button type="button" className="ghost" onClick={props.onClose}>Cancel</button>
          <button type="button" onClick={() => void add(false)} disabled={sending || wrong !== null}>Add</button>
          <button type="submit" className="primary" disabled={sending || wrong !== null || !count?.boxes}
            title={wrong ?? (!count?.boxes ? `${chosen} has no Boxes to sort yet` : undefined)}>
            Add and start sorting
          </button>
        </div>
      </form>
    </Modal>
  );
}

type Edit =
  | { kind: "rename" }
  | { kind: "rename-choice"; choice: string }
  | { kind: "add-choice" }
  | { kind: "remove-choice"; choice: string }
  | { kind: "delete" };

/**
 * Edit Attribute (ADR 0050): rename it or its Choices, which their values follow; add a Choice;
 * remove a Choice, which unsets its Boxes; or delete the Attribute. The last two ask first, with
 * the Boxes they unset.
 */
export function EditAttributeDialog(props: {
  label: string | null;
  attribute: AttributeCount | null;
  config?: Config;
  onClose: () => void;
  onChanged: () => void;
}) {
  const { label, attribute } = props;
  const [edit, setEdit] = useState<Edit | null>(null);
  const [text, setText] = useState("");
  const [problem, setProblem] = useState<string | null>(null);
  const [sending, setSending] = useState(false);
  const min = props.config?.attributes.min_choices ?? 2;
  const max = props.config?.attributes.max_choices ?? 6;
  const open = label !== null && attribute !== null;
  useEffect(() => {
    setEdit(null);
    setProblem(null);
  }, [label, attribute?.name, open]);
  if (!open) return <Modal open={false} className="annotate-dialog" labelledBy="edit-attribute-title" onClose={props.onClose}>{null}</Modal>;

  const choices = attribute.choices.map((c) => c.choice);
  const boxes = attribute.choices.reduce((sum, c) => sum + c.boxes, 0);
  const begin = (next: Edit, start = "") => {
    setEdit(next);
    setText(start);
    setProblem(null);
  };
  const named = text.trim();
  const wrong = edit?.kind === "rename"
    ? nameProblem(named, "Attribute")
    : edit?.kind === "rename-choice"
      ? choicesProblem(choices.map((c) => (c === edit.choice ? named : c)), min, max)
      : edit?.kind === "add-choice"
        ? choicesProblem([...choices, named], min, max)
        : null;

  const go = async () => {
    if (!edit || wrong) return;
    setSending(true);
    setProblem(null);
    const body: AttributeRequest = { action: edit.kind, label, attribute: attribute.name, choices: [] };
    if (edit.kind === "rename") body.to = named;
    if (edit.kind === "rename-choice") Object.assign(body, { choice: edit.choice, to: named });
    if (edit.kind === "add-choice") body.choice = named;
    if (edit.kind === "remove-choice") body.choice = edit.choice;
    const result = await change(body);
    setSending(false);
    if (!result.ok) return setProblem(result.detail);
    setEdit(null);
    props.onChanged();
    if (edit.kind === "delete") props.onClose();
  };

  const asking = edit?.kind === "remove-choice" || edit?.kind === "delete";
  const unset = edit?.kind === "remove-choice"
    ? (attribute.choices.find((c) => c.choice === edit.choice)?.boxes ?? 0)
    : boxes;
  return (
    <Modal open className="annotate-dialog" labelledBy="edit-attribute-title" onClose={props.onClose}>
      <div className="form">
        <header className="overlay-head">
          <h2 id="edit-attribute-title">{label}: {attribute.name}</h2>
          <button type="button" className="ghost" onClick={props.onClose} aria-label="Close">✕</button>
        </header>
        <p className="hint">
          {plural(boxes, "Box has", "Boxes have")} a value, {plural(attribute.unset, "is", "are")} unset. Renaming keeps
          every value; removing a Choice unsets the Boxes that have it.
        </p>
        <ul className="attribute-choices">
          {attribute.choices.map((c) => (
            <li key={c.choice}>
              <span>{c.choice}</span> <span className="muted small">{plural(c.boxes, "Box", "Boxes")}</span>
              <span className="spacer" />
              <button type="button" className="ghost" onClick={() => begin({ kind: "rename-choice", choice: c.choice }, c.choice)}>Rename</button>
              <button type="button" className="ghost" disabled={choices.length <= min}
                title={choices.length <= min ? `An Attribute keeps at least ${min} Choices` : undefined}
                onClick={() => begin({ kind: "remove-choice", choice: c.choice })}>Remove</button>
            </li>
          ))}
        </ul>
        {edit && !asking && (
          <form className="field" onSubmit={(e) => { e.preventDefault(); void go(); }}>
            <label htmlFor="edit-attribute-text">
              {edit.kind === "rename" ? "New name" : edit.kind === "add-choice" ? "New Choice" : `Rename ${edit.choice} to`}
            </label>
            <input id="edit-attribute-text" value={text} autoFocus onChange={(e) => setText(e.target.value)} />
            {named && wrong && <p className="hint is-problem" role="alert">{wrong}</p>}
            <div className="button-row end">
              <button type="button" className="ghost" onClick={() => setEdit(null)}>Cancel</button>
              <button type="submit" className="primary" disabled={sending || wrong !== null}>Save</button>
            </div>
          </form>
        )}
        {edit && asking && (
          <div className="notice">
            <p>
              {edit.kind === "delete"
                ? <>Delete <strong>{attribute.name}</strong> from {label}</>
                : <>Remove <strong>{edit.choice}</strong> from {attribute.name}</>}
              {unset > 0 ? `: ${plural(unset, `${label} Box loses`, `${label} Boxes lose`)} ${edit.kind === "delete" ? "their value" : "it"}.` : "."}
            </p>
            <div className="button-row end">
              <button type="button" className="ghost" onClick={() => setEdit(null)}>Keep it</button>
              <button type="button" className="danger" onClick={() => void go()} disabled={sending}>
                {edit.kind === "delete" ? "Delete the Attribute" : "Remove the Choice"}
              </button>
            </div>
          </div>
        )}
        {problem && <p className="hint is-problem" role="alert">{problem}</p>}
        {!edit && (
          <div className="button-row end">
            <button type="button" className="danger" onClick={() => begin({ kind: "delete" })}>Delete…</button>
            <span className="spacer" />
            <button type="button" onClick={() => begin({ kind: "rename" }, attribute.name)}>Rename</button>
            <button type="button" disabled={choices.length >= max}
              title={choices.length >= max ? `At most ${max} Choices` : undefined}
              onClick={() => begin({ kind: "add-choice" })}>Add a Choice</button>
          </div>
        )}
      </div>
    </Modal>
  );
}

/** What Sort Boxes can sort: each Label and Attribute with Boxes unset, in Label set order. */
export function toSort(pool?: PoolSummary): { label: string; attribute: string; unset: number }[] {
  return (pool?.label_counts ?? []).flatMap((count) =>
    count.attributes.filter((a) => a.unset > 0).map((a) => ({ label: count.label, attribute: a.name, unset: a.unset })));
}

/** Sort Boxes (ADR 0050): which Label's Attribute to set on the Boxes still without it, and where. */
export function SortBoxesDialog(props: {
  open: boolean;
  pool?: PoolSummary;
  onClose: () => void;
  onOpened: (state: SortState) => void;
  onStarted: (id: string) => void;
}) {
  const [remote, setRemote] = useState(loadRemote);
  const [picked, setPicked] = useState<string | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const [sending, setSending] = useState(false);
  const startSorting = useStartSorting(props);
  const pairs = toSort(props.pool);
  const key = (p: { label: string; attribute: string }) => `${p.label}\u0000${p.attribute}`;
  const chosen = pairs.find((p) => key(p) === picked) ?? pairs[0];

  const go = async () => {
    if (!chosen) return;
    setProblem(null);
    setSending(true);
    const failed = await startSorting(chosen.label, chosen.attribute, remote);
    setSending(false);
    if (failed) setProblem(failed);
  };

  return (
    <Modal open={props.open} className="annotate-dialog" labelledBy="sort-title" onClose={props.onClose}>
      <div className="form">
        <header className="overlay-head">
          <h2 id="sort-title">Sort Boxes</h2>
          <button type="button" className="ghost" onClick={props.onClose} aria-label="Close">✕</button>
        </header>
        {pairs.length === 0 ? (
          <p className="hint">Every Box has a value for each of its Label's Attributes. Add an Attribute to sort by.</p>
        ) : (
          <fieldset className="field">
            <legend>Set</legend>
            {pairs.map((p) => (
              <label key={key(p)} className="radio-row">
                <input type="radio" name="sort-pair" checked={chosen === p} onChange={() => setPicked(key(p))} />
                <span><strong>{p.label}</strong>: {p.attribute}</span>
                <span className="muted small">{plural(p.unset, "Box", "Boxes")} unset</span>
              </label>
            ))}
          </fieldset>
        )}
        <WhereSwitch id="sort" remote={remote} onChange={(on) => { setRemote(on); saveRemote(on); }} />
        {problem && <p className="hint is-problem" role="alert">{problem}</p>}
        <div className="button-row end">
          <button type="button" className="ghost" onClick={props.onClose}>Cancel</button>
          <button type="button" className="primary" onClick={go} disabled={sending || !chosen}>Start sorting</button>
        </div>
      </div>
    </Modal>
  );
}

/** Sorting on a device, started here (sort-boxes --remote): its QR code and link while it runs, a Stop, and how it ended. */
export function SortStatus(props: { id: string | null; onEnd?: () => void }) {
  const detail = useCommand(props.id);
  const ended = detail?.exit_code !== null && detail?.exit_code !== undefined;
  const [problem, setProblem] = useState<string | null>(null);
  const { onEnd } = props;
  const link = detail?.link ?? null;
  useEffect(() => {
    if (ended) onEnd?.();
  }, [ended, onEnd]);

  if (props.id === null) return null;
  if (ended) {
    const failed = detail.exit_code !== 0;
    const output = lastLines(failed ? detail.stderr : detail.stdout);
    return (
      <div className={`status ${failed ? "is-failed" : "is-done"}`} role="status">
        <p>{failed ? `Failed (exit code ${detail.exit_code})` : "Sorting has ended."}</p>
        {output && <pre>{output}</pre>}
      </div>
    );
  }
  if (!link || !detail) {
    return <p className="status is-running" role="status"><span className="pulse" aria-hidden="true" /> Starting sort-boxes…</p>;
  }
  const stop = async () => {
    setProblem(null);
    const { error, response } = await api.POST("/api/commands/{id}/stop", { params: { path: { id: detail.id } } });
    if (!response.ok) setProblem(detailOf(response, error));
  };
  return (
    <div className="remote-annotate" role="status">
      {detail.link_qr && <img src={detail.link_qr} alt="QR code of the link to sort Boxes on another device" />}
      <div className="remote-annotate-text">
        <p>
          <span className="pulse" aria-hidden="true" /> Scan the code with the phone or tablet's camera to sort Boxes there.
        </p>
        <p className="small muted">It must be on the same Wi-Fi as this computer. Anyone on that network with this link can sort, so share it with no one.</p>
        <div className="remote-annotate-actions">
          <a className="button" href={link} target="_blank" rel="noreferrer">Open the sorting page</a>
          <button type="button" className="danger" onClick={stop} title="End the session; every decision is saved already">Stop</button>
        </div>
        {problem && <p className="problem" role="alert">{problem}</p>}
      </div>
    </div>
  );
}

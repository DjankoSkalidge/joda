import { useEffect, useState } from "react";
import { api, started, type AttributeCount, type AttributeRequest, type Config, type PoolSummary, type SortState, type Started } from "../api/client";
import { attributeProblem, choicesProblem, nameProblem, namesOf, toSort } from "../attributes";
import { count } from "../numbers";
import { useRemoteChoice } from "../storage";
import { useSubmit } from "../useSubmit";
import { useOpenSort } from "../windows";
import { DialogForm, Modal, ProblemLine } from "./Modal";
import { RemoteSwitch } from "./Remote";

/** Where Boxes are sorted: over this page, or on a phone or tablet on this network (ADR 0050). */
const SORT_ON = "joda-sort-on";

/** Change an Attribute over the Dashboard: the number of Boxes it changed, or why not. */
async function change(body: AttributeRequest): Promise<Started<number>> {
  const result = await started(api.POST("/api/attributes", { body }));
  return result.ok ? { ok: true, data: result.data.boxes } : result;
}

/** Sort Boxes' "on a phone or tablet" switch. */
function SortWhere(props: { id: string; remote: boolean; onChange: (remote: boolean) => void }) {
  return (
    <RemoteSwitch id={props.id} title="Sort on a phone or tablet" doneHere="Boxes are sorted" windowOf="sort-boxes'"
      remote={props.remote} onChange={props.onChange} />
  );
}

/** Start sorting one Label's Attribute: over this page, in its window, or on a device. */
function useStartSorting(props: { onOpened: (state: SortState) => void; onStarted: (id: string) => void }) {
  const openSort = useOpenSort();
  return async (label: string, attribute: string, remote: boolean): Promise<Started<null>> => {
    if (remote) {
      const result = await started(api.POST("/api/commands/sort-boxes", { body: { label, attribute, remote } }));
      if (!result.ok) return result;
      props.onStarted(result.data.id);
      return { ok: true, data: null };
    }
    const result = await openSort({ label, attribute });
    if (!result.ok) return result;
    if (result.data) props.onOpened(result.data);
    return { ok: true, data: null };
  };
}

function ChoiceFields(props: { fields: string[]; onChange: (fields: string[]) => void; min: number; max: number }) {
  const { fields, onChange, min, max } = props;
  return (
    <>
      <div className="choice-fields">
        {fields.map((field, i) => (
          <span key={i} className="choice-field">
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
  const [remote, setRemote] = useRemoteChoice(SORT_ON);
  const { sending, problem, send } = useSubmit();
  const startSorting = useStartSorting(props);
  const min = props.config?.attributes.min_choices ?? 2;
  const max = props.config?.attributes.max_choices ?? 6;
  const counts = props.pool?.label_counts ?? [];
  const chosen = counts.some((c) => c.label === label) ? label : (counts[0]?.label ?? "");
  const chosenCount = counts.find((c) => c.label === chosen);
  const choices = namesOf(fields);
  const wrong = attributeProblem(chosen, name.trim(), choices, (chosenCount?.attributes ?? []).map((a) => a.name), min, max);

  const add = (sort: boolean) => {
    if (wrong) return;
    const attribute = name.trim();
    void send(async (): Promise<Started<null>> => {
      const added = await change({ action: "add", label: chosen, attribute, choices });
      if (!added.ok) return added;
      setName("");
      setFields(["", ""]);
      props.onAdded();
      if (sort && chosenCount && chosenCount.boxes > 0) return startSorting(chosen, attribute, remote);
      props.onClose();
      return { ok: true, data: null };
    });
  };

  return (
    <DialogForm
      open={props.open}
      className="annotate-dialog"
      titleId="attribute-title"
      title="Add Attribute"
      onClose={props.onClose}
      onSubmit={() => add(true)}
      problem={problem ?? (name || choices.length > 0 ? wrong : null)}
      actions={
        <>
          <button type="button" onClick={() => add(false)} disabled={sending || wrong !== null}>Add</button>
          <button type="submit" className="primary" disabled={sending || wrong !== null || !chosenCount?.boxes}
            title={wrong ?? (!chosenCount?.boxes ? `${chosen} has no Boxes to sort yet` : undefined)}>
            Add and start sorting
          </button>
        </>
      }
    >
      <p className="hint">
        Describe a Label's Boxes after they are drawn, such as a hand's orientation: left or right. Sort Boxes sets it
        a Box at a time; a Training run can then train on each Choice as a class of its own.
      </p>
      <div className="field">
        <label htmlFor="attribute-label">Label</label>
        <select id="attribute-label" value={chosen} onChange={(e) => setLabel(e.target.value)} disabled={counts.length === 0}>
          {counts.map((c) => (
            <option key={c.label} value={c.label}>
              {c.label} — {count(c.boxes, "Box", "Boxes")}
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
      <SortWhere id="attribute" remote={remote} onChange={setRemote} />
    </DialogForm>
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
  const { sending, problem, setProblem, send } = useSubmit();
  const min = props.config?.attributes.min_choices ?? 2;
  const max = props.config?.attributes.max_choices ?? 6;
  const open = label !== null && attribute !== null;
  useEffect(() => {
    setEdit(null);
    setProblem(null);
  }, [label, attribute?.name, open, setProblem]);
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
    const body: AttributeRequest = { action: edit.kind, label, attribute: attribute.name, choices: [] };
    if (edit.kind === "rename") body.to = named;
    if (edit.kind === "rename-choice") Object.assign(body, { choice: edit.choice, to: named });
    if (edit.kind === "add-choice") body.choice = named;
    if (edit.kind === "remove-choice") body.choice = edit.choice;
    if (!(await send(() => change(body)))) return;
    setEdit(null);
    props.onChanged();
    if (edit.kind === "delete") props.onClose();
  };

  const asking = edit?.kind === "remove-choice" || edit?.kind === "delete";
  const unset = edit?.kind === "remove-choice"
    ? (attribute.choices.find((c) => c.choice === edit.choice)?.boxes ?? 0)
    : boxes;
  return (
    <DialogForm open className="annotate-dialog" titleId="edit-attribute-title" title={`${label}: ${attribute.name}`}
      onClose={props.onClose} problem={problem}>
      <p className="hint">
        {count(boxes, "Box has", "Boxes have")} a value, {count(attribute.unset, "is", "are")} unset. Renaming keeps
        every value; removing a Choice unsets the Boxes that have it.
      </p>
      <ul className="attribute-choices">
        {attribute.choices.map((c) => (
          <li key={c.choice}>
            <span>{c.choice}</span> <span className="muted small">{count(c.boxes, "Box", "Boxes")}</span>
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
          <ProblemLine problem={named ? wrong : null} />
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
            {unset > 0 ? `: ${count(unset, `${label} Box loses`, `${label} Boxes lose`)} ${edit.kind === "delete" ? "their value" : "it"}.` : "."}
          </p>
          <div className="button-row end">
            <button type="button" className="ghost" onClick={() => setEdit(null)}>Keep it</button>
            <button type="button" className="danger" onClick={() => void go()} disabled={sending}>
              {edit.kind === "delete" ? "Delete the Attribute" : "Remove the Choice"}
            </button>
          </div>
        </div>
      )}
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
    </DialogForm>
  );
}

/** Sort Boxes (ADR 0050): which Label's Attribute to set on the Boxes still without it, and where. */
export function SortBoxesDialog(props: {
  open: boolean;
  pool?: PoolSummary;
  onClose: () => void;
  onOpened: (state: SortState) => void;
  onStarted: (id: string) => void;
}) {
  const [remote, setRemote] = useRemoteChoice(SORT_ON);
  const [picked, setPicked] = useState<string | null>(null);
  const { sending, problem, send } = useSubmit();
  const startSorting = useStartSorting(props);
  const pairs = toSort(props.pool);
  const key = (p: { label: string; attribute: string }) => `${p.label}\u0000${p.attribute}`;
  const chosen = pairs.find((p) => key(p) === picked) ?? pairs[0];

  const go = () => {
    if (chosen) void send(() => startSorting(chosen.label, chosen.attribute, remote));
  };

  return (
    <DialogForm
      open={props.open}
      className="annotate-dialog"
      titleId="sort-title"
      title="Sort Boxes"
      onClose={props.onClose}
      problem={problem}
      actions={<button type="button" className="primary" onClick={go} disabled={sending || !chosen}>Start sorting</button>}
    >
      {pairs.length === 0 ? (
        <p className="hint">Every Box has a value for each of its Label's Attributes. Add an Attribute to sort by.</p>
      ) : (
        <fieldset className="field">
          <legend>Set</legend>
          {pairs.map((p) => (
            <label key={key(p)} className="radio-row">
              <input type="radio" name="sort-pair" checked={chosen === p} onChange={() => setPicked(key(p))} />
              <span><strong>{p.label}</strong>: {p.attribute}</span>
              <span className="muted small">{count(p.unset, "Box", "Boxes")} unset</span>
            </label>
          ))}
        </fieldset>
      )}
      <SortWhere id="sort" remote={remote} onChange={setRemote} />
    </DialogForm>
  );
}

import { useEffect, useRef, useState } from "react";
import type { UnheldBoxes } from "../api/client";
import { rowFor, type ClassRow, type LabelAttribute } from "../classMap";

/**
 * One Label's own classes (ADR 0051): a row per class, with its name and the Choices it takes per
 * Attribute (none ticked: any). Below, the Boxes in no class, each with a button that adds a class for them.
 */
export function ClassMapEditor(props: {
  label: string;
  attributes: LabelAttribute[];
  rows: ClassRow[];
  onChange: (rows: ClassRow[]) => void;
  counts?: Record<string, number>; // Boxes per class name, from the preview
  unheld: UnheldBoxes[]; // this Label's Boxes in no class
}) {
  const { label, attributes, rows, onChange } = props;
  const change = (i: number, row: ClassRow) => onChange(rows.map((r, j) => (j === i ? row : r)));
  const setChoices = (i: number, row: ClassRow, attribute: string, choices: string[]) => {
    const values = { ...row.values };
    if (choices.length > 0) values[attribute] = choices;
    else delete values[attribute];
    change(i, { ...row, values });
  };

  return (
    <div className="class-map">
      <table>
        <thead>
          <tr>
            <th>Class</th>
            {attributes.map((a) => <th key={a.name}>{a.name}</th>)}
            <th className="num">Boxes</th>
            <th aria-label="Remove" />
          </tr>
        </thead>
        <tbody>
          {rows.map((row, i) => (
            <tr key={i}>
              <td>
                <input aria-label={`${label} class ${i + 1} name`} value={row.name} spellCheck={false}
                  onChange={(e) => change(i, { ...row, name: e.target.value })} />
              </td>
              {attributes.map((a) => (
                <td key={a.name}>
                  <ChoicePicker name={`${label} class ${i + 1} ${a.name}`} choices={a.choices}
                    ticked={row.values[a.name] ?? []} onChange={(choices) => setChoices(i, row, a.name, choices)} />
                </td>
              ))}
              <td className="num">{props.counts?.[row.name.trim()] ?? "–"}</td>
              <td>
                <button type="button" className="link" aria-label={`Remove ${label} class ${i + 1}`}
                  disabled={rows.length === 1} onClick={() => onChange(rows.filter((_, j) => j !== i))}>×</button>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      <button type="button" className="link" onClick={() => onChange([...rows, { name: "", values: {} }])}>+ Add class</button>
      {props.unheld.length > 0 && (
        <div className="notice unheld">
          <strong>In no class</strong>, so training is refused:
          <ul>
            {props.unheld.map((group, i) => {
              const unset = Object.entries(group.values).filter(([, c]) => c === null).map(([a]) => a);
              const set = Object.fromEntries(
                Object.entries(group.values).filter((entry): entry is [string, string] => entry[1] !== null),
              );
              const described = Object.entries(group.values).map(([a, c]) => `${a}=${c ?? "unset"}`).join(", ");
              return (
                <li key={i}>
                  {group.boxes} with {described || "any values"}{" "}
                  {unset.length > 0 ? (
                    <span className="muted">: set {unset.join(" and ")} with Sort Boxes</span>
                  ) : (
                    <button type="button" className="link" onClick={() => onChange([...rows, rowFor(label, set)])}>
                      + class for these
                    </button>
                  )}
                </li>
              );
            })}
          </ul>
        </div>
      )}
    </div>
  );
}

/**
 * The Choices of one Attribute a class takes, ticked in a list that drops down from a button naming them:
 * none ticked is any. Ticked Choices keep the Attribute's order.
 */
function ChoicePicker(props: { name: string; choices: string[]; ticked: string[]; onChange: (ticked: string[]) => void }) {
  const { name, choices, ticked, onChange } = props;
  const [open, setOpen] = useState(false);
  const root = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!open) return;
    const close = (e: Event) => {
      if (!root.current?.contains(e.target as Node)) setOpen(false);
    };
    document.addEventListener("mousedown", close);
    document.addEventListener("focusin", close);
    return () => {
      document.removeEventListener("mousedown", close);
      document.removeEventListener("focusin", close);
    };
  }, [open]);
  const toggle = (choice: string) =>
    onChange(choices.filter((c) => (c === choice ? !ticked.includes(c) : ticked.includes(c))));
  const shown = choices.filter((c) => ticked.includes(c));

  return (
    <div className="choice-picker" ref={root} onKeyDown={(e) => {
      if (e.key === "Escape" && open) {
        e.preventDefault(); // the list closes, not the dialog
        e.stopPropagation();
        setOpen(false);
      }
    }}>
      <button type="button" aria-label={name} aria-expanded={open} title={shown.join(", ") || "any"}
        className={shown.length === 0 ? "is-any" : undefined} onClick={() => setOpen((now) => !now)}>
        {shown.length === 0 ? "any" : shown.join(", ")}
      </button>
      {open && (
        <div className="choice-menu" role="group" aria-label={`${name} Choices`}>
          {choices.map((choice) => (
            <label key={choice}>
              <input type="checkbox" checked={ticked.includes(choice)} onChange={() => toggle(choice)} />
              {choice}
            </label>
          ))}
          <p className="hint">None ticked: any</p>
        </div>
      )}
    </div>
  );
}

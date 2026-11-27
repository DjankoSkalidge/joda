import { useEffect, useRef, useState } from "react";

/** What the Annotate button does with the Labels chosen in its menu (ADR 0034). */
export type AnnotateChoice = {
  /** The Labels to check, for `only_labels`; empty: every Label, an ordinary session. */
  only: string[];
  /** The button's text. */
  label: string;
  /** The Labels' names, on hover, when the text does not name them. */
  title: string | null;
  /** Why Annotate cannot start: no Label ticked. */
  disabled: string | null;
};

/** `off` holds the unticked Labels, so a Label added later starts ticked. */
export function annotateChoice(labels: string[], off: ReadonlySet<string>): AnnotateChoice {
  const ticked = labels.filter((label) => !off.has(label));
  if (ticked.length === labels.length) return { only: [], label: "Annotate", title: null, disabled: null };
  if (ticked.length === 0) return { only: [], label: "Annotate", title: null, disabled: "Tick at least one Label to annotate" };
  if (ticked.length === 1) return { only: ticked, label: `Annotate: ${ticked[0]}`, title: `Check the images for ${ticked[0]} only`, disabled: null };
  return { only: ticked, label: `Annotate: ${ticked.length} Labels`, title: `Check the images for ${ticked.join(", ")} only`, disabled: null };
}

/** The ▾ beside Annotate: the Labels with a checkbox each, to annotate for some of them only. */
export function AnnotateLabels(props: { labels: string[]; off: ReadonlySet<string>; onChange: (off: Set<string>) => void }) {
  const [open, setOpen] = useState(false);
  const root = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!open) return;
    const close = (event: MouseEvent) => {
      if (root.current && !root.current.contains(event.target as Node)) setOpen(false);
    };
    const escape = (event: KeyboardEvent) => event.key === "Escape" && setOpen(false);
    document.addEventListener("mousedown", close);
    document.addEventListener("keydown", escape);
    return () => {
      document.removeEventListener("mousedown", close);
      document.removeEventListener("keydown", escape);
    };
  }, [open]);

  const toggle = (label: string, ticked: boolean) => {
    const next = new Set(props.off);
    if (ticked) next.delete(label);
    else next.add(label);
    props.onChange(next);
  };

  return (
    <div className="label-menu" ref={root}>
      <button
        type="button"
        className="lead-button label-menu-button"
        aria-label="Choose the Labels to annotate"
        aria-expanded={open}
        title="Annotate for some Labels only"
        onClick={() => setOpen(!open)}
      >
        ▾
      </button>
      {open && (
        <fieldset className="label-menu-list">
          <legend>Check the images for</legend>
          {props.labels.map((label) => (
            <label key={label}>
              <input type="checkbox" checked={!props.off.has(label)} onChange={(e) => toggle(label, e.target.checked)} /> {label}
            </label>
          ))}
        </fieldset>
      )}
    </div>
  );
}

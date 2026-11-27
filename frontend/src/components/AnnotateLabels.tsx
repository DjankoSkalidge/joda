import { useEffect, useRef, useState } from "react";

/** What the Annotate button does with the Labels chosen in its menu (ADR 0034). */
export type AnnotateChoice = {
  /** The Labels to check, for `only_labels`; empty: every Label, an ordinary session. */
  only: string[];
  /** A second row on the button naming the Labels, so the button grows taller, never wider; null for every Label. */
  detail: string | null;
  /** The Labels' names, on hover, when the text does not name them. */
  title: string | null;
  /** Why Annotate cannot start: no Label ticked. */
  disabled: string | null;
};

/** `off` holds the unticked Labels, so a Label added later starts ticked. */
export function annotateChoice(labels: string[], off: ReadonlySet<string>): AnnotateChoice {
  const ticked = labels.filter((label) => !off.has(label));
  if (ticked.length === labels.length) return { only: [], detail: null, title: null, disabled: null };
  if (ticked.length === 0) return { only: [], detail: "no Label", title: null, disabled: "Tick at least one Label to annotate" };
  const detail = ticked.length === 1 ? (ticked[0] as string) : `${ticked.length} Labels`;
  return { only: ticked, detail, title: `Check the images for ${ticked.join(", ")} only`, disabled: null };
}

/** Where annotate opens: a window on this computer, or a page on a phone, tablet or other computer (ADR 0036). */
export type AnnotateOn = "here" | "device";

/** What the button's second row says about where, beside the Labels' `detail`. */
export function annotateDetail(detail: string | null, on: AnnotateOn): string | null {
  if (on === "here") return detail;
  return detail ? `${detail} · on a device` : "on a device";
}

/**
 * The ▾ beside Annotate: where it opens, and, with more than one Label, the Labels with a
 * checkbox each, to annotate for some of them only.
 */
export function AnnotateLabels(props: {
  labels: string[];
  off: ReadonlySet<string>;
  onChange: (off: Set<string>) => void;
  on?: AnnotateOn;
  onOn?: (on: AnnotateOn) => void;
}) {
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
        aria-label="Choose how to annotate"
        aria-expanded={open}
        title="Annotate on another device, or for some Labels only"
        onClick={() => setOpen(!open)}
      >
        ▾
      </button>
      {open && (
        <div className="label-menu-list">
          {props.onOn && (
            <fieldset>
              <legend>Annotate on</legend>
              <label title="A window opens on the computer that runs jdas">
                <input type="radio" name="annotate-on" checked={props.on !== "device"} onChange={() => props.onOn?.("here")} /> this computer
              </label>
              <label title="A link and QR code to open on a phone, tablet or another computer on this network">
                <input type="radio" name="annotate-on" checked={props.on === "device"} onChange={() => props.onOn?.("device")} /> a phone or tablet
              </label>
            </fieldset>
          )}
          {props.labels.length > 1 && (
            <fieldset>
              <legend>Check the images for</legend>
              {props.labels.map((label) => (
                <label key={label}>
                  <input type="checkbox" checked={!props.off.has(label)} onChange={(e) => toggle(label, e.target.checked)} /> {label}
                </label>
              ))}
            </fieldset>
          )}
        </div>
      )}
    </div>
  );
}

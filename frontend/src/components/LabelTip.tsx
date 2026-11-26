import type { ReactNode } from "react";

/**
 * A field's name with a ? beside it; hovering the name or focusing the ? shows `tip` over the
 * field below. The field needs the class `has-tip`, and its input `aria-describedby={tipId(htmlFor)}`.
 */
export function LabelTip(props: { htmlFor?: string; label: ReactNode; tip: string; id: string }) {
  return (
    <div className="field-label">
      {props.htmlFor ? <label htmlFor={props.htmlFor}>{props.label}</label> : props.label}
      <button type="button" className="tip-handle" aria-label={typeof props.label === "string" ? `About ${props.label}` : "About this setting"} aria-describedby={tipId(props.id)}>
        ?
      </button>
      <span className="tip" id={tipId(props.id)} role="tooltip">
        {props.tip}
      </span>
    </div>
  );
}

/** The id of the tip that describes the field `id`. */
export function tipId(id: string): string {
  return `${id}-tip`;
}

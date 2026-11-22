import { useEffect, useRef, type ReactNode } from "react";

export type Side = "left" | "bottom" | "right" | "top";

const EXPAND_ARROW: Record<Side, [string, string]> = {
  // [pull out, push back]
  left: ["›", "‹"],
  right: ["‹", "›"],
  bottom: ["▴", "▾"],
  top: ["▾", "▴"],
};

/**
 * A panel that slides in from one side over the blurred Dashboard. Clicking the blur or
 * pressing Escape closes it; the tab on its inner edge pulls it out over the whole screen.
 */
export function Overlay(props: {
  side: Side;
  open: boolean;
  expanded: boolean;
  title: string;
  onClose: () => void;
  onExpand: (expanded: boolean) => void;
  children: ReactNode;
}) {
  const { side, open, expanded, title, onClose, onExpand, children } = props;
  const panel = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!open) return;
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    panel.current?.focus();
    return () => window.removeEventListener("keydown", onKey);
  }, [open, onClose]);

  const [pullOut, pushBack] = EXPAND_ARROW[side];
  return (
    <>
      <div className={`backdrop ${open ? "is-open" : ""}`} onClick={onClose} aria-hidden="true" />
      <div
        ref={panel}
        className={`overlay overlay-${side} ${open ? "is-open" : ""} ${expanded ? "is-expanded" : ""}`}
        role="dialog"
        aria-modal="true"
        aria-label={title}
        aria-hidden={!open}
        tabIndex={-1}
        inert={!open}
      >
        <button
          type="button"
          className="overlay-tab"
          onClick={() => onExpand(!expanded)}
          title={expanded ? "Back to a panel" : "Pull out over the whole screen"}
          aria-label={expanded ? "Back to a panel" : "Pull out over the whole screen"}
        >
          {expanded ? pushBack : pullOut}
        </button>
        <header className="overlay-head">
          <h2>{title}</h2>
          <button type="button" className="ghost" onClick={onClose} aria-label="Close">
            ✕
          </button>
        </header>
        <div className="overlay-body">{children}</div>
      </div>
    </>
  );
}

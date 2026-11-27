import { useEffect, useRef, type ReactNode } from "react";

/** A modal <dialog>; Escape closes it alone, not the panel behind it too. */
export function Modal(props: { open: boolean; className: string; labelledBy: string; onClose: () => void; children: ReactNode }) {
  const dialog = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const element = dialog.current;
    if (!element) return;
    if (props.open && !element.open) element.showModal();
    if (!props.open && element.open) element.close();
  }, [props.open]);
  return (
    <dialog
      ref={dialog}
      className={props.className}
      aria-labelledby={props.labelledBy}
      onClose={props.onClose}
      onKeyDown={(event) => {
        if (event.key === "Escape") event.stopPropagation(); // the dialog closes itself; the panel stays
      }}
      onClick={(event) => {
        if (event.target === dialog.current) props.onClose(); // a click on the blur around it
      }}
    >
      {props.children}
    </dialog>
  );
}

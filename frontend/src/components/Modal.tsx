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

/** A dialog's title, with ✕ to close it. */
export function DialogHead(props: { id: string; title: ReactNode; onClose: () => void; className?: string }) {
  return (
    <header className={`overlay-head ${props.className ?? ""}`}>
      <h2 id={props.id}>{props.title}</h2>
      <button type="button" className="ghost" onClick={props.onClose} aria-label="Close">✕</button>
    </header>
  );
}

/** Why the last attempt failed, under a form; nothing when it did not. */
export function ProblemLine({ problem }: { problem: string | null | undefined }) {
  return problem ? <p className="hint is-problem" role="alert">{problem}</p> : null;
}

/**
 * The config popups' frame: a Modal holding a form (or a plain block, without `onSubmit`) with the title
 * and ✕, the body, the last problem, and Cancel followed by `actions`. Without `actions`, no button row.
 */
export function DialogForm(props: {
  open: boolean;
  className: string;
  /** The title's element id, which labels the dialog. */
  titleId: string;
  title: ReactNode;
  onClose: () => void;
  onSubmit?: () => void;
  problem?: string | null;
  actions?: ReactNode;
  cancelDisabled?: boolean;
  children: ReactNode;
}) {
  const body = (
    <>
      <DialogHead id={props.titleId} title={props.title} onClose={props.onClose} />
      {props.children}
      <ProblemLine problem={props.problem} />
      {props.actions !== undefined && (
        <div className="button-row end">
          <button type="button" className="ghost" onClick={props.onClose} disabled={props.cancelDisabled}>Cancel</button>
          {props.actions}
        </div>
      )}
    </>
  );
  const { onSubmit } = props;
  return (
    <Modal open={props.open} className={props.className} labelledBy={props.titleId} onClose={props.onClose}>
      {onSubmit ? (
        <form
          className="form"
          onSubmit={(event) => {
            event.preventDefault();
            onSubmit();
          }}
        >
          {body}
        </form>
      ) : (
        <div className="form">{body}</div>
      )}
    </Modal>
  );
}

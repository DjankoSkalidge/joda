import { useState } from "react";
import { api, started, type ProjectSummary } from "../api/client";
import { Modal } from "./Modal";

const MAX_NAME_LENGTH = 80; // the server's limit too (jdas.project.MAX_NAME_LENGTH)

/** Edit name, then a dialog to type the name the Project is shown by; empty goes back to its folder's (ADR 0039). */
export function RenameProject(props: { project: ProjectSummary; onRenamed: () => void }) {
  const { project } = props;
  const [open, setOpen] = useState(false);
  const [name, setName] = useState(project.name);
  const [saving, setSaving] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);

  const show = () => {
    setName(project.name);
    setProblem(null);
    setOpen(true);
  };
  const close = () => {
    if (!saving) setOpen(false);
  };
  const save = async () => {
    setProblem(null);
    setSaving(true);
    const result = await started(api.PUT("/api/project/name", { body: { name } }));
    setSaving(false);
    if (!result.ok) return setProblem(result.detail);
    setOpen(false);
    props.onRenamed();
  };

  return (
    <>
      <button type="button" className="ghost" onClick={show}>
        Edit name
      </button>
      {open && (
        <Modal open className="pick-dialog" labelledBy="rename-title" onClose={close}>
          <form
            className="form"
            onSubmit={(event) => {
              event.preventDefault();
              void save();
            }}
          >
            <header className="overlay-head">
              <h2 id="rename-title">Name this Project</h2>
              <button type="button" className="ghost" onClick={close} aria-label="Close">✕</button>
            </header>
            <div className="field">
              <label htmlFor="project-name">Name</label>
              <input id="project-name" type="text" value={name} maxLength={MAX_NAME_LENGTH} autoFocus
                onChange={(event) => setName(event.target.value)} placeholder={project.folder} />
            </div>
            <p className="hint">
              Shown on the Dashboard and in the browser tab. Empty goes back to the folder's name,{" "}
              <strong>{project.folder}</strong>. The folder itself is not renamed.
            </p>
            {problem && <p className="hint is-problem" role="alert">{problem}</p>}
            <div className="button-row end">
              <button type="button" className="ghost" onClick={close} disabled={saving}>Cancel</button>
              <button type="submit" disabled={saving}>{saving ? "Saving…" : "Confirm"}</button>
            </div>
          </form>
        </Modal>
      )}
    </>
  );
}

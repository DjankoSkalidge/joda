import { useState } from "react";
import { api, started, type ProjectSummary } from "../api/client";
import { useSubmit } from "../useSubmit";
import { DialogForm } from "./Modal";

const MAX_NAME_LENGTH = 80; // the server's limit too (joda.project.MAX_NAME_LENGTH)

/** Edit name, then a dialog to type the name the Project is shown by; empty goes back to its folder's (ADR 0039). */
export function RenameProject(props: { project: ProjectSummary; onRenamed: () => void }) {
  const { project } = props;
  const [open, setOpen] = useState(false);
  const [name, setName] = useState(project.name);
  const { sending: saving, problem, setProblem, send } = useSubmit();

  const show = () => {
    setName(project.name);
    setProblem(null);
    setOpen(true);
  };
  const close = () => {
    if (!saving) setOpen(false);
  };
  const save = async () => {
    if (!(await send(() => started(api.PUT("/api/project/name", { body: { name } }))))) return;
    setOpen(false);
    props.onRenamed();
  };

  return (
    <>
      <button type="button" className="ghost" onClick={show}>
        Edit name
      </button>
      {open && (
        <DialogForm
          open
          className="pick-dialog"
          titleId="rename-title"
          title="Name this Project"
          onClose={close}
          onSubmit={() => void save()}
          problem={problem}
          cancelDisabled={saving}
          actions={<button type="submit" disabled={saving}>{saving ? "Saving…" : "Confirm"}</button>}
        >
          <div className="field">
            <label htmlFor="project-name">Name</label>
            <input id="project-name" type="text" value={name} maxLength={MAX_NAME_LENGTH} autoFocus
              onChange={(event) => setName(event.target.value)} placeholder={project.folder} />
          </div>
          <p className="hint">
            Shown on the Dashboard and in the browser tab. Empty goes back to the folder's name,{" "}
            <strong>{project.folder}</strong>. The folder itself is not renamed.
          </p>
        </DialogForm>
      )}
    </>
  );
}

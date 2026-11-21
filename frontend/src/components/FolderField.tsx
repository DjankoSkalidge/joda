import { useState } from "react";
import { api, started } from "../api/client";

/**
 * A folder path: typed or pasted, or chosen in the system's folder dialog, which jdas serve
 * opens on this machine (ADR 0015). Without a display the dialog is unavailable; typing still works.
 */
export function FolderField(props: {
  id: string;
  label: string;
  value: string;
  onChange: (path: string) => void;
  dialogTitle: string;
  windowsReason: string | null;
  required?: boolean;
}) {
  const { id, label, value, onChange, dialogTitle, windowsReason, required } = props;
  const [picking, setPicking] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);

  const pick = async () => {
    setPicking(true);
    setProblem(null);
    const result = await started(
      api.POST("/api/pick-folder", { body: { title: dialogTitle, start: value || null } }),
    );
    setPicking(false);
    if (!result.ok) setProblem(result.detail);
    else if (result.data.path) onChange(result.data.path);
  };

  return (
    <div className="field">
      <label htmlFor={id}>{label}</label>
      <div className="folder-field">
        <input
          id={id}
          type="text"
          value={value}
          placeholder="/home/you/Pictures"
          onChange={(event) => onChange(event.target.value)}
          required={required}
          spellCheck={false}
        />
        <button
          type="button"
          onClick={pick}
          disabled={picking || windowsReason !== null}
          title={windowsReason ?? "Choose in the folder dialog"}
        >
          {picking ? "Choosing…" : "Choose…"}
        </button>
      </div>
      {picking && <p className="hint">The folder dialog is open on this computer; it may be behind the browser.</p>}
      {problem && <p className="hint is-problem">{problem}</p>}
    </div>
  );
}

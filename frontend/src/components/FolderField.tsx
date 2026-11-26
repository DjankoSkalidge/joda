import { useState } from "react";
import { api, started } from "../api/client";
import { LabelTip, tipId } from "./LabelTip";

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
  tip?: string; // shown on hover beside the label, as in the advanced forms
}) {
  const { id, label, value, onChange, dialogTitle, windowsReason, required, tip } = props;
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
    <div className={tip ? "field has-tip" : "field"}>
      {tip ? <LabelTip id={id} htmlFor={id} label={label} tip={tip} /> : <label htmlFor={id}>{label}</label>}
      <div className="folder-field">
        <input
          id={id}
          type="text"
          value={value}
          placeholder="/home/you/Pictures"
          onChange={(event) => onChange(event.target.value)}
          required={required}
          spellCheck={false}
          aria-describedby={tip ? tipId(id) : undefined}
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

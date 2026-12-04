import { useState } from "react";
import { api, detailOf } from "../api/client";
import { useWindows } from "../windows";
import { CommandEnded, Running, useCommand } from "./CommandStatus";
import { CopyButton } from "./CopyButton";

/**
 * Whether a tool runs on a phone or tablet (annotate and sort-boxes --remote, ADR 0036, 0050) or on this
 * computer: over the Dashboard, or in its window when Tk windows are preferred (ADR 0047).
 */
export function RemoteSwitch(props: {
  id: string;
  /** "Annotate on a phone or tablet" */
  title: string;
  /** What happens here instead, and whose window: "images are annotated", "annotate's". */
  doneHere: string;
  windowOf: string;
  remote: boolean;
  onChange: (remote: boolean) => void;
}) {
  const { inWindow } = useWindows();
  return (
    <label className={`remote-card ${props.remote ? "is-on" : ""}`}>
      <span className="remote-card-text">
        <strong id={`${props.id}-remote`}>{props.title}</strong>
        <span id={`${props.id}-remote-hint`} className="hint">
          {props.remote
            ? "A link and QR code to open on a phone, tablet or another computer on the same Wi-Fi."
            : inWindow
              ? `Off: ${props.doneHere} in ${props.windowOf} window on this computer (Prefer Tk windows).`
              : `Off: ${props.doneHere} right here, over the Dashboard.`}
        </span>
      </span>
      <input
        type="checkbox"
        role="switch"
        className="switch"
        aria-labelledby={`${props.id}-remote`}
        aria-describedby={`${props.id}-remote-hint`}
        checked={props.remote}
        onChange={(e) => props.onChange(e.target.checked)}
      />
    </label>
  );
}

/** What the remote status says for each tool that runs on a device. */
const REMOTE_WORDS = {
  annotate: {
    starting: "Starting annotate for another device…",
    doing: "annotate",
    ended: "Annotating on the device has ended.",
    stopTitle: "End the session as Finish on the device does; unsaved Boxes there are lost",
  },
  "sort-boxes": {
    starting: "Starting sort-boxes for another device…",
    doing: "sort Boxes",
    ended: "Sorting has ended.",
    stopTitle: "End the session; every decision is saved already",
  },
} as const;

/**
 * A tool running on another device, started here (annotate or sort-boxes --remote, ADR 0036, 0050): its QR
 * code and link while it runs, a Stop for when the device is out of reach, and how it ended.
 */
export function RemoteStatus(props: { tool: keyof typeof REMOTE_WORDS; id: string | null; onEnd?: () => void }) {
  const words = REMOTE_WORDS[props.tool];
  const { detail, ended, failed } = useCommand(props.id, props.onEnd);
  const [problem, setProblem] = useState<string | null>(null);

  if (props.id === null) return null;
  if (detail && ended) {
    return <CommandEnded detail={detail} done={words.ended} output={failed ? detail.stderr : detail.stdout} />;
  }
  if (!detail?.link) return <Running>{words.starting}</Running>;

  const { link } = detail;
  const stop = async () => {
    setProblem(null);
    const { error, response } = await api.POST("/api/commands/{id}/stop", { params: { path: { id: detail.id } } });
    if (!response.ok) setProblem(detailOf(response, error));
  };
  return (
    <div className="remote-annotate" role="status">
      {detail.link_qr && <img src={detail.link_qr} alt={`QR code of the link to ${words.doing} on another device`} />}
      <div className="remote-annotate-text">
        <p><span className="pulse" aria-hidden="true" /> Scan the code with the phone or tablet's camera to {words.doing} there.</p>
        <p className="small muted">
          It must be on the same Wi-Fi as this computer. Anyone on that network with this link can {words.doing}, so
          share it with no one.
        </p>
        <code className="small">{link}</code>
        <div className="remote-annotate-actions">
          <CopyButton text={link} label="Copy link" />
          <a className="button" href={link} target="_blank" rel="noreferrer">Open it here</a>
          <button type="button" className="danger" onClick={() => void stop()} title={words.stopTitle}>Stop</button>
        </div>
        {problem && <p className="problem" role="alert">{problem}</p>}
      </div>
    </div>
  );
}

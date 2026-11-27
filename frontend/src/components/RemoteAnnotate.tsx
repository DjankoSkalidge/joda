import { useEffect, useState } from "react";
import { api, detailOf } from "../api/client";
import { lastLines, useCommand } from "./CommandStatus";

/**
 * Annotate on another device (annotate --remote, ADR 0036): its QR code and link while it runs,
 * a Stop for when the device is out of reach, and how it ended.
 */
export function RemoteAnnotate(props: { id: string | null; onEnd?: () => void }) {
  const detail = useCommand(props.id);
  const ended = detail?.exit_code !== null && detail?.exit_code !== undefined;
  const [copied, setCopied] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);
  const { onEnd } = props;
  useEffect(() => {
    if (ended) onEnd?.();
  }, [ended, onEnd]);

  if (props.id === null) return null;
  if (ended) {
    const failed = detail.exit_code !== 0;
    const output = lastLines(detail.stderr);
    return (
      <div className={`status ${failed ? "is-failed" : "is-done"}`} role="status">
        <p>{failed ? `Failed (exit code ${detail.exit_code})` : "Annotating on the device has ended."}</p>
        {failed && output && <pre>{output}</pre>}
      </div>
    );
  }
  if (!detail?.link) {
    return (
      <p className="status is-running" role="status">
        <span className="pulse" aria-hidden="true" /> Starting annotate for another device…
      </p>
    );
  }

  const link = detail.link;
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(link);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 2000);
    } catch {
      setProblem("The browser did not let the link be copied; select it instead.");
    }
  };
  const stop = async () => {
    setProblem(null);
    const { error, response } = await api.POST("/api/commands/{id}/stop", { params: { path: { id: detail.id } } });
    if (!response.ok) setProblem(detailOf(response, error));
  };

  return (
    <div className="remote-annotate" role="status">
      {detail.link_qr && <img src={detail.link_qr} alt="QR code of the link to annotate on another device" />}
      <div className="remote-annotate-text">
        <p><span className="pulse" aria-hidden="true" /> Scan the code with the phone or tablet's camera to annotate there.</p>
        <p className="small muted">
          It must be on the same Wi-Fi as this computer. Anyone on that network with this link can annotate, so share it with no one.
        </p>
        <code className="small">{link}</code>
        <div className="remote-annotate-actions">
          <button type="button" onClick={copy}>{copied ? "Copied" : "Copy link"}</button>
          <button type="button" className="danger" onClick={stop} title="End the session as Finish on the device does; unsaved Boxes there are lost">
            Stop
          </button>
        </div>
        {problem && <p className="problem" role="alert">{problem}</p>}
      </div>
    </div>
  );
}

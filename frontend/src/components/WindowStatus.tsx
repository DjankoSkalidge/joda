import { useEffect } from "react";
import type { AnnotateState } from "../api/client";
import { toolName } from "../windows";
import { Marked } from "./AnnotationsPanel";
import { lastLines, useCommand } from "./CommandStatus";

/**
 * A tool open in its Tk window on this computer ("Prefer Tk windows", ADR 0047): that it is open, and
 * how it ended. After inspect, its Marked images, to re-annotate.
 */
export function WindowStatus(props: { id: string | null; onEnd?: () => void; onAnnotate: (state: AnnotateState) => void }) {
  const detail = useCommand(props.id);
  const ended = detail?.exit_code !== null && detail?.exit_code !== undefined;
  const { onEnd } = props;
  useEffect(() => {
    if (ended) onEnd?.();
  }, [ended, onEnd]);

  if (props.id === null || !detail) return null;
  const tool = toolName(detail);
  if (!ended) {
    return (
      <p className="status is-running" role="status">
        <span className="pulse" aria-hidden="true" /> {tool} is open in a window on this computer; close the window to go on.
      </p>
    );
  }
  const failed = detail.exit_code !== 0;
  const output = lastLines(detail.stderr);
  return (
    <div className={`status ${failed ? "is-failed" : "is-done"}`} role="status">
      <p>{failed ? `${tool} failed (exit code ${detail.exit_code})` : `${tool}'s window was closed.`}</p>
      {failed && output && <pre>{output}</pre>}
      {!failed && detail.marked && <Marked marked={detail.marked} onAnnotate={props.onAnnotate} />}
    </div>
  );
}

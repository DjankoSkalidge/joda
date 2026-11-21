import { useEffect, useState } from "react";
import { api, type CommandDetail } from "../api/client";

/** Follows one started command until it ends: running, done, or failed with the end of its output. */
export function useCommand(id: string | null): CommandDetail | null {
  const [detail, setDetail] = useState<CommandDetail | null>(null);
  useEffect(() => {
    setDetail(null);
    if (id === null) return;
    let live = true;
    let timer = 0;
    const tick = async () => {
      try {
        const { data } = await api.GET("/api/commands/{id}", { params: { path: { id } } });
        if (!live) return;
        if (data) setDetail(data);
        if (!data || data.exit_code === null) timer = window.setTimeout(tick, 1000);
      } catch {
        if (live) timer = window.setTimeout(tick, 3000);
      }
    };
    void tick();
    return () => {
      live = false;
      window.clearTimeout(timer);
    };
  }, [id]);
  return detail;
}

/** The last lines someone needs to see why a command failed, or what it did. */
export function lastLines(text: string, count = 6): string {
  return text.trimEnd().split("\n").slice(-count).join("\n");
}

export function CommandStatus(props: { id: string | null; running: string; done: string; onEnd?: () => void }) {
  const detail = useCommand(props.id);
  const ended = detail?.exit_code !== null && detail?.exit_code !== undefined;
  const { onEnd } = props;
  useEffect(() => {
    if (ended) onEnd?.();
  }, [ended, onEnd]);

  if (props.id === null) return null;
  if (!detail || !ended) {
    return (
      <p className="status is-running" role="status">
        <span className="pulse" aria-hidden="true" /> {props.running}
      </p>
    );
  }
  const failed = detail.exit_code !== 0;
  const output = lastLines(detail.stderr || detail.stdout);
  return (
    <div className={`status ${failed ? "is-failed" : "is-done"}`} role="status">
      <p>{failed ? `Failed (exit code ${detail.exit_code})` : props.done}</p>
      {output && <pre>{output}</pre>}
    </div>
  );
}

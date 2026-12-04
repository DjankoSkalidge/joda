import { useEffect, useState, type ReactNode } from "react";
import { api, type CommandDetail } from "../api/client";

/** A started command as it is followed: its detail once known, and whether it has ended, and failed. */
export type Followed = { detail: CommandDetail | null; ended: boolean; failed: boolean };

/** Follows one started command until it ends: running, done, or failed; `onEnd` is called once it has ended. */
export function useCommand(id: string | null, onEnd?: () => void): Followed {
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
  const ended = detail !== null && detail.exit_code !== null;
  useEffect(() => {
    if (ended) onEnd?.();
  }, [ended, onEnd]);
  return { detail, ended, failed: ended && detail?.exit_code !== 0 };
}

/** The last lines someone needs to see why a command failed, or what it did. */
export function lastLines(text: string, count = 6): string {
  return text.trimEnd().split("\n").slice(-count).join("\n");
}

/** While a command runs: a pulse and what it does. */
export function Running({ children }: { children: ReactNode }) {
  return (
    <p className="status is-running" role="status">
      <span className="pulse" aria-hidden="true" /> {children}
    </p>
  );
}

/**
 * How an ended command went: `done`, or "failed" with its exit code; then `output`'s last lines,
 * when there are any, and anything else to show.
 */
export function CommandEnded(props: { detail: CommandDetail; done: string; failedAs?: string; output?: string; children?: ReactNode }) {
  const failed = props.detail.exit_code !== 0;
  const output = props.output ? lastLines(props.output) : "";
  return (
    <div className={`status ${failed ? "is-failed" : "is-done"}`} role="status">
      <p>{failed ? `${props.failedAs ?? "Failed"} (exit code ${props.detail.exit_code})` : props.done}</p>
      {output && <pre>{output}</pre>}
      {props.children}
    </div>
  );
}

/** A command started from the page: running, then how it ended with the end of its output. */
export function CommandStatus(props: { id: string | null; running: string; done: string; onEnd?: () => void }) {
  const { detail, ended } = useCommand(props.id, props.onEnd);
  if (props.id === null) return null;
  if (!detail || !ended) return <Running>{props.running}</Running>;
  return <CommandEnded detail={detail} done={props.done} output={detail.stderr || detail.stdout} />;
}

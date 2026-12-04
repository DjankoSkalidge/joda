import type { AnnotateState } from "../api/client";
import { toolName } from "../windows";
import { Marked } from "./AnnotationsPanel";
import { CommandEnded, Running, useCommand } from "./CommandStatus";

/**
 * A tool open in its Tk window on this computer ("Prefer Tk windows", ADR 0047): that it is open, and
 * how it ended. After inspect, its Marked images, to re-annotate.
 */
export function WindowStatus(props: { id: string | null; onEnd?: () => void; onAnnotate: (state: AnnotateState) => void }) {
  const { detail, ended, failed } = useCommand(props.id, props.onEnd);
  if (props.id === null || !detail) return null;
  const tool = toolName(detail);
  if (!ended) return <Running>{tool} is open in a window on this computer; close the window to go on.</Running>;
  return (
    <CommandEnded detail={detail} done={`${tool}'s window was closed.`} failedAs={`${tool} failed`} output={failed ? detail.stderr : ""}>
      {!failed && detail.marked && <Marked marked={detail.marked} onAnnotate={props.onAnnotate} />}
    </CommandEnded>
  );
}

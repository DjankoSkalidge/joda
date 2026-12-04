import { useState } from "react";

/** Copies `text` to the clipboard, says "Copied" for a moment, and says so when the browser refuses. */
export function CopyButton(props: { text: string; label: string }) {
  const [state, setState] = useState<"idle" | "copied" | "refused">("idle");
  if (typeof navigator === "undefined" || !navigator.clipboard) return null;
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(props.text);
      setState("copied");
      window.setTimeout(() => setState("idle"), 1500);
    } catch {
      setState("refused");
    }
  };
  return (
    <button type="button" onClick={() => void copy()}
      title={state === "refused" ? "The browser did not let it be copied; select it instead" : undefined}>
      {state === "copied" ? "Copied" : state === "refused" ? "Select it to copy" : props.label}
    </button>
  );
}

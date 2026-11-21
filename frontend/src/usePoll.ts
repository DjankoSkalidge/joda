import { useEffect, useState } from "react";
import type { Problem } from "./api/client";

export type Polled<T> = { data?: T; problem?: Problem };

/** Calls `load` now and every `seconds` after, while the page is open. */
export function usePoll<T>(load: () => Promise<Polled<T>>, seconds: number): Polled<T> {
  const [state, setState] = useState<Polled<T>>({});
  useEffect(() => {
    let live = true;
    const tick = async () => {
      try {
        const next = await load();
        if (live) setState((previous) => ({ data: next.data ?? previous.data, problem: next.problem }));
      } catch {
        if (live) setState((previous) => ({ ...previous, problem: { kind: "error", detail: "jdas serve is not answering" } }));
      }
    };
    void tick();
    const timer = window.setInterval(tick, seconds * 1000);
    return () => {
      live = false;
      window.clearInterval(timer);
    };
  }, [load, seconds]);
  return state;
}

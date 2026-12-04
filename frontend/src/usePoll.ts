import { useCallback, useEffect, useRef, useState } from "react";
import { problemOf, type Problem } from "./api/client";

type Polled<T> = { data?: T; problem?: Problem };
type Poll<T> = Polled<T> & { refresh: () => void };

/** A request as `usePoll` loads it: its data, or the Problem why there is none. */
export function polled<T>(call: () => Promise<{ data?: T; error?: unknown; response: Response }>): () => Promise<Polled<T>> {
  return async () => {
    const { data, error, response } = await call();
    return data ? { data } : { problem: problemOf(response, error) };
  };
}

/** Calls `load` now and every `seconds` after, while the page is open; `refresh` calls it at once. */
export function usePoll<T>(load: () => Promise<Polled<T>>, seconds: number): Poll<T> {
  const [state, setState] = useState<Polled<T>>({});
  const tickRef = useRef<() => void>(() => {});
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
    tickRef.current = () => void tick();
    void tick();
    const timer = window.setInterval(tick, seconds * 1000);
    return () => {
      live = false;
      window.clearInterval(timer);
    };
  }, [load, seconds]);
  const refresh = useCallback(() => tickRef.current(), []);
  return { ...state, refresh };
}

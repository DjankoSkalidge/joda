import { useCallback, useEffect, useRef, useState } from "react";
import type { Failure, Result, ToolBackend } from "./backend";

export type Screen = "loading" | "ready" | "signed-out" | "moved" | "finished" | "gone";
export type Toast = { text: string; action?: { name: string; run: () => void } };

/**
 * A tool view's session, apart from what it shows: which screen, the current state, a toast, and
 * running one request at a time. `onState` hears every new state, `fresh` when it was taken over
 * from another device (so nothing of the page's own may be kept).
 */
export function useToolSession<State, Act>(
  backend: ToolBackend<State, Act>,
  initial: State | undefined,
  options: { offline: string; onState?: (next: State, fresh: boolean) => void },
) {
  const [screen, setScreen] = useState<Screen>(initial ? "ready" : "loading");
  const [state, setState] = useState<State | null>(initial ?? null);
  const [gone, setGone] = useState("");
  const [busy, setBusy] = useState(false);
  const [toast, setToast] = useState<Toast | null>(null);
  const latest = useRef(options);
  latest.current = options;

  const apply = useCallback((next: State, fresh = false) => {
    setState(next);
    setScreen("ready");
    latest.current.onState?.(next, fresh);
  }, []);

  const fail = useCallback((failure: Failure, retry?: () => void) => {
    switch (failure.kind) {
      case "signed-out":
        return setScreen("signed-out");
      case "moved":
        return setScreen("moved");
      case "gone":
        setGone(failure.detail);
        return setScreen("gone");
      case "stale":
        setToast({ text: "The session had moved on; this is where it is now." });
        void backend.load().then((r) => (r.ok ? apply(r.state) : undefined));
        return;
      case "offline":
        return setToast({ text: latest.current.offline, action: retry ? { name: "Try again", run: retry } : undefined });
      case "refused":
        return setToast({ text: failure.detail });
    }
  }, [apply, backend]);

  const load = useCallback(async () => {
    const result = await backend.load();
    if (result.ok) apply(result.state);
    else fail(result.failure, () => void load());
  }, [apply, fail, backend]);

  const first = useRef(initial);
  useEffect(() => {
    // The Dashboard opens it with its first state; a device page asks for it.
    if (first.current) apply(first.current);
    else void load();
  }, [load, apply]);

  /** Send one request, as long as no other is under way; true when its new state is shown. */
  const run = useCallback(async (request: () => Promise<Result<State>>, retry: () => void): Promise<boolean> => {
    setBusy(true);
    setToast(null);
    const result = await request();
    setBusy(false);
    if (!result.ok) {
      fail(result.failure, retry);
      return false;
    }
    apply(result.state);
    return true;
  }, [apply, fail]);

  const finish = useCallback(async () => {
    const ended = await backend.finish();
    if (ended) setScreen(ended);
  }, [backend]);

  const claim = useCallback(async () => {
    if (!backend.claim) return;
    const result = await backend.claim();
    if (result.ok) apply(result.state, true);
    else fail(result.failure);
  }, [apply, fail, backend]);

  return { screen, state, gone, busy, toast, setToast, run, finish, claim };
}

export type ToolSession<State> = ReturnType<typeof useToolSession<State, unknown>>;

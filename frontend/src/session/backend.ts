// A tool session that a view shows one item at a time: Annotate and Sort Boxes (ADR 0036, 0047, 0050).
// The session is held by the computer that runs jdas: by the tool's own server for a phone or tablet
// (annotate and sort-boxes --remote), or by jdas serve over the Dashboard. Both answer with the same
// models, so one view shows both; a ToolBackend says where its requests go.
import { useEffect, useMemo, useRef } from "react";
import { detailOf } from "../api/errors";
import { JDAS_HEADERS } from "../api/headers";

/** Why a request failed, as the page tells it. */
export type Failure =
  | { kind: "signed-out" } // no token: an old link
  | { kind: "moved" } // another device has the session now
  | { kind: "stale"; detail: string } // the session is at another item than the page thought
  | { kind: "offline" } // no answer: the Wi-Fi, or the session has ended
  | { kind: "refused"; detail: string }
  | { kind: "gone"; detail: string }; // over the Dashboard: the session was closed meanwhile

/** A request's new state, or why there is none. */
export type Result<S> = { ok: true; state: S } | { ok: false; failure: Failure };

type Answer<T> = { data?: T; error?: unknown; response: Response };

/** Why a device server refused. */
function failureOf(response: Response, error: unknown): Failure {
  if (response.status === 401) return { kind: "signed-out" };
  if (response.status === 423) return { kind: "moved" };
  const detail = detailOf(response, error);
  if (response.status === 409) return { kind: "stale", detail };
  return { kind: "refused", detail };
}

/** In the Dashboard: a 404 means the session was closed meanwhile (in another tab, or jdas serve restarted). */
function dashboardFailureOf(response: Response, error: unknown): Failure {
  if (response.status === 404) return { kind: "gone", detail: detailOf(response, error) };
  return failureOf(response, error);
}

/** A request's state, or why there is none; a network error is "offline", never thrown. */
async function call<S>(
  request: () => Promise<Answer<S>>,
  failure: (response: Response, error: unknown) => Failure = failureOf,
): Promise<Result<S>> {
  try {
    const { data, error, response } = await request();
    if (data) return { ok: true, state: data };
    return { ok: false, failure: failure(response, error) };
  } catch {
    return { ok: false, failure: { kind: "offline" } };
  }
}

/** Where a tool view's session is held, and what to call its parts there. */
export type ToolBackend<State, Act> = {
  load: () => Promise<Result<State>>;
  /** One decision (Save & Next, Skip, a Choice, Back…) at `position`. */
  act: (what: Act, position: number) => Promise<Result<State>>;
  /** The image of the item at `position`, fetched with the page's cookie. */
  imageUrl: (position: number) => string;
  /** End the session; null when the caller takes over (the Dashboard closes the view). */
  finish: () => Promise<"finished" | "signed-out" | "moved" | null>;
  /** "Use it here": take the session from another device; only a device server has devices. */
  claim?: () => Promise<Result<State>>;
  /** What to say when the page is not signed in. */
  signedOut: string;
  /** The Finish button's name: Finish on a device, Close over the Dashboard. */
  finishName: string;
};

/** A device server's session (annotate and sort-boxes --remote): its own routes, under /api. */
export function deviceBackend<State, Act>(requests: {
  state: () => Promise<Answer<State>>;
  act: (what: Act, position: number) => Promise<Answer<State>>;
  claim: () => Promise<Answer<State>>;
  finish: () => Promise<{ response: Response }>;
  signedOut: string;
}): ToolBackend<State, Act> {
  return {
    load: () => call(requests.state),
    act: (what, position) => call(() => requests.act(what, position)),
    imageUrl: (position) => `/api/image/${position}`,
    finish: async () => {
      try {
        const { response } = await requests.finish();
        if (response.status === 401) return "signed-out";
        if (response.status === 423) return "moved";
      } catch {
        // The server may stop before it answers.
      }
      return "finished";
    },
    claim: () => call(requests.claim),
    signedOut: requests.signedOut,
    finishName: "Finish",
  };
}

/**
 * The same session held by jdas serve over the whole Dashboard (ADR 0047), under `path`. It holds the
 * Pool's lock while open, so it closes when the view closes it, and when the page is left: nothing is
 * left open unattended. `requests` must be the same object on every render (module constants).
 */
export function useDashboardBackend<State, Act, Counts>(
  requests: {
    path: "/api/annotate" | "/api/sort-boxes";
    state: () => Promise<Answer<State>>;
    act: (what: Act, position: number) => Promise<Answer<State>>;
    close: () => Promise<{ data?: Counts }>;
    signedOut: string;
  },
  onClosed: (counts: Counts | null) => void,
): ToolBackend<State, Act> {
  const closed = useRef(false);
  useCloseOnLeave(requests.path, closed);
  return useMemo<ToolBackend<State, Act>>(() => ({
    load: () => call(requests.state, dashboardFailureOf),
    act: (what, position) => call(() => requests.act(what, position), dashboardFailureOf),
    imageUrl: (position) => `${requests.path}/images/${position}`,
    finish: async () => {
      closed.current = true;
      try {
        const { data } = await requests.close();
        onClosed(data ?? null);
      } catch {
        onClosed(null);
      }
      return null;
    },
    signedOut: requests.signedOut,
    finishName: "Close",
  }), [requests, onClosed]);
}

/**
 * Leaving the page (closing the tab, reloading) closes the session held by jdas serve, as Close
 * does (ADR 0047): it holds the Pool's lock, which must not be held for nobody. `closed` is set
 * once it has been closed already.
 */
function useCloseOnLeave(path: string, closed: { current: boolean }) {
  useEffect(() => {
    const leave = () => {
      if (closed.current) return;
      closed.current = true;
      const url = new URL(path, window.location.origin);
      void fetch(url, { method: "DELETE", keepalive: true, headers: JDAS_HEADERS }).catch(() => undefined);
    };
    window.addEventListener("pagehide", leave);
    return () => window.removeEventListener("pagehide", leave);
  }, [path, closed]);
}

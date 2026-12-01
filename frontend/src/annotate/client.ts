// The typed client for annotate --remote's API, generated from openapi-annotate.json (ADR 0036, as ADR 0012).
import createClient from "openapi-fetch";
import type { components, paths } from "./schema";

// X-Jdas: the server only takes a change with this header, which another site's page cannot send.
export const api = createClient<paths>({ baseUrl: window.location.origin, headers: { "X-Jdas": "1" } });

// The same models as the Dashboard's Annotate (jdas.annotate_web.models), so one view shows both (ADR 0047).
export type AnnotateState = components["schemas"]["AnnotateState"];
export type AnnotateBox = components["schemas"]["AnnotateBox"];
export type AnnotateLabel = components["schemas"]["AnnotateLabel"];

/** Why a request failed, as the page tells it. */
export type Failure =
  | { kind: "signed-out" } // no token: an old link
  | { kind: "moved" } // another device has the session now
  | { kind: "stale"; detail: string } // the session is at another image than the page thought
  | { kind: "offline" } // no answer: the Wi-Fi, or the session has ended
  | { kind: "refused"; detail: string };

/** Why a request failed: a device server's reasons, or, in the Dashboard, a session that was closed meanwhile. */
export type ViewFailure = Failure | { kind: "gone"; detail: string };
export type AnnotateResult = { ok: true; state: AnnotateState } | { ok: false; failure: ViewFailure };

export function failureOf(response: Response | undefined, error: unknown): Failure {
  if (!response) return { kind: "offline" };
  if (response.status === 401) return { kind: "signed-out" };
  if (response.status === 423) return { kind: "moved" };
  const detail =
    typeof error === "object" && error !== null && "detail" in error && typeof (error as { detail: unknown }).detail === "string"
      ? (error as { detail: string }).detail
      : `${response.status} ${response.statusText}`;
  if (response.status === 409) return { kind: "stale", detail };
  return { kind: "refused", detail };
}

/** In the Dashboard: a 404 means the session was closed meanwhile (in another tab, or jdas serve restarted). */
export function dashboardFailureOf(response: Response, error: unknown): ViewFailure {
  const failed = failureOf(response, error);
  if (response.status === 404) return { kind: "gone", detail: "detail" in failed ? failed.detail : "it is not open" };
  return failed;
}

/** A request's state, or why there is none; a network error is "offline", never thrown. */
export async function callFor<S>(
  request: () => Promise<{ data?: S; error?: unknown; response: Response }>,
  failure: (response: Response, error: unknown) => ViewFailure = failureOf,
): Promise<{ ok: true; state: S } | { ok: false; failure: ViewFailure }> {
  try {
    const { data, error, response } = await request();
    if (data) return { ok: true, state: data };
    return { ok: false, failure: failure(response, error) };
  } catch {
    return { ok: false, failure: { kind: "offline" } };
  }
}

/** A request's AnnotateState, or why there is none. */
export const call = (
  request: () => Promise<{ data?: AnnotateState; error?: unknown; response: Response }>,
  failure?: (response: Response, error: unknown) => ViewFailure,
): Promise<AnnotateResult> => callFor(request, failure);

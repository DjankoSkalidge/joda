// The typed client for annotate --remote's API, generated from openapi-annotate.json (ADR 0036, as ADR 0012).
import createClient from "openapi-fetch";
import type { components, paths } from "./schema";

// X-Jdas: the server only takes a change with this header, which another site's page cannot send.
export const api = createClient<paths>({ baseUrl: window.location.origin, headers: { "X-Jdas": "1" } });

export type State = components["schemas"]["State"];
export type LabelInfo = components["schemas"]["LabelInfo"];

/** Why a request failed, as the page tells it. */
export type Failure =
  | { kind: "signed-out" } // no token: an old link
  | { kind: "moved" } // another device has the session now
  | { kind: "stale"; detail: string } // the session is at another image than the page thought
  | { kind: "offline" } // no answer: the Wi-Fi, or the session has ended
  | { kind: "refused"; detail: string };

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

/** A request's State, or why there is none; a network error is "offline", never thrown. */
export async function call(request: () => Promise<{ data?: State; error?: unknown; response: Response }>): Promise<
  { ok: true; state: State } | { ok: false; failure: Failure }
> {
  try {
    const { data, error, response } = await request();
    if (data) return { ok: true, state: data };
    return { ok: false, failure: failureOf(response, error) };
  } catch {
    return { ok: false, failure: { kind: "offline" } };
  }
}

// The typed client for jdas serve's API. Its types come from openapi.json (`npm run types`),
// which jdas generates from its models, so a renamed field breaks this build (ADR 0012).
import createClient from "openapi-fetch";
import type { components, paths } from "./schema";

// X-Jdas: jdas serve only accepts a request that changes something with this header, which a
// form or another site's page cannot send (ADR 0015).
export const api = createClient<paths>({ baseUrl: window.location.origin, headers: { "X-Jdas": "1" } });

export type ProjectSummary = components["schemas"]["ProjectSummary"];
export type RunSummary = components["schemas"]["RunSummary"];
export type RunDetail = components["schemas"]["RunDetail"];
export type Config = components["schemas"]["Config"];
export type Command = components["schemas"]["Command"];
export type CommandDetail = components["schemas"]["CommandDetail"];

/** Why a request got no data: not signed in (an old or missing link), or another error. */
export type Problem = { kind: "signed-out" } | { kind: "error"; detail: string };

export function problemOf(response: Response, error: unknown): Problem {
  if (response.status === 401) return { kind: "signed-out" };
  const detail =
    typeof error === "object" && error !== null && "detail" in error && typeof error.detail === "string"
      ? error.detail
      : `${response.status} ${response.statusText}`;
  return { kind: "error", detail };
}

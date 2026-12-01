// The typed client for split-label --remote's API, generated from openapi-label_split.json (ADR 0046, as ADR 0012).
import createClient from "openapi-fetch";
import { callFor, dashboardFailureOf, failureOf, type ViewFailure } from "../annotate/client";
import type { components, paths } from "./schema";
export { dashboardFailureOf, failureOf };

// X-Jdas: the server only takes a change with this header, which another site's page cannot send.
export const api = createClient<paths>({ baseUrl: window.location.origin, headers: { "X-Jdas": "1" } });

// The same models as the Dashboard's Sort Boxes (jdas.label_split_web.models), so one view shows both (ADR 0047).
export type SplitState = components["schemas"]["SplitState"];
export type SplitBox = components["schemas"]["SplitBox"];

export type SplitFailure = ViewFailure;
export type SplitResult = { ok: true; state: SplitState } | { ok: false; failure: SplitFailure };

/** A request's SplitState, or why there is none; a network error is "offline", never thrown. */
export const call = (
  request: () => Promise<{ data?: SplitState; error?: unknown; response: Response }>,
  failure?: (response: Response, error: unknown) => SplitFailure,
): Promise<SplitResult> => callFor(request, failure);

// The typed client for sort-boxes --remote's API, generated from openapi-sort_boxes.json (ADR 0050, as ADR 0012).
import createClient from "openapi-fetch";
import { callFor, dashboardFailureOf, failureOf, type ViewFailure } from "../annotate/client";
import type { components, paths } from "./schema";
export { dashboardFailureOf, failureOf };

// X-Jdas: the server only takes a change with this header, which another site's page cannot send.
export const api = createClient<paths>({ baseUrl: window.location.origin, headers: { "X-Jdas": "1" } });

// The same models as the Dashboard's Sort Boxes (jdas.sorting_web.models), so one view shows both (ADR 0047).
export type SortState = components["schemas"]["SortState"];
export type SortBox = components["schemas"]["SortBox"];

export type SortFailure = ViewFailure;
export type SortResult = { ok: true; state: SortState } | { ok: false; failure: SortFailure };

/** A request's SortState, or why there is none; a network error is "offline", never thrown. */
export const call = (
  request: () => Promise<{ data?: SortState; error?: unknown; response: Response }>,
  failure?: (response: Response, error: unknown) => SortFailure,
): Promise<SortResult> => callFor(request, failure);

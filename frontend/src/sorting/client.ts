// The typed client for sort-boxes --remote's API, generated from openapi-sort_boxes.json (ADR 0050, as ADR 0012).
import createClient from "openapi-fetch";
import { JODA_HEADERS } from "../api/headers";
import type { components, paths } from "./schema";

export const api = createClient<paths>({ baseUrl: window.location.origin, headers: JODA_HEADERS });

// The same models as the Dashboard's Sort Boxes (joda.sorting_web.models), so one view shows both (ADR 0047).
export type SortState = components["schemas"]["SortState"];
export type SortBox = components["schemas"]["SortBox"];

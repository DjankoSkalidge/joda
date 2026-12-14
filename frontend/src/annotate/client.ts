// The typed client for annotate --remote's API, generated from openapi-annotate.json (ADR 0036, as ADR 0012).
import createClient from "openapi-fetch";
import { JODA_HEADERS } from "../api/headers";
import type { components, paths } from "./schema";

export const api = createClient<paths>({ baseUrl: window.location.origin, headers: JODA_HEADERS });

// The same models as the Dashboard's Annotate (joda.annotate_web.models), so one view shows both (ADR 0047).
export type AnnotateState = components["schemas"]["AnnotateState"];

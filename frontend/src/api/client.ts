// The typed client for jdas serve's API. Its types come from openapi.json (`npm run types`),
// which jdas generates from its models, so a renamed field breaks this build (ADR 0012).
import createClient from "openapi-fetch";
import type { components, paths } from "./schema";

// X-Jdas: jdas serve only accepts a request that changes something with this header, which a
// form or another site's page cannot send (ADR 0015).
export const api = createClient<paths>({ baseUrl: window.location.origin, headers: { "X-Jdas": "1" } });

type Schemas = components["schemas"];
export type ProjectSummary = Schemas["ProjectSummary"];
export type PoolSummary = Schemas["PoolSummary"];
export type BoxStats = Schemas["BoxStats"];
export type SizeSpread = Schemas["SizeSpread"];
export type LabelSizes = Schemas["LabelSizes"];
export type SourceFolder = Schemas["SourceFolder"];
export type RunSummary = Schemas["RunSummary"];
export type RunDetail = Schemas["RunDetail"];
export type RunTest = Schemas["RunTest"];
export type QuantizedModel = Schemas["QuantizedModel"];
export type Precision = Schemas["QuantizeRequest"]["precision"];
export type Epoch = Schemas["Epoch"];
export type Scores = Schemas["Scores"];
export type Config = Schemas["Config"];
export type Command = Schemas["Command"];
export type CommandDetail = Schemas["CommandDetail"];
export type Session = Schemas["Session"];
export type LogEvent = Schemas["LogEvent"];
export type Nudges = Schemas["Nudges"];
export type TrainNudge = Schemas["TrainNudge"];
export type SortNudge = Schemas["SortNudge"];
export type AnnotateNudge = Schemas["AnnotateNudge"];
export type AddToPoolNudge = Schemas["AddToPoolNudge"];
export type AddToPoolRequest = Schemas["AddToPoolRequest"];
export type TrainRequest = Schemas["TrainRequest"];
export type OptionConfig = Schemas["OptionConfig"];
export type FamilyConfig = Schemas["FamilyConfig"];
export type InspectRequest = Schemas["InspectRequest"];
export type InspectionState = Schemas["InspectionState"];
export type InspectionView = Schemas["InspectionView"];
export type InspectionResult = Schemas["InspectionResult"];
export type InspectionSummary = Schemas["InspectionSummary"];
export type SortState = Schemas["SortState"];
export type AttributeCount = Schemas["AttributeCount"];
export type AttributeRequest = Schemas["AttributeRequest"];
export type SortCounts = Schemas["SortCounts"];
export type AnnotateState = Schemas["AnnotateState"];
export type AnnotateCounts = Schemas["AnnotateCounts"];
export type PredictionBox = Schemas["PredictionBox"];
export type GroundTruthBox = Schemas["GroundTruthBox"];
export type ReshufflePreview = Schemas["ReshufflePreview"];
export type ReshuffleRequest = Schemas["ReshuffleRequest"];
export type StatusName = Config["inspect"]["statuses"][number];

/** Why a request got no data: not signed in (an old or missing link), or another error. */
export type Problem = { kind: "signed-out" } | { kind: "error"; detail: string };

export function problemOf(response: Response, error: unknown): Problem {
  if (response.status === 401) return { kind: "signed-out" };
  return { kind: "error", detail: detailOf(response, error) };
}

/** The text of an error answer: jdas's own `detail`, or the first of a validation error's. */
export function detailOf(response: Response, error: unknown): string {
  if (typeof error === "object" && error !== null && "detail" in error) {
    const detail = (error as { detail: unknown }).detail;
    if (typeof detail === "string") return detail;
    if (Array.isArray(detail) && detail.length > 0) {
      const first = detail[0] as { loc?: unknown[]; msg?: string };
      const field = first.loc?.slice(1).join(".");
      return field ? `${field}: ${first.msg}` : (first.msg ?? "the request was refused");
    }
  }
  return `${response.status} ${response.statusText}`;
}

/** What starting something answers: the started command, or why not. */
export type Started<T> = { ok: true; data: T } | { ok: false; detail: string };

export async function started<T>(
  call: Promise<{ data?: T; error?: unknown; response: Response }>,
): Promise<Started<T>> {
  try {
    const { data, error, response } = await call;
    if (response.ok) return { ok: true, data: data as T };
    if (response.status === 401) return { ok: false, detail: "Not signed in: open the link 'jdas serve' printed." };
    return { ok: false, detail: detailOf(response, error) };
  } catch {
    return { ok: false, detail: "jdas serve is not answering" };
  }
}

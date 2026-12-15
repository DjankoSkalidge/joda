// The typed client for joda serve's API. Its types come from openapi.json (`npm run types`),
// which joda generates from its models, so a renamed field breaks this build (ADR 0012).
import createClient from "openapi-fetch";
import { detailOf } from "./errors";
import { JODA_HEADERS } from "./headers";

export { detailOf };
import type { components, paths } from "./schema";


export const api = createClient<paths>({ baseUrl: window.location.origin, headers: JODA_HEADERS });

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
export type RunProgress = Schemas["RunProgress"];
export type Epoch = Schemas["Epoch"];
export type Scores = Schemas["Scores"];
export type Config = Schemas["Config"];
export type Command = Schemas["Command"];
export type CommandDetail = Schemas["CommandDetail"];
export type Session = Schemas["Session"];
export type LogEvent = Schemas["LogEvent"];
export type TrainNudge = Schemas["TrainNudge"];
export type SortNudge = Schemas["SortNudge"];
export type AnnotateNudge = Schemas["AnnotateNudge"];
export type AddToPoolNudge = Schemas["AddToPoolNudge"];
export type AddToPoolRequest = Schemas["AddToPoolRequest"];
export type TrainRequest = Schemas["TrainRequest"];
export type TrainQueue = Schemas["TrainQueue"];
export type QueuedRun = Schemas["QueuedRun"];
export type ClassMapPreview = Schemas["ClassMapPreview"];
export type UnheldBoxes = Schemas["UnheldBoxes"];
export type OptionConfig = Schemas["OptionConfig"];
export type FamilyConfig = Schemas["FamilyConfig"];
export type InspectRequest = Schemas["InspectRequest"];
export type AnnotateRequest = Schemas["AnnotateRequest"];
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
export type GroundTruthBox = Schemas["GroundTruthBox"];
export type ReshufflePreview = Schemas["ReshufflePreview"];
export type ReshuffleRequest = Schemas["ReshuffleRequest"];

/** Why a request got no data: not signed in (an old or missing link), or another error. */
export type Problem = { kind: "signed-out" } | { kind: "error"; detail: string };

/** What to do when joda serve answers 401: its link signs the page in, and each start prints a new one. */
export const SIGNED_OUT = "Not signed in: open the link that 'joda serve' printed (each start of joda serve prints a new one).";

/** A Problem in words, for a note on the page. */
export function problemText(problem: Problem): string {
  return problem.kind === "signed-out" ? SIGNED_OUT : problem.detail;
}

export function problemOf(response: Response, error: unknown): Problem {
  if (response.status === 401) return { kind: "signed-out" };
  return { kind: "error", detail: detailOf(response, error) };
}

/** What starting something answers: the started command, or why not. */
export type Started<T> = { ok: true; data: T } | { ok: false; detail: string };

export async function started<T>(
  call: Promise<{ data?: T; error?: unknown; response: Response }>,
): Promise<Started<T>> {
  try {
    const { data, error, response } = await call;
    if (response.ok) return { ok: true, data: data as T };
    if (response.status === 401) return { ok: false, detail: SIGNED_OUT };
    return { ok: false, detail: detailOf(response, error) };
  } catch {
    return { ok: false, detail: "joda serve is not answering" };
  }
}

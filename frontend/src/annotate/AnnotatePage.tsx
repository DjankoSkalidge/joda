import { deviceBackend } from "../session/backend";
import { AnnotateView, type AnnotateAct } from "./AnnotateView";
import { api, type AnnotateState } from "./client";

const BACKEND = deviceBackend<AnnotateState, AnnotateAct>({
  state: () => api.GET("/api/state"),
  act: ({ kind, boxes }, position) => {
    if (kind === "save") return api.POST("/api/save", { body: { position, boxes } });
    if (kind === "skip") return api.POST("/api/skip", { body: { position } });
    if (kind === "discard") return api.POST("/api/discard", { body: { position } });
    return api.POST("/api/previous", { body: { position } });
  },
  claim: () => api.POST("/api/claim"),
  finish: () => api.POST("/api/finish"),
  signedOut: "Scan the QR code, or open the link, that jdas annotate --remote printed for this session.",
});

/** The annotate page of `jdas annotate --remote` (ADR 0036): its session, on a phone, a tablet or another computer. */
export function AnnotatePage() {
  return <AnnotateView backend={BACKEND} />;
}

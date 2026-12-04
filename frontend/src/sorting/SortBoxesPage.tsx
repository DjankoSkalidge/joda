import { deviceBackend } from "../session/backend";
import { api, type SortState } from "./client";
import { SortBoxesView, type SortAct } from "./SortBoxesView";

const BACKEND = deviceBackend<SortState, SortAct>({
  state: () => api.GET("/api/state"),
  act: (what, position) => {
    if (what.kind === "sort") return api.POST("/api/sort", { body: { position, option: what.option } });
    if (what.kind === "delete") return api.POST("/api/delete", { body: { position } });
    if (what.kind === "skip") return api.POST("/api/skip", { body: { position } });
    return api.POST("/api/back", { body: { position } });
  },
  claim: () => api.POST("/api/claim"),
  finish: () => api.POST("/api/finish"),
  signedOut: "Open the link, or scan the QR code, that jdas sort-boxes printed for this session.",
});

/** The page of `jdas sort-boxes --remote` (ADR 0050): its session, on a phone or a tablet, one device at a time. */
export function SortBoxesPage() {
  return <SortBoxesView backend={BACKEND} />;
}

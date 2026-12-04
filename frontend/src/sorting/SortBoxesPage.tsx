import { useMemo } from "react";
import { api, call } from "./client";
import { SortBoxesView, type SortBoxesBackend } from "./SortBoxesView";

/** The page of `jdas sort-boxes --remote` (ADR 0050): its session, on a phone or a tablet, one device at a time. */
export function SortBoxesPage() {
  const backend = useMemo<SortBoxesBackend>(() => ({
    load: () => call(() => api.GET("/api/state")),
    act: (what, position) => call(() => {
      if (what.kind === "sort") return api.POST("/api/sort", { body: { position, option: what.option } });
      if (what.kind === "delete") return api.POST("/api/delete", { body: { position } });
      if (what.kind === "skip") return api.POST("/api/skip", { body: { position } });
      return api.POST("/api/back", { body: { position } });
    }),
    imageUrl: (position) => `/api/image/${position}`,
    finish: async () => {
      try {
        const { response } = await api.POST("/api/finish");
        if (response.status === 401) return "signed-out";
        if (response.status === 423) return "moved";
      } catch {
        // The server may stop before it answers.
      }
      return "finished";
    },
    claim: () => call(() => api.POST("/api/claim")),
    signedOut: "Open the link, or scan the QR code, that jdas sort-boxes printed for this session.",
    finishName: "Finish",
  }), []);
  return <SortBoxesView backend={backend} />;
}

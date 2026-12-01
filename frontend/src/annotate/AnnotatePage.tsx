import { useMemo } from "react";
import { AnnotateView, type AnnotateBackend } from "./AnnotateView";
import { api, call } from "./client";

/** The annotate page of `jdas annotate --remote` (ADR 0036): its session, on a phone, a tablet or another computer. */
export function AnnotatePage() {
  const backend = useMemo<AnnotateBackend>(() => ({
    load: () => call(() => api.GET("/api/state")),
    act: (what, position, boxes) => call(() => {
      if (what === "save") return api.POST("/api/save", { body: { position, boxes } });
      if (what === "skip") return api.POST("/api/skip", { body: { position } });
      if (what === "discard") return api.POST("/api/discard", { body: { position } });
      return api.POST("/api/previous", { body: { position } });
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
    signedOut: "Scan the QR code, or open the link, that jdas annotate --remote printed for this session.",
    finishName: "Finish",
  }), []);
  return <AnnotateView backend={backend} />;
}

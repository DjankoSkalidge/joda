import { useEffect, type MutableRefObject } from "react";

/**
 * Leaving the page (closing the tab, reloading) closes the session held by jdas serve, as Close
 * does (ADR 0047): it holds the Pool's lock, which must not be held for nobody. `closed` is set
 * once it has been closed already.
 */
export function useCloseOnLeave(path: string, closed: MutableRefObject<boolean>) {
  useEffect(() => {
    const leave = () => {
      if (closed.current) return;
      closed.current = true;
      const url = new URL(path, window.location.origin);
      void fetch(url, { method: "DELETE", keepalive: true, headers: { "X-Jdas": "1" } }).catch(() => undefined);
    };
    window.addEventListener("pagehide", leave);
    return () => window.removeEventListener("pagehide", leave);
  }, [path, closed]);
}

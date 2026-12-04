import { useCallback, useState } from "react";
import type { Started } from "./api/client";

/**
 * Sending a form or a button's request: `sending` while it is under way, and `problem` when it was
 * refused. `send` answers with the request's data, or null when it failed (the problem is set then).
 */
export function useSubmit() {
  const [sending, setSending] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);
  const send = useCallback(async <T,>(call: () => Promise<Started<T>>): Promise<{ data: T } | null> => {
    setProblem(null);
    setSending(true);
    const result = await call();
    setSending(false);
    if (!result.ok) {
      setProblem(result.detail);
      return null;
    }
    return { data: result.data };
  }, []);
  return { sending, problem, setProblem, send };
}

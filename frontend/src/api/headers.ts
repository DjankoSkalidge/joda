/**
 * X-Joda: joda serve (and the device servers of annotate and sort-boxes --remote) only accept a request
 * that changes something with this header, which a form or another site's page cannot send (ADR 0015).
 * In a module of its own, so the device pages need not load the Dashboard's client.
 */
export const JODA_HEADERS = { "X-Joda": "1" } as const;

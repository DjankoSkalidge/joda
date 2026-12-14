// A stand-in for joda serve: records every request the page sends and answers it.
type Sent = { method: string; path: string; query: Record<string, string>; body: unknown };
type Answer = { status?: number; body: unknown };
type Handler = (request: Sent) => Answer | undefined;

let sent: Sent[] = [];
let handlers: Handler[] = [];

/** Answer requests: the first handler that returns an answer wins; otherwise 404. */
export function answer(handler: Handler): void {
  handlers.push(handler);
}

/** The requests sent so far, optionally only those to `path` with `method`. */
export function requests(method?: string, path?: string): Sent[] {
  return sent.filter((r) => (!method || r.method === method) && (!path || r.path === path));
}

/** The body of the one request sent to `path` with `method`. */
export function bodyOf(method: string, path: string): unknown {
  const matching = requests(method, path);
  if (matching.length !== 1) throw new Error(`expected one ${method} ${path}, got ${matching.length}`);
  return matching[0]?.body;
}

export function resetApi(): void {
  sent = [];
  handlers = [];
}

export async function fakeFetch(input: RequestInfo | URL, init?: RequestInit): Promise<Response> {
  const request = input instanceof Request ? input : new Request(input, init);
  const text = await request.text();
  const url = new URL(request.url);
  const record: Sent = {
    method: request.method, path: url.pathname, query: Object.fromEntries(url.searchParams),
    body: text ? JSON.parse(text) : undefined,
  };
  sent.push(record);
  for (const handler of handlers) {
    const reply = handler(record);
    if (reply) {
      const status = reply.status ?? 200;
      return new Response(status === 204 ? null : JSON.stringify(reply.body), { // a 204 has no body at all
        status,
        headers: { "Content-Type": "application/json" },
      });
    }
  }
  return new Response(JSON.stringify({ detail: "not found" }), { status: 404, headers: { "Content-Type": "application/json" } });
}

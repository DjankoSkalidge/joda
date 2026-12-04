import { useCallback, useEffect, useMemo, useRef } from "react";

/** An image that did not arrive; `detail` is the server's reason, when it gave one (else the network, or a status). */
export class ImageFailed extends Error {
  constructor(readonly detail: string | null) {
    super(detail ?? "the image did not arrive");
  }
}

/** The image at `url` as an object URL, fetched with the session's cookie. */
export async function fetchObjectUrl(url: string): Promise<string> {
  const response = await fetch(url, { credentials: "same-origin" });
  if (!response.ok) {
    const body = (await response.json().catch(() => null)) as { detail?: unknown } | null;
    throw new ImageFailed(typeof body?.detail === "string" ? body.detail : null);
  }
  return URL.createObjectURL(await response.blob());
}

/**
 * Images fetched once and kept while they are near the current one: `get` fetches (or shares the fetch
 * under way), `keep` lets every other go and frees its object URL, and leaving the view frees them all.
 */
export function useImageCache<Key, Value>(urlOf: (value: Value) => string) {
  const cache = useRef(new Map<Key, Promise<Value>>());
  const urlOfRef = useRef(urlOf);
  urlOfRef.current = urlOf;

  const release = useCallback((promise: Promise<Value>) => {
    void promise.then((value) => URL.revokeObjectURL(urlOfRef.current(value)), () => undefined);
  }, []);

  useEffect(() => {
    const images = cache.current;
    return () => {
      for (const promise of images.values()) release(promise);
      images.clear();
    };
  }, [release]);

  const get = useCallback((key: Key, load: () => Promise<Value>): Promise<Value> => {
    let promise = cache.current.get(key);
    if (!promise) {
      promise = load();
      promise.catch(() => cache.current.delete(key));
      cache.current.set(key, promise);
    }
    return promise;
  }, []);

  const keep = useCallback((keys: Key[]) => {
    for (const [key, promise] of cache.current) {
      if (!keys.includes(key)) {
        release(promise);
        cache.current.delete(key);
      }
    }
  }, [release]);

  return useMemo(() => ({ get, keep }), [get, keep]);
}

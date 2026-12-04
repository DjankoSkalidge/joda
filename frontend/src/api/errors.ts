// What a refused request says, apart from any API client, so the device pages can use it too.

/** The text of an error answer: jdas's own `detail`, or the first of a validation error's. */
export function detailOf(response: Response, error: unknown): string {
  if (typeof error === "object" && error !== null && "detail" in error) {
    const detail = (error as { detail: unknown }).detail;
    if (typeof detail === "string") return detail;
    if (Array.isArray(detail) && detail.length > 0) {
      const first = detail[0] as { loc?: unknown[]; msg?: string };
      const field = first.loc?.slice(1).join(".");
      return field ? `${field}: ${first.msg}` : (first.msg ?? "the request was refused");
    }
  }
  return `${response.status} ${response.statusText}`;
}

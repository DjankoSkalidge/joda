import { describe, expect, test } from "vitest";
import type { Command } from "./api/client";
import { isWindowCommand, openHere } from "./windows";

const ok = <T,>(data: T, status = 201) => Promise.resolve({ data, response: new Response(null, { status }) });
const refused = () => Promise.resolve({ error: { detail: "no display" }, response: new Response(null, { status: 409 }) });

describe("Prefer Tk windows (ADR 0047)", () => {
  test("opens over the page, or starts the window command, and passes on a refusal", async () => {
    const command = { id: "c7" } as Command;
    expect(await openHere(false, () => ok("state"), () => ok(command, 202))).toEqual({ ok: true, data: { view: "state" } });
    expect(await openHere(true, () => ok("state"), () => ok(command, 202))).toEqual({ ok: true, data: { window: "c7" } });
    const result = await openHere(true, () => ok("state"), refused);
    expect(result.ok).toBe(false);
  });

  test("a window command is a tool's, not on a device", () => {
    const of = (command: string, args: string[]) => ({ command, args }) as unknown as Command;
    expect(isWindowCommand(of("annotate", ["--", "/p/pool"]))).toBe(true);
    expect(isWindowCommand(of("inspect", ["--", "m.onnx", "/p/pool"]))).toBe(true);
    expect(isWindowCommand(of("annotate", ["--remote", "--", "/p/pool"]))).toBe(false);
    expect(isWindowCommand(of("sort-boxes", ["--label=hand", "--attribute=side", "--", "/p/pool"]))).toBe(true);
    expect(isWindowCommand(of("sort-boxes", ["--remote", "--", "/p/pool"]))).toBe(false);
    expect(isWindowCommand(of("train", ["-y"]))).toBe(false);
  });
});

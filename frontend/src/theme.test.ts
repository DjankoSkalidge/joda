import { describe, expect, it } from "vitest";
import { chooseTheme } from "./theme";

const names = ["default", "ocean"];

describe("chooseTheme", () => {
  it("uses the default with nothing asked or stored", () => {
    expect(chooseTheme("", null, names)).toEqual({ theme: "default" });
  });

  it("keeps the stored theme when none is asked", () => {
    expect(chooseTheme("?project=x", "ocean", names)).toEqual({ theme: "ocean" });
  });

  it("ignores a stored theme that no longer exists", () => {
    expect(chooseTheme("", "gone", names)).toEqual({ theme: "default" });
  });

  it("loads and stores the theme asked for", () => {
    expect(chooseTheme("?theme=ocean", null, names)).toEqual({ theme: "ocean", store: "ocean" });
  });

  it("forgets the stored theme when the default is asked for", () => {
    expect(chooseTheme("?theme=default", "ocean", names)).toEqual({ theme: "default", store: null });
  });

  it("keeps the stored theme and reports an unknown one", () => {
    expect(chooseTheme("?theme=nope", "ocean", names)).toEqual({ theme: "ocean", unknown: "nope" });
  });
});

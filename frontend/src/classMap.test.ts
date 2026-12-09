import { describe, expect, test } from "vitest";
import { buildClassMap, CUSTOM, rowFor, seedRows } from "./classMap";

const ATTRIBUTES = { hand: [{ name: "side", choices: ["left", "right"] }, { name: "age", choices: ["kid", "adult"] }] };

describe("the Class map", () => {
  test("a custom Label starts with a class per Choice of the Attribute chosen before, else its first", () => {
    expect(seedRows("hand", ATTRIBUTES.hand, "age").map((r) => r.name)).toEqual(["hand_kid", "hand_adult"]);
    expect(seedRows("hand", ATTRIBUTES.hand)).toEqual([
      { name: "hand_left", values: { side: ["left"] } }, { name: "hand_right", values: { side: ["right"] } }]);
    expect(seedRows("dog", [])).toEqual([{ name: "dog", values: {} }]);
  });

  test("each Label as itself, by an Attribute, or with its own classes, in order; 'any' is left out", () => {
    const rows = { hand: [{ name: " young ", values: { age: ["kid"], side: [] } }] };
    const { map, problem } = buildClassMap(["hand", "dog"], { hand: CUSTOM }, rows, ATTRIBUTES);

    expect(problem).toBeNull();
    expect(map).toEqual({ young: { label: "hand", values: { age: "kid" } }, dog: { label: "dog", values: {} } });
    expect(buildClassMap(["hand"], { hand: "side" }, {}, ATTRIBUTES).map).toEqual({
      hand_left: { label: "hand", values: { side: "left" } }, hand_right: { label: "hand", values: { side: "right" } }});
  });

  test("a class taking several Choices of an Attribute sends them as a list", () => {
    const rows = { hand: [{ name: "any_side", values: { side: ["left", "right"], age: ["adult"] } }] };

    expect(buildClassMap(["hand"], { hand: CUSTOM }, rows, ATTRIBUTES).map).toEqual({
      any_side: { label: "hand", values: { side: ["left", "right"], age: "adult" } } });
  });

  test("a class without a name, or two of one name, is refused", () => {
    const named = (...names: string[]) =>
      buildClassMap(["hand", "dog"], { hand: CUSTOM }, { hand: names.map((name) => ({ name, values: {} })) }, ATTRIBUTES).problem;
    expect(named("a", " ")).toBe("Every class needs a name");
    expect(named("a", "a")).toBe("Two classes are named a");
    expect(named("dog")).toBe("Two classes are named dog"); // the plain dog class
  });

  test("a row for Boxes in no class is named after their values", () => {
    expect(rowFor("hand", { side: "left", age: "kid" })).toEqual({ name: "hand_left_kid", values: { side: ["left"], age: ["kid"] } });
  });
});

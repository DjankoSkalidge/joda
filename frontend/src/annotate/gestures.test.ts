import { describe, expect, it } from "vitest";
import { swipeOf, swipeProgress } from "./gestures";
import { labelFor } from "./labels";

const ipad = { w: 1000, h: 700 };

describe("swipes", () => {
  it("means Save & Next to the left, Back to the right, Skip up and Discard down", () => {
    expect(swipeOf(-200, 10, 400, ipad)).toBe("save");
    expect(swipeOf(200, -10, 400, ipad)).toBe("previous");
    expect(swipeOf(5, -200, 400, ipad)).toBe("skip");
    expect(swipeOf(-5, 200, 400, ipad)).toBe("discard");
  });

  it("means nothing when too short, or diagonal", () => {
    expect(swipeOf(-50, 0, 400, ipad)).toBeNull();
    expect(swipeOf(-200, 180, 400, ipad)).toBeNull();
  });

  it("takes a quick flick of half the distance", () => {
    expect(swipeOf(-80, 0, 100, ipad)).toBe("save");
    expect(swipeOf(-80, 0, 800, ipad)).toBeNull();
  });

  it("says how far along a swipe is, for the hint under the finger", () => {
    expect(swipeProgress(-70, 0, ipad)).toEqual({ swipe: "save", progress: 0.5 });
    expect(swipeProgress(0, 500, ipad)).toEqual({ swipe: "discard", progress: 1 });
  });

  it("needs a shorter swipe on a phone", () => {
    expect(swipeOf(0, -80, 400, { w: 390, h: 400 })).toBe("skip");
  });
});

describe("the Label a new Box gets", () => {
  it("is the first one an Incomplete image still has to be checked for", () => {
    expect(labelFor("cat", ["cat", "dog", "bird"], ["bird"], "cat")).toBe("bird");
  });

  it("is otherwise the one in use", () => {
    expect(labelFor("dog", ["cat", "dog"], [], "cat")).toBe("dog");
    expect(labelFor(null, ["cat", "dog"], [], "cat")).toBe("cat");
  });

  it("is never one the session does not check", () => {
    expect(labelFor("cat", ["dog"], ["cat"], "dog")).toBe("dog");
  });
});

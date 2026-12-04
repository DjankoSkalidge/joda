import { describe, expect, test } from "vitest";
import type { TrainNudge } from "./api/client";
import { addToPoolInvitation, annotateInvitation, sortInvitation, trainInvitation, trainLabel } from "./nudges";

const train = (more: Partial<TrainNudge>): TrainNudge =>
  ({ kind: "new_data", annotated: 0, background: 0, sessions: 1, run: "003", draw: null, images_per_label: null, test_reserve_changed: false, ...more }) as TrainNudge;

describe("Nudges", () => {
  test("Add to Pool counts what is left", () => {
    expect(addToPoolInvitation({ left: 0, limit: 100 }).note).toBe("Nothing left to annotate");
    expect(addToPoolInvitation({ left: 1, limit: 100 }).note).toBe("Only 1 image left to annotate");
  });

  test("Annotate counts the Unannotated and Incomplete images together", () => {
    expect(annotateInvitation({ unannotated: 2, incomplete: 1 }).note).toBe("3 images left\n1 incomplete · 2 unannotated");
  });

  test("Sort Boxes counts the values left", () => {
    expect(sortInvitation({ boxes_left: 1 }).note).toBe("1 value left to set");
  });

  test("Train's button and note follow the kind of Nudge", () => {
    expect(trainLabel(null)).toBe("Train");
    expect(trainLabel(train({ kind: "first_model" }))).toBe("Train your first model");
    expect(trainInvitation(train({ annotated: 4, background: 1 })).note).toBe("5 images annotated since 003");
    expect(trainInvitation(train({ annotated: 1, test_reserve_changed: true })).note).toBe("1 image annotated since 003 · new test images");
    expect(trainInvitation(train({ sessions: 2 })).title).toContain("in 2 annotate sessions since 003");
  });
});

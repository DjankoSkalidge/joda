// What a Nudge says under its button on the stage, and in its tooltip: words only, apart from React.
import type { AddToPoolNudge, AnnotateNudge, SortNudge, TrainNudge } from "./api/client";
import { count } from "./numbers";

/** What the Add to Pool Nudge says under its button, and in its tooltip. */
export function addToPoolInvitation(nudge: AddToPoolNudge): { note: string; title: string } {
  return {
    note: nudge.left === 0 ? "Nothing left to annotate" : `Only ${count(nudge.left, "image")} left to annotate`,
    title: `Fewer than ${nudge.limit} images are left to annotate: add pictures before you run out.`,
  };
}

/** What the Annotate Nudge says under its button, on two lines, and in its tooltip. */
export function annotateInvitation(nudge: AnnotateNudge): { note: string; title: string } {
  const left = nudge.unannotated + nudge.incomplete;
  return {
    note: `${count(left, "image")} left\n` +
      `${nudge.incomplete.toLocaleString()} incomplete · ${nudge.unannotated.toLocaleString()} unannotated`,
    title: "Annotate shows these images: the Unannotated ones, and the Incomplete ones, " +
      "annotated before a Label was added and not checked for it yet.",
  };
}

/** What the Sort Boxes Nudge says under its button, and in its tooltip (ADR 0050). */
export function sortInvitation(nudge: SortNudge): { note: string; title: string } {
  return {
    note: `${count(nudge.boxes_left, "value")} left to set`,
    title: "Boxes with an Attribute of their Label unset: drawn since it was added, or skipped while sorting.",
  };
}

/** The Train button's words: what the Nudge invites to train, if anything. */
export function trainLabel(nudge: TrainNudge | null): string {
  if (!nudge) return "Train";
  return { first_model: "Train your first model", new_data: "Train on new data", new_draw: "Train on the new Test reserve" }[nudge.kind];
}

/** What the Nudge says under the Train button, and in its tooltip. */
export function trainInvitation(nudge: TrainNudge): { note: string; title: string } {
  if (nudge.kind === "new_draw") {
    return {
      note: `No model on Reserve draw ${nudge.draw} yet`,
      title: `The Test reserve was reshuffled after ${nudge.run} was trained, so no model can be scored on the new ` +
        "one yet: earlier models learned from some of its images (ADR 0035).",
    };
  }
  if (nudge.kind === "first_model") {
    return {
      note: `Every Label is in ${nudge.images_per_label}+ images`,
      title: `Every Label has Boxes in at least ${nudge.images_per_label} images: enough to train a first model ` +
        "and see where it goes wrong. The Nudge says so again at 50, 100 and 150.",
    };
  }
  const saved = nudge.annotated + nudge.background;
  const note = `${count(saved, "image")} annotated since ${nudge.run}`;
  const parts = [
    `${nudge.annotated.toLocaleString()} saved with Boxes and ${nudge.background.toLocaleString()} as Background images, ` +
      `in ${count(nudge.sessions, "annotate session")} since ${nudge.run} began ` +
      "(an image saved again counts again).",
  ];
  if (nudge.test_reserve_changed) {
    parts.push(`The Test reserve has changed too, so the new run's scores are not directly comparable with ${nudge.run}'s.`);
  }
  return { note: nudge.test_reserve_changed ? `${note} · new test images` : note, title: parts.join(" ") };
}

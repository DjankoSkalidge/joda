// What jdas serve answers, as typed objects: a field the API renames or adds breaks the type check.
import type { AnnotateState, Config, RunDetail, RunTest, Scores, SplitState } from "../api/client";

export const config: Config = {
  add_to_pool: {
    types: ["images", "videos", "both"],
    default_types: "both",
    share_types: ["equal", "square", "random"],
    default_share_type: "equal",
    min_size: 320,
    blur_threshold: 50,
    frame_gap: 60,
    max_frames_per_video: 10,
    running_low: 100,
  },
  train: {
    families: [
      {
        name: "yolo", title: "YOLO", default_model: "yolo26m", models: ["yolo26n", "yolo26m"],
        settings: { epochs: 150, patience: 30, imgsz: 640, batch: 0.85, cache: "ram" },
        options: ["epochs", "imgsz", "batch", "optimizer", "lr0"], sizes: {}, batch_share: true, suffix: ".pt",
      },
      {
        name: "rt-detr", title: "RT-DETR", default_model: "rtdetr-l", models: ["rtdetr-l"],
        settings: { epochs: 150, patience: 30, imgsz: 640, batch: 0.85, cache: "ram", optimizer: "AdamW", lr0: 0.0001 },
        options: ["epochs", "imgsz", "batch", "optimizer", "lr0"], sizes: {}, batch_share: true, suffix: ".pt",
      },
      {
        name: "rf-detr", title: "RF-DETR", default_model: "rf-detr-medium", models: ["rf-detr-nano", "rf-detr-medium"],
        settings: { epochs: 100, batch: "auto", lr0: 0.0001 },
        options: ["epochs", "imgsz", "batch", "lr0"], sizes: { "rf-detr-nano": 384, "rf-detr-medium": 576 },
        batch_share: false, suffix: ".pth",
      },
    ],
    val: 0.2,
    backgrounds: 0.1,
    settings: { epochs: 150, patience: 30, imgsz: 640, batch: 0.85, cache: "ram" },
    options: [
      { key: "epochs", label: "Epochs", kind: "int", help: "train at most N epochs", low: 1, above: false, high: null, step: null, choices: [], default: null },
      {
        key: "optimizer", label: "Optimizer", kind: "choice", help: "auto picks one", low: null, above: false, high: null,
        step: null, choices: ["auto", "SGD", "AdamW", "Adam"], default: "auto",
      },
      { key: "imgsz", label: "Image size", kind: "int", help: "the image size", low: 32, above: false, high: null, step: 32, choices: [], default: null },
      { key: "batch", label: "Batch", kind: "batch", help: "images per step", low: 0, above: true, high: null, step: null, choices: [], default: null },
      { key: "lr0", label: "Learning rate (lr0)", kind: "float", help: "the learning rate", low: 0, above: true, high: 1, step: null, choices: [], default: null },
    ],
  },
  inspect: { min_confidence: 0.25, min_confidence_lowest: 0.05, min_confidence_highest: 0.95, statuses: ["annotated", "background"] },
  test_reserve: { fraction: 0.1, background_ratio: "proportional" },
  windows: { available: true, reason: null },
  label_split: { min_into: 2, max_into: 6 },
};

export function scores(map50_95: number): Scores {
  return { label: "all", images: 10, instances: 20, precision: 0.8, recall: 0.7, map50: 0.9, map50_95, f1: 0.75 };
}

export function test(fingerprint: string | null, date: string, map50_95 = 0.5, split = "test"): RunTest {
  return {
    by: "test", confidence: 0.3, date, images: 10, label_scores: [], scores: scores(map50_95), split,
    test_fingerprint: fingerprint,
  };
}

/** A run with only what Compare runs reads; the rest of RunDetail is left out. */
export function run(name: string, tests: RunTest[]): RunDetail {
  return { name, tests } as RunDetail;
}

/** Sort Boxes at its first Box: hand, split into left and right (ADR 0046). */
export function sortingState(overrides: Partial<SplitState> = {}): SplitState {
  return {
    project: "hands", old: "hand", old_color: "#e6194b",
    options: [
      { label: "left", number: 1, color: "#3cb44b", sorted: 0 },
      { label: "right", number: 2, color: "#ffe119", sorted: 0 },
    ],
    position: 1, total: 2, done: false, finished: false, image: "a.jpg", next_image: "b.jpg",
    box: { label: "hand", cx: 0.5, cy: 0.5, w: 0.2, h: 0.2 }, others: [],
    colors: { hand: "#e6194b", left: "#3cb44b", right: "#ffe119" },
    boxes_left: 2, can_go_back: false, summary: { sorted: 0, deleted: 0, skipped: 0 },
    ...overrides,
  };
}

export function annotatingState(overrides: Partial<AnnotateState> = {}): AnnotateState {
  return {
    project: "pets", only: false, suggesting_from: null,
    labels: [
      { name: "cat", number: 1, color: "#e6194b", checking: true },
      { name: "dog", number: 2, color: "#3cb44b", checking: true },
    ],
    position: 1, total: 2, done: false, image: { name: "a.jpg", error: null }, label: "cat", still_to_check: [],
    locked: [], boxes: [], can_go_back: false,
    summary: { annotated: 0, background: 0, skipped: 0, discarded: 0, suggested: 0, kept: 0 },
    ...overrides,
  };
}

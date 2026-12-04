import { fireEvent, render } from "@testing-library/react";
import { describe, expect, test } from "vitest";
import type { PoolSummary } from "../api/client";
import { Stage } from "./Stage";
import { UploadStatus, useUploadToPool } from "./UploadDrop";

const folder = (path: string, name: string, images: number) => ({ path, name, parent: null, images, annotated: 0, left_out: false });

const pool = {
  images: { total: 100, unannotated: 40, discarded: 0, annotated: 50, background: 10 },
  labels: ["cow", "sheep", "goat"],
  label_counts: [
    { label: "cow", boxes: 50, images: 1, checked: 1, to_check: 0 },
    { label: "sheep", boxes: 47, images: 1, checked: 1, to_check: 0 },
    { label: "goat", boxes: 3, images: 1, checked: 1, to_check: 0 },
  ],
  source_folders: [folder("/farm", "farm", 60), folder("/field", "field", 30), folder("/barn", "barn", 10)],
} as unknown as PoolSummary;

const lead = { label: "Go", onClick: () => {} };

function stage() {
  return render(<Stage pool={pool} runs={[]} onOpen={() => {}} addToPool={lead} annotate={lead} train={lead} />);
}

describe("the hover pie", () => {
  test("the Pool and Annotations hexagons have one, Models none", () => {
    const { container } = stage();
    expect(container.querySelector(".hex-pool .hex-pie")).not.toBeNull();
    expect(container.querySelector(".hex-annotations .hex-pie")).not.toBeNull();
    expect(container.querySelector(".hex-models .hex-pie")).toBeNull();
  });

  test("a wedge per slice, clipped to the hexagon where it stands, not where the wedges are moved to", () => {
    const { container } = stage();
    const clipped = container.querySelector(".hex-pool g[clip-path]");
    // a clip on a moved group moves with it, and cuts the pie down to a corner
    expect(clipped?.getAttribute("transform")).toBeNull();
    expect(clipped?.querySelectorAll("path")).toHaveLength(3);
  });

  test("wedges are named; a thin one only while the pointer is over it, and its count with it", () => {
    const { container } = stage();
    const names = () => [...container.querySelectorAll(".hex-annotations .slice-name")].map((n) => n.textContent);
    expect(names()).toEqual(["cow", "sheep"]);
    fireEvent.mouseEnter(container.querySelectorAll(".hex-annotations .hex-pie-shape path")[2]!);
    expect(names()).toEqual(["cow", "sheep", "goat"]);
    expect(container.querySelector(".hex-annotations .slice-value")?.textContent).toBe("3 Boxes");
  });

  test("every named wedge shows its share; the count only while the pointer is over it", () => {
    const { container } = stage();
    const shares = [...container.querySelectorAll(".hex-pool .slice-share")].map((n) => n.textContent);
    expect(shares).toEqual(["60%", "30%", "10%"]);
    expect(container.querySelector(".hex-pool .slice-value")).toBeNull();
  });
});

describe("Sort Boxes", () => {
  test("a loop on the Annotations hexagon, only while a Label split is in progress", () => {
    const { container, rerender } = stage();
    expect(container.querySelector(".step-link-loop")).toBeNull();
    rerender(<Stage pool={pool} runs={[]} onOpen={() => {}} addToPool={lead} annotate={lead} train={lead}
      sort={{ label: "Sort Boxes", onClick: () => {} }} />);
    expect(container.querySelector(".cell-annotations .step-link-loop button")?.textContent).toBe("Sort Boxes");
  });

  test("Export points out of the Models hexagon, below it, and says why when it cannot start", () => {
    const { container } = render(<Stage pool={pool} runs={[]} onOpen={() => {}} addToPool={lead} annotate={lead}
      train={lead} export={{ label: "Export", onClick: () => {}, disabled: "No Training run has an ONNX export yet" }} />);
    const button = container.querySelector<HTMLButtonElement>(".cell-models .step-link-out button");
    expect(button?.textContent).toBe("Export");
    expect(button).toBeDisabled();
    expect(button?.title).toBe("No Training run has an ONNX export yet");
  });
});

describe("dropping a file on the Pool hexagon", () => {
  function Dropping() {
    const upload = useUploadToPool(pool, () => {});
    return (
      <>
        <Stage pool={pool} runs={[]} onOpen={() => {}} addToPool={lead} annotate={lead} train={lead} upload={upload} />
        <UploadStatus upload={upload} />
      </>
    );
  }
  const files = (count: number) => ({
    types: ["Files"],
    items: [],
    files: Array.from({ length: count }, (_, i) => new File(["x"], `p${i}.jpg`)),
  });

  test("only the Pool hexagon takes a drop, and says so while a file is over it", () => {
    const { container } = render(<Dropping />);
    const hex = container.querySelector(".hex-pool")!;
    fireEvent.dragEnter(hex, { dataTransfer: files(1) });
    expect(hex.classList.contains("is-drop-target")).toBe(true);
    expect(hex.textContent).toContain("Drop to add it to the Pool");
    expect(container.querySelector(".hex-annotations")!.getAttribute("title")).toBeNull();
    fireEvent.dragLeave(hex, { dataTransfer: files(1) });
    expect(hex.classList.contains("is-drop-target")).toBe(false);
  });

  test("more than one file is refused, under the stage", () => {
    const { container, getByRole } = render(<Dropping />);
    fireEvent.drop(container.querySelector(".hex-pool")!, { dataTransfer: files(2) });
    expect(getByRole("alert").textContent).toContain("Drop one file at a time (2 were dropped)");
  });
});

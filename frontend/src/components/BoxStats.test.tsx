import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, test, vi } from "vitest";
import type { BoxStats, PoolSummary } from "../api/client";
import { answer, bodyOf, requests } from "../test/fakeApi";
import { BoxStatsSection, SizeStrip, sizeRange, spreadRange, ticksFor } from "./BoxStats";

const STATS = "/api/pool/box-stats";

const POOL = {
  labels: ["cat", "dog"],
  label_counts: [
    { label: "cat", boxes: 3, images: 2 },
    { label: "dog", boxes: 0, images: 0 },
  ],
} as unknown as PoolSummary;

const CAT: BoxStats = {
  label: "cat", boxes: 3, images_unread: 0,
  size: { p5: 12, p25: 15, median: 20, p75: 30, p95: 380 }, median_aspect: 0.9,
  points: [{ w: 20, h: 20, image: "a.jpg" }, { w: 18, h: 22, image: "a.jpg" }, { w: 400, h: 380, image: "b.jpg" }],
  every: 1, centres: [[1, 0], [0, 2]],
  outliers: [{ image: "b.jpg", index: 0, w: 400, h: 380, why: "large (z +4.1)" }],
  outliers_total: 1, duplicates: 0, images_to_redo: ["b.jpg"],
};

describe("Box statistics of a Label", () => {
  test("open on the first Label: its charts and outliers", async () => {
    answer((r) => (r.path === STATS && r.query.label === "cat" ? { body: CAT } : undefined));
    render(<BoxStatsSection pool={POOL} onAnnotate={() => {}} />);

    expect(screen.getByRole("button", { name: "cat" })).toHaveAttribute("aria-pressed", "true");
    expect(await screen.findByRole("img", { name: /Width against height of 3 cat Boxes/ })).toBeInTheDocument();
    expect(screen.getByRole("img", { name: /Where the centres of 3 cat Boxes sit/ })).toBeInTheDocument();
    expect(screen.getByText("b.jpg")).toBeInTheDocument();
  });

  test("pressing another Label shows its charts, and pressing it again hides them", async () => {
    const user = userEvent.setup();
    answer((r) => (r.path === STATS ? { body: r.query.label === "cat" ? CAT : { ...CAT, label: "dog", boxes: 0 } } : undefined));
    render(<BoxStatsSection pool={POOL} onAnnotate={() => {}} />);
    await screen.findByText("b.jpg");

    await user.click(screen.getByRole("button", { name: "dog" }));
    expect(await screen.findByText("No dog Boxes yet.")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "cat" })).toHaveAttribute("aria-pressed", "false");

    await user.click(screen.getByRole("button", { name: "dog" }));

    expect(screen.queryByText("No dog Boxes yet.")).toBeNull();
    expect(requests("GET", STATS).map((r) => r.query.label)).toEqual(["cat", "dog"]);
  });

  test("the outliers' button opens Annotate on just their images", async () => {
    const user = userEvent.setup();
    const view = { position: 0 };
    answer((r) => (r.path === STATS ? { body: CAT } : undefined));
    answer((r) => (r.method === "POST" && r.path === "/api/annotate" ? { status: 201, body: view } : undefined));
    const onAnnotate = vi.fn();
    render(<BoxStatsSection pool={POOL} onAnnotate={onAnnotate} />);

    await user.click(await screen.findByRole("button", { name: "Annotate the 1 image with outliers" }));

    expect(bodyOf("POST", "/api/annotate")).toEqual({ add_labels: [], redo: ["b.jpg"], only_labels: [] });
    expect(onAnnotate).toHaveBeenCalledWith(view);
  });
});

describe("the size strip in the Annotation numbers", () => {
  test("names its five sizes", () => {
    render(<SizeStrip label="cat" size={CAT.size} range={[10, 500]} />);

    expect(screen.getByRole("img", { name: "cat Box size √(w·h): p5 12 · p25 15 · median 20 · p75 30 · p95 380 px" }))
      .toBeInTheDocument();
  });

  test("puts every Label on one axis", () => {
    expect(spreadRange([CAT.size, { p5: 3, p25: 4, median: 5, p75: 6, p95: 7 }])).toEqual([2, 500]);
  });
});

describe("the size axis", () => {
  test("reaches out to 1-2-5 steps and ticks powers of ten when it is long", () => {
    expect(sizeRange(CAT)).toEqual([10, 500]);
    expect(ticksFor(10, 500)).toEqual([10, 20, 50, 100, 200, 500]);
    expect(ticksFor(2, 5000)).toEqual([10, 100, 1000]);
  });
});

import { render, screen, within } from "@testing-library/react";
import { describe, expect, test } from "vitest";
import type { Scores } from "../api/client";
import { ScoreTable } from "./ModelsPanel";

const row = (label: string, own: Scores["own"] = null): Scores => ({
  label, images: 10, instances: 12, precision: 0.8, recall: 0.7, map50: 0.9, map50_95: 0.6, f1: 0.75, own,
});

describe("the run's score table", () => {
  test("shows each Label's own threshold with its F1 there, and its precision and recall on hover (ADR 0033)", () => {
    render(
      <ScoreTable
        overall={row("all")}
        labels={[row("pizza", { confidence: 0.31, precision: 1, recall: 0.9, f1: 0.947 }), row("hotdog")]}
        split="test"
        confidence={0.22}
      />,
    );

    expect(screen.getByRole("columnheader", { name: "Own threshold" })).toBeInTheDocument();
    const pizza = within(screen.getByRole("row", { name: /pizza/ })).getByText("0.31 · F1 0.947");
    expect(pizza).toHaveAttribute("title", "At 0.31: precision 1.000, recall 0.900");
    expect(within(screen.getByRole("row", { name: /hotdog/ })).getByText("–")).toHaveAttribute(
      "title", "No threshold of its own: no val Boxes of this Label, or no val Split to choose one on");
  });

  test("has no Own threshold column for a run tested before it was recorded", () => {
    render(<ScoreTable overall={row("all")} labels={[row("pizza")]} split="test" confidence={0.22} />);

    expect(screen.queryByRole("columnheader", { name: "Own threshold" })).not.toBeInTheDocument();
  });
});

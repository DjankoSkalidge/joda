import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { useState } from "react";
import { describe, expect, test } from "vitest";
import { AnnotateLabels, annotateChoice } from "./AnnotateLabels";

const LABELS = ["cat", "dog", "bird"];

describe("what Annotate does with the Labels ticked (ADR 0034)", () => {
  test("all ticked is an ordinary session", () => {
    expect(annotateChoice(LABELS, new Set())).toEqual({ only: [], label: "Annotate", title: null, disabled: null });
  });

  test("one Label is named on the button", () => {
    expect(annotateChoice(LABELS, new Set(["cat", "bird"]))).toMatchObject({ only: ["dog"], label: "Annotate: dog" });
  });

  test("more are counted on the button and named on hover, in Label set order", () => {
    expect(annotateChoice(LABELS, new Set(["dog"]))).toEqual({
      only: ["cat", "bird"], label: "Annotate: 2 Labels", title: "Check the images for cat, bird only", disabled: null,
    });
  });

  test("none ticked cannot start", () => {
    expect(annotateChoice(LABELS, new Set(LABELS)).disabled).toBe("Tick at least one Label to annotate");
  });

  test("a Label added later starts ticked", () => {
    expect(annotateChoice([...LABELS, "fox"], new Set(["cat", "bird"])).only).toEqual(["dog", "fox"]);
  });
});

function Menu() {
  const [off, setOff] = useState<Set<string>>(new Set());
  return (
    <>
      <AnnotateLabels labels={LABELS} off={off} onChange={setOff} />
      <output>{annotateChoice(LABELS, off).label}</output>
      <button type="button">elsewhere</button>
    </>
  );
}

describe("the Labels menu beside Annotate", () => {
  test("lists the Labels ticked, and unticking narrows the session", async () => {
    const user = userEvent.setup();
    render(<Menu />);
    const opener = screen.getByRole("button", { name: "Choose the Labels to annotate" });
    expect(screen.queryByRole("checkbox")).not.toBeInTheDocument();

    await user.click(opener);
    expect(opener).toHaveAttribute("aria-expanded", "true");
    expect(screen.getAllByRole("checkbox").map((box) => (box as HTMLInputElement).checked)).toEqual([true, true, true]);
    await user.click(screen.getByRole("checkbox", { name: "cat" }));
    await user.click(screen.getByRole("checkbox", { name: "bird" }));

    expect(screen.getByRole("status")).toHaveTextContent("Annotate: dog");
  });

  test("closes on a click elsewhere or Escape, keeping the choice", async () => {
    const user = userEvent.setup();
    render(<Menu />);
    await user.click(screen.getByRole("button", { name: "Choose the Labels to annotate" }));
    await user.click(screen.getByRole("checkbox", { name: "cat" }));

    await user.click(screen.getByRole("button", { name: "elsewhere" }));
    expect(screen.queryByRole("checkbox")).not.toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Choose the Labels to annotate" }));
    expect(screen.getByRole("checkbox", { name: "cat" })).not.toBeChecked();
    await user.keyboard("{Escape}");
    expect(screen.queryByRole("checkbox")).not.toBeInTheDocument();
  });
});

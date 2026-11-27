import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { useState } from "react";
import { describe, expect, test } from "vitest";
import { AnnotateLabels, annotateChoice, annotateDetail, type AnnotateOn } from "./AnnotateLabels";

const LABELS = ["cat", "dog", "bird"];

describe("what Annotate does with the Labels ticked (ADR 0034)", () => {
  test("all ticked is an ordinary session", () => {
    expect(annotateChoice(LABELS, new Set())).toEqual({ only: [], detail: null, title: null, disabled: null });
  });

  test("one Label is named on the button's second row", () => {
    expect(annotateChoice(LABELS, new Set(["cat", "bird"]))).toMatchObject({ only: ["dog"], detail: "dog" });
  });

  test("more are counted on the button and named on hover, in Label set order", () => {
    expect(annotateChoice(LABELS, new Set(["dog"]))).toEqual({
      only: ["cat", "bird"], detail: "2 Labels", title: "Check the images for cat, bird only", disabled: null,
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
      <output>{annotateChoice(LABELS, off).detail}</output>
      <button type="button">elsewhere</button>
    </>
  );
}

describe("the Labels menu beside Annotate", () => {
  test("lists the Labels ticked, and unticking narrows the session", async () => {
    const user = userEvent.setup();
    render(<Menu />);
    const opener = screen.getByRole("button", { name: "Choose how to annotate" });
    expect(screen.queryByRole("checkbox")).not.toBeInTheDocument();

    await user.click(opener);
    expect(opener).toHaveAttribute("aria-expanded", "true");
    expect(screen.getAllByRole("checkbox").map((box) => (box as HTMLInputElement).checked)).toEqual([true, true, true]);
    await user.click(screen.getByRole("checkbox", { name: "cat" }));
    await user.click(screen.getByRole("checkbox", { name: "bird" }));

    expect(screen.getByRole("status")).toHaveTextContent("dog");
  });

  test("closes on a click elsewhere or Escape, keeping the choice", async () => {
    const user = userEvent.setup();
    render(<Menu />);
    await user.click(screen.getByRole("button", { name: "Choose how to annotate" }));
    await user.click(screen.getByRole("checkbox", { name: "cat" }));

    await user.click(screen.getByRole("button", { name: "elsewhere" }));
    expect(screen.queryByRole("checkbox")).not.toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Choose how to annotate" }));
    expect(screen.getByRole("checkbox", { name: "cat" })).not.toBeChecked();
    await user.keyboard("{Escape}");
    expect(screen.queryByRole("checkbox")).not.toBeInTheDocument();
  });
});

describe("annotating on another device (ADR 0036)", () => {
  test("is said on the button's second row, with the Labels", () => {
    expect(annotateDetail(null, "here")).toBeNull();
    expect(annotateDetail(null, "device")).toBe("on a device");
    expect(annotateDetail("dog", "device")).toBe("dog · on a device");
  });

  test("is chosen in the menu, which a single Label also has for it", async () => {
    const user = userEvent.setup();
    function Where() {
      const [on, setOn] = useState<AnnotateOn>("here");
      return (
        <>
          <AnnotateLabels labels={["cat"]} off={new Set()} onChange={() => undefined} on={on} onOn={setOn} />
          <output>{on}</output>
        </>
      );
    }
    render(<Where />);
    await user.click(screen.getByRole("button", { name: "Choose how to annotate" }));
    expect(screen.queryByRole("checkbox")).not.toBeInTheDocument();

    await user.click(screen.getByRole("radio", { name: "a phone or tablet" }));

    expect(screen.getByRole("status")).toHaveTextContent("device");
  });
});

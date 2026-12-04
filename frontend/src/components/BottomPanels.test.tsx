import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, test, vi } from "vitest";
import type { ProjectSummary } from "../api/client";
import { BottomPanels } from "./BottomPanels";

const PROJECT = { name: "pets", path: "/home/me/pets", pool: { labels: ["cat", "dog"] } } as unknown as ProjectSummary;

function panels(props: { prefer?: boolean; reason?: string | null } = {}) {
  const onPreferWindows = vi.fn();
  render(<BottomPanels project={PROJECT} runs={[]} onRenamed={vi.fn()} preferWindows={props.prefer ?? false} onPreferWindows={onPreferWindows}
    windowsReason={props.reason ?? null} />);
  return { user: userEvent.setup(), onPreferWindows, box: screen.getByRole("checkbox", { name: "Prefer Tk windows" }) };
}

describe("Prefer Tk windows in the Project details (ADR 0047)", () => {
  test("ticking it asks for the tools' windows", async () => {
    const { user, onPreferWindows, box } = panels();
    expect(box).not.toBeChecked();

    await user.click(box);

    expect(onPreferWindows).toHaveBeenCalledWith(true);
  });

  test("without a display it is off and says why", () => {
    const { box } = panels({ prefer: true, reason: "no display: started over SSH" });

    expect(box).toBeDisabled();
    expect(box).not.toBeChecked();
    expect(screen.getByText("Windows cannot open: no display: started over SSH.")).toBeInTheDocument();
  });
});

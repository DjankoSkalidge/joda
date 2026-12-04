// Escape closes a dialog alone, not the panel behind it (Modal; a bug in the dialogs that bypassed it).
import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, test, vi } from "vitest";
import { config } from "../test/fixtures";
import { AddToPoolDialog } from "./AddToPoolDialog";
import { ExportDialog } from "./ExportDialog";
import { Overlay } from "./Overlay";
import { TrainDialog } from "./TrainDialog";

function overPanel(dialog: React.ReactNode) {
  const closePanel = vi.fn();
  render(
    <Overlay side="right" open expanded={false} title="Models" onClose={closePanel} onExpand={vi.fn()}>
      {dialog}
    </Overlay>,
  );
  return closePanel;
}

describe("Escape in a dialog over a panel", () => {
  const dialogs: [string, React.ReactNode][] = [
    ["New Training run", <TrainDialog open config={config} labels={["cat"]} withoutFolders={null} folderCount={0}
      onShowFolders={vi.fn()} onClose={vi.fn()} onStarted={vi.fn()} />],
    ["Export a model", <ExportDialog open runs={[]} onClose={vi.fn()} onStarted={vi.fn()} />],
    ["Add to Pool", <AddToPoolDialog open config={config} project="/p" onClose={vi.fn()} onStarted={vi.fn()} />],
  ];
  test.each(dialogs)("%s leaves the panel open", (title, dialog) => {
    const closePanel = overPanel(dialog);
    fireEvent.keyDown(screen.getByRole("heading", { name: title }), { key: "Escape" });
    expect(closePanel).not.toHaveBeenCalled();
  });
});

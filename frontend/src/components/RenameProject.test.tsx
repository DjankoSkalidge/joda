import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, test, vi } from "vitest";
import type { ProjectSummary } from "../api/client";
import { answer, bodyOf, requests } from "../test/fakeApi";
import { RenameProject } from "./RenameProject";

const PATH = "/api/project/name";
const project = { name: "Garden cats", folder: "cats" } as ProjectSummary; // the dialog reads only these

async function openDialog(user: ReturnType<typeof userEvent.setup>) {
  await user.click(screen.getByRole("button", { name: "Edit name" }));
  return screen.findByRole("textbox", { name: "Name" });
}

describe("Edit name", () => {
  test("opens a dialog with the current name, and Confirm saves the new one", async () => {
    answer((r) => (r.method === "PUT" && r.path === PATH ? { status: 204, body: null } : undefined));
    const user = userEvent.setup();
    const onRenamed = vi.fn();
    render(<RenameProject project={project} onRenamed={onRenamed} />);

    const input = await openDialog(user);
    expect(input).toHaveValue("Garden cats");
    await user.clear(input);
    await user.type(input, "Backyard cats");
    await user.click(screen.getByRole("button", { name: "Confirm" }));

    expect(bodyOf("PUT", PATH)).toEqual({ name: "Backyard cats" });
    expect(onRenamed).toHaveBeenCalledOnce();
    expect(screen.queryByRole("textbox", { name: "Name" })).not.toBeInTheDocument();
  });

  test("Cancel closes the dialog and changes nothing", async () => {
    const user = userEvent.setup();
    const onRenamed = vi.fn();
    render(<RenameProject project={project} onRenamed={onRenamed} />);

    await user.type(await openDialog(user), " and dogs");
    await user.click(screen.getByRole("button", { name: "Cancel" }));

    expect(requests()).toEqual([]);
    expect(onRenamed).not.toHaveBeenCalled();
    expect(screen.queryByRole("textbox", { name: "Name" })).not.toBeInTheDocument();
  });

  test("a refused name keeps the dialog open and says why", async () => {
    answer((r) => (r.method === "PUT" && r.path === PATH
      ? { status: 400, body: { detail: "a Project's name is one line" } } : undefined));
    const user = userEvent.setup();
    const onRenamed = vi.fn();
    render(<RenameProject project={project} onRenamed={onRenamed} />);

    await openDialog(user);
    await user.click(screen.getByRole("button", { name: "Confirm" }));

    expect(await screen.findByRole("alert")).toHaveTextContent("a Project's name is one line");
    expect(onRenamed).not.toHaveBeenCalled();
    expect(screen.getByRole("textbox", { name: "Name" })).toBeInTheDocument();
  });
});

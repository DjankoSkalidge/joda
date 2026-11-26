// Runs before every test file (vite.config.ts): DOM matchers, a fake API, and what jsdom lacks.
import "@testing-library/jest-dom/vitest";
import { cleanup } from "@testing-library/react";
import { afterEach, vi } from "vitest";
import { fakeFetch, resetApi } from "./fakeApi";

// Before any module creates the API client, which keeps the fetch it finds (api/client.ts).
vi.stubGlobal("fetch", fakeFetch);

// jsdom has <dialog> but not its methods.
HTMLDialogElement.prototype.showModal ??= function (this: HTMLDialogElement) {
  this.open = true;
};
HTMLDialogElement.prototype.close ??= function (this: HTMLDialogElement) {
  this.open = false;
};

afterEach(() => {
  cleanup();
  resetApi();
});

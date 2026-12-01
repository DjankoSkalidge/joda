// The page is built into the Python package, which serves it (ADR 0012).
// While developing, run `jdas serve PROJECT --dev-page http://127.0.0.1:5173` next to
// `npm run dev`: this dev server passes /api and /signin on to jdas serve.
/// <reference types="vitest/config" />
import react from "@vitejs/plugin-react";
import { resolve } from "node:path";
import { defineConfig } from "vite";

const jdasServe = `http://127.0.0.1:${process.env.JDAS_PORT ?? "8359"}`;

export default defineConfig({
  plugins: [react()],
  server: {
    host: "127.0.0.1", // this machine only, like jdas serve
    port: 5173,
    strictPort: true,
    proxy: { "/api": jdasServe, "/signin": jdasServe },
  },
  build: {
    outDir: "../src/jdas/dashboard/static",
    emptyOutDir: true,
    // Three pages: the Dashboard, the annotate page that annotate --remote serves (ADR 0036), and the
    // page split-label --remote serves to sort a Label split's Boxes (ADR 0046).
    rollupOptions: {
      input: {
        index: resolve(import.meta.dirname, "index.html"),
        annotate: resolve(import.meta.dirname, "annotate.html"),
        label_split: resolve(import.meta.dirname, "label_split.html"),
      },
    },
  },
  test: {
    environment: "jsdom",
    setupFiles: ["./src/test/setup.ts"],
  },
});

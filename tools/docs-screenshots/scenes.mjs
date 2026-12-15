// The docs' screenshots (docs/images/). Each scene starts on the Dashboard's home page.
// Scenes that change the Project (queue, attribute, sort) come last.
const away = (page) => page.mouse.move(2, 2);
const openHex = async (page, settle, name) => { await page.click(`.hex-${name}`); await settle(); await away(page); };
const lead = (click, text) => click(text, ".lead-button, .stage button");
const pick = (page, selector, value) => page.select(selector, value);
const type = async (page, selector, text) => { await page.click(selector, { clickCount: 3 }); await page.type(selector, text); };

export const scenes = {
  dashboard: async ({ page, shot }) => { await away(page); await shot("dashboard"); },
  poolPanel: async ({ page, shot, settle }) => { await openHex(page, settle, "pool"); await shot("pool-panel"); },
  annotationsPanel: async ({ page, shot, settle }) => { await openHex(page, settle, "annotations"); await shot("annotations-panel"); },
  modelsPanel: async ({ page, shot, settle }) => { await openHex(page, settle, "models"); await shot("models-panel"); },
  modelsRunning: async ({ page, shot, settle }) => { await openHex(page, settle, "models"); await shot("models-running"); },
  addToPool: async ({ page, shot, click }) => {
    await lead(click, "^Add to Pool$");
    await type(page, "#add-source, input[placeholder='/home/you/Pictures']", "/home/you/Pictures/table tennis");
    await page.type("input[placeholder='e.g. 200']", "100");
    await away(page); await shot("dialog-add-to-pool");
  },
  annotateDialog: async ({ page, shot, click }) => {
    await lead(click, "^Annotate$");
    const select = await page.$("dialog[open] select");
    const options = await page.$$eval("dialog[open] select option", (o) => o.map((x) => x.value));
    if (select && options.length > 1) await select.select(options.find((v) => v.includes("002")) ?? options[1]);
    await away(page); await shot("dialog-annotate");
  },
  annotateView: async ({ page, shot, click, settle }) => {
    await lead(click, "^Annotate$");
    const options = await page.$$eval("dialog[open] select option", (o) => o.map((x) => x.value));
    const select = await page.$("dialog[open] select");
    if (select && options.length > 1) await select.select(options.find((v) => v.includes("002")) ?? options[1]);
    await click("^Start annotating$"); await settle(); await away(page);
    await shot("annotate-help");
    await click("^Start$"); await settle(); await away(page);
    await shot("annotate-view");
    await click("^Close$");
  },
  trainDialog: async ({ page, shot, click, settle }) => {
    await openHex(page, settle, "models"); await click("New Training run"); await away(page); await shot("dialog-train");
  },
  compare: async ({ page, shot, click, settle }) => {
    await openHex(page, settle, "models"); await click("^Compare runs$");
    await page.$$eval("dialog[open] input[type=checkbox]", (boxes) => boxes.forEach((b) => b.click()));
    await settle(); await click("^Compare \\d+ runs$"); await away(page); await shot("compare");
  },
  inspectDialog: async ({ page, shot, settle }) => {
    await page.click(".inspect-button"); await settle(); await away(page); await shot("dialog-inspect");
  },
  inspection: async ({ page, shot, click, settle, wait }) => {
    await page.click(".inspect-button"); await settle();
    await page.click("input[name=inspect-target][value=reserve]").catch(() => {}); await settle();
    await click("^Inspect$", "dialog[open] button"); await wait(4000); await settle(); await away(page);
    await shot("inspection");
    await page.keyboard.press("w"); await wait(6000); await settle();
    await page.keyboard.press("b"); await settle(); await away(page);
    await shot("inspection-mistakes");
    await click("Back to the Dashboard|^Close", "button").catch(() => {});
  },
  exportDialog: async ({ page, shot, click }) => { await lead(click, "^Export$"); await away(page); await shot("dialog-export"); },
  reshuffle: async ({ page, shot, click, settle }) => {
    await openHex(page, settle, "pool"); await click("^Reshuffle Test reserve$"); await away(page); await shot("dialog-reshuffle");
  },
  terminology: async ({ page, shot, settle }) => { await page.click(".terms-handle"); await settle(); await away(page); await shot("terminology"); },
  projectDetails: async ({ page, shot, settle, click }) => {
    await page.evaluate(() => document.querySelector(".bottom")?.scrollIntoView({ block: "end" })); await settle();
    await click("^List$"); await away(page);
    await shot("project-details", ".bottom");
  },
  queue: async ({ page, shot, settle }) => {
    await page.evaluate(async () => {
      const post = async (path, body) => {
        const answer = await fetch(path, {
          method: "POST", headers: { "Content-Type": "application/json", "X-Joda": "1" }, body: JSON.stringify(body),
        });
        if (!answer.ok) throw new Error(`${path}: ${await answer.text()}`);
      };
      await post("/api/queue/pause", {}); // so neither run starts
      await post("/api/queue", { family: "yolo", model: "yolo26m", note: "medium model overnight", options: { epochs: 150 } });
      await post("/api/queue", { family: "rt-detr", note: "try a transformer" });
    });
    await page.reload({ waitUntil: "networkidle0" });
    await openHex(page, settle, "models"); await shot("models-queue");
    await page.evaluate(async () => { // their folders would stay, and show in the scenes after this one
      const { entries } = await (await fetch("/api/queue", { headers: { "X-Joda": "1" } })).json();
      for (const { id } of entries) {
        const answer = await fetch(`/api/queue/${encodeURIComponent(id)}`, {
          method: "DELETE", headers: { "Content-Type": "application/json", "X-Joda": "1" },
        });
        if (!answer.ok) throw new Error(`remove ${id}: ${await answer.text()}`);
      }
    });
  },
  addAttribute: async ({ page, shot, click, settle }) => {
    await openHex(page, settle, "annotations"); await click("Add Attribute");
    await pick(page, "#attribute-label", "ball");
    await page.type("#attribute-name", "colour");
    await page.type("input[aria-label='Choice 1']", "white");
    await page.type("input[aria-label='Choice 2']", "orange");
    await away(page); await shot("dialog-add-attribute");
    await click("^Add$", "dialog[open] button"); await settle();
  },
  annotationsAttribute: async ({ page, shot, settle }) => { await openHex(page, settle, "annotations"); await shot("annotations-attribute"); },
  sortBoxes: async ({ page, shot, click, settle, wait }) => {
    await lead(click, "^Sort Boxes$"); await away(page); await shot("dialog-sort-boxes");
    await click("^Start sorting$"); await wait(1500); await settle(); await away(page);
    await shot("sort-boxes-view");
    await click("^Close$").catch(() => {});
  },
};

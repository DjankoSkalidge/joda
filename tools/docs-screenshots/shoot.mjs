// Screenshots of the joda Dashboard for docs/images/, taken with headless Chrome.
// Usage: node shoot.mjs PROJECT OUT_DIR [scene ...]   (no scenes: all of them)
// Starts `joda serve --no-browser` on PROJECT, signs in with the printed link, and runs each scene.
import { spawn } from "node:child_process";
import { mkdirSync } from "node:fs";
import puppeteer from "puppeteer-core";

const [project, out, ...only] = process.argv.slice(2);
const JODA = process.env.JODA ?? "joda";
const CHROME = process.env.CHROME ?? "/usr/bin/google-chrome";
const THEME = process.env.THEME ? `?theme=${process.env.THEME}` : "";
mkdirSync(out, { recursive: true });

const server = spawn(JODA, ["serve", project, "--no-browser", "--port", "8459"], { stdio: ["ignore", "pipe", "pipe"] });
const link = await new Promise((resolve, reject) => {
  let seen = "";
  const look = (chunk) => {
    seen += chunk;
    const m = seen.match(/http:\/\/127\.0\.0\.1:\d+\/signin\?token=\S+/);
    if (m) resolve(m[0]);
  };
  server.stdout.on("data", look);
  server.stderr.on("data", look);
  server.on("exit", (code) => reject(new Error(`joda serve exited ${code}: ${seen}`)));
  setTimeout(() => reject(new Error(`no link from joda serve: ${seen}`)), 20000);
});
const base = new URL(link).origin;

const browser = await puppeteer.launch({ executablePath: CHROME, headless: true, args: ["--no-sandbox"] });
const page = await browser.newPage();
await page.setViewport({ width: 1440, height: 900, deviceScaleFactor: 1 });
await page.goto(link + (THEME ? `&theme=${process.env.THEME}` : ""), { waitUntil: "networkidle0" });

const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const settle = async () => { await page.waitForNetworkIdle({ idleTime: 400 }).catch(() => {}); await wait(700); };
// The Project's real folder is a scratch folder: show the docs' example path instead.
const SHOWN = process.env.SHOWN_PARENT ?? "/home/you/projects";
const parent = project.replace(/\/[^/]+\/?$/, "");
const shot = async (name, clip) => {
  await settle();
  await page.evaluate((from, to) => {
    const walk = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
    for (let n = walk.nextNode(); n; n = walk.nextNode()) if (n.nodeValue.includes(from)) n.nodeValue = n.nodeValue.split(from).join(to);
    for (const input of document.querySelectorAll("input")) if (input.value.includes(from)) input.value = input.value.split(from).join(to);
  }, parent, SHOWN);
  if (typeof clip === "string") await (await page.$(clip)).screenshot({ path: `${out}/${name}.png` });
  else await page.screenshot({ path: `${out}/${name}.png`, ...(clip ? { clip } : {}) });
  console.log("wrote", name);
};
/** Click the first visible button or link whose text matches. */
const click = async (text, scope = "button, a, summary, label") => {
  const ok = await page.evaluate((text, scope) => {
    const re = new RegExp(text, "i");
    const el = [...document.querySelectorAll(scope)].find((e) => re.test(e.textContent ?? "") && e.offsetParent !== null);
    if (!el) return false;
    el.click();
    return true;
  }, text, scope);
  if (!ok) throw new Error(`nothing to click for /${text}/`);
  await settle();
};
const home = async () => { await page.goto(base + "/" + THEME, { waitUntil: "networkidle0" }); await settle(); };
const escape = async () => { await page.keyboard.press("Escape"); await settle(); };

const scenes = (await import(process.env.SCENES ?? "./scenes.mjs")).scenes;
try {
  for (const [name, scene] of Object.entries(scenes)) {
    if (only.length && !only.includes(name)) continue;
    await home();
    try {
      await scene({ page, shot, click, escape, wait, settle, base });
    } catch (e) {
      console.error(`scene ${name} failed: ${e.message}`);
    }
  }
} finally {
  await browser.close();
  server.kill("SIGINT");
}

// Themes: another look for the same Dashboard. A theme is a stylesheet in src/themes/, named after
// its file; "default" is styles.css. Open the page with ?theme=<name> to pick one: the choice is
// remembered in this browser, and ?theme=default goes back. Only the chosen stylesheet is loaded, so
// a theme either starts with @import "../styles.css" and overrides what it changes, or replaces it
// whole. The stylesheets components import themselves (annotate.css, session.css) still load; a
// theme overrides them by the cascade, as it comes after them. A theme may also have settings
// beside its stylesheet, in src/themes/<name>.ts: what CSS cannot change.
import defaultTheme from "./styles.css?url";
import { readStored, writeStored } from "./storage";

const STORAGE_KEY = "jdas-theme";
const DEFAULT_THEME = "default";

/** What a theme sets that a stylesheet cannot; each one left out keeps the Dashboard's own. */
export type ThemeSettings = {
  /** The browser tab's name, after the Project's: "<project> · <title>". */
  title?: string;
  /** How the Project log first shows. */
  logView?: "bricks" | "list";
};

const settingsFiles = import.meta.glob<ThemeSettings>(["./themes/*.ts", "!./themes/*.test.ts"], { import: "default", eager: true });
let settings: ThemeSettings = {};

/** The loaded theme's settings; none before loadTheme, as in tests. */
export function themeSettings(): ThemeSettings {
  return settings;
}

const themeFiles = import.meta.glob<string>("./themes/*.css", { query: "?url", import: "default", eager: true });

const THEMES: Record<string, string> = {
  [DEFAULT_THEME]: defaultTheme,
  ...Object.fromEntries(Object.entries(themeFiles).map(([path, url]) => [themeName(path), url])),
};

function themeName(path: string): string {
  return path.replace(/^.*\//, "").replace(/\.(css|ts)$/, "");
}

type Choice = {
  theme: string;
  /** What to store: a name, null to forget the stored one, undefined to leave it. */
  store?: string | null;
  /** A ?theme= that names no theme. */
  unknown?: string;
};

/** The theme to load, from the page's query string and the stored choice. */
export function chooseTheme(search: string, stored: string | null, names: readonly string[]): Choice {
  const asked = new URLSearchParams(search).get("theme");
  const kept = stored !== null && names.includes(stored) ? stored : DEFAULT_THEME;
  if (asked === null) return { theme: kept };
  if (!names.includes(asked)) return { theme: kept, unknown: asked };
  return { theme: asked, store: asked === DEFAULT_THEME ? null : asked };
}

/** Load the chosen theme's stylesheet; resolves once it applies (or fails), so the page draws in it. */
export function loadTheme(): Promise<void> {
  const names = Object.keys(THEMES);
  const choice = chooseTheme(window.location.search, readStored(STORAGE_KEY), names);
  if (choice.unknown !== undefined) console.warn(`No theme "${choice.unknown}"; themes: ${names.join(", ")}`);
  if (choice.store !== undefined) writeStored(STORAGE_KEY, choice.store);
  document.documentElement.dataset.theme = choice.theme;
  settings = Object.entries(settingsFiles).find(([path]) => themeName(path) === choice.theme)?.[1] ?? {};

  const link = document.createElement("link");
  link.rel = "stylesheet";
  link.href = THEMES[choice.theme]!;
  const loaded = new Promise<void>((done) => {
    link.onload = () => done();
    link.onerror = () => done();
  });
  document.head.append(link);
  return loaded;
}

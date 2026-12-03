// Build-time data for the site. Every number on the page comes from files under ../results, read here; nothing is
// typed by hand. The summary CSVs (python -m shallowend.report) are copied to public/data for download.
// Provenance: every CSV row carries __f (its file, relative to results/) and __i (its 0-based data row), and every
// JSON object carries __f, so the page can name the exact source of each number it prints (src/lib/num.js) and
// scripts/check_site_numbers.py can recompute it from the same files after the build.
import { readFileSync, writeFileSync, readdirSync, existsSync, mkdirSync, copyFileSync } from "node:fs";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import { execSync } from "node:child_process";
import { csvParse, autoType } from "d3-dsv";

const here = dirname(fileURLToPath(import.meta.url));
const repo = join(here, "..", "..");
const results = join(repo, "results");
const pub = join(here, "..", "public", "data");
mkdirSync(pub, { recursive: true });

const readCsv = (rel) => csvParse(readFileSync(join(results, rel), "utf8"), autoType).map((r, i) => ({ ...r, __f: rel, __i: i }));
// JSON results without the bulky per-item lists and environment blocks (they stay in the files).
const DROP = new Set(["machine", "runtime_state", "packages", "items", "frames", "absrel_inv_items"]);
const slim = (o) => (Array.isArray(o) ? o.map(slim) : o && typeof o === "object"
  ? Object.fromEntries(Object.entries(o).filter(([k, v]) => !(DROP.has(k) && typeof v !== "number")).map(([k, v]) => [k, slim(v)])) : o);
const readJson = (rel) => (existsSync(join(results, rel)) ? { ...slim(JSON.parse(readFileSync(join(results, rel), "utf8"))), __f: rel } : null);
const jsonDir = (dir, keep = () => true) => (existsSync(join(results, dir))
  ? readdirSync(join(results, dir)).filter((f) => f.endsWith(".json") && keep(f)).sort().map((f) => readJson(`${dir}/${f}`)) : []);

const summary = {};
if (existsSync(join(results, "summary"))) {
  for (const f of readdirSync(join(results, "summary")).filter((f) => f.endsWith(".csv")).sort()) {
    summary[f.replace(".csv", "")] = readCsv(`summary/${f}`);
    copyFileSync(join(results, "summary", f), join(pub, f));
  }
}
if (existsSync(join(results, "phase0-floor", "summary.csv"))) {
  summary.floor = readCsv("phase0-floor/summary.csv");
  copyFileSync(join(results, "phase0-floor", "summary.csv"), join(pub, "phase0_floor.csv"));
}

const clips = readJson("env/clips_manifest.json") ?? {};
const weights = readJson("phase0-reference/weights_cdn_vs_hf.json");

let commit = "unknown";
try { commit = execSync("git rev-parse --short HEAD", { cwd: repo }).toString().trim(); } catch {}

const site = {
  built: new Date().toISOString().slice(0, 10),
  commit,
  summary,
  architecture: readJson("env/architecture.json"),
  weightsIdentical: weights ? Object.values(weights.results).every((r) => r.identical) : null,
  applePackage: jsonDir("phase0-apple-package"),
  cpuDiagnostic: jsonDir("phase1-diagnostics"),
  mlxValidate: jsonDir("phase2-mlx", (f) => f.startsWith("validate_")),
  // One compressed package run on each compute unit (shallowend.diag_units); the per-run files are left out.
  diagUnits: jsonDir("diag-units", (f) => !f.includes("-floor__")),
  repairCheck: readJson("release/candidate-h-mlx-w8g64-fp16l32-sintel-every-frame.json"),
  releaseCheck: readJson("release/shallowend-dp2-h-mlx-w8g64-sintel-single.json"),
  clips: Object.fromEntries(Object.entries(clips).filter(([k]) => k !== "__f").map(([k, v]) => [k, { page: v.page, license: v.license,
    artist: (v.artist_html ?? "").replace(/<[^>]+>/g, "").trim(), role: v.role }])),
};
mkdirSync(join(here, "..", "src", "data"), { recursive: true });
writeFileSync(join(here, "..", "src", "data", "site.json"), JSON.stringify(site));
console.log("site.json:", Object.keys(summary).map((k) => `${k}(${summary[k].length})`).join(" "));

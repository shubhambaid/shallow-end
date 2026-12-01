// Build-time data for the site. Every number on the page comes from files under ../results, read here; nothing is
// typed by hand. The summary CSVs (python -m shallowend.report) are copied to public/data for download.
import { readFileSync, writeFileSync, readdirSync, existsSync, mkdirSync, copyFileSync } from "node:fs";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import { execSync } from "node:child_process";
import { csvParse, autoType } from "d3-dsv";

const here = dirname(fileURLToPath(import.meta.url));
const repo = join(here, "..", "..");
const results = join(repo, "results");
const readJSON = (p) => (existsSync(p) ? JSON.parse(readFileSync(p, "utf8")) : null);

const summary = {};
const sdir = join(results, "summary");
mkdirSync(join(here, "..", "public", "data"), { recursive: true });
if (existsSync(sdir)) {
  for (const f of readdirSync(sdir).filter((f) => f.endsWith(".csv"))) {
    summary[f.replace(".csv", "")] = csvParse(readFileSync(join(sdir, f), "utf8"), autoType);
    copyFileSync(join(sdir, f), join(here, "..", "public", "data", f));
  }
}
const floorCsv = join(results, "phase0-floor", "summary.csv");
if (existsSync(floorCsv)) {
  summary.floor = csvParse(readFileSync(floorCsv, "utf8"), autoType);
  copyFileSync(floorCsv, join(here, "..", "public", "data", "phase0_floor.csv"));
}

const arch = readJSON(join(results, "env", "architecture.json"));
const clips = readJSON(join(results, "env", "clips_manifest.json")) ?? {};
const weights = readJSON(join(results, "phase0-reference", "weights_cdn_vs_hf.json"));
const applePkg = existsSync(join(results, "phase0-apple-package"))
  ? readdirSync(join(results, "phase0-apple-package")).filter((f) => f.endsWith(".json"))
      .map((f) => readJSON(join(results, "phase0-apple-package", f)))
  : [];
const diag = existsSync(join(results, "phase1-diagnostics"))
  ? readdirSync(join(results, "phase1-diagnostics")).filter((f) => f.endsWith(".json"))
      .map((f) => readJSON(join(results, "phase1-diagnostics", f)))
  : [];
const mlxValidate = existsSync(join(results, "phase2-mlx"))
  ? readdirSync(join(results, "phase2-mlx")).filter((f) => f.startsWith("validate_"))
      .map((f) => readJSON(join(results, "phase2-mlx", f)))
  : [];

// One compressed package run on each compute unit (shallowend.diag_units): which unit's error is the package's own.
const diagUnits = existsSync(join(results, "diag-units"))
  ? readdirSync(join(results, "diag-units")).filter((f) => f.includes("__") && f.endsWith(".json") && !f.includes("-floor__"))
      .map((f) => readJSON(join(results, "diag-units", f)))
  : [];

let commit = "unknown";
try { commit = execSync("git rev-parse --short HEAD", { cwd: repo }).toString().trim(); } catch {}

const site = {
  built: new Date().toISOString().slice(0, 10),
  commit,
  summary,
  architecture: arch?.sizes ?? null,
  weightsIdentical: weights ? Object.values(weights.results).every((r) => r.identical) : null,
  applePackage: applePkg.map((d) => ({ package: d.ours, bitwise: d.all_bitwise_equal, max_absrel_inv: d.max_absrel_inv,
    frames: d.frames.length })),
  cpuDiagnostic: diag.map((d) => ({ size: d.size, dataset: d.dataset, n: d.n_items, results: d.results })),
  mlxValidate: mlxValidate.map((d) => ({ size: d.size, worst_block_rel_max: d.worst_block.rel_max,
    final_absrel_inv_max: d.final_absrel_inv_max, focal_rel_diff_max: d.focal_rel_diff_max })),
  diagUnits: diagUnits.map((d) => ({ size: d.size, dataset: d.dataset, recipe: d.recipe,
    units: Object.fromEntries(Object.entries(d.units).map(([u, v]) => [u, v.status === "ok" ? { n: v.n, absrel_inv: v.absrel_inv_mean } : { status: v.status }])) })),
  clips: Object.fromEntries(Object.entries(clips).map(([k, v]) => [k, { page: v.page, license: v.license,
    artist: (v.artist_html ?? "").replace(/<[^>]+>/g, "").trim(), role: v.role }])),
};
mkdirSync(join(here, "..", "src", "data"), { recursive: true });
writeFileSync(join(here, "..", "src", "data", "site.json"), JSON.stringify(site));
console.log("site.json:", Object.keys(summary).map((k) => `${k}(${summary[k].length})`).join(" "));

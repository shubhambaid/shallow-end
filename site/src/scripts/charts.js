// Client-side charts (Observable Plot). Data: src/data/site.json, built from ../results at build time.
import * as Plot from "@observablehq/plot";
import site from "../data/site.json";

const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const W = (el) => Math.max(300, el.clientWidth);
const base = (el, h = 0.6) => ({
  width: W(el), height: Math.round(Math.min(440, W(el) * h)), marginLeft: 64, marginBottom: 44, marginRight: 16,
  style: { background: "transparent", color: css("--text-2"), fontSize: "12px", fontFamily: css("--font") },
});
const SIZES = ["S", "B", "L", "H"];
const sizeColor = () => ({ domain: SIZES, range: [css("--series-1"), css("--series-3"), css("--series-2"), css("--series-4")], legend: true,
  tickFormat: (s) => (s === "H" ? "H+" : s) });
const S = site.summary ?? {};

// Full-precision deployment paths (Phase 1). The FP32 PyTorch reference is drawn as a ring, the rest as dots.
const PATHS = ["PyTorch GPU FP32", "PyTorch GPU bf16", "Core ML GPU", "Core ML Neural Engine", "Core ML CPU"];
const pathOf = (r) => r.backend === "torch"
  ? `PyTorch ${r.device === "cpu" ? "CPU" : "GPU"} ${r.precision === "fp32" ? "FP32" : r.precision}`
  : r.backend === "mlx" ? (r.precision === "fp32" ? "MLX FP32" : "MLX fp16")
  : ({ gpu: "Core ML GPU", ane: "Core ML Neural Engine", cpu: "Core ML CPU", all: "Core ML all units" })[r.compute_units] ?? r.compute_units;
const pathColor = (domain) => ({ domain, legend: true,
  range: domain.map((p) => ({ "PyTorch GPU FP32": css("--text"), "PyTorch GPU bf16": css("--series-4"), "Core ML GPU": css("--series-1"),
    "Core ML Neural Engine": css("--series-3"), "Core ML CPU": css("--series-2"), "PyTorch CPU FP32": css("--text-2"),
    "Core ML all units": css("--accent"), "MLX FP32": css("--series-5"), "MLX fp16": css("--series-5") })[p]) });
const DS_NAME = { ibims: "iBims-1 (indoor, 100 images)", kitti: "KITTI (outdoor, 200 frames)", sintel: "Sintel (synthetic, 1064 frames)" };
const sizeLabel = (s) => (s === "H" ? "H+" : s);

const renderers = {
  accuracy(el) {
    const rows = (S.phase1_eval ?? []).filter((r) => r["gt_focal.delta1"] > 0);
    if (!rows.length) return null;
    const wrap = document.createElement("div");
    let first = true;
    for (const ds of ["ibims", "kitti", "sintel"]) {
      const d = rows.filter((r) => r.dataset === ds).map((r) => ({ ...r, path: pathOf(r), sz: sizeLabel(r.size) }));
      if (!d.length) continue;
      const h = document.createElement("h3");
      h.textContent = DS_NAME[ds];
      wrap.append(h, Plot.plot({ ...base(el, 0.22), height: 170, marginLeft: 40,
        x: { label: "δ1 with the true focal length (higher is better)", grid: true },
        y: { label: null, domain: ["S", "B", "L", "H+"].filter((s) => d.some((r) => r.sz === s)) },
        color: { ...pathColor(PATHS.filter((p) => rows.some((r) => pathOf(r) === p))), legend: first },
        marks: [Plot.ruleY(d, Plot.groupY({ x1: "min", x2: "max" }, { y: "sz", x: "gt_focal.delta1", stroke: css("--border") })),
                Plot.dot(d.filter((r) => r.path !== "PyTorch GPU FP32"), { x: "gt_focal.delta1", y: "sz", fill: "path", r: 3.5, fillOpacity: 0.85, tip: true,
                  channels: { path: "path", "δ1 (true f)": "gt_focal.delta1", "δ1 (predicted f)": "pred_focal.delta1" } }),
                Plot.dot(d.filter((r) => r.path === "PyTorch GPU FP32"), { x: "gt_focal.delta1", y: "sz", stroke: "path", r: 6.5, strokeWidth: 1.5 })] }));
      first = false;
    }
    return wrap;
  },
  latency(el) {
    // "all" units is left to the table: it sits next to the Neural Engine and needs a sixth colour.
    // MLX: only its reduced-precision base (fp16; fp16s where plain fp16 overflows), the variant that competes on speed.
    const all = [...(S.phase1_bench ?? []), ...(S.phase3_bench ?? []).filter((r) => r.backend === "mlx" && !r.recipe)];
    const mlxBase = (r) => r.precision === ["fp16", "fp16s", "bf16"].find((p) => all.some((x) => x.backend === "mlx" && x.size === r.size && x.precision === p));
    const rows = all.filter((r) => r.hw === "480x640" && r.median_ms > 0 && r.compute_units !== "all" && (r.backend !== "mlx" || mlxBase(r)))
      .map((r) => ({ ...r, path: pathOf(r), sz: sizeLabel(r.size) }));
    if (!rows.length) return null;
    const paths = [...PATHS, "PyTorch CPU FP32", "MLX fp16"].filter((p) => rows.some((r) => r.path === p));
    return Plot.plot({ ...base(el, 0.45), marginLeft: 40,
      x: { type: "log", label: "median latency per 640x480 frame, ms (log, lower is better)", grid: true },
      y: { label: null, domain: ["S", "B", "L", "H+"].filter((s) => rows.some((r) => r.sz === s)) },
      color: pathColor(paths),
      marks: [Plot.ruleY(rows, Plot.groupY({ x1: "min", x2: "max" }, { y: "sz", x: "median_ms", stroke: css("--border") })),
              Plot.dot(rows, { x: "median_ms", y: "sz", fill: "path", r: 4, tip: true,
                channels: { path: "path", precision: "precision", "median ms": "median_ms", "p90 ms": "p90_ms" } })] });
  },
  floor(el) {
    // pair "e" compares two deployment paths with each other, not with the CPU FP32 reference: not on this chart
    const rows = (S.floor ?? []).filter((r) => r["net.absrel_inv"] > 0 && r.pair !== "e");
    if (!rows.length) return null;
    const label = (r) => r.description.replace("torch CPU FP32 vs ", "").replace("torch ", "PyTorch ");
    return Plot.plot({ ...base(el, 0.75), marginLeft: 190,
      x: { type: "log", label: "difference from the CPU FP32 reference (inverse-depth AbsRel, log)", grid: true,
        ticks: [1e-6, 1e-5, 1e-4, 1e-3, 1e-2], tickFormat: pctTick },
      y: { label: null, domain: [...new Set(rows.sort((a, b) => a["net.absrel_inv"] - b["net.absrel_inv"]).map(label))] },
      color: sizeColor(), symbol: { domain: ["ibims", "kitti"], legend: true },
      marks: [Plot.dot(rows, { x: "net.absrel_inv", y: label, stroke: "size", symbol: "dataset", r: 4.5, strokeWidth: 1.6, tip: true,
        channels: { pair: "pair", dataset: "dataset" } })] });
  },
  pareto(el) {
    // Whole-model (or whole-encoder) recipes on iBims-1, Core ML on the GPU. MLX ":all" adds only the focal estimator,
    // which does not touch the depth map, so it duplicates ":enc" and is left to the table.
    const rows = paretoRows("ibims");
    if (!rows.length) return null;
    const sizes = ["S", "B", "L", "H+"].filter((s) => rows.some((r) => r.sz === s));
    const band = (S.deployment_spread ?? []).filter((r) => r.dataset === "ibims").map((r) => ({ sz: sizeLabel(r.size), hi: r.absrel_inv_hi }))
      .filter((r) => sizes.includes(r.sz));
    const lo = Math.min(...rows.map((r) => r.absrel_inv), ...band.map((b) => b.hi)) / 1.6;
    const fams = FAMILIES.filter((f) => rows.some((r) => r.fam === f));
    const narrow = W(el) < 640;
    const facet = narrow ? "fy" : "fx";
    const tipCh = { recipe: "recipe", AbsRel: (r) => pctTick(r.absrel_inv), MiB: (r) => (r.package_bytes ? (r.package_bytes / 2 ** 20).toFixed(0) : "") };
    const dot = (data, filled) => Plot.dot(data, { [facet]: "sz", x: "bits", dx: (r) => FAM_DX[r.fam], y: "absrel_inv", r: 4.5, strokeWidth: 1.6,
      ...(filled ? { fill: "fam" } : { stroke: "fam" }), tip: true, channels: tipCh });
    return Plot.plot({ ...base(el, 0.5), ...(narrow ? { height: 60 + 190 * sizes.length, marginRight: 36 } : {}), marginLeft: 64, marginTop: 28,
      ...(narrow ? { fy: { domain: sizes, label: null, padding: 0.18 } } : { fx: { domain: sizes, label: null, axis: "top" } }),
      x: { domain: [4, 5, 6, 8], type: "point", label: "bits per weight", padding: 0.4 },
      y: { type: "log", label: "difference from FP32 (inverse-depth AbsRel, log)", labelAnchor: "center", grid: true,
        ticks: (narrow ? [1e-3, 1e-1, 10] : [1e-3, 1e-2, 1e-1, 1, 10, 100]).filter((t) => t >= lo / 2), tickFormat: pctTick,
        domain: [lo, Math.max(...rows.map((r) => r.absrel_inv)) * 1.2] },
      color: { domain: fams, range: fams.map((f) => FAM_COLOR[f]()), legend: true },
      marks: [Plot.frame({ stroke: css("--border") }), Plot.rectY(band, { [facet]: "sz", y1: lo, y2: "hi", fill: css("--good"), fillOpacity: 0.13 }),
              dot(rows.filter((r) => !r.encOnly), true), dot(rows.filter((r) => r.encOnly), false)] });
  },
  sensitivity(el) {
    // One component at 4-bit palettization (Core ML, GPU), the rest FP16; "everything" is pal4:all.
    const rows = (S.phase3_coreml ?? []).filter((r) => r.compute_units === "gpu" && r.dataset === "ibims" && r.absrel_inv > 0
      && /^pal4:/.test(r.recipe) && COMPONENTS[r.recipe.split(":")[1]]).map((r) => ({ ...r, comp: COMPONENTS[r.recipe.split(":")[1]], sz: sizeLabel(r.size) }));
    if (!rows.length) return null;
    const order = Object.values(COMPONENTS).filter((c) => rows.some((r) => r.comp === c));
    const narrow = W(el) < 640;
    return Plot.plot({ ...base(el, 0.5), height: 70 + 44 * order.length, marginLeft: narrow ? 172 : 190, marginRight: 28,
      x: { type: "log", label: "difference from FP32 (AbsRel, log)", grid: true, tickFormat: pctTick, ticks: (narrow ? [1e-2, 1, 100] : [1e-3, 1e-2, 1e-1, 1, 10])
          .filter((v) => v >= Math.min(...rows.map((r) => r.absrel_inv)) && v <= Math.max(...rows.map((r) => r.absrel_inv))) },
      y: { domain: order, label: null },
      color: { ...sizeColor(), domain: SIZES.filter((z) => rows.some((r) => r.size === z)) },
      marks: [Plot.ruleY(rows, Plot.groupY({ x1: "min", x2: "max" }, { y: "comp", x: "absrel_inv", stroke: css("--border") })),
              Plot.dot(rows, { x: "absrel_inv", y: "comp", fill: "size", r: 4.5, tip: true,
                channels: { recipe: "recipe", "MiB": (r) => (r.package_bytes / 2 ** 20).toFixed(0) } })] });
  },
  video(el) {
    // Median jitter over the Sintel scenes every size ran. Paths with non-finite output on some scenes are left to the table.
    const rows = (S.phase4_modes ?? []).filter((r) => r.kind === "sintel" && r.complete === 1 && r.jitter > 0)
      .map((r) => ({ ...r, label: VIDEO_MODES[r.mode] }));
    if (!rows.length) return null;
    const order = Object.values(VIDEO_MODES).filter((m) => rows.some((r) => r.label === m));
    return Plot.plot({ ...base(el, 0.4), height: 100 + 50 * order.length, marginLeft: W(el) < 640 ? 130 : 170,
      x: { label: "median jitter on Sintel (lower is steadier)", grid: true, zero: true, ticks: 5 },
      y: { domain: order, label: null }, color: sizeColor(),
      marks: [Plot.ruleY(rows, Plot.groupY({ x1: "min", x2: "max" }, { y: "label", x: "jitter", stroke: css("--border") })),
              Plot.dot(rows, { x: "jitter", y: "label", fill: "size", r: 4.5, fillOpacity: 0.8, tip: true,
                channels: { backend: "backend", device: "device", precision: "precision" } })] });
  },
};

const VIDEO_MODES = { frame: "One frame at a time", w4: "Rolling, 4 frames", w16: "Rolling, 16 frames", b16: "Buffered, 16 frames" };
const COMPONENTS = { patch: "Patch embedding", within: "Within-frame encoder blocks", cross: "Cross-frame encoder blocks",
  reassemble: "Decoder: reassemble", decoder: "Decoder: fusion", head: "Depth head", all: "Everything" };
const FAMILIES = ["Core ML linear", "Core ML palettized", "Core ML palettized, groups of 16", "MLX affine, groups of 64", "MLX affine, groups of 32"];
const FAM_COLOR = { "Core ML linear": () => css("--series-1"), "Core ML palettized": () => css("--series-2"),
  "Core ML palettized, groups of 16": () => css("--series-4"), "MLX affine, groups of 64": () => css("--series-3"), "MLX affine, groups of 32": () => css("--series-5") };
const FAM_DX = { "Core ML linear": -12, "Core ML palettized": -6, "Core ML palettized, groups of 16": 0, "MLX affine, groups of 64": 6, "MLX affine, groups of 32": 12 };
const famOf = (r) => r.backend === "mlx" ? (/g64/.test(r.recipe) ? "MLX affine, groups of 64" : "MLX affine, groups of 32")
  : r.recipe.startsWith("lin") ? "Core ML linear" : /^pal\d+g/.test(r.recipe) ? "Core ML palettized, groups of 16" : "Core ML palettized";
// Recipes that compress the whole model (Core ML) or every encoder Linear (MLX); "mx" (MLX's mxfp4) and W8A8 stay in the table.
function paretoRows(ds) {
  const cml = (S.phase3_coreml ?? []).filter((r) => r.compute_units === "gpu" && /^(lin8|lin4b32|pal\d+(g16)?):(all|enc)$/.test(r.recipe));
  const mlx = (S.phase3_mlx ?? []).filter((r) => /^w\dg\d+:enc$/.test(r.recipe));
  return [...cml, ...mlx].filter((r) => r.dataset === ds && r.absrel_inv > 0)
    .map((r) => ({ ...r, sz: sizeLabel(r.size), bits: bits(r.recipe), fam: famOf(r), encOnly: r.backend === "coreml" && r.recipe.endsWith(":enc") }));
}

function pctTick(v) {
  const p = 100 * v;
  return `${p >= 1 ? p.toFixed(0) : p.toPrecision(1)}%`;
}

function bits(recipe) {
  if (!recipe) return 16;
  const m = String(recipe).match(/(?:lin|pal|w)(\d+)/);
  return m ? +m[1] : 16;
}

function render() {
  for (const el of document.querySelectorAll("[data-chart]")) {
    const fn = renderers[el.dataset.chart];
    const node = fn ? fn(el) : null;
    el.replaceChildren(...(node ? [node] : []));
    const pending = document.querySelector(`[data-pending="${el.dataset.chart}"]`);
    if (pending) pending.hidden = Boolean(node);
    el.hidden = !node;
  }
}
render();
let t;
addEventListener("resize", () => { clearTimeout(t); t = setTimeout(render, 150); });
new MutationObserver(render).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });

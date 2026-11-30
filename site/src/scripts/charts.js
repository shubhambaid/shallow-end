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
  : r.backend === "mlx" ? (r.precision === "fp32" ? "MLX FP32" : "MLX fp16 or bf16")
  : ({ gpu: "Core ML GPU", ane: "Core ML Neural Engine", cpu: "Core ML CPU", all: "Core ML all units" })[r.compute_units] ?? r.compute_units;
const pathColor = (domain) => ({ domain, legend: true,
  range: domain.map((p) => ({ "PyTorch GPU FP32": css("--text"), "PyTorch GPU bf16": css("--series-4"), "Core ML GPU": css("--series-1"),
    "Core ML Neural Engine": css("--series-3"), "Core ML CPU": css("--series-2"), "PyTorch CPU FP32": css("--text-2"),
    "Core ML all units": css("--accent"), "MLX FP32": css("--series-5"), "MLX fp16 or bf16": css("--series-5") })[p]) });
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
    // MLX: only its reduced-precision base (fp16, bf16 where fp16 overflows), the variant that competes on speed.
    const all = S.phase1_bench ?? [];
    const mlxBase = (r) => r.precision === (all.some((x) => x.backend === "mlx" && x.size === r.size && x.precision === "fp16") ? "fp16" : "bf16");
    const rows = all.filter((r) => r.hw === "480x640" && r.median_ms > 0 && r.compute_units !== "all" && (r.backend !== "mlx" || mlxBase(r)))
      .map((r) => ({ ...r, path: pathOf(r), sz: sizeLabel(r.size) }));
    if (!rows.length) return null;
    const paths = [...PATHS, "PyTorch CPU FP32", "MLX fp16 or bf16"].filter((p) => rows.some((r) => r.path === p));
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
    const rows = [...(S.phase3_coreml ?? []), ...(S.phase3_mlx ?? [])].filter((r) => r.absrel_inv > 0 && r.dataset === "ibims");
    if (!rows.length) return null;
    const spread = (S.deployment_spread ?? []).filter((r) => r.dataset === "ibims");
    const hi = Math.max(...spread.map((r) => r.absrel_inv_hi), 1e-4);
    return Plot.plot({ ...base(el, 0.62),
      x: { label: "bits per weight (nominal recipe)", grid: true },
      y: { type: "log", label: "inverse-depth AbsRel vs FP32 reference (log)", grid: true, tickFormat: pctTick },
      color: sizeColor(), symbol: { domain: ["coreml", "mlx"], legend: true },
      marks: [Plot.rectY([{ y1: 1e-5, y2: hi }], { x1: 2, x2: 16.5, y1: "y1", y2: "y2", fill: css("--good"), fillOpacity: 0.12 }),
              Plot.text([{ x: 16.3, y: hi }], { x: "x", y: "y", text: () => "Apple's own full-precision paths", textAnchor: "end", dy: -6, fill: css("--good") }),
              Plot.dot(rows, { x: (r) => bits(r.recipe), y: "absrel_inv", stroke: "size", symbol: "backend", r: 4.5, strokeWidth: 1.6, tip: true,
                channels: { recipe: "recipe", units: "compute_units" } })] });
  },
};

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

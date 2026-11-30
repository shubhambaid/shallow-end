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

const renderers = {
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

// Client-side charts (Observable Plot). Data: src/data/site.json, built from ../results at build time.
import * as Plot from "@observablehq/plot";
import site from "../data/site.json";

const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const W = (el) => Math.max(300, el.clientWidth);
const base = (el, h = 0.6) => ({
  width: W(el), height: Math.round(Math.min(440, W(el) * h)), marginLeft: 64, marginBottom: 44, marginRight: 16,
  style: { background: "transparent", color: css("--text-2"), fontSize: "12px", fontFamily: css("--sans") },
});
const SIZES = ["S", "B", "L", "H"];
const sizeColor = () => ({ domain: SIZES, range: [css("--blue"), css("--green"), css("--orange"), css("--purple")], legend: true,
  tickFormat: (s) => (s === "H" ? "H+" : s) });
const S = site.summary ?? {};

// One ordered-dither pattern per theme colour, injected once; bands use fill: "url(#bayer-<name>)".
function ensurePatterns() {
  if (document.getElementById("bayer-defs")) return;
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("id", "bayer-defs"); svg.setAttribute("width", "0"); svg.setAttribute("height", "0");
  svg.style.position = "absolute";
  const defs = document.createElementNS(ns, "defs");
  for (const name of ["green", "gray", "blue", "orange"]) {
    const p = document.createElementNS(ns, "pattern");
    p.setAttribute("id", `bayer-${name}`); p.setAttribute("width", "4"); p.setAttribute("height", "4");
    p.setAttribute("patternUnits", "userSpaceOnUse");
    // Bayer 4x4 at roughly 40% coverage: thresholds 0, 8, 2, 10, 12, 4 of 16
    for (const [x, y] of [[0, 0], [2, 2], [2, 0], [0, 2], [1, 1], [3, 3]]) {
      const r = document.createElementNS(ns, "rect");
      r.setAttribute("x", x); r.setAttribute("y", y); r.setAttribute("width", "1"); r.setAttribute("height", "1");
      r.setAttribute("fill", `var(--${name})`); r.setAttribute("fill-opacity", "0.55");
      p.appendChild(r);
    }
    defs.appendChild(p);
  }
  svg.appendChild(defs);
  document.body.prepend(svg);
}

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
    ensurePatterns();
    const spread = (S.deployment_spread ?? []).filter((r) => r.dataset === "ibims");
    const hi = Math.max(...spread.map((r) => r.absrel_inv_hi), 1e-4);
    return Plot.plot({ ...base(el, 0.62),
      x: { label: "bits per weight (nominal recipe)", grid: true },
      y: { type: "log", label: "inverse-depth AbsRel vs FP32 reference (log)", grid: true, tickFormat: pctTick },
      color: sizeColor(), symbol: { domain: ["coreml", "mlx"], legend: true },
      marks: [Plot.rectY([{ y1: 1e-5, y2: hi }], { x1: 2, x2: 16.5, y1: "y1", y2: "y2", fill: "url(#bayer-green)" }),
              Plot.text([{ x: 16.3, y: hi }], { x: "x", y: "y", text: () => "Apple's own full-precision paths", textAnchor: "end", dy: -6, fill: css("--green") }),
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

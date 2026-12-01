// Every number in the page's prose is made here. n() renders it as
//   <span class="n" data-src='{"op":..,"fmt":..,"refs":[..]}' title="source">text</span>
// where each ref names a file under results/ and a row (CSV, by index) or a key path (JSON) and a column.
// scripts/check_site_numbers.py re-reads those files after the build, recomputes every span and fails the build if
// the text does not match, or if any digit in the prose is outside a span and not on its static allowlist.
// Rows and objects reach the page from build-data.mjs carrying __f (file, relative to results/) and, for CSV, __i.

export const FMT = {
  pct0: (v) => `${(100 * v).toFixed(0)}%`, pct1: (v) => `${(100 * v).toFixed(1)}%`, pct2: (v) => `${(100 * v).toFixed(2)}%`,
  pts0: (v) => (100 * v).toFixed(0), pts1: (v) => (100 * v).toFixed(1), pts2: (v) => (100 * v).toFixed(2),
  sci1: (v) => v.toExponential(1), f3: (v) => v.toFixed(3), f0: (v) => v.toFixed(0),
  mega: (v) => `${(v / 1e6).toFixed(0)}M`, mega1: (v) => `${(v / 1e6).toFixed(1)}M`, mib: (v) => `${(v / 2 ** 20).toFixed(0)} MiB`, ms: (v) => `${v.toFixed(0)} ms`,
  x: (v) => `${Math.round(v)}`, int: (v) => `${Math.round(v)}`,
};
const OPS = {
  v: (a) => a[0], max: (a) => Math.max(...a), min: (a) => Math.min(...a), diff: (a) => a[0] - a[1], ratio: (a) => a[0] / a[1],
  speedup: (a) => 1 - a[0] / a[1], count: (a) => a.length, share: (a) => a.slice(0, -1).reduce((x, y) => x + y, 0) / a[a.length - 1],
};

const esc = (s) => String(s).replace(/&/g, "&amp;").replace(/"/g, "&quot;").replace(/</g, "&lt;");

/** A CSV cell: row must come from site.json (it carries __f and __i). */
export function C(row, col) {
  if (!row || row.__f === undefined) throw new Error(`C(): row without source for ${col}`);
  const v = row[col];
  if (typeof v !== "number" || !isFinite(v)) throw new Error(`C(): ${row.__f} row ${row.__i} ${col} is not a number`);
  return { f: row.__f, i: row.__i, c: col, v };
}
/** A JSON value: obj is a file's content from site.json (it carries __f); path is a key list from the file root. */
export function J(obj, path) {
  if (!obj || obj.__f === undefined) throw new Error(`J(): object without source for ${path}`);
  const v = path.reduce((o, k) => (o == null ? undefined : o[k]), obj);
  if (typeof v !== "number" || !isFinite(v)) throw new Error(`J(): ${obj.__f} ${path.join(".")} is not a number`);
  return { f: obj.__f, p: path, v };
}
/** A row (or object) as a reference for op "count": its value is 1. */
export function R(row) {
  if (!row || row.__f === undefined) throw new Error("R(): row without source");
  return row.__i === undefined ? { f: row.__f, p: [], v: 1 } : { f: row.__f, i: row.__i, c: null, v: 1 };
}

const where = (r) => (r.i !== undefined ? `${r.f} row ${r.i + 2}${r.c ? ` ${r.c}` : ""}` : `${r.f} ${r.p.join(".")}`);

/** The rendered number as an HTML string. */
export function n(op, refs, fmt) {
  if (!OPS[op] || !FMT[fmt]) throw new Error(`n(): unknown op ${op} or format ${fmt}`);
  if (!refs.length) throw new Error("n(): no sources");
  const value = OPS[op](refs.map((r) => r.v));
  const text = FMT[fmt](value);
  const src = { op, fmt, refs: refs.map(({ v, ...r }) => r) };
  const title = `${op === "v" ? "" : `${op} of `}${refs.map(where).slice(0, 6).join("; ")}${refs.length > 6 ? `; and ${refs.length - 6} more` : ""}`;
  return `<span class="n" data-src="${esc(JSON.stringify(src))}" title="${esc(title)}">${text}</span>`;
}
/** Shorthand for one value. */
export const v1 = (ref, fmt) => n("v", [ref], fmt);

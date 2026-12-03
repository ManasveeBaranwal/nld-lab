// Interactive figures (Plotly), always on white: parameter plane, bifurcation diagrams, two-parameter
// diagram, basins, phase portraits, learning curves.
import { COLORS, baseLayout, plotConfig } from "./util.js";

const P = () => window.Plotly;
const plain = (sys, k) => (sys && sys.plain && sys.plain[k]) || k;
const LABEL = { "Bogdanov-Takens": "BT", Bautin: "GH", cusp: "CP", "zero-Hopf": "ZH", GH: "GH", BT: "BT", CP: "CP" };

function discrete(colors) {
  const n = colors.length;
  return colors.flatMap((c, i) => [[i / n, c], [(i + 1) / n, c]]);
}

export function regionColor(i, a = 0.5) { return hexA(COLORS.regions[i % 8], a); }
export const CODIM2_LABEL = LABEL;
function hexA(hex, a) {
  const n = parseInt(hex.slice(1), 16);
  return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${a})`;
}

// ------------------------------------------------------------------ the parameter plane (first look)
export function planePlot(div, look, sys, small = false, opts = {}) {
  const pl = look.plane || {};
  const mp = pl.map;
  if (!mp) { div.innerHTML = `<div class="h-full flex items-center justify-center text-[12px] text-[#6e7977]">no map</div>`; return; }
  const pair = pl.pair;
  const traces = [];
  const k = mp.legend.length;
  const cs = discrete(mp.legend.map((_, i) => hexA(COLORS.regions[i % 8], 0.32)));
  if (pair.length === 2) {
    traces.push({ type: "heatmap", x: mp.axes[0], y: mp.axes[1], z: mp.labels, zmin: -0.5, zmax: k - 0.5,
      colorscale: cs, showscale: false, hoverongaps: false,
      customdata: mp.labels.map((row) => row.map((v) => mp.legend[v])),
      hovertemplate: `${plain(sys, pair[0])} = %{x:.3g}<br>${plain(sys, pair[1])} = %{y:.3g}<br>%{customdata}<extra></extra>` });
    for (const [key, vals] of Object.entries(mp.curves || {})) {
      const fold = key.startsWith("fold");
      traces.push({ type: "contour", x: mp.axes[0], y: mp.axes[1], z: vals, showscale: false, hoverinfo: "skip",
        contours: { start: 0, end: 0, size: 1, coloring: "none" },
        line: { color: COLORS.ink, width: small ? 1.2 : 1.8, dash: fold ? "solid" : "dash" }, name: fold ? "fold / branch point" : "Hopf",
        showlegend: false });
    }
    if (!small && !opts.htmlLegend) {
      traces.push({ type: "scatter", x: [null], y: [null], mode: "lines", line: { color: COLORS.ink, width: 1.8 }, name: "fold / branch point" });
      traces.push({ type: "scatter", x: [null], y: [null], mode: "lines", line: { color: COLORS.ink, width: 1.8, dash: "dash" }, name: "Hopf" });
      mp.legend.forEach((lab, i) => traces.push({ type: "scatter", x: [null], y: [null], mode: "markers",
        marker: { size: 12, symbol: "square", color: hexA(COLORS.regions[i % 8], 0.5) }, name: `${lab} (${Math.round(100 * mp.fractions[i])}%)` }));
    }
    const cd = pl.codim2 || [];
    if (cd.length) traces.push({ type: "scatter", mode: small ? "markers" : "markers+text", x: cd.map((o) => o[pair[0]]), y: cd.map((o) => o[pair[1]]),
      text: cd.map((o) => LABEL[o.kind] || o.kind), textposition: "top right", textfont: { size: 12, color: COLORS.ink },
      marker: { size: small ? 7 : 10, color: COLORS.ink, line: { color: "#fff", width: 1.5 } }, name: "organising points",
      hovertemplate: cd.map((o) => `${o.kind}<br>${plain(sys, pair[0])} = ${(+o[pair[0]]).toPrecision(4)}<br>${plain(sys, pair[1])} = ${(+o[pair[1]]).toPrecision(4)}<extra></extra>`), showlegend: false });
    const v = sys.params;
    if (v && pair.every((p) => p in v)) traces.push({ type: "scatter", mode: "markers", x: [v[pair[0]]], y: [v[pair[1]]],
      marker: { size: small ? 8 : 11, color: "#fff", line: { color: COLORS.ink, width: 2 } }, name: "current values",
      hovertemplate: `current values<extra></extra>`, showlegend: !small && !opts.htmlLegend });
    const shapes = [];
    const rg = sys.param_ranges || {};
    if (!small && pair.every((p) => rg[p])) shapes.push({ type: "rect", x0: rg[pair[0]][0], x1: rg[pair[0]][1], y0: rg[pair[1]][0], y1: rg[pair[1]][1],
      line: { color: "#57606A", width: 1.2, dash: "dot" } });
    const layout = baseLayout({
      margin: small ? { l: 4, r: 4, t: 4, b: 4 } : { l: 58, r: 12, t: 12, b: 48 },
      xaxis: { ...baseLayout().xaxis, title: small ? undefined : { text: plain(sys, pair[0]) }, range: [mp.axes[0][0], mp.axes[0].at(-1)], visible: !small },
      yaxis: { ...baseLayout().yaxis, title: small ? undefined : { text: plain(sys, pair[1]) }, range: [mp.axes[1][0], mp.axes[1].at(-1)], visible: !small },
      showlegend: !small && !opts.htmlLegend, legend: { ...baseLayout().legend, x: 1.02, y: 1, xanchor: "left" }, shapes, dragmode: small ? false : "zoom",
    });
    P().react(div, traces, layout, { ...plotConfig, staticPlot: small, displayModeBar: small ? false : "hover" });
  } else {
    const x = mp.axes[0];
    const lab = mp.labels[0] && Array.isArray(mp.labels[0]) ? mp.labels[0] : mp.labels;
    traces.push({ type: "heatmap", x, y: [0, 1], z: [lab, lab], zmin: -0.5, zmax: k - 0.5, colorscale: cs, showscale: false,
      customdata: [lab.map((v) => mp.legend[v]), lab.map((v) => mp.legend[v])], hovertemplate: `${plain(sys, pair[0])} = %{x:.3g}<br>%{customdata}<extra></extra>` });
    const shapes = (look.critical || []).filter((c) => c.param === pair[0]).map((c) => ({ type: "line", x0: c.value, x1: c.value, y0: 0, y1: 1, line: { color: COLORS.ink, width: 1.6 } }));
    if (sys.params && pair[0] in sys.params) shapes.push({ type: "line", x0: sys.params[pair[0]], x1: sys.params[pair[0]], y0: 0, y1: 1, line: { color: "#57606A", width: 1.2, dash: "dot" } });
    if (!small) mp.legend.forEach((l, i) => traces.push({ type: "scatter", x: [null], y: [null], mode: "markers", marker: { size: 12, symbol: "square", color: hexA(COLORS.regions[i % 8], 0.5) }, name: `${l} (${Math.round(100 * mp.fractions[i])}%)` }));
    P().react(div, traces, baseLayout({ margin: small ? { l: 4, r: 4, t: 4, b: 4 } : { l: 30, r: 12, t: 10, b: 44 }, shapes,
      xaxis: { ...baseLayout().xaxis, title: small ? undefined : { text: plain(sys, pair[0]) }, visible: !small },
      yaxis: { visible: false, range: [0, 1] }, showlegend: !small, legend: { orientation: "h", y: -0.45 } }),
    { ...plotConfig, staticPlot: small, displayModeBar: small ? false : "hover" });
  }
}

// ------------------------------------------------------------------ one-parameter bifurcation diagram
export function diagramPlot(div, d, sys, coord = 0) {
  const traces = [];
  const seen = { s: false, u: false };
  for (const b of d.branches) {
    // split into stability segments
    let start = 0;
    for (let i = 1; i <= b.p.length; i++) {
      if (i === b.p.length || b.stable[i] !== b.stable[start]) {
        const st = b.stable[start];
        const end = Math.min(i + 1, b.p.length);
        traces.push({ type: "scatter", mode: "lines", x: b.p.slice(start, end), y: b.x.slice(start, end).map((r) => r[coord]),
          line: { color: COLORS.stable, width: st ? 2.4 : 1.7, dash: st ? "solid" : "dash" },
          name: st ? "stable equilibrium" : "unstable equilibrium", legendgroup: st ? "s" : "u", showlegend: !seen[st ? "s" : "u"],
          hovertemplate: `${plain(sys, d.param)} = %{x:.4g}<br>${plain(sys, sys.states[coord])} = %{y:.4g}<br>${st ? "stable" : "unstable"}<extra></extra>` });
        seen[st ? "s" : "u"] = true;
        start = i;
      }
    }
  }
  for (const stable of [true, false]) {
    const cs = d.cycles.filter((c) => c.stable === stable);
    if (!cs.length) continue;
    for (const [i, key] of ["xmax", "xmin"].entries())
      traces.push({ type: "scatter", mode: "lines+markers", x: cs.map((c) => c.p), y: cs.map((c) => c[key][coord]),
        line: { color: COLORS.cycle, width: stable ? 2 : 1.4, dash: stable ? "solid" : "dash" }, marker: { size: 4, color: stable ? COLORS.cycle : "#fff", line: { color: COLORS.cycle, width: 1 } },
        name: `${stable ? "stable" : "unstable"} limit cycle (max/min)`, legendgroup: `c${stable}`, showlegend: i === 0,
        customdata: cs.map((c) => c.period), hovertemplate: `${plain(sys, d.param)} = %{x:.4g}<br>${key === "xmax" ? "max" : "min"} = %{y:.4g}<br>period %{customdata:.3g}<extra></extra>` });
  }
  if (d.special.length) traces.push({ type: "scatter", mode: "markers+text", x: d.special.map((s) => s.p), y: d.special.map((s) => s.x[coord]),
    text: d.special.map((s) => s.kind === "H" ? `H${s.type ? ` (${String(s.type).slice(0, 3)})` : ""}` : s.kind), textposition: "top right",
    textfont: { size: 11, color: COLORS.ink }, marker: { size: 8, color: COLORS.ink, symbol: "square", line: { color: "#fff", width: 1 } },
    name: "bifurcation points", hovertemplate: d.special.map((s) => `${s.kind}${s.type ? " " + s.type : ""} at ${plain(sys, d.param)} = ${(+s.p).toPrecision(5)}${s.l1 != null ? `<br>l1 = ${(+s.l1).toPrecision(3)}` : ""}<extra></extra>`) });
  P().react(div, traces, baseLayout({ xaxis: { ...baseLayout().xaxis, title: { text: plain(sys, d.param) } },
    yaxis: { ...baseLayout().yaxis, title: { text: plain(sys, sys.states[coord]) } }, legend: { ...baseLayout().legend, orientation: "h", x: 0, y: -0.2, yanchor: "top", bgcolor: "rgba(0,0,0,0)", borderwidth: 0 }, margin: { l: 58, r: 18, t: 12, b: 96 } }), plotConfig);
}

export function twoParamPlot(div, t, sys) {
  const traces = [];
  const style = { hopf: [COLORS.ink, "dash", "Hopf curve"], fold: [COLORS.ink, "solid", "fold curve"], branch: ["#57606A", "dot", "branch points"] };
  for (const [k, c] of Object.entries(t.curves)) {
    const [col, dash, name] = style[k] || [COLORS.ink, "solid", k];
    traces.push({ type: "scatter", mode: "markers+lines", x: c.p1, y: c.p2, line: { color: col, dash, width: 1.8 }, marker: { size: 4, color: col }, name,
      hovertemplate: `${plain(sys, t.p1)} = %{x:.4g}<br>${plain(sys, t.p2)} = %{y:.4g}<extra>${name}</extra>` });
  }
  if (t.lpc) traces.push({ type: "scatter", mode: "lines+markers", x: t.lpc.p1, y: t.lpc.p2, line: { color: COLORS.cycle, width: 2 }, marker: { size: 4 }, name: "fold of cycles" });
  if (t.cyc_end) traces.push({ type: "scatter", mode: "lines+markers", x: t.cyc_end.p1, y: t.cyc_end.p2, line: { color: COLORS.cycle, width: 2, dash: "dot" }, marker: { size: 4, symbol: "x" }, name: "stable cycle ends (homoclinic loop)" });
  if (t.codim2.length) traces.push({ type: "scatter", mode: "markers+text", x: t.codim2.map((c) => c.p1), y: t.codim2.map((c) => c.p2), text: t.codim2.map((c) => c.kind),
    textposition: "top right", marker: { size: 10, color: COLORS.ink, line: { color: "#fff", width: 1.5 } }, name: "codimension-2 points" });
  P().react(div, traces, baseLayout({ xaxis: { ...baseLayout().xaxis, title: { text: plain(sys, t.p1) } }, yaxis: { ...baseLayout().yaxis, title: { text: plain(sys, t.p2) } } }), plotConfig);
}

export function basinsPlot(div, b, sys) {
  const k = b.attractors.length;
  // attractors, then "other" (orbits that settle on a cycle), then orbits that escape
  const colors = [...b.attractors.map((_, i) => hexA(COLORS.regions[i % 8], 0.55)), "#bfe3dc", "#f1ddd2"];
  const z = b.labels.map((row) => row.map((v) => (v < 0 ? k + 1 : v)));
  const traces = [];
  const two = z.length > 1;
  traces.push({ type: "heatmap", x: b.x, y: two ? b.y : [0, 1], z: two ? z : [z[0], z[0]], zmin: -0.5, zmax: k + 1.5,
    colorscale: discrete(colors), showscale: false,
    hovertemplate: two ? `${plain(sys, b.axes[0])} = %{x:.3g}<br>${plain(sys, b.axes[1])} = %{y:.3g}<br>basin %{z}<extra></extra>`
      : `${plain(sys, b.axes[0])} = %{x:.3g}<br>basin %{z}<extra></extra>` });
  b.attractors.forEach((a, i) => traces.push({ type: "scatter", mode: "markers", x: [a.x[0]], y: [two ? a.x[1] : 0.5],
    marker: { size: 11, symbol: a.kind === "cycle" ? "circle-open" : "x", color: COLORS.ink, line: { width: 2, color: COLORS.ink } },
    name: `${i}: ${a.kind} (${Math.round(100 * (b.fractions[String(i)] || 0))}%)` }));
  P().react(div, traces, baseLayout({ xaxis: { ...baseLayout().xaxis, title: { text: plain(sys, b.axes[0]) } },
    yaxis: { ...baseLayout().yaxis, title: { text: two ? plain(sys, b.axes[1]) : "" }, visible: two } }), plotConfig);
}

// ------------------------------------------------------------------ learning curves
export function curvesPlot(div, curves) {
  const kinds = [...new Set(Object.values(curves).map((c) => c.kind))];
  const traces = Object.entries(curves).map(([name, c]) => {
    const col = COLORS.series[kinds.indexOf(c.kind) % COLORS.series.length];
    return { type: "scatter", mode: "lines", x: c.epoch, y: c.val, name, line: { color: col, width: 1.6 }, opacity: 0.9,
      hovertemplate: `${name}<br>epoch %{x}<br>validation %{y:.3e}<extra></extra>` };
  });
  P().react(div, traces, baseLayout({ xaxis: { ...baseLayout().xaxis, title: { text: "epoch" } },
    yaxis: { ...baseLayout().yaxis, type: "log", title: { text: "validation error (normalised)" }, exponentformat: "power" } }), plotConfig);
}

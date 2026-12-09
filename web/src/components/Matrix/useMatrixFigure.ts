import { format as d3format } from 'd3-format';
import { useMemo } from 'react';
import type { Annotation, Data, HeatmapData, Layout, Shape } from 'plotly.js';
import { CELL, FAMILY_FULL_NAMES } from '../../data/constants';
import { colorscaleFor } from '../../data/colorscale';
import { metricConfig, TRAINING_TIME_CONFIG, type MetricConfig } from '../../data/metricConfig';
import {
  formatSnakeCaseLabel,
  groupBoundaries,
  groupLabels,
  orderedCases,
  orderedMethods,
  pivotValues,
  rowBestMethods,
} from '../../data/selectors';
import { exogenousOverlayShapes, extendedOverlayShapes, selectionShapes } from './overlayShapes';
import { getPlotTheme } from '../../theme/plotTheme';
import type { SelectionState } from '../../state/selectionReducer';
import type { ScoreRow } from '../../types/data';

export type TrainingTimeBreakdown = { fitSeconds: number | null; predictSeconds: number | null };

export type MatrixFigure = {
  data: Data[];
  layout: Partial<Layout>;
  rowOrder: string[];
  colOrder: string[];
  /** `${case_id}|${method}` -> fit/predict split, for the training-time overlay's hover
   * tooltip (see MatrixGraph). One entry per method's local (`!used_extended_history`)
   * row — fit_seconds/predict_seconds are duplicated identically across a row's metric
   * rows, so any one of them gives the same value. */
  trainingBreakdownOf: Map<string, TrainingTimeBreakdown>;
  /** `${case_id}|${method}` -> lines for the cell's hover tooltip: its 95% interval and
   * how it compares with the best cell in the current view. Empty while the training-time
   * overlay is held, and for a cell with no interval. */
  intervalLinesOf: Map<string, string[]>;
};

/** How a cell is named in `tied_with` / `incomparable_with`. Mirrors `cell_name` in
 * src/tsforecastbench/bench/eval/intervals.py. */
export function cellName(row: ScoreRow): string {
  return row.used_extended_history ? `${row.method}|extended` : row.method;
}

/** A cell's name as the tooltip shows it. */
function cellLabel(row: ScoreRow): string {
  return row.used_extended_history ? `${row.method}, extended history` : row.method;
}

export type Standing = 'best' | 'tied' | 'worse' | 'unknown';

/** How `row` compares with `best`, the best cell in the current view. 'unknown' when the
 * cell has no tie lists or was forecast from other starts than the best. */
export function standingAgainst(row: ScoreRow, best: ScoreRow | undefined): Standing {
  if (best === undefined) return 'unknown';
  if (row === best) return 'best';
  const name = cellName(best);
  if (row.tied_with == null || row.incomparable_with?.includes(name)) return 'unknown';
  return row.tied_with.includes(name) ? 'tied' : 'worse';
}

function intervalLines(
  row: ScoreRow,
  standing: Standing,
  best: ScoreRow | undefined,
  show: (v: number) => string,
): string[] {
  const { ci_low: lo, ci_high: hi } = row;
  if (lo == null || hi == null || !Number.isFinite(lo) || !Number.isFinite(hi)) return [];
  const lines = [`95% interval: ${show(lo)} to ${show(hi)}`];
  if (standing === 'best') lines.push('Best in this view');
  else if (standing === 'tied')
    lines.push(`Cannot be told apart from ${cellLabel(best!)} (best in this view)`);
  else if (standing === 'worse') lines.push(`Worse than ${cellLabel(best!)} (best in this view)`);
  return lines;
}

/** Round-number seconds ticks (0, 1, 10, 100, ...) up to the first one at or past
 * `maxSeconds`, positioned in the same log10(seconds + 1) space the training-time
 * overlay colors cells in — so the colorbar reads in real seconds despite the
 * underlying color mapping being log-scaled to cope with training time's heavy tail.
 * Unitless (no "s" suffix): the colorbar's "Time per<br>forecast<br>[s]" title already
 * carries the unit. */
function trainingTimeColorTicks(maxSeconds: number): { tickvals: number[]; ticktext: string[] } {
  const candidates = [0, 1, 10, 100, 1000, 10000, 100000];
  const ticks: number[] = [];
  for (const t of candidates) {
    ticks.push(t);
    if (t > maxSeconds) break;
  }
  return { tickvals: ticks.map((t) => Math.log10(t + 1)), ticktext: ticks.map((t) => `${t}`) };
}

/** 1-2-5 log-spaced ticks across [min, max] (raw, unscaled values), displayed at `scale`
 * (matching how cell text is scaled — see metricConfig.ts's `scale`). Unlike cell text's
 * fixed decimal count, tick labels drop decimals entirely once the displayed value passes
 * 1, so a heavy-tailed range doesn't force needless ticks like "1000.00"/"2000.00" — e.g.
 * for MAE (scale 1) this yields ...0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, ..., 500, 1000. Used for
 * metrics whose color (not cell text) pivots on log10(value) — see `colorScale: 'log'` in
 * metricConfig.ts. */
function niceLogTicks(
  min: number,
  max: number,
  scale: number,
): { tickvals: number[]; ticktext: string[] } {
  if (!(min > 0) || !(max > 0) || min >= max) return { tickvals: [], ticktext: [] };
  const lo = Math.floor(Math.log10(min));
  const hi = Math.ceil(Math.log10(max));
  const scaleExp = Math.round(Math.log10(scale));
  const tickvals: number[] = [];
  const ticktext: string[] = [];
  // A tolerance guards the boundary check: `m * 10 ** e` and `min`/`max` are computed via
  // different floating-point paths (exponentiation vs. a data min/max), so a candidate that
  // is mathematically exactly `min` can come out a hair below it and get skipped.
  const tolerance = 1e-9;
  for (let e = lo; e <= hi; e++) {
    for (const m of [1, 2, 5]) {
      const v = m * 10 ** e;
      if (v < min * (1 - tolerance) || v > max * (1 + tolerance)) continue;
      const displayExp = e + scaleExp;
      const decimals = Math.max(0, -displayExp);
      tickvals.push(Math.log10(v));
      ticktext.push((m * 10 ** displayExp).toFixed(decimals));
    }
  }
  return { tickvals, ticktext };
}

/** Colorbar title: "Skill<br>vs<br>X" for Skill_vs_X metrics (narrower than the full metric
 * name), otherwise "MetricName<br>[unit]". Plotly text only breaks on `<br>`, not `\n`. */
function colorbarTitle(metric: string, cfg: MetricConfig): string {
  if (metric.startsWith('Skill_vs_')) {
    return `Skill<br>vs<br>${metric.slice('Skill_vs_'.length)}`;
  }
  return `${metric}<br>[${cfg.unit}]`;
}

/** Builds the case x method heatmap figure for one metric. `rows` must be filtered only by
 * metric/case-eligibility/family (matching app/app.py's `df_metric`) — NOT by
 * `used_extended_history`, since the extended-history rows a case may have are exactly
 * what `showExtended` swaps in. Port of app/app.py's `render_matrix`. */
export function useMatrixFigure(
  rows: ScoreRow[],
  metric: string,
  selection: SelectionState,
  showExtended: boolean,
  showExo: boolean,
  showTrainingTime: boolean,
  isDark: boolean = false,
): MatrixFigure | null {
  return useMemo(() => {
    if (!metric || rows.length === 0) return null;
    const pt = getPlotTheme(isDark);

    // When the training-time overlay is held, every cell pivots on fit_seconds +
    // predict_seconds instead of `value` — including the showExtended/showExo swap-in cells
    // below — so the whole matrix temporarily shows the cost to produce one forecast
    // instead of the selected metric's score. See TRAINING_TIME_CONFIG's doc comment for
    // why this is a sum of two already-per-origin-averaged fields, not a raw total.
    const valueOf = showTrainingTime
      ? (r: ScoreRow) => (r.fit_seconds ?? 0) + (r.predict_seconds ?? 0)
      : (r: ScoreRow) => r.value;

    const dfLocal = rows.filter((r) => !r.used_extended_history);
    const rowOrder = orderedCases(dfLocal);
    const colOrder = orderedMethods(dfLocal);
    if (rowOrder.length === 0 || colOrder.length === 0) return null;

    const values = pivotValues(dfLocal, rowOrder, colOrder, valueOf);
    const cfg = showTrainingTime ? TRAINING_TIME_CONFIG : metricConfig(metric);
    const fmt = d3format(cfg.format);

    // The row each cell shows, kept in step with the swaps below, so its interval and its
    // standing against the best describe the number on screen.
    const shownRowOf = new Map<string, ScoreRow>();
    for (const row of dfLocal) shownRowOf.set(`${row.case_id}|${row.method}`, row);

    const domainOf = new Map<string, string>();
    const familyOf = new Map<string, string>();
    const trainingBreakdownOf = new Map<string, TrainingTimeBreakdown>();
    for (const row of dfLocal) {
      domainOf.set(row.case_id, row.domain);
      familyOf.set(row.method, row.family);
      trainingBreakdownOf.set(`${row.case_id}|${row.method}`, {
        fitSeconds: row.fit_seconds,
        predictSeconds: row.predict_seconds,
      });
    }

    // Every method has a `used_extended_history=false` ("local") row on the shared
    // curated span, plotted by default. `pools_segments` methods additionally get a
    // `used_extended_history=true` row wherever the case has real history beyond the
    // curated span. When `showExtended` is on, those cells are swapped in for the local
    // score and marked with a corner triangle — they're fit on more data than the rest
    // of the row and aren't directly comparable.
    let extendedOverlayCells: Array<[string, string]> = [];
    const extendedRowOf = new Map<string, ScoreRow>();
    if (showExtended) {
      for (const row of rows) {
        if (!row.used_extended_history) continue;
        extendedRowOf.set(`${row.case_id}|${row.method}`, row);
        const r = rowOrder.indexOf(row.case_id);
        const c = colOrder.indexOf(row.method);
        const v = valueOf(row);
        if (r === -1 || c === -1 || v === null) continue;
        values[r]![c] = v;
        shownRowOf.set(`${row.case_id}|${row.method}`, row);
        extendedOverlayCells.push([row.case_id, row.method]);
      }
    }

    // A method with an exogenous-aware sibling (e.g. "LightGBM" / "LightGBM+exo") is
    // shown as a single column. When `showExo` is on, cases with real exogenous data
    // (case_exo_tier != "none") get that sibling's score swapped in and marked with a
    // teal corner. Port of app/app.py's `show_exo` branch (render_matrix lines 275-293).
    //
    // This runs after the `showExtended` block and writes the same cells, so with both
    // toggles on it has to pick the sibling's extended-history row itself — reading only
    // `dfLocal` here would silently undo the swap above and leave the pink triangle
    // claiming a full-history value the cell isn't showing. Where the sibling has no
    // extended row, the local one is used and that cell's pink marker is dropped.
    const exoOverlayCells: Array<[string, string]> = [];
    const exoCellsWithoutExtended = new Set<string>();
    if (showExo) {
      const localMethods = new Set(dfLocal.map((r) => r.method));
      const exoPairs = new Map(
        colOrder
          .filter((m) => localMethods.has(`${m}+exo`))
          .map((m): [string, string] => [m, `${m}+exo`]),
      );
      if (exoPairs.size > 0) {
        const tierOf = new Map<string, string>();
        for (const row of rows) tierOf.set(row.case_id, row.case_exo_tier);
        const exoMethodNames = new Set(exoPairs.values());
        for (const row of dfLocal) {
          if (!exoMethodNames.has(row.method)) continue;
          const base = row.method.slice(0, -'+exo'.length);
          const r = rowOrder.indexOf(row.case_id);
          const c = colOrder.indexOf(base);
          const extRow = extendedRowOf.get(`${row.case_id}|${row.method}`);
          const extValue = extRow ? valueOf(extRow) : null;
          const v = extValue ?? valueOf(row);
          if (r === -1 || c === -1 || v === null) continue;
          if ((tierOf.get(row.case_id) ?? 'none') === 'none') continue;
          values[r]![c] = v;
          shownRowOf.set(`${row.case_id}|${base}`, extValue !== null ? extRow! : row);
          exoOverlayCells.push([row.case_id, base]);
          if (extValue === null) exoCellsWithoutExtended.add(`${row.case_id}|${base}`);
        }
      }
    }
    if (exoCellsWithoutExtended.size > 0) {
      extendedOverlayCells = extendedOverlayCells.filter(
        ([caseId, method]) => !exoCellsWithoutExtended.has(`${caseId}|${method}`),
      );
    }

    // Training time is heavy-tailed (most methods are fast, a few much slower), so cell
    // color pivots on log10(seconds + 1) rather than the raw seconds `values` used for
    // cell text/ranking below — a linear scale would leave almost every cell looking
    // identical. The colorbar ticks further down relabel this log space back to real
    // seconds. Several metrics (MAE/RMSE/MAPE/sMAPE) are heavy-tailed the same way —
    // `colorScale: 'log'` in metricConfig.ts opts them into an analogous log10(value) color
    // mapping (floored at the smallest positive value present, so an exact 0 doesn't map to
    // -Infinity).
    const isLogScale = !showTrainingTime && cfg.colorScale === 'log';
    const positiveValues = values.flat().filter((v) => Number.isFinite(v) && v > 0);
    const logFloor = positiveValues.length ? Math.min(...positiveValues) : Number.EPSILON;
    const logMax = positiveValues.length ? Math.max(...positiveValues) : 1;
    const colorZ = showTrainingTime
      ? values.map((row) => row.map((v) => (Number.isNaN(v) ? NaN : Math.log10(v + 1))))
      : isLogScale
        ? values.map((row) =>
            row.map((v) => (Number.isNaN(v) ? NaN : Math.log10(Math.max(v, logFloor)))),
          )
        : values;

    // Greys runs from white (t=0) to black (t=1), same as Plotly's own zmin/zmax mapping
    // (cfg.center is null for every Greys-cmap config today, so Plotly auto-ranges to this
    // same colorZ min/max) — once a cell's background crosses mid-grey, default dark
    // annotation text stops being readable and needs to switch to a light color instead.
    const isGreyscale = cfg.cmap === 'Greys';
    const finiteColorZ = colorZ.flat().filter((v) => Number.isFinite(v));
    const colorZMin = finiteColorZ.length ? Math.min(...finiteColorZ) : 0;
    const colorZMax = finiteColorZ.length ? Math.max(...finiteColorZ) : 1;

    // No "s" suffix on training-time cells: the colorbar title already labels the unit.
    // `scale` lets a metric's cell text be a plain number (e.g. MAPE's `12`) while the unit
    // itself (e.g. "%") is stated once, on the colorbar, instead of repeated in every cell.
    const scale = cfg.scale ?? 1;
    const text = values.map((rowValues) =>
      rowValues.map((v) => (Number.isNaN(v) ? '—' : fmt(v * scale))),
    );
    // The overlay is a quick glance at timing, not a ranking — skip the fastest-method
    // bolding that normally highlights the best-scoring method per row.
    const bestOfRow = showTrainingTime
      ? new Map<string, string>()
      : rowBestMethods(rowOrder, colOrder, values, cfg.lowerIsBetter);

    // The best cell of each row, as shown: the same cell that is bolded, so the ties and
    // the tooltips compare against what is on screen (checkboxes and family filter included).
    const bestShownOf = new Map<string, ScoreRow | undefined>();
    for (const [caseId, method] of bestOfRow) {
      bestShownOf.set(caseId, shownRowOf.get(`${caseId}|${method}`));
    }

    const intervalLinesOf = new Map<string, string[]>();
    const standingOf = new Map<string, Standing>();
    if (!showTrainingTime) {
      for (const [key, row] of shownRowOf) {
        const best = bestShownOf.get(row.case_id);
        const standing = standingAgainst(row, best);
        standingOf.set(key, standing);
        const lines = intervalLines(row, standing, best, (v) => fmt(v * scale));
        if (lines.length) intervalLinesOf.set(key, lines);
      }
    }

    const annotations: Partial<Annotation>[] = [];
    rowOrder.forEach((caseId, r) => {
      const bestMethod = bestOfRow.get(caseId);
      colOrder.forEach((method, c) => {
        const isBest = method === bestMethod;
        // A cell that cannot be told apart from the best is bold too, at the normal size.
        const isTied = standingOf.get(`${caseId}|${method}`) === 'tied';
        const cellText = text[r]![c]!;
        const t =
          isGreyscale && colorZMax > colorZMin
            ? (colorZ[r]![c]! - colorZMin) / (colorZMax - colorZMin)
            : NaN;
        const isDarkCell = Number.isFinite(t) && t > 0.5;
        annotations.push({
          x: method,
          y: caseId,
          xref: 'x',
          yref: 'y',
          text: isBest || isTied ? `<b>${cellText}</b>` : cellText,
          showarrow: false,
          // Explicit black/light split (not `undefined`) so this stays keyed only to the
          // cell's own color, independent of layout.font.color (the page-theme label color).
          font: { size: isBest ? 13 : 10, color: isDarkCell ? '#f5f5f5' : '#000000' },
        });
      });
    });

    const nRows = rowOrder.length;
    const nCols = colOrder.length;
    const boundaryLine = { color: pt.boundaryLineColor, width: 4 };
    const shapes: Partial<Shape>[] = [
      ...groupBoundaries(rowOrder, domainOf).map((y): Partial<Shape> => ({
        type: 'line',
        x0: -0.5,
        x1: nCols - 0.5,
        y0: y,
        y1: y,
        line: boundaryLine,
      })),
      ...groupBoundaries(colOrder, familyOf).map((x): Partial<Shape> => ({
        type: 'line',
        x0: x,
        x1: x,
        y0: -0.5,
        y1: nRows - 0.5,
        line: boundaryLine,
      })),
      ...extendedOverlayShapes(extendedOverlayCells, rowOrder, colOrder),
      ...exogenousOverlayShapes(exoOverlayCells, rowOrder, colOrder),
      ...selectionShapes(selection, rowOrder, colOrder),
    ];

    for (const [pos, label] of groupLabels(colOrder, familyOf)) {
      annotations.push({
        x: pos,
        y: -0.5,
        xref: 'x',
        yref: 'y',
        yanchor: 'bottom',
        yshift: 6,
        text: `<b>${(FAMILY_FULL_NAMES[label] ?? formatSnakeCaseLabel(label)).replace(' ', '<br>')}</b>`,
        showarrow: false,
        font: { size: 13, color: pt.labelText },
      });
    }
    for (const [pos, label] of groupLabels(rowOrder, domainOf)) {
      annotations.push({
        x: -0.5,
        y: pos,
        xref: 'x',
        yref: 'y',
        xanchor: 'right',
        xshift: -6,
        align: 'right',
        text: `<b>${formatSnakeCaseLabel(label, '<br>')}</b>`,
        showarrow: false,
        font: { size: 13, color: pt.labelText },
      });
    }

    // Axis super-titles, both anchored to the same point — the top-left cell's left edge —
    // and growing in opposite directions from it. "Methods" is left-aligned there and flows
    // right, into the matrix. "Cases" is right-aligned at that same point (same xshift: -6 as
    // the domain row labels above, so it lines up with them exactly) and flows left, landing
    // directly above the domain row labels rather than over the grid itself.
    annotations.push({
      x: -0.5,
      y: -0.5,
      xref: 'x',
      yref: 'y',
      xanchor: 'left',
      yanchor: 'bottom',
      yshift: 52,
      text: 'Methods',
      showarrow: false,
      opacity: 0.85,
      font: { size: 16, color: pt.labelText },
    });
    annotations.push({
      x: -0.5,
      y: -0.5,
      xref: 'x',
      yref: 'y',
      xanchor: 'right',
      xshift: -6,
      yanchor: 'bottom',
      yshift: 30,
      text: 'Cases',
      showarrow: false,
      opacity: 0.85,
      font: { size: 16, color: pt.labelText },
    });

    // @types/plotly.js is missing `zmid` (a real, documented plotly.js heatmap option —
    // just absent from this package's typings), hence the inline extension below.
    const heatmap: Partial<HeatmapData> = {
      type: 'heatmap',
      z: colorZ,
      x: colOrder,
      y: rowOrder,
      colorscale: colorscaleFor(cfg),
      // Native per-cell hover is off; MatrixGraph draws its own row/column tooltip
      // overlay instead (see HoverTooltips), matching app/app.py's clientside callback.
      hoverinfo: 'none',
      colorbar: {
        // "Time per<br>forecast<br>[s]" is no wider than colorbarTitle()'s longest line
        // ("[target unit]"), so it still fits within margin.r below (see the
        // margin.autoexpand note further down for why that matters).
        title: {
          text: showTrainingTime ? 'Time per<br>forecast<br>[s]' : colorbarTitle(metric, cfg),
        },
        len: 0.6,
        thickness: 16,
        x: 1.0,
        xanchor: 'left',
        ...(showTrainingTime
          ? {
              tickmode: 'array' as const,
              ...trainingTimeColorTicks(
                values.flat().reduce((m, v) => (Number.isFinite(v) ? Math.max(m, v) : m), 0),
              ),
            }
          : isLogScale
            ? {
                tickmode: 'array' as const,
                ...niceLogTicks(logFloor, logMax, scale),
              }
            : {}),
      },
    };
    if (cfg.center !== null) {
      const finite = values.flat().filter((v) => Number.isFinite(v));
      const dataLo = finite.length ? Math.min(...finite) : cfg.center;
      const dataHi = finite.length ? Math.max(...finite) : cfg.center;
      // vlo/vhi cap the colour scale against a single catastrophic outlier — they're
      // not a fixed range. Shrink to whatever's actually on screen (so filtering
      // methods/domains re-derives contrast) but still saturate an outlier beyond the
      // cap to the edge colour rather than letting it wash out the rest of the view.
      const lo =
        cfg.vlo !== undefined && cfg.vhi !== undefined
          ? Math.min(Math.max(dataLo, cfg.vlo), cfg.vhi)
          : (cfg.vlo ?? dataLo);
      const hi =
        cfg.vlo !== undefined && cfg.vhi !== undefined
          ? Math.max(Math.min(dataHi, cfg.vhi), cfg.vlo)
          : (cfg.vhi ?? dataHi);
      heatmap.zmin = Math.min(lo, cfg.center);
      heatmap.zmax = Math.max(hi, cfg.center);
      heatmap.zmid = cfg.center;
    }

    // @types/plotly.js is missing `margin.autoexpand` (a real, documented plotly.js
    // option — just absent from this package's typings, like `zmid` above). Without it,
    // Plotly lets a wide colorbar title grow past this fixed margin, silently shrinking
    // the plot area within the figure's fixed width/height — which is what made the
    // training-time overlay's grid look narrower than the normal metric view. Disabling
    // it guarantees the heatmap cells occupy exactly the same pixels either way. `r` is
    // sized to fit the colorbar title's widest possible second line ("[target unit]"),
    // left-anchored at the colorbar's own x — a plain 80px clipped it mid-word.
    const margin: NonNullable<Layout['margin']> = {
      // l fits the domain row labels (now horizontal, up to two lines) and the "Cases"
      // super-title, both of which spill left past the plot's own edge. t includes room for
      // "Methods"/"Cases" stacked above the family group labels.
      l: 100,
      t: 96,
      r: 120,
      b: 80,
      autoexpand: false,
    };

    const layout: Partial<Layout> = {
      annotations,
      shapes,
      // Both derived from the margin object itself (not separate constants) so they can
      // never drift out of sync with it — the heatmap's pixel area is exactly
      // width - (margin.l + margin.r) by height - (margin.t + margin.b). A fixed
      // MATRIX_MARGIN constant here previously fell out of sync with margin.t/margin.b
      // (after the axis super-titles grew margin.t), silently shrinking the plot area for
      // short matrices (e.g. NSE/KGE's 3-row view) enough to push the heatmap off-canvas.
      height: CELL * nRows + (margin.t ?? 0) + (margin.b ?? 0),
      width: CELL * nCols + (margin.l ?? 0) + (margin.r ?? 0),
      margin,
      paper_bgcolor: pt.paperBg,
      plot_bgcolor: pt.plotBg,
      font: { color: pt.labelText },
      dragmode: false,
      xaxis: {
        side: 'bottom',
        tickangle: -35,
        constrain: 'domain',
        fixedrange: true,
        showticklabels: false,
        showgrid: false,
        ticks: '',
      },
      yaxis: {
        autorange: 'reversed',
        scaleanchor: 'x',
        scaleratio: 1,
        fixedrange: true,
        showticklabels: false,
        showgrid: false,
        ticks: '',
      },
    };

    return {
      data: [heatmap as Data],
      layout,
      rowOrder,
      colOrder,
      trainingBreakdownOf,
      intervalLinesOf,
    };
  }, [rows, metric, selection, showExtended, showExo, showTrainingTime, isDark]);
}

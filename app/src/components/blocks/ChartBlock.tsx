import { useMemo, useState, type JSX, type KeyboardEvent } from 'react';
import type {
  ChartBlock as ChartBlockData,
  ChartSeriesStyle,
} from '../../schema';
import { InlineRenderer } from '../InlineRenderer';
import type { BlockRenderContext } from './types';

export interface ChartBlockProps {
  block: ChartBlockData;
  context: BlockRenderContext;
}

const VIEW_WIDTH = 680;
const VIEW_HEIGHT = 340;
const MARGIN_TOP = 24;
const MARGIN_RIGHT = 24;
const MARGIN_BOTTOM = 54;
const PLOT_H = VIEW_HEIGHT - MARGIN_TOP - MARGIN_BOTTOM;

const SERIES_COLORS = [
  'var(--chart-1)',
  'var(--chart-2)',
  'var(--chart-3)',
  'var(--chart-4)',
  'var(--chart-5)',
  'var(--chart-6)',
] as const;

const DASH_MAP: Record<ChartSeriesStyle, string | undefined> = {
  solid: undefined,
  dashed: '7 4',
  dotted: '2 4',
};

const NUMBER_FORMATTER = new Intl.NumberFormat('pt-BR', {
  maximumFractionDigits: 2,
});

const SMALL_NUMBER_FORMATTER = new Intl.NumberFormat('pt-BR', {
  maximumFractionDigits: 3,
});

const SCI_MANTISSA_FORMATTER = new Intl.NumberFormat('pt-BR', {
  minimumFractionDigits: 1,
  maximumFractionDigits: 2,
});

const LOG_SUBTICK_MANTISSA_FORMATTER = new Intl.NumberFormat('pt-BR', {
  maximumFractionDigits: 1,
});

const SUPERSCRIPT_MAP: Record<string, string> = {
  '-': '⁻',
  '0': '⁰',
  '1': '¹',
  '2': '²',
  '3': '³',
  '4': '⁴',
  '5': '⁵',
  '6': '⁶',
  '7': '⁷',
  '8': '⁸',
  '9': '⁹',
};

function toSuperscript(exp: number): string {
  return String(exp)
    .split('')
    .map((ch) => SUPERSCRIPT_MAP[ch] ?? ch)
    .join('');
}

function formatNumber(val: number, options?: { isLogTick?: boolean }): string {
  if (!Number.isFinite(val)) {
    return '—';
  }
  if (val === 0) {
    return '0';
  }

  const isLogTick = options?.isLogTick ?? false;
  const absVal = Math.abs(val);

  if (isLogTick) {
    let exp = Math.floor(Math.log10(absVal));
    let mantissa = Number((val / 10 ** exp).toPrecision(6));
    if (Math.abs(mantissa) >= 10) {
      mantissa /= 10;
      exp += 1;
    }
    const isPurePowerOfTen = Math.abs(Math.abs(mantissa) - 1) < 1e-5;
    if (isPurePowerOfTen && (exp <= -2 || exp >= 4)) {
      return `${val < 0 ? '−' : ''}10${toSuperscript(exp)}`;
    }
    if (absVal < 0.01 || absVal >= 1e5) {
      const mStr = LOG_SUBTICK_MANTISSA_FORMATTER.format(mantissa);
      return `${mStr}×10${toSuperscript(exp)}`;
    }
  }

  if (absVal < 0.01 || absVal >= 1e5) {
    let exp = Math.floor(Math.log10(absVal));
    let mantissa = Number((val / 10 ** exp).toFixed(2));
    if (Math.abs(mantissa) >= 10) {
      mantissa = Number((mantissa / 10).toFixed(2));
      exp += 1;
    }
    const mStr = SCI_MANTISSA_FORMATTER.format(mantissa);
    return `${mStr}×10${toSuperscript(exp)}`;
  }

  if (absVal < 0.1) {
    return SMALL_NUMBER_FORMATTER.format(val);
  }
  return NUMBER_FORMATTER.format(val);
}

function formatValue(val: number, unit?: string): string {
  const formatted = formatNumber(val);
  return unit ? `${formatted} ${unit}` : formatted;
}

function formatTickValue(val: number, unit: string | undefined, isLog: boolean): string {
  const formatted = formatNumber(val, { isLogTick: isLog });
  return unit ? `${formatted} ${unit}` : formatted;
}

function truncateXLabel(label: string, maxChars: number): string {
  if (label.length <= maxChars) {
    return label;
  }
  return `${label.slice(0, Math.max(1, maxChars - 1)).trimEnd()}…`;
}

function niceNumber(range: number, round: boolean): number {
  if (range <= 0 || !Number.isFinite(range)) {
    return 1;
  }
  const exponent = Math.floor(Math.log10(range));
  const fraction = range / 10 ** exponent;
  let niceFraction: number;

  if (round) {
    if (fraction < 1.5) {
      niceFraction = 1;
    } else if (fraction < 3) {
      niceFraction = 2;
    } else if (fraction < 7) {
      niceFraction = 5;
    } else {
      niceFraction = 10;
    }
  } else {
    if (fraction <= 1) {
      niceFraction = 1;
    } else if (fraction <= 2) {
      niceFraction = 2;
    } else if (fraction <= 5) {
      niceFraction = 5;
    } else {
      niceFraction = 10;
    }
  }

  return niceFraction * 10 ** exponent;
}

interface ComputedYScale {
  isLog: boolean;
  domainMin: number;
  domainMax: number;
  logMin: number;
  logMax: number;
  ticks: number[];
}

function computeLogYScale(block: ChartBlockData): ComputedYScale {
  const positiveValues: number[] = [];

  for (const series of block.series) {
    for (const val of series.values) {
      if (val !== null && Number.isFinite(val) && val > 0) {
        positiveValues.push(val);
      }
    }
  }

  if (block.annotations) {
    for (const ann of block.annotations) {
      if (ann.axis === 'y' && typeof ann.at === 'number' && Number.isFinite(ann.at) && ann.at > 0) {
        positiveValues.push(ann.at);
      }
    }
  }

  const safeYMin =
    block.y_min !== undefined && Number.isFinite(block.y_min) && block.y_min > 0
      ? block.y_min
      : undefined;
  const safeYMax =
    block.y_max !== undefined && Number.isFinite(block.y_max) && block.y_max > 0
      ? block.y_max
      : undefined;

  let dataMin = positiveValues.length > 0 ? Math.min(...positiveValues) : 1;
  let dataMax = positiveValues.length > 0 ? Math.max(...positiveValues) : 10;

  if (dataMin === dataMax) {
    const exp = Math.floor(Math.log10(dataMin));
    dataMin = 10 ** (exp - 1);
    dataMax = 10 ** (exp + 1);
  }

  const rawMin = safeYMin ?? dataMin;
  const rawMax = safeYMax ?? dataMax;

  let logMin =
    safeYMin !== undefined ? Math.log10(rawMin) : Math.floor(Math.log10(rawMin));
  let logMax =
    safeYMax !== undefined ? Math.log10(rawMax) : Math.ceil(Math.log10(rawMax));

  if (!Number.isFinite(logMin) || !Number.isFinite(logMax)) {
    logMin = 0;
    logMax = 1;
  }

  if (logMax <= logMin) {
    logMax = logMin + 1;
  }

  const span = logMax - logMin;
  const minExp = Math.floor(logMin);
  const maxExp = Math.ceil(logMax);
  const ticks: number[] = [];

  if (span < 2) {
    const multipliers = [1, 2, 5];
    for (let exp = minExp; exp <= maxExp; exp += 1) {
      for (const m of multipliers) {
        const val = Number((m * 10 ** exp).toPrecision(10));
        const lv = Math.log10(val);
        if (lv >= logMin - 1e-9 && lv <= logMax + 1e-9) {
          ticks.push(val);
        }
      }
    }
  } else {
    const decadeSpan = Math.max(1, maxExp - minExp);
    let expStep = 1;
    if (decadeSpan > 7) {
      const minStep = Math.ceil(decadeSpan / 7);
      const maxStep = Math.max(minStep, Math.ceil(decadeSpan / 4));
      expStep = Math.ceil(decadeSpan / 6);
      for (let candidate = minStep; candidate <= maxStep; candidate += 1) {
        if (decadeSpan % candidate === 0) {
          expStep = candidate;
          break;
        }
      }
    }

    for (let exp = minExp; exp <= maxExp; exp += expStep) {
      if (exp >= logMin - 1e-9 && exp <= logMax + 1e-9) {
        ticks.push(10 ** exp);
      }
    }
  }

  const finalTicks =
    ticks.length >= 2
      ? ticks
      : [10 ** logMin, 10 ** ((logMin + logMax) / 2), 10 ** logMax];

  return {
    isLog: true,
    domainMin: 10 ** logMin,
    domainMax: 10 ** logMax,
    logMin,
    logMax,
    ticks: finalTicks,
  };
}

function computeYScale(block: ChartBlockData): ComputedYScale {
  if (block.y_scale === 'log') {
    return computeLogYScale(block);
  }

  const allValues: number[] = [];

  for (const series of block.series) {
    for (const val of series.values) {
      if (val !== null && Number.isFinite(val)) {
        allValues.push(val);
      }
    }
  }

  if (block.annotations) {
    for (const ann of block.annotations) {
      if (ann.axis === 'y' && typeof ann.at === 'number' && Number.isFinite(ann.at)) {
        allValues.push(ann.at);
      }
    }
  }

  let dataMin = allValues.length > 0 ? Math.min(...allValues) : 0;
  let dataMax = allValues.length > 0 ? Math.max(...allValues) : 1;

  if (dataMin === dataMax) {
    if (dataMin === 0) {
      dataMax = 1;
    } else if (dataMin > 0) {
      dataMin = 0;
      dataMax = dataMax * 1.2;
    } else {
      dataMin = dataMin * 1.2;
      dataMax = 0;
    }
  }

  const rawSpan = dataMax - dataMin;
  let rawMin: number;
  let rawMax: number;

  if (block.kind === 'bar') {
    rawMin = block.y_min ?? Math.min(0, dataMin);
    rawMax = block.y_max ?? Math.max(0, dataMax);
  } else {
    rawMin = block.y_min ?? dataMin - rawSpan * 0.05;
    rawMax = block.y_max ?? dataMax + rawSpan * 0.05;
  }

  if (rawMin >= rawMax) {
    rawMax = rawMin + 1;
  }

  const targetTickCount = 5;
  const niceRange = niceNumber(rawMax - rawMin, false);
  const step = niceNumber(niceRange / (targetTickCount - 1), true);

  const domainMin =
    block.y_min !== undefined ? block.y_min : Math.floor(rawMin / step) * step;
  const domainMax =
    block.y_max !== undefined ? block.y_max : Math.ceil(rawMax / step) * step;

  const finalMax = domainMax > domainMin ? domainMax : domainMin + step;

  const ticks: number[] = [];
  const firstTick = Math.ceil(domainMin / step - 1e-9) * step;
  for (
    let val = firstTick;
    val <= finalMax + step * 1e-6 && ticks.length < 10;
    val += step
  ) {
    const clean = Math.abs(val) < step * 1e-9 ? 0 : Number(val.toPrecision(10));
    ticks.push(clean);
  }

  if (ticks.length < 2) {
    return {
      isLog: false,
      domainMin,
      domainMax: finalMax,
      logMin: 0,
      logMax: 1,
      ticks: [domainMin, (domainMin + finalMax) / 2, finalMax],
    };
  }

  return {
    isLog: false,
    domainMin,
    domainMax: finalMax,
    logMin: 0,
    logMax: 1,
    ticks,
  };
}

function computeVisibleXIndices(labelCount: number, xTickStep: number): Set<number> {
  const visible = new Set<number>();
  if (labelCount <= 0) {
    return visible;
  }
  if (xTickStep <= 1) {
    for (let i = 0; i < labelCount; i += 1) {
      visible.add(i);
    }
    return visible;
  }

  const indices: number[] = [];
  for (let i = 0; i < labelCount; i += xTickStep) {
    indices.push(i);
  }

  const lastIdx = labelCount - 1;
  const lastShown = indices[indices.length - 1];
  if (lastShown !== undefined && lastShown !== lastIdx) {
    const gapToEnd = lastIdx - lastShown;
    if (gapToEnd >= Math.ceil(xTickStep * 0.65)) {
      indices.push(lastIdx);
    } else if (indices.length >= 2) {
      indices[indices.length - 1] = lastIdx;
    }
  }

  for (const idx of indices) {
    visible.add(idx);
  }
  return visible;
}

interface Point2D {
  idx: number;
  x: number;
  y: number;
  val: number;
}

export function ChartBlock({
  block,
  context,
}: ChartBlockProps): JSX.Element {
  const [activeIdx, setActiveIdx] = useState<number | null>(null);

  const labelCount = block.labels.length;
  const seriesCount = block.series.length;

  const { isLog, domainMin, domainMax, logMin, logMax, ticks } = useMemo(
    () => computeYScale(block),
    [block],
  );

  const formattedYTicks = useMemo(
    () => ticks.map((tickVal) => formatTickValue(tickVal, block.y_unit, isLog)),
    [ticks, block.y_unit, isLog],
  );

  const marginLeft = useMemo(() => {
    const maxTickChars = Math.max(
      1,
      ...formattedYTicks.map((label) => label.length),
    );
    const estimatedTickWidth = Math.ceil(maxTickChars * 6.8);
    const yLabelReserve = block.y_label ? 30 : 12;
    return Math.min(144, Math.max(56, yLabelReserve + estimatedTickWidth + 10));
  }, [formattedYTicks, block.y_label]);

  const plotW = Math.max(120, VIEW_WIDTH - marginLeft - MARGIN_RIGHT);

  const { xMaxChars, visibleXIndices, xPad } = useMemo(() => {
    const maxChars = labelCount <= 4 ? 16 : labelCount <= 6 ? 12 : 10;
    const maxLabelLen = Math.max(
      1,
      ...block.labels.map((label) => label.length),
    );
    const effectiveChars = Math.min(maxLabelLen, maxChars);
    const minSlotW = Math.max(54, effectiveChars * 7.2 + 16);
    const maxVisible = Math.max(2, Math.floor(plotW / minSlotW));
    const step = labelCount > maxVisible ? Math.ceil(labelCount / maxVisible) : 1;
    const pad =
      block.kind === 'bar'
        ? 0
        : Math.max(14, Math.min(34, Math.ceil(effectiveChars * 3.1)));

    return {
      xMaxChars: maxChars,
      visibleXIndices: computeVisibleXIndices(labelCount, step),
      xPad: pad,
    };
  }, [block.labels, block.kind, labelCount, plotW]);

  const yToSvg = (v: number): number => {
    if (!Number.isFinite(v)) {
      return MARGIN_TOP + PLOT_H;
    }
    if (isLog) {
      if (v <= 0) {
        return MARGIN_TOP + PLOT_H;
      }
      const denom = logMax - logMin || 1;
      const ratio = (Math.log10(v) - logMin) / denom;
      const safeRatio = Math.max(-0.05, Math.min(1.05, ratio));
      return MARGIN_TOP + PLOT_H - safeRatio * PLOT_H;
    }
    const denom = domainMax - domainMin || 1;
    const ratio = (v - domainMin) / denom;
    return MARGIN_TOP + PLOT_H - ratio * PLOT_H;
  };

  const bandW = plotW / Math.max(1, labelCount);

  const xCenter = (idx: number): number => {
    if (block.kind === 'bar') {
      return marginLeft + (idx + 0.5) * bandW;
    }
    if (labelCount <= 1) {
      return marginLeft + plotW / 2;
    }
    return marginLeft + xPad + (idx / (labelCount - 1)) * (plotW - 2 * xPad);
  };

  const baselineValue = isLog
    ? domainMin
    : Math.min(Math.max(0, domainMin), domainMax);
  const baselineY = isLog ? MARGIN_TOP + PLOT_H : yToSvg(baselineValue);

  const handleHitKeyDown = (
    event: KeyboardEvent<SVGRectElement>,
    idx: number,
  ) => {
    if (event.key === 'ArrowLeft') {
      event.preventDefault();
      setActiveIdx((idx - 1 + labelCount) % labelCount);
    } else if (event.key === 'ArrowRight') {
      event.preventDefault();
      setActiveIdx((idx + 1) % labelCount);
    } else if (event.key === 'Escape') {
      setActiveIdx(null);
    }
  };

  const tooltipAnchor = useMemo(() => {
    if (activeIdx === null || activeIdx < 0 || activeIdx >= labelCount) {
      return null;
    }

    const anchorX = xCenter(activeIdx);
    const ys: number[] = [];
    for (const series of block.series) {
      const val = series.values[activeIdx];
      if (val !== null && val !== undefined && Number.isFinite(val)) {
        if (!isLog || val > 0) {
          ys.push(yToSvg(val));
        }
      }
    }

    const anchorY =
      ys.length > 0 ? Math.min(...ys) : MARGIN_TOP + PLOT_H * 0.35;
    const rawLeftPct = (anchorX / VIEW_WIDTH) * 100;
    const rawTopPct = (anchorY / VIEW_HEIGHT) * 100;

    const placeBelow = rawTopPct < 28;
    const align: 'left' | 'center' | 'right' =
      rawLeftPct < 24 ? 'left' : rawLeftPct > 76 ? 'right' : 'center';

    const leftPct = Math.max(10, Math.min(90, rawLeftPct));
    const topPct = placeBelow
      ? Math.max(10, Math.min(72, rawTopPct))
      : Math.max(22, Math.min(82, rawTopPct));

    return {
      leftPct,
      topPct,
      placeBelow,
      align,
    };
  }, [
    activeIdx,
    labelCount,
    block.kind,
    block.series,
    isLog,
    marginLeft,
    plotW,
    xPad,
    bandW,
    domainMin,
    domainMax,
    logMin,
    logMax,
  ]);

  const renderBars = (): JSX.Element => {
    const groupW = bandW * 0.72;
    const barGap = seriesCount > 1 ? 3 : 0;
    const barW = Math.max(
      4,
      (groupW - barGap * (seriesCount - 1)) / Math.max(1, seriesCount),
    );

    return (
      <g className="chart-bars">
        {block.labels.map((_label, catIdx) => {
          const groupStart = xCenter(catIdx) - groupW / 2;
          return (
            <g key={catIdx}>
              {block.series.map((series, sIdx) => {
                const val = series.values[catIdx];
                if (
                  val === null ||
                  val === undefined ||
                  !Number.isFinite(val) ||
                  (isLog && val <= 0)
                ) {
                  return null;
                }
                const yVal = yToSvg(val);
                const rectY = Math.min(baselineY, yVal);
                const rectH = Math.max(1, Math.abs(baselineY - yVal));
                const rectX = groupStart + sIdx * (barW + barGap);
                const color = SERIES_COLORS[sIdx % SERIES_COLORS.length];
                const isDimmed = activeIdx !== null && activeIdx !== catIdx;

                return (
                  <rect
                    key={sIdx}
                    x={rectX}
                    y={rectY}
                    width={barW}
                    height={rectH}
                    rx={2}
                    fill={color}
                    fillOpacity={isDimmed ? 0.55 : 0.92}
                    className="chart-bar"
                  />
                );
              })}
            </g>
          );
        })}
      </g>
    );
  };

  const renderLinesAndAreas = (): JSX.Element => {
    const areaBaseY =
      !isLog && domainMin < 0 && domainMax > 0
        ? baselineY
        : MARGIN_TOP + PLOT_H;

    return (
      <g className="chart-series-group">
        {block.series.map((series, sIdx) => {
          const color = SERIES_COLORS[sIdx % SERIES_COLORS.length];
          const dash = DASH_MAP[series.style ?? 'solid'];

          const segments: Point2D[][] = [];
          let currentSeg: Point2D[] = [];

          series.values.forEach((val, idx) => {
            const isPlottable =
              val !== null && Number.isFinite(val) && (!isLog || val > 0);
            if (isPlottable) {
              currentSeg.push({
                idx,
                x: xCenter(idx),
                y: yToSvg(val),
                val,
              });
            } else if (currentSeg.length > 0) {
              segments.push(currentSeg);
              currentSeg = [];
            }
          });
          if (currentSeg.length > 0) {
            segments.push(currentSeg);
          }

          return (
            <g key={sIdx} className="chart-series">
              {block.kind === 'area' &&
                segments.map((seg, segIdx) => {
                  if (seg.length < 2) {
                    return null;
                  }
                  const first = seg[0];
                  const last = seg[seg.length - 1];
                  if (!first || !last) {
                    return null;
                  }
                  const pointsStr = seg
                    .map((p) => `${p.x.toFixed(1)},${p.y.toFixed(1)}`)
                    .join(' L ');
                  const areaD = `M ${first.x.toFixed(1)},${areaBaseY.toFixed(1)} L ${pointsStr} L ${last.x.toFixed(1)},${areaBaseY.toFixed(1)} Z`;

                  return (
                    <path
                      key={`area-${segIdx}`}
                      d={areaD}
                      fill={color}
                      fillOpacity={0.14}
                      className="chart-area"
                    />
                  );
                })}

              {segments.map((seg, segIdx) => {
                if (seg.length < 2) {
                  return null;
                }
                const lineD = seg
                  .map(
                    (p, i) =>
                      `${i === 0 ? 'M' : 'L'} ${p.x.toFixed(1)},${p.y.toFixed(1)}`,
                  )
                  .join(' ');

                return (
                  <path
                    key={`line-${segIdx}`}
                    d={lineD}
                    fill="none"
                    stroke={color}
                    strokeWidth={2.25}
                    strokeDasharray={dash}
                    strokeLinecap="round"
                    strokeLinejoin="round"
                    className="chart-line"
                  />
                );
              })}

              {segments.flat().map((p) => {
                const isActive = activeIdx === p.idx;
                return (
                  <circle
                    key={`pt-${p.idx}`}
                    cx={p.x}
                    cy={p.y}
                    r={isActive ? 5 : 3}
                    fill={color}
                    stroke="var(--paper, #ffffff)"
                    strokeWidth={isActive ? 2 : 1.25}
                    className={`chart-point${isActive ? ' is-active' : ''}`}
                  />
                );
              })}
            </g>
          );
        })}
      </g>
    );
  };

  const renderAnnotations = (): JSX.Element | null => {
    if (!block.annotations || block.annotations.length === 0) {
      return null;
    }

    const PILL_H = 18;
    const PILL_ROW_GAP = 4;
    const PILL_H_GAP = 8;
    const plotLeft = marginLeft;
    const plotRight = VIEW_WIDTH - MARGIN_RIGHT;
    const plotTop = MARGIN_TOP;
    const plotBottom = MARGIN_TOP + PLOT_H;

    interface RectBox {
      x: number;
      y: number;
      w: number;
      h: number;
    }

    interface PositionedAnnotation {
      key: number;
      axis: 'x' | 'y';
      lineX1: number;
      lineX2: number;
      lineY1: number;
      lineY2: number;
      boxX: number;
      boxY: number;
      boxW: number;
      label: string;
    }

    const boxesOverlap = (a: RectBox, b: RectBox, padX = 6, padY = 3): boolean =>
      a.x < b.x + b.w + padX &&
      a.x + a.w + padX > b.x &&
      a.y < b.y + b.h + padY &&
      a.y + a.h + padY > b.y;

    const placedRects: RectBox[] = [];
    const positioned: PositionedAnnotation[] = [];

    // 1. Anotações verticais (axis === 'x'): escalona pílulas em linhas (row = 0, 1, 2...)
    // quando houver proximidade horizontal para impedir qualquer sobreposição.
    const xItems: Array<{
      idx: number;
      ax: number;
      boxX: number;
      textWidth: number;
      label: string;
    }> = [];

    block.annotations.forEach((ann, idx) => {
      if (ann.axis !== 'x') return;
      const xIdx =
        typeof ann.at === 'number' ? ann.at : block.labels.indexOf(ann.at);
      if (xIdx < 0 || xIdx >= labelCount) return;

      const ax = xCenter(xIdx);
      const textWidth = Math.max(
        40,
        Math.min(plotW - 4, Math.ceil(ann.label.length * 6.6 + 14)),
      );
      const rawBoxX = ax - textWidth / 2;
      const boxX = Math.max(
        plotLeft + 2,
        Math.min(plotRight - textWidth - 2, rawBoxX),
      );
      xItems.push({ idx, ax, boxX, textWidth, label: ann.label });
    });

    xItems.sort((a, b) => a.boxX - b.boxX || a.ax - b.ax || a.idx - b.idx);

    const rowEndX: number[] = [];
    for (const item of xItems) {
      let row = 0;
      while (
        row < rowEndX.length &&
        item.boxX < (rowEndX[row] ?? -Infinity) + PILL_H_GAP
      ) {
        row += 1;
      }
      rowEndX[row] = item.boxX + item.textWidth;

      const boxY = Math.min(
        plotBottom - PILL_H - 2,
        plotTop + 4 + row * (PILL_H + PILL_ROW_GAP),
      );
      placedRects.push({
        x: item.boxX,
        y: boxY,
        w: item.textWidth,
        h: PILL_H,
      });

      positioned.push({
        key: item.idx,
        axis: 'x',
        lineX1: item.ax,
        lineX2: item.ax,
        lineY1: plotTop,
        lineY2: plotBottom,
        boxX: item.boxX,
        boxY,
        boxW: item.textWidth,
        label: item.label,
      });
    }

    // 2. Anotações horizontais (axis === 'y'): ancora no lado livre (direita ou esquerda)
    // e posiciona abaixo da linha quando próximo ao topo, evitando colisão com pílulas verticais.
    block.annotations.forEach((ann, idx) => {
      if (ann.axis !== 'y') return;
      if (
        typeof ann.at !== 'number' ||
        !Number.isFinite(ann.at) ||
        (isLog && ann.at <= 0)
      ) {
        return;
      }
      const ay = yToSvg(ann.at);
      if (ay < plotTop - 1 || ay > plotBottom + 1) {
        return;
      }

      const textWidth = Math.max(
        40,
        Math.min(plotW - 4, Math.ceil(ann.label.length * 6.6 + 14)),
      );
      const rightX = Math.max(plotLeft + 2, plotRight - textWidth - 4);
      const leftX = Math.min(plotRight - textWidth - 2, plotLeft + 6);

      const aboveY = ay - PILL_H - 3;
      const belowY = ay + 4;
      const canAbove = aboveY >= plotTop + 2;
      const canBelow = belowY + PILL_H <= plotBottom - 2;

      const primaryY = canAbove
        ? aboveY
        : canBelow
          ? belowY
          : Math.max(plotTop + 2, Math.min(plotBottom - PILL_H - 2, aboveY));
      const secondaryY =
        primaryY === aboveY && canBelow
          ? belowY
          : primaryY === belowY && canAbove
            ? aboveY
            : null;

      const candidates: Array<{ x: number; y: number }> = [
        { x: rightX, y: primaryY },
        { x: leftX, y: primaryY },
      ];
      if (secondaryY !== null) {
        candidates.push({ x: rightX, y: secondaryY });
        candidates.push({ x: leftX, y: secondaryY });
      }
      // Fallback adicional caso existam múltiplas linhas horizontais próximas
      const stepDownY = primaryY + PILL_H + PILL_ROW_GAP;
      const stepUpY = primaryY - (PILL_H + PILL_ROW_GAP);
      if (stepDownY + PILL_H <= plotBottom - 2) {
        candidates.push({ x: rightX, y: stepDownY });
        candidates.push({ x: leftX, y: stepDownY });
      }
      if (stepUpY >= plotTop + 2) {
        candidates.push({ x: rightX, y: stepUpY });
        candidates.push({ x: leftX, y: stepUpY });
      }

      let chosen = candidates[0] ?? { x: rightX, y: primaryY };
      for (const cand of candidates) {
        const candRect: RectBox = {
          x: cand.x,
          y: cand.y,
          w: textWidth,
          h: PILL_H,
        };
        if (!placedRects.some((existing) => boxesOverlap(candRect, existing))) {
          chosen = cand;
          break;
        }
      }

      placedRects.push({
        x: chosen.x,
        y: chosen.y,
        w: textWidth,
        h: PILL_H,
      });

      positioned.push({
        key: idx,
        axis: 'y',
        lineX1: plotLeft,
        lineX2: plotRight,
        lineY1: ay,
        lineY2: ay,
        boxX: chosen.x,
        boxY: chosen.y,
        boxW: textWidth,
        label: ann.label,
      });
    });

    if (positioned.length === 0) {
      return null;
    }

    return (
      <g className="chart-annotations">
        {/* Linhas de referência primeiro para que nenhuma linha corte o texto de outra pílula */}
        {positioned.map((item) => (
          <line
            key={`line-${item.key}`}
            x1={item.lineX1}
            x2={item.lineX2}
            y1={item.lineY1}
            y2={item.lineY2}
            className="chart-annotation-line"
          />
        ))}
        {/* Pílulas de rótulo acima das linhas */}
        {positioned.map((item) => (
          <g key={`pill-${item.key}`} className="chart-annotation">
            <rect
              x={item.boxX}
              y={item.boxY}
              width={item.boxW}
              height={PILL_H}
              rx={4}
              className="chart-annotation-bg"
            />
            <text
              x={item.boxX + item.boxW / 2}
              y={item.boxY + 12.5}
              textAnchor="middle"
              className="chart-annotation-text"
            >
              {item.label}
            </text>
          </g>
        ))}
      </g>
    );
  };

  return (
    <figure
      id={block.id}
      className={`block block-chart block-chart--${block.kind}${isLog ? ' block-chart--log' : ''}`}
    >
      <header className="chart-header">
        <h3 className="chart-title">
          <InlineRenderer text={block.title} context={context} />
        </h3>
        <div className="chart-legend" aria-label="Legenda das séries">
          {block.series.map((series, sIdx) => {
            const color = SERIES_COLORS[sIdx % SERIES_COLORS.length];
            const dash = DASH_MAP[series.style ?? 'solid'];
            return (
              <span key={sIdx} className="chart-legend__item">
                {block.kind === 'bar' ? (
                  <span
                    className="chart-legend__swatch chart-legend__swatch--bar"
                    style={{ backgroundColor: color }}
                    aria-hidden="true"
                  />
                ) : (
                  <svg
                    width={18}
                    height={10}
                    viewBox="0 0 18 10"
                    className="chart-legend__swatch"
                    aria-hidden="true"
                  >
                    <line
                      x1={1}
                      x2={17}
                      y1={5}
                      y2={5}
                      stroke={color}
                      strokeWidth={2.5}
                      strokeDasharray={dash}
                      strokeLinecap="round"
                    />
                  </svg>
                )}
                <span className="chart-legend__name">{series.name}</span>
              </span>
            );
          })}
        </div>
      </header>

      <div className="chart-stage">
        <div
          className="chart-plot-wrap"
          onMouseLeave={() => setActiveIdx(null)}
        >
          <svg
            viewBox={`0 0 ${VIEW_WIDTH} ${VIEW_HEIGHT}`}
            className="chart-svg"
            role="img"
            aria-label={block.alt}
          >
            {/* Grades horizontais e rótulos Y */}
            <g className="chart-grid">
              {ticks.map((tickVal, idx) => {
                const y = yToSvg(tickVal);
                return (
                  <g key={idx}>
                    <line
                      x1={marginLeft}
                      x2={VIEW_WIDTH - MARGIN_RIGHT}
                      y1={y}
                      y2={y}
                      className="chart-grid-line"
                    />
                    <text
                      x={marginLeft - 8}
                      y={y + 4}
                      textAnchor="end"
                      className="chart-axis-tick"
                    >
                      {formattedYTicks[idx]}
                    </text>
                  </g>
                );
              })}
            </g>

            {/* Linha de base y = 0 quando o domínio linear cruza zero */}
            {!isLog && domainMin < 0 && domainMax > 0 && (
              <line
                x1={marginLeft}
                x2={VIEW_WIDTH - MARGIN_RIGHT}
                y1={baselineY}
                y2={baselineY}
                className="chart-zero-line"
              />
            )}

            {/* Guia vertical ativa */}
            {activeIdx !== null && (
              <line
                x1={xCenter(activeIdx)}
                x2={xCenter(activeIdx)}
                y1={MARGIN_TOP}
                y2={MARGIN_TOP + PLOT_H}
                className="chart-crosshair"
              />
            )}

            {/* Rótulos do eixo X */}
            <g className="chart-x-axis">
              {block.labels.map((label, idx) => {
                if (!visibleXIndices.has(idx)) {
                  return null;
                }
                const displayLabel = truncateXLabel(label, xMaxChars);
                const isTruncated = displayLabel !== label;
                return (
                  <text
                    key={idx}
                    x={xCenter(idx)}
                    y={MARGIN_TOP + PLOT_H + 18}
                    textAnchor="middle"
                    className="chart-axis-tick"
                  >
                    {isTruncated && <title>{label}</title>}
                    {displayLabel}
                  </text>
                );
              })}
            </g>

            {/* Título do eixo Y */}
            {block.y_label && (
              <text
                x={14}
                y={MARGIN_TOP + PLOT_H / 2}
                textAnchor="middle"
                transform={`rotate(-90 14 ${MARGIN_TOP + PLOT_H / 2})`}
                className="chart-axis-label"
              >
                {block.y_label}
              </text>
            )}

            {/* Título do eixo X */}
            {block.x_label && (
              <text
                x={marginLeft + plotW / 2}
                y={VIEW_HEIGHT - 10}
                textAnchor="middle"
                className="chart-axis-label"
              >
                {block.x_label}
              </text>
            )}

            {/* Dados */}
            {block.kind === 'bar' ? renderBars() : renderLinesAndAreas()}

            {/* Anotações */}
            {renderAnnotations()}

            {/* Colunas interativas acessíveis */}
            <g className="chart-hit-layer">
              {block.labels.map((label, idx) => {
                const cx = xCenter(idx);
                const prevX =
                  idx === 0 ? marginLeft : (xCenter(idx - 1) + cx) / 2;
                const nextX =
                  idx === labelCount - 1
                    ? VIEW_WIDTH - MARGIN_RIGHT
                    : (cx + xCenter(idx + 1)) / 2;
                const colW = Math.max(8, nextX - prevX);

                const summaryText = block.series
                  .map((s) => {
                    const v = s.values[idx];
                    return `${s.name}: ${v !== null && v !== undefined ? formatValue(v, block.y_unit) : 'sem dado'}`;
                  })
                  .join('; ');

                return (
                  <rect
                    key={idx}
                    x={prevX}
                    y={MARGIN_TOP}
                    width={colW}
                    height={PLOT_H}
                    fill="transparent"
                    tabIndex={0}
                    role="button"
                    aria-label={`${label} — ${summaryText}`}
                    className="chart-hit-col"
                    onMouseEnter={() => setActiveIdx(idx)}
                    onFocus={() => setActiveIdx(idx)}
                    onClick={() => setActiveIdx(idx)}
                    onKeyDown={(e) => handleHitKeyDown(e, idx)}
                  />
                );
              })}
            </g>
          </svg>

          {activeIdx !== null && tooltipAnchor && (
            <div
              className={`chart-tooltip chart-tooltip--align-${tooltipAnchor.align}${tooltipAnchor.placeBelow ? ' chart-tooltip--below' : ''}`}
              style={{
                left: `${tooltipAnchor.leftPct.toFixed(1)}%`,
                top: `${tooltipAnchor.topPct.toFixed(1)}%`,
              }}
              role="tooltip"
            >
              <div className="chart-tooltip__label">
                {block.labels[activeIdx]}
              </div>
              <div className="chart-tooltip__items">
                {block.series.map((series, sIdx) => {
                  const val = series.values[activeIdx];
                  const color = SERIES_COLORS[sIdx % SERIES_COLORS.length];
                  return (
                    <div key={sIdx} className="chart-tooltip__item">
                      <span
                        className="chart-tooltip__dot"
                        style={{ backgroundColor: color }}
                        aria-hidden="true"
                      />
                      <span className="chart-tooltip__name">{series.name}</span>
                      <strong className="chart-tooltip__val">
                        {val !== null && val !== undefined
                          ? formatValue(val, block.y_unit)
                          : '—'}
                      </strong>
                    </div>
                  );
                })}
              </div>
            </div>
          )}
        </div>

        <div className="chart-readout" aria-live="polite">
          {activeIdx !== null ? (
            <>
              <span className="chart-readout__label">
                {block.labels[activeIdx]}
              </span>
              <div className="chart-readout__items">
                {block.series.map((series, sIdx) => {
                  const val = series.values[activeIdx];
                  const color = SERIES_COLORS[sIdx % SERIES_COLORS.length];
                  return (
                    <span key={sIdx} className="chart-readout__item">
                      <span
                        className="chart-readout__dot"
                        style={{ backgroundColor: color }}
                        aria-hidden="true"
                      />
                      <span className="chart-readout__name">
                        {series.name}:
                      </span>{' '}
                      <strong className="chart-readout__val">
                        {val !== null && val !== undefined
                          ? formatValue(val, block.y_unit)
                          : '—'}
                      </strong>
                    </span>
                  );
                })}
              </div>
            </>
          ) : (
            <span className="chart-readout__hint">
              Passe o cursor ou selecione um ponto para inspecionar valores
            </span>
          )}
        </div>
      </div>

      <figcaption className="chart-caption">
        <span className="chart-caption__text">
          <InlineRenderer text={block.caption} context={context} />
        </span>
        {block.source && (
          <span className="chart-source">
            Fonte: <InlineRenderer text={block.source} context={context} />
          </span>
        )}
      </figcaption>
    </figure>
  );
}

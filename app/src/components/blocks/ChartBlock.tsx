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
const MARGIN = { left: 60, right: 24, top: 24, bottom: 52 };
const PLOT_W = VIEW_WIDTH - MARGIN.left - MARGIN.right;
const PLOT_H = VIEW_HEIGHT - MARGIN.top - MARGIN.bottom;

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

function formatValue(val: number, unit?: string): string {
  const formatted = NUMBER_FORMATTER.format(val);
  return unit ? `${formatted} ${unit}` : formatted;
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

function computeYScale(block: ChartBlockData): {
  domainMin: number;
  domainMax: number;
  ticks: number[];
} {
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
      if (ann.axis === 'y' && typeof ann.at === 'number') {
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
      domainMin,
      domainMax: finalMax,
      ticks: [domainMin, (domainMin + finalMax) / 2, finalMax],
    };
  }

  return { domainMin, domainMax: finalMax, ticks };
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

  const { domainMin, domainMax, ticks } = useMemo(
    () => computeYScale(block),
    [block],
  );

  const yToSvg = (v: number): number => {
    const ratio = (v - domainMin) / (domainMax - domainMin);
    return MARGIN.top + PLOT_H - ratio * PLOT_H;
  };

  const xPad = block.kind === 'bar' ? 0 : 14;
  const bandW = PLOT_W / labelCount;

  const xCenter = (idx: number): number => {
    if (block.kind === 'bar') {
      return MARGIN.left + (idx + 0.5) * bandW;
    }
    if (labelCount <= 1) {
      return MARGIN.left + PLOT_W / 2;
    }
    return MARGIN.left + xPad + (idx / (labelCount - 1)) * (PLOT_W - 2 * xPad);
  };

  const xTickStep = labelCount > 8 ? Math.ceil(labelCount / 7) : 1;

  const baselineValue = Math.min(Math.max(0, domainMin), domainMax);
  const baselineY = yToSvg(baselineValue);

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

  const renderBars = (): JSX.Element => {
    const groupW = bandW * 0.72;
    const barGap = seriesCount > 1 ? 3 : 0;
    const barW = Math.max(
      4,
      (groupW - barGap * (seriesCount - 1)) / seriesCount,
    );

    return (
      <g className="chart-bars">
        {block.labels.map((_label, catIdx) => {
          const groupStart = xCenter(catIdx) - groupW / 2;
          return (
            <g key={catIdx}>
              {block.series.map((series, sIdx) => {
                const val = series.values[catIdx];
                if (val === null || val === undefined) {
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
      domainMin < 0 && domainMax > 0 ? baselineY : MARGIN.top + PLOT_H;

    return (
      <g className="chart-series-group">
        {block.series.map((series, sIdx) => {
          const color = SERIES_COLORS[sIdx % SERIES_COLORS.length];
          const dash = DASH_MAP[series.style ?? 'solid'];

          const segments: Point2D[][] = [];
          let currentSeg: Point2D[] = [];

          series.values.forEach((val, idx) => {
            if (val !== null && Number.isFinite(val)) {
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

    return (
      <g className="chart-annotations">
        {block.annotations.map((ann, idx) => {
          const textWidth = Math.max(40, ann.label.length * 6.4 + 12);

          if (ann.axis === 'x') {
            const xIdx =
              typeof ann.at === 'number'
                ? ann.at
                : block.labels.indexOf(ann.at);
            if (xIdx < 0 || xIdx >= labelCount) {
              return null;
            }
            const ax = xCenter(xIdx);
            const rawBoxX = ax - textWidth / 2;
            const boxX = Math.max(
              MARGIN.left + 2,
              Math.min(VIEW_WIDTH - MARGIN.right - textWidth - 2, rawBoxX),
            );
            const boxY = MARGIN.top + 4;

            return (
              <g key={idx} className="chart-annotation">
                <line
                  x1={ax}
                  x2={ax}
                  y1={MARGIN.top}
                  y2={MARGIN.top + PLOT_H}
                  className="chart-annotation-line"
                />
                <rect
                  x={boxX}
                  y={boxY}
                  width={textWidth}
                  height={18}
                  rx={4}
                  className="chart-annotation-bg"
                />
                <text
                  x={boxX + textWidth / 2}
                  y={boxY + 12.5}
                  textAnchor="middle"
                  className="chart-annotation-text"
                >
                  {ann.label}
                </text>
              </g>
            );
          }

          if (typeof ann.at !== 'number') {
            return null;
          }
          const ay = yToSvg(ann.at);
          if (ay < MARGIN.top - 1 || ay > MARGIN.top + PLOT_H + 1) {
            return null;
          }
          const boxX = VIEW_WIDTH - MARGIN.right - textWidth - 4;
          const boxY = Math.max(MARGIN.top + 2, ay - 21);

          return (
            <g key={idx} className="chart-annotation">
              <line
                x1={MARGIN.left}
                x2={VIEW_WIDTH - MARGIN.right}
                y1={ay}
                y2={ay}
                className="chart-annotation-line"
              />
              <rect
                x={boxX}
                y={boxY}
                width={textWidth}
                height={18}
                rx={4}
                className="chart-annotation-bg"
              />
              <text
                x={boxX + textWidth / 2}
                y={boxY + 12.5}
                textAnchor="middle"
                className="chart-annotation-text"
              >
                {ann.label}
              </text>
            </g>
          );
        })}
      </g>
    );
  };

  return (
    <figure
      id={block.id}
      className={`block block-chart block-chart--${block.kind}`}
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
        <svg
          viewBox={`0 0 ${VIEW_WIDTH} ${VIEW_HEIGHT}`}
          className="chart-svg"
          role="img"
          aria-label={block.alt}
          onMouseLeave={() => setActiveIdx(null)}
        >
          {/* Grades horizontais e rótulos Y */}
          <g className="chart-grid">
            {ticks.map((tickVal, idx) => {
              const y = yToSvg(tickVal);
              return (
                <g key={idx}>
                  <line
                    x1={MARGIN.left}
                    x2={VIEW_WIDTH - MARGIN.right}
                    y1={y}
                    y2={y}
                    className="chart-grid-line"
                  />
                  <text
                    x={MARGIN.left - 8}
                    y={y + 4}
                    textAnchor="end"
                    className="chart-axis-tick"
                  >
                    {formatValue(tickVal, block.y_unit)}
                  </text>
                </g>
              );
            })}
          </g>

          {/* Linha de base y = 0 quando o domínio cruza zero */}
          {domainMin < 0 && domainMax > 0 && (
            <line
              x1={MARGIN.left}
              x2={VIEW_WIDTH - MARGIN.right}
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
              y1={MARGIN.top}
              y2={MARGIN.top + PLOT_H}
              className="chart-crosshair"
            />
          )}

          {/* Rótulos do eixo X */}
          <g className="chart-x-axis">
            {block.labels.map((label, idx) => {
              const isLast = idx === labelCount - 1;
              const show =
                idx % xTickStep === 0 ||
                (isLast &&
                  (labelCount - 1) % xTickStep >= Math.ceil(xTickStep / 2));
              if (!show) {
                return null;
              }
              return (
                <text
                  key={idx}
                  x={xCenter(idx)}
                  y={MARGIN.top + PLOT_H + 18}
                  textAnchor="middle"
                  className="chart-axis-tick"
                >
                  {label}
                </text>
              );
            })}
          </g>

          {/* Título do eixo Y */}
          {block.y_label && (
            <text
              x={16}
              y={MARGIN.top + PLOT_H / 2}
              textAnchor="middle"
              transform={`rotate(-90 16 ${MARGIN.top + PLOT_H / 2})`}
              className="chart-axis-label"
            >
              {block.y_label}
            </text>
          )}

          {/* Título do eixo X */}
          {block.x_label && (
            <text
              x={MARGIN.left + PLOT_W / 2}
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
                idx === 0 ? MARGIN.left : (xCenter(idx - 1) + cx) / 2;
              const nextX =
                idx === labelCount - 1
                  ? VIEW_WIDTH - MARGIN.right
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
                  y={MARGIN.top}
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

import type { JSX, ReactNode } from 'react';
import { formatPt } from './format';
import { SVG_TOKENS } from './svg-tokens';

export interface VizPanelProps {
  title?: string;
  subtitle?: string;
  legend?: ReactNode;
  caption?: ReactNode;
  className?: string;
  children: ReactNode;
}

export function VizPanel({
  title,
  subtitle,
  legend,
  caption,
  className,
  children,
}: VizPanelProps): JSX.Element {
  return (
    <div className={className ? `wlab-viz-panel ${className}` : 'wlab-viz-panel'}>
      {(title || subtitle || legend) && (
        <div className="wlab-viz-header">
          {(title || subtitle) && (
            <div>
              {title && <h5 className="wlab-viz-title">{title}</h5>}
              {subtitle && <p className="wlab-viz-subtitle">{subtitle}</p>}
            </div>
          )}
          {legend && <div className="wlab-viz-legend">{legend}</div>}
        </div>
      )}

      <div className="wlab-viz-body">{children}</div>

      {caption && <p className="wlab-viz-caption">{caption}</p>}
    </div>
  );
}

export interface PlotMargin {
  top: number;
  right: number;
  bottom: number;
  left: number;
}

export interface SvgPlotContext {
  width: number;
  height: number;
  innerWidth: number;
  innerHeight: number;
  margin: PlotMargin;
  xDomain: readonly [number, number];
  yDomain: readonly [number, number];
  xScale: (x: number) => number;
  yScale: (y: number) => number;
}

export interface SvgPlotFrameProps {
  ariaLabel: string;
  width?: number;
  height?: number;
  margin?: Partial<PlotMargin>;
  xDomain: readonly [number, number];
  yDomain: readonly [number, number];
  xTicks?: readonly number[];
  yTicks?: readonly number[];
  formatXTick?: (value: number) => string;
  formatYTick?: (value: number) => string;
  xLabel?: string;
  yLabel?: string;
  showGrid?: boolean;
  showZeroLines?: boolean;
  className?: string;
  children: ReactNode | ((ctx: SvgPlotContext) => ReactNode);
}

function defaultTicks(domain: readonly [number, number], count = 5): number[] {
  const [min, max] = domain;
  if (!Number.isFinite(min) || !Number.isFinite(max) || max === min) {
    return [min];
  }
  const steps = Math.max(2, count);
  const ticks: number[] = [];
  for (let i = 0; i < steps; i += 1) {
    ticks.push(min + ((max - min) * i) / (steps - 1));
  }
  return ticks;
}

function defaultTickFormat(value: number): string {
  const abs = Math.abs(value);
  if (abs === 0) return '0';
  if (abs >= 100 || Number.isInteger(value)) return formatPt(value, 0);
  if (abs >= 1) return formatPt(value, 1);
  return formatPt(value, 2);
}

/**
 * Moldura SVG responsiva com grade (`--line`), eixos (`--border-strong`), ticks,
 * linhas zero opcionais e tipografia legível (`fontSize >= 10`).
 */
export function SvgPlotFrame({
  ariaLabel,
  width = 520,
  height = 280,
  margin: marginOverride,
  xDomain,
  yDomain,
  xTicks,
  yTicks,
  formatXTick = defaultTickFormat,
  formatYTick = defaultTickFormat,
  xLabel,
  yLabel,
  showGrid = true,
  showZeroLines = true,
  className,
  children,
}: SvgPlotFrameProps): JSX.Element {
  const margin: PlotMargin = {
    top: marginOverride?.top ?? 18,
    right: marginOverride?.right ?? 18,
    bottom: marginOverride?.bottom ?? (xLabel ? 42 : 28),
    left: marginOverride?.left ?? (yLabel ? 54 : 42),
  };

  const innerWidth = Math.max(1, width - margin.left - margin.right);
  const innerHeight = Math.max(1, height - margin.top - margin.bottom);

  const [xMin, xMax] = xDomain;
  const [yMin, yMax] = yDomain;
  const xSpan = xMax - xMin || 1;
  const ySpan = yMax - yMin || 1;

  const xScale = (x: number): number => ((x - xMin) / xSpan) * innerWidth;
  const yScale = (y: number): number => innerHeight - ((y - yMin) / ySpan) * innerHeight;

  const resolvedXTicks = xTicks ?? defaultTicks(xDomain, 5);
  const resolvedYTicks = yTicks ?? defaultTicks(yDomain, 5);

  const hasZeroX = showZeroLines && xMin < 0 && xMax > 0;
  const hasZeroY = showZeroLines && yMin < 0 && yMax > 0;

  const ctx: SvgPlotContext = {
    width,
    height,
    innerWidth,
    innerHeight,
    margin,
    xDomain,
    yDomain,
    xScale,
    yScale,
  };

  return (
    <svg
      viewBox={`0 0 ${width} ${height}`}
      className={className ? `wlab-viz-svg ${className}` : 'wlab-viz-svg'}
      role="img"
      aria-label={ariaLabel}
    >
      <g transform={`translate(${margin.left}, ${margin.top})`}>
        {/* Grade */}
        {showGrid && (
          <g aria-hidden="true">
            {resolvedYTicks.map((tick, idx) => {
              const py = yScale(tick);
              return (
                <line
                  key={`gy-${idx}`}
                  x1={0}
                  x2={innerWidth}
                  y1={py}
                  y2={py}
                  stroke={SVG_TOKENS.line}
                  strokeWidth={1}
                />
              );
            })}
            {resolvedXTicks.map((tick, idx) => {
              const px = xScale(tick);
              return (
                <line
                  key={`gx-${idx}`}
                  x1={px}
                  x2={px}
                  y1={0}
                  y2={innerHeight}
                  stroke={SVG_TOKENS.line}
                  strokeWidth={1}
                />
              );
            })}
          </g>
        )}

        {/* Linhas Zero */}
        {hasZeroY && (
          <line
            x1={0}
            x2={innerWidth}
            y1={yScale(0)}
            y2={yScale(0)}
            stroke={SVG_TOKENS.borderStrong}
            strokeWidth={1.15}
            strokeDasharray="4 3"
            aria-hidden="true"
          />
        )}
        {hasZeroX && (
          <line
            x1={xScale(0)}
            x2={xScale(0)}
            y1={0}
            y2={innerHeight}
            stroke={SVG_TOKENS.borderStrong}
            strokeWidth={1.15}
            strokeDasharray="4 3"
            aria-hidden="true"
          />
        )}

        {/* Eixos X e Y */}
        <line
          x1={0}
          x2={innerWidth}
          y1={innerHeight}
          y2={innerHeight}
          stroke={SVG_TOKENS.borderStrong}
          strokeWidth={1.25}
          aria-hidden="true"
        />
        <line
          x1={0}
          x2={0}
          y1={0}
          y2={innerHeight}
          stroke={SVG_TOKENS.borderStrong}
          strokeWidth={1.25}
          aria-hidden="true"
        />

        {/* Ticks X */}
        <g aria-hidden="true">
          {resolvedXTicks.map((tick, idx) => {
            const px = xScale(tick);
            return (
              <g key={`tx-${idx}`} transform={`translate(${px}, ${innerHeight})`}>
                <line y2={4} stroke={SVG_TOKENS.borderStrong} strokeWidth={1} />
                <text
                  y={16}
                  textAnchor="middle"
                  fill={SVG_TOKENS.muted}
                  fontSize={10.5}
                  fontFamily={SVG_TOKENS.fontMono}
                >
                  {formatXTick(tick)}
                </text>
              </g>
            );
          })}
        </g>

        {/* Ticks Y */}
        <g aria-hidden="true">
          {resolvedYTicks.map((tick, idx) => {
            const py = yScale(tick);
            return (
              <g key={`ty-${idx}`} transform={`translate(0, ${py})`}>
                <line x2={-4} stroke={SVG_TOKENS.borderStrong} strokeWidth={1} />
                <text
                  x={-8}
                  dy="0.32em"
                  textAnchor="end"
                  fill={SVG_TOKENS.muted}
                  fontSize={10.5}
                  fontFamily={SVG_TOKENS.fontMono}
                >
                  {formatYTick(tick)}
                </text>
              </g>
            );
          })}
        </g>

        {/* Rótulos dos eixos (fontSize >= 10) */}
        {xLabel && (
          <text
            x={innerWidth / 2}
            y={innerHeight + margin.bottom - 6}
            textAnchor="middle"
            fill={SVG_TOKENS.ink}
            fontSize={11}
            fontWeight={600}
            fontFamily={SVG_TOKENS.fontSans}
          >
            {xLabel}
          </text>
        )}
        {yLabel && (
          <text
            transform={`translate(${-margin.left + 14}, ${innerHeight / 2}) rotate(-90)`}
            textAnchor="middle"
            fill={SVG_TOKENS.ink}
            fontSize={11}
            fontWeight={600}
            fontFamily={SVG_TOKENS.fontSans}
          >
            {yLabel}
          </text>
        )}

        {/* Camada de dados fornecida pelo widget */}
        {typeof children === 'function' ? children(ctx) : children}
      </g>
    </svg>
  );
}

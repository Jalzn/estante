import { useEffect, useId, useMemo, useState } from 'react';
import { z } from 'zod';
import type { WidgetDefinition } from '../types';

export const leastSquaresProjectionPropsSchema = z
  .object({
    preset: z.enum(['linear', 'ruido', 'colinear']).default('linear'),
  })
  .strict();

export type LeastSquaresProjectionProps = z.infer<typeof leastSquaresProjectionPropsSchema>;

export const LEAST_SQUARES_PROJECTION_DEFAULT_PROPS: LeastSquaresProjectionProps = {
  preset: 'linear',
};

type PresetKey = LeastSquaresProjectionProps['preset'];

interface DataPoint {
  t: number;
  y: number;
}

interface PresetSpec {
  id: PresetKey;
  label: string;
  ariaLabel: string;
  desc: string;
  points: DataPoint[];
  tDomain: [number, number];
  defaultOutlierIdx: number;
}

const PRESETS: Record<PresetKey, PresetSpec> = {
  linear: {
    id: 'linear',
    label: 'Tendência linear',
    ariaLabel: 'Conjunto de 6 pontos com tendência linear suave e pequenos resíduos',
    desc: 'Seis pontos bem espaçados em t ∈ [0; 5] com resíduos pequenos.',
    points: [
      { t: 0.0, y: 1.1 },
      { t: 1.0, y: 1.9 },
      { t: 2.0, y: 3.1 },
      { t: 3.0, y: 3.8 },
      { t: 4.0, y: 5.2 },
      { t: 5.0, y: 5.9 },
    ],
    tDomain: [-0.4, 5.4],
    defaultOutlierIdx: 5,
  },
  ruido: {
    id: 'ruido',
    label: 'Com ruído',
    ariaLabel: 'Conjunto de 6 pontos com ruído moderado destacando segmentos de resíduo',
    desc: 'Resíduos pronunciados — observe que ∑eᵢ = 0 e ∑tᵢeᵢ = 0 continuam exatos.',
    points: [
      { t: 0.0, y: 0.5 },
      { t: 1.0, y: 2.8 },
      { t: 2.0, y: 1.9 },
      { t: 3.0, y: 4.7 },
      { t: 4.0, y: 3.8 },
      { t: 5.0, y: 6.4 },
    ],
    tDomain: [-0.4, 5.4],
    defaultOutlierIdx: 3,
  },
  colinear: {
    id: 'colinear',
    label: 'Quase colinear',
    ariaLabel: 'Conjunto de 6 pontos concentrados em intervalo estreito tornando A transposta A mal condicionada',
    desc: 'Abscissas concentradas em [2,40; 2,60]: colunas 1 e t quase colineares elevam κ₂(AᵀA).',
    points: [
      { t: 2.4, y: 2.8 },
      { t: 2.44, y: 3.2 },
      { t: 2.48, y: 2.9 },
      { t: 2.52, y: 3.5 },
      { t: 2.56, y: 3.1 },
      { t: 2.6, y: 3.7 },
    ],
    tDomain: [2.32, 2.68],
    defaultOutlierIdx: 5,
  },
};

const PRESET_ORDER: PresetKey[] = ['linear', 'ruido', 'colinear'];

export interface LeastSquaresSolution {
  c0: number;
  c1: number;
  g11: number;
  g12: number;
  g22: number;
  aty0: number;
  aty1: number;
  yHat: number[];
  residuals: number[];
  ate0: number;
  ate1: number;
  ateNorm: number;
  resNorm: number;
  resNormSq: number;
  pNorm: number;
  yNorm: number;
  angleDeg: number;
  condATA: number;
  rSquared: number;
}

const SUBSCRIPT_INDEX = ['₁', '₂', '₃', '₄', '₅', '₆'] as const;

const SUPERSCRIPT_DIGITS: Record<string, string> = {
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
  '-': '⁻',
};

function toSuperscript(n: number): string {
  return String(n)
    .split('')
    .map((ch) => SUPERSCRIPT_DIGITS[ch] ?? ch)
    .join('');
}

function formatPt(value: number, digits = 2): string {
  if (!Number.isFinite(value)) return '—';
  const safe = Math.abs(value) < 1e-13 ? 0 : value;
  return safe.toFixed(digits).replace('.', ',').replace('-', '−');
}

function formatSciPt(value: number, digits = 2): string {
  if (!Number.isFinite(value)) return '—';
  const absVal = Math.abs(value);
  if (absVal === 0) return '0,00';
  if (absVal >= 1e-3 && absVal < 1e4) {
    return formatPt(value, digits);
  }
  const exp = Math.floor(Math.log10(absVal));
  const mant = value / Math.pow(10, exp);
  return `${mant.toFixed(digits).replace('.', ',').replace('-', '−')} × 10${toSuperscript(exp)}`;
}

export function solveLeastSquares(points: DataPoint[]): LeastSquaresSolution {
  const m = points.length;
  let sumT = 0;
  let sumT2 = 0;
  let sumY = 0;
  let sumTY = 0;

  for (let i = 0; i < m; i += 1) {
    const { t, y } = points[i];
    sumT += t;
    sumT2 += t * t;
    sumY += y;
    sumTY += t * y;
  }

  const g11 = m;
  const g12 = sumT;
  const g22 = sumT2;
  const det = g11 * g22 - g12 * g12;

  const c0 = Math.abs(det) > 1e-15 ? (g22 * sumY - g12 * sumTY) / det : sumY / m;
  const c1 = Math.abs(det) > 1e-15 ? (g11 * sumTY - g12 * sumY) / det : 0;

  const yHat: number[] = [];
  const residuals: number[] = [];
  let ate0 = 0;
  let ate1 = 0;
  let resNormSq = 0;
  let pNormSq = 0;
  let yNormSq = 0;
  let dotPE = 0;

  const yMean = sumY / m;
  let ssTot = 0;

  for (let i = 0; i < m; i += 1) {
    const { t, y } = points[i];
    const yh = c0 + c1 * t;
    const ei = y - yh;
    yHat.push(yh);
    residuals.push(ei);
    ate0 += ei;
    ate1 += t * ei;
    resNormSq += ei * ei;
    pNormSq += yh * yh;
    yNormSq += y * y;
    dotPE += yh * ei;
    ssTot += (y - yMean) * (y - yMean);
  }

  const resNorm = Math.sqrt(resNormSq);
  const pNorm = Math.sqrt(pNormSq);
  const yNorm = Math.sqrt(yNormSq);
  const ateNorm = Math.hypot(ate0, ate1);

  let angleDeg = 90;
  if (pNorm > 1e-12 && resNorm > 1e-12) {
    const cosAng = Math.max(-1, Math.min(1, dotPE / (pNorm * resNorm)));
    angleDeg = (Math.acos(cosAng) * 180) / Math.PI;
  }

  const tr = g11 + g22;
  const diff = g11 - g22;
  const disc = Math.sqrt(diff * diff + 4 * g12 * g12);
  const lamMax = 0.5 * (tr + disc);
  const lamMin = Math.max(1e-15, 0.5 * (tr - disc));
  const condATA = lamMax / lamMin;
  const rSquared = ssTot > 1e-12 ? Math.max(0, 1 - resNormSq / ssTot) : 1;

  return {
    c0,
    c1,
    g11,
    g12,
    g22,
    aty0: sumY,
    aty1: sumTY,
    yHat,
    residuals,
    ate0,
    ate1,
    ateNorm,
    resNorm,
    resNormSq,
    pNorm,
    yNorm,
    angleDeg,
    condATA,
    rSquared,
  };
}

function LeastSquaresProjectionLabComponent(props: LeastSquaresProjectionProps) {
  const uid = useId();
  const [presetKey, setPresetKey] = useState<PresetKey>(props.preset);
  const [basePoints, setBasePoints] = useState<DataPoint[]>(() =>
    PRESETS[props.preset].points.map((pt) => ({ ...pt })),
  );
  const [selectedIdx, setSelectedIdx] = useState<number>(PRESETS[props.preset].defaultOutlierIdx);
  const [outlierDelta, setOutlierDelta] = useState<number>(0);

  useEffect(() => {
    setPresetKey(props.preset);
    setBasePoints(PRESETS[props.preset].points.map((pt) => ({ ...pt })));
    setSelectedIdx(PRESETS[props.preset].defaultOutlierIdx);
    setOutlierDelta(0);
  }, [props.preset]);

  const preset = PRESETS[presetKey];

  const activePoints = useMemo(
    () =>
      basePoints.map((pt, idx) =>
        idx === selectedIdx ? { t: pt.t, y: pt.y + outlierDelta } : pt,
      ),
    [basePoints, selectedIdx, outlierDelta],
  );

  const sol = useMemo(() => solveLeastSquares(activePoints), [activePoints]);

  const handleSelectPreset = (key: PresetKey) => {
    setPresetKey(key);
    setBasePoints(PRESETS[key].points.map((pt) => ({ ...pt })));
    setSelectedIdx(PRESETS[key].defaultOutlierIdx);
    setOutlierDelta(0);
  };

  const handleReset = () => {
    handleSelectPreset(props.preset);
  };

  // Geometria do gráfico SVG principal
  const width = 520;
  const height = 320;
  const padL = 46;
  const padR = 24;
  const padT = 24;
  const padB = 38;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  const [tMin, tMax] = preset.tDomain;

  // Domínio vertical dinâmico estável com folga
  const yExtent = useMemo(() => {
    let lo = 0;
    let hi = 7;
    for (let i = 0; i < activePoints.length; i += 1) {
      lo = Math.min(lo, activePoints[i].y - 0.8, sol.yHat[i] - 0.6);
      hi = Math.max(hi, activePoints[i].y + 0.8, sol.yHat[i] + 0.6);
    }
    return [Math.floor(lo), Math.ceil(hi)] as [number, number];
  }, [activePoints, sol.yHat]);

  const [yMin, yMax] = yExtent;
  const toX = (t: number) => padL + ((t - tMin) / (tMax - tMin)) * plotW;
  const toY = (y: number) => padT + ((yMax - y) / (yMax - yMin)) * plotH;

  // Ticks de t e y
  const tTicks = useMemo(() => {
    if (presetKey === 'colinear') return [2.4, 2.48, 2.56, 2.6];
    return [0, 1, 2, 3, 4, 5];
  }, [presetKey]);

  const yTicks = useMemo(() => {
    const span = yMax - yMin;
    const step = span <= 8 ? 1 : span <= 14 ? 2 : 3;
    const arr: number[] = [];
    for (let v = yMin; v <= yMax; v += step) {
      arr.push(v);
    }
    return arr;
  }, [yMin, yMax]);

  // Maior resíduo absoluto para destacar no gráfico
  const maxResIdx = useMemo(() => {
    let best = 0;
    for (let i = 1; i < sol.residuals.length; i += 1) {
      if (Math.abs(sol.residuals[i]) > Math.abs(sol.residuals[best])) {
        best = i;
      }
    }
    return best;
  }, [sol.residuals]);

  const lineStartY = sol.c0 + sol.c1 * tMin;
  const lineEndY = sol.c0 + sol.c1 * tMax;
  const lineSlopePx = (toY(lineEndY) - toY(lineStartY)) / Math.max(1, toX(tMax) - toX(tMin));

  return (
    <div
      className="lsp-root"
      role="region"
      aria-label="Laboratório interativo de mínimos quadrados, equações normais e projeção ortogonal"
    >
      <style>{`
        .lsp-root {
          background: transparent;
          color: var(--ink);
          font-family: var(--font-sans, 'DM Sans', system-ui, -apple-system, sans-serif);
          font-variant-numeric: tabular-nums;
          box-sizing: border-box;
          width: 100%;
          max-width: 100%;
          overflow-x: clip;
        }
        .lsp-header {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 0.45rem;
          padding-bottom: 0.65rem;
          border-bottom: 1px solid var(--line);
        }
        .lsp-presets,
        .lsp-actions {
          display: flex;
          flex-wrap: wrap;
          gap: 0.35rem;
          align-items: center;
        }
        .lsp-btn {
          min-height: 36px;
          padding: 0.3rem 0.65rem;
          border-radius: 6px;
          border: 1px solid var(--border-strong);
          background: transparent;
          color: var(--ink);
          font-family: var(--font-sans, 'DM Sans', system-ui, -apple-system, sans-serif);
          font-size: 0.78rem;
          font-weight: 500;
          white-space: nowrap;
          cursor: pointer;
          transition: background-color 140ms ease, border-color 140ms ease, color 140ms ease;
        }
        .lsp-btn--reset {
          border-color: var(--line);
          color: var(--muted);
        }
        .lsp-btn:hover {
          background: var(--accent-soft);
          border-color: var(--accent);
          color: var(--ink);
        }
        .lsp-btn[data-active="true"] {
          background: var(--accent);
          color: var(--accent-ink, var(--paper));
          border-color: var(--accent);
        }
        .lsp-btn:focus-visible,
        .lsp-range:focus-visible {
          outline: 2px solid var(--focus-ring);
          outline-offset: 2px;
        }
        .lsp-workspace {
          display: grid;
          grid-template-columns: minmax(0, 1.2fr) minmax(265px, 0.8fr);
          gap: 0.9rem;
          padding: 0.8rem 0;
          border-bottom: 1px solid var(--line);
          align-items: start;
        }
        .lsp-card {
          display: flex;
          flex-direction: column;
          gap: 0.45rem;
          padding: 0.65rem 0.75rem;
          border-radius: 10px;
          background: var(--surface);
          border: 1px solid var(--line);
          min-width: 0;
        }
        .lsp-head {
          display: flex;
          align-items: baseline;
          justify-content: space-between;
          gap: 0.45rem;
          flex-wrap: wrap;
        }
        .lsp-title {
          font-size: 0.82rem;
          font-weight: 700;
          color: var(--ink);
        }
        .lsp-sub {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.72rem;
          color: var(--muted);
        }
        .lsp-svg {
          width: 100%;
          height: auto;
          display: block;
          background: var(--paper);
          border: 1px solid var(--line);
          border-radius: 8px;
        }
        .lsp-legend {
          display: flex;
          flex-wrap: wrap;
          gap: 0.4rem 0.85rem;
          font-size: 0.73rem;
          color: var(--muted);
        }
        .lsp-legend-item {
          display: inline-flex;
          align-items: center;
          gap: 0.35rem;
        }
        .lsp-side {
          display: flex;
          flex-direction: column;
          gap: 0.65rem;
          min-width: 0;
        }
        .lsp-point-tabs {
          display: flex;
          flex-wrap: wrap;
          gap: 0.3rem;
        }
        .lsp-pt-btn {
          min-width: 38px;
          min-height: 32px;
          padding: 0.2rem 0.45rem;
          border-radius: 6px;
          border: 1px solid var(--border-strong);
          background: var(--paper);
          color: var(--ink);
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.74rem;
          font-weight: 600;
          cursor: pointer;
        }
        .lsp-pt-btn[data-active="true"] {
          background: var(--accent);
          color: var(--accent-ink, var(--paper));
          border-color: var(--accent);
        }
        .lsp-pt-btn:focus-visible {
          outline: 2px solid var(--focus-ring);
          outline-offset: 2px;
        }
        .lsp-control-top {
          display: flex;
          justify-content: space-between;
          align-items: baseline;
          gap: 0.4rem;
        }
        .lsp-label {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.76rem;
          font-weight: 600;
          color: var(--ink);
        }
        .lsp-pill {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.74rem;
          font-weight: 600;
          color: var(--accent);
          background: var(--accent-soft);
          padding: 0.05rem 0.38rem;
          border-radius: 999px;
          white-space: nowrap;
        }
        .lsp-range {
          width: 100%;
          accent-color: var(--accent);
          cursor: pointer;
          margin: 0;
          height: 22px;
          display: block;
        }
        .lsp-eq-panel {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.74rem;
          display: flex;
          flex-direction: column;
          gap: 0.45rem;
          overflow-x: auto;
          max-width: 100%;
        }
        .lsp-eq-row {
          display: flex;
          align-items: center;
          flex-wrap: wrap;
          gap: 0.35rem;
        }
        .lsp-mat2 {
          display: inline-grid;
          grid-template-columns: repeat(2, minmax(3.1rem, auto));
          gap: 0.14rem 0.45rem;
          padding: 0.16rem 0.38rem;
          border-left: 2px solid var(--border-strong);
          border-right: 2px solid var(--border-strong);
          border-radius: 4px;
          background: var(--paper);
          text-align: right;
        }
        .lsp-vec2 {
          display: inline-grid;
          grid-template-columns: minmax(3.1rem, auto);
          gap: 0.14rem;
          padding: 0.16rem 0.36rem;
          border-left: 2px solid var(--border-strong);
          border-right: 2px solid var(--border-strong);
          border-radius: 4px;
          background: var(--paper);
          text-align: right;
        }
        .lsp-ortho-box {
          padding: 0.45rem 0.6rem;
          border-radius: 8px;
          background: var(--paper);
          border: 1px solid var(--line);
          display: flex;
          flex-direction: column;
          gap: 0.22rem;
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.73rem;
        }
        .lsp-ok-txt { color: var(--ok); font-weight: 700; }
        .lsp-warn-txt { color: var(--warn); font-weight: 700; }
        .lsp-metrics {
          display: grid;
          grid-template-columns: repeat(4, minmax(0, 1fr));
          padding-top: 0.7rem;
          gap: 0.5rem 0;
        }
        .lsp-metric {
          padding: 0 0.65rem;
          min-width: 0;
        }
        .lsp-metric:first-child { padding-left: 0; }
        .lsp-metric:last-child { padding-right: 0; }
        .lsp-metric + .lsp-metric { border-left: 1px solid var(--line); }
        .lsp-metric-label {
          font-size: 0.72rem;
          font-weight: 500;
          color: var(--muted);
          margin-bottom: 0.12rem;
        }
        .lsp-metric-value {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.92rem;
          font-weight: 700;
          color: var(--ink);
          word-break: break-word;
        }
        .lsp-metric-value--ok { color: var(--ok); }
        .lsp-metric-value--warn { color: var(--warn); }
        .lsp-metric-sub {
          font-size: 0.7rem;
          color: var(--muted);
          margin-top: 0.1rem;
        }
        @media (max-width: 780px) {
          .lsp-workspace {
            grid-template-columns: 1fr;
          }
          .lsp-metrics {
            grid-template-columns: repeat(2, minmax(0, 1fr));
            row-gap: 0.65rem;
          }
          .lsp-metric:nth-child(3) {
            padding-left: 0;
            border-left: none;
          }
        }
        @media (max-width: 480px) {
          .lsp-btn,
          .lsp-pt-btn {
            min-height: 44px;
          }
        }
      `}</style>

      {/* Cabeçalho */}
      <div className="lsp-header">
        <div className="lsp-presets" role="group" aria-label="Conjuntos de pontos pré-definidos">
          {PRESET_ORDER.map((key) => (
            <button
              key={key}
              type="button"
              className="lsp-btn"
              data-active={presetKey === key}
              aria-label={PRESETS[key].ariaLabel}
              onClick={() => handleSelectPreset(key)}
            >
              {PRESETS[key].label}
            </button>
          ))}
        </div>
        <div className="lsp-actions">
          <button
            type="button"
            className="lsp-btn"
            data-active={Math.abs(outlierDelta) > 0.05}
            aria-label="Injetar ou limpar perturbação outlier no ponto selecionado"
            onClick={() => setOutlierDelta((d) => (Math.abs(d) > 0.05 ? 0 : 2.8))}
          >
            {Math.abs(outlierDelta) > 0.05 ? 'Limpar outlier' : 'Injetar outlier (+2,8)'}
          </button>
          <button type="button" className="lsp-btn lsp-btn--reset" onClick={handleReset}>
            Resetar
          </button>
        </div>
      </div>

      {/* Área principal */}
      <div className="lsp-workspace">
        {/* Gráfico 2D da reta e resíduos */}
        <div className="lsp-card">
          <div className="lsp-head">
            <span className="lsp-title">
              Reta ótima ŷ = {formatPt(sol.c0, 2)} {sol.c1 >= 0 ? '+' : '−'} {formatPt(Math.abs(sol.c1), 2)}·t
            </span>
            <span className="lsp-sub">6 pontos · resíduos verticais eᵢ = yᵢ − ŷᵢ</span>
          </div>

          <svg
            className="lsp-svg"
            viewBox={`0 0 ${width} ${height}`}
            role="img"
            aria-label={`Gráfico de mínimos quadrados com reta ótima y chapéu igual a ${formatPt(sol.c0, 2)} mais ${formatPt(sol.c1, 2)} vezes t, norma do resíduo ${formatPt(sol.resNorm, 3)} e erro de ortogonalidade A transposta vezes e igual a ${formatSciPt(sol.ateNorm, 2)}`}
          >
            <defs>
              <clipPath id={`${uid}-plot-clip`}>
                <rect x={padL} y={padT} width={plotW} height={plotH} rx="3" />
              </clipPath>
            </defs>

            <rect
              x={padL}
              y={padT}
              width={plotW}
              height={plotH}
              fill="var(--paper)"
              stroke="var(--line)"
              strokeWidth="1"
            />

            {/* Grade horizontal e vertical */}
            {yTicks.map((yv) => (
              <g key={`yg-${yv}`}>
                <line
                  x1={padL}
                  y1={toY(yv)}
                  x2={width - padR}
                  y2={toY(yv)}
                  stroke="var(--line)"
                  strokeWidth={yv === 0 ? 1.2 : 0.9}
                />
                <text
                  x={padL - 8}
                  y={toY(yv) + 3.5}
                  textAnchor="end"
                  fontSize="10"
                  fill="var(--muted)"
                  fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                >
                  {formatPt(yv, 0)}
                </text>
              </g>
            ))}
            {tTicks.map((tv) => (
              <g key={`tg-${tv}`}>
                <line
                  x1={toX(tv)}
                  y1={padT}
                  x2={toX(tv)}
                  y2={height - padB}
                  stroke="var(--line)"
                  strokeWidth="0.9"
                />
                <text
                  x={toX(tv)}
                  y={height - padB + 16}
                  textAnchor="middle"
                  fontSize="10"
                  fill="var(--muted)"
                  fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                >
                  {presetKey === 'colinear' ? formatPt(tv, 2) : formatPt(tv, 0)}
                </text>
              </g>
            ))}

            {/* Eixos */}
            <text
              x={padL + plotW / 2}
              y={height - 6}
              textAnchor="middle"
              fontSize="10.5"
              fontWeight="600"
              fill="var(--muted)"
            >
              Variável independente t
            </text>
            <text
              x={14}
              y={padT + plotH / 2}
              textAnchor="middle"
              fontSize="10.5"
              fontWeight="600"
              fill="var(--muted)"
              transform={`rotate(-90 14 ${padT + plotH / 2})`}
            >
              Observação y
            </text>

            <g clipPath={`url(#${uid}-plot-clip)`}>
              {/* Reta ótima de mínimos quadrados */}
              <line
                x1={toX(tMin)}
                y1={toY(lineStartY)}
                x2={toX(tMax)}
                y2={toY(lineEndY)}
                stroke="var(--accent)"
                strokeWidth="2.8"
              />

              {/* Segmentos verticais de resíduo e_i = y_i - yHat_i */}
              {activePoints.map((pt, i) => {
                const px = toX(pt.t);
                const pyObs = toY(pt.y);
                const pyHat = toY(sol.yHat[i]);
                const ei = sol.residuals[i];
                const isSel = i === selectedIdx;
                const isMax = i === maxResIdx && Math.abs(ei) > 0.12;
                // Posiciona o rótulo do maior resíduo no lado oposto à inclinação da reta ótima
                const preferredSide = ei * lineSlopePx < 0 ? -1 : 1;
                const labelEstW = 68;
                const fitsRight = px + 10 + labelEstW <= padL + plotW - 4;
                const fitsLeft = px - 10 - labelEstW >= padL + 4;
                const resSide =
                  preferredSide === 1
                    ? fitsRight
                      ? 1
                      : -1
                    : fitsLeft
                      ? -1
                      : 1;
                const resLabelX = px + resSide * 10;
                const resLabelAnchor = resSide === 1 ? 'start' : 'end';
                const resLabelY =
                  resSide === preferredSide
                    ? pyHat + (pyObs - pyHat) * 0.62 + 3
                    : Math.max(padT + 14, Math.min(height - padB - 10, pyObs + (ei >= 0 ? 12 : -6)));
                return (
                  <g key={`pt-${i}`}>
                    <line
                      x1={px}
                      y1={pyHat}
                      x2={px}
                      y2={pyObs}
                      stroke="var(--chart-2, #b85000)"
                      strokeWidth={isSel ? 2.6 : 2.0}
                      strokeDasharray="4 3"
                    />
                    {/* Ponto projetado (t_i, yHat_i) */}
                    <circle
                      cx={px}
                      cy={pyHat}
                      r={3.5}
                      fill="var(--paper)"
                      stroke="var(--accent)"
                      strokeWidth="2"
                    />
                    {/* Ponto observado (t_i, y_i) */}
                    <circle
                      cx={px}
                      cy={pyObs}
                      r={isSel ? 6.2 : 4.8}
                      fill={isSel ? 'var(--chart-2, #b85000)' : 'var(--chart-1, #006ba4)'}
                      stroke="var(--paper)"
                      strokeWidth="1.6"
                    />
                    {/* Rótulo do ponto selecionado ou maior resíduo */}
                    <text
                      x={px + (i >= 4 ? -10 : 10)}
                      y={pyObs + (ei >= 0 ? -9 : 14)}
                      textAnchor={i >= 4 ? 'end' : 'start'}
                      fontSize="10"
                      fontWeight="700"
                      fill={isSel ? 'var(--chart-2, #b85000)' : 'var(--chart-1, #006ba4)'}
                      stroke="var(--paper)"
                      strokeWidth={3.5}
                      strokeLinejoin="round"
                      paintOrder="stroke"
                      fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                    >
                      P{i + 1}
                    </text>
                    {isMax && (
                      <text
                        x={resLabelX}
                        y={resLabelY}
                        textAnchor={resLabelAnchor}
                        fontSize="10"
                        fontWeight="700"
                        fill="var(--chart-2, #b85000)"
                        stroke="var(--paper)"
                        strokeWidth={4}
                        strokeLinejoin="round"
                        paintOrder="stroke"
                        fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                      >
                        e{SUBSCRIPT_INDEX[i] ?? i + 1} = {formatPt(ei, 2)}
                      </text>
                    )}
                  </g>
                );
              })}
            </g>
          </svg>

          {/* Legenda com swatches SVG com flexShrink: 0 */}
          <div className="lsp-legend">
            <span className="lsp-legend-item">
              <svg width="20" height="8" viewBox="0 0 20 8" style={{ flexShrink: 0, minWidth: 20 }} aria-hidden="true">
                <line x1="0" y1="4" x2="20" y2="4" stroke="var(--accent)" strokeWidth="2.8" />
              </svg>
              <span>Reta ótima ŷ = c₀ + c₁t</span>
            </span>
            <span className="lsp-legend-item">
              <svg width="20" height="8" viewBox="0 0 20 8" style={{ flexShrink: 0, minWidth: 20 }} aria-hidden="true">
                <line x1="0" y1="4" x2="20" y2="4" stroke="var(--chart-2, #b85000)" strokeWidth="2.2" strokeDasharray="4 2.5" />
              </svg>
              <span>Resíduos eᵢ = yᵢ − ŷᵢ</span>
            </span>
            <span className="lsp-legend-item">
              <svg width="16" height="12" viewBox="0 0 16 12" style={{ flexShrink: 0, minWidth: 16 }} aria-hidden="true">
                <circle cx="8" cy="6" r="4.5" fill="var(--chart-1, #006ba4)" />
              </svg>
              <span>Pontos (tᵢ, yᵢ)</span>
            </span>
            <span className="lsp-legend-item">
              <svg width="16" height="12" viewBox="0 0 16 12" style={{ flexShrink: 0, minWidth: 16 }} aria-hidden="true">
                <circle cx="8" cy="6" r="3.5" fill="var(--paper)" stroke="var(--accent)" strokeWidth="2" />
              </svg>
              <span>Projeção p = Ax̂</span>
            </span>
          </div>
          <div className="lsp-sub">{preset.desc}</div>
        </div>

        {/* Painel direito: edição de ponto / outlier + projeção ortogonal + equações normais */}
        <div className="lsp-side">
          {/* Controle de ponto / outlier */}
          <div className="lsp-card">
            <div className="lsp-head">
              <span className="lsp-title">Perturbar ponto / testar outlier</span>
              <span className="lsp-sub">t{SUBSCRIPT_INDEX[selectedIdx] ?? selectedIdx + 1} = {formatPt(activePoints[selectedIdx].t, 2)}</span>
            </div>
            <div className="lsp-point-tabs" role="group" aria-label="Selecionar ponto para perturbar">
              {activePoints.map((_, idx) => (
                <button
                  key={`sel-${idx}`}
                  type="button"
                  className="lsp-pt-btn"
                  data-active={selectedIdx === idx}
                  aria-label={`Selecionar ponto P${idx + 1}`}
                  onClick={() => {
                    setSelectedIdx(idx);
                    setOutlierDelta(0);
                  }}
                >
                  P{idx + 1}
                </button>
              ))}
            </div>
            <div>
              <div className="lsp-control-top">
                <label className="lsp-label" htmlFor={`${uid}-delta`}>
                  Deslocamento Δy em P{selectedIdx + 1}
                </label>
                <span className="lsp-pill">
                  {outlierDelta >= 0 ? `+${formatPt(outlierDelta, 2)}` : formatPt(outlierDelta, 2)}
                </span>
              </div>
              <input
                id={`${uid}-delta`}
                className="lsp-range"
                type="range"
                min={-4.0}
                max={4.0}
                step={0.1}
                value={outlierDelta}
                aria-label={`Perturbação vertical delta y no ponto P${selectedIdx + 1}`}
                onChange={(e) => setOutlierDelta(Number(e.target.value))}
              />
            </div>
          </div>

          {/* Esquema geométrico da projeção ortogonal em R^6 */}
          <div className="lsp-card">
            <div className="lsp-head">
              <span className="lsp-title">Geometria em ℝ⁶: e ⊥ Im(A)</span>
              <span className="lsp-sub">∠(p, e) = {formatPt(sol.angleDeg, 2)}°</span>
            </div>
            <svg
              className="lsp-svg"
              viewBox="0 0 260 132"
              role="img"
              aria-label="Esquema geométrico da projeção ortogonal p igual a A vezes x chapéu sobre a imagem de A, com vetor resíduo e perpendicular a Im(A)"
            >
              <defs>
                <marker id={`${uid}-a1`} viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto">
                  <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="var(--chart-1, #006ba4)" />
                </marker>
                <marker id={`${uid}-a2`} viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto">
                  <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="var(--accent)" />
                </marker>
                <marker id={`${uid}-a3`} viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto">
                  <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="var(--chart-2, #b85000)" />
                </marker>
              </defs>
              {/* Plano Im(A) */}
              <polygon
                points="22,108 196,118 242,74 78,66"
                fill="var(--accent-soft)"
                stroke="var(--accent)"
                strokeWidth="1.2"
              />
              {/* Símbolo de ângulo reto 90° */}
              <polyline
                points="164,95 164,84 175,84.5"
                fill="none"
                stroke="var(--ink)"
                strokeWidth="1.3"
              />
              {/* Vetor p = Ax̂ */}
              <line x1="64" y1="96" x2="173" y2="95" stroke="var(--accent)" strokeWidth="2.5" markerEnd={`url(#${uid}-a2)`} />
              {/* Vetor y */}
              <line x1="64" y1="96" x2="174" y2="24" stroke="var(--chart-1, #006ba4)" strokeWidth="2.4" markerEnd={`url(#${uid}-a1)`} />
              {/* Vetor resíduo e = y - p */}
              <line x1="175" y1="95" x2="175" y2="27" stroke="var(--chart-2, #b85000)" strokeWidth="2.4" strokeDasharray="4 2.5" markerEnd={`url(#${uid}-a3)`} />
              {/* Origem */}
              <circle cx="64" cy="96" r="3" fill="var(--ink)" />
              {/* Rótulos com paintOrder="stroke" */}
              <text x="110" y="54" fontSize="11" fontWeight="700" fill="var(--chart-1, #006ba4)" stroke="var(--paper)" strokeWidth={3.5} paintOrder="stroke" fontFamily="var(--font-mono, monospace)">
                y
              </text>
              <text x="115" y="109" fontSize="10.5" fontWeight="700" fill="var(--accent)" stroke="var(--paper)" strokeWidth={3.5} paintOrder="stroke" fontFamily="var(--font-mono, monospace)">
                p = Ax̂
              </text>
              <text x="184" y="61" fontSize="10.5" fontWeight="700" fill="var(--chart-2, #b85000)" stroke="var(--paper)" strokeWidth={3.5} paintOrder="stroke" fontFamily="var(--font-mono, monospace)">
                e = y − p
              </text>
              <text x="206" y="104" fontSize="10" fontWeight="700" fill="var(--muted)" stroke="var(--paper)" strokeWidth={3} paintOrder="stroke" fontFamily="var(--font-mono, monospace)">
                Im(A)
              </text>
            </svg>
          </div>

          {/* Equações normais A^T A x = A^T y e ortogonalidade */}
          <div className="lsp-card">
            <div className="lsp-head">
              <span className="lsp-title">Equações normais: AᵀA x̂ = Aᵀy</span>
            </div>
            <div className="lsp-eq-panel">
              <div className="lsp-eq-row">
                <span className="lsp-mat2">
                  <span>{formatPt(sol.g11, 2)}</span>
                  <span>{formatPt(sol.g12, 2)}</span>
                  <span>{formatPt(sol.g12, 2)}</span>
                  <span>{formatPt(sol.g22, 2)}</span>
                </span>
                <span className="lsp-vec2">
                  <span style={{ color: 'var(--accent)', fontWeight: 700 }}>{formatPt(sol.c0, 2)}</span>
                  <span style={{ color: 'var(--accent)', fontWeight: 700 }}>{formatPt(sol.c1, 2)}</span>
                </span>
                <span>=</span>
                <span className="lsp-vec2">
                  <span>{formatPt(sol.aty0, 2)}</span>
                  <span>{formatPt(sol.aty1, 2)}</span>
                </span>
              </div>

              <div className="lsp-ortho-box">
                <div>
                  (Aᵀe)₁ = ∑eᵢ = <span className="lsp-ok-txt">{formatSciPt(sol.ate0, 2)}</span>
                </div>
                <div>
                  (Aᵀe)₂ = ∑tᵢeᵢ = <span className="lsp-ok-txt">{formatSciPt(sol.ate1, 2)}</span>
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* Métricas ao vivo */}
      <div className="lsp-metrics" aria-live="polite">
        <div className="lsp-metric">
          <div className="lsp-metric-label">Parâmetros x̂ = (c₀; c₁)ᵀ</div>
          <div className="lsp-metric-value">
            ({formatPt(sol.c0, 2)}; {formatPt(sol.c1, 2)})ᵀ
          </div>
          <div className="lsp-metric-sub">R² = {formatPt(sol.rSquared, 3)}</div>
        </div>

        <div className="lsp-metric">
          <div className="lsp-metric-label">Norma do resíduo ‖e‖₂</div>
          <div className="lsp-metric-value">{formatPt(sol.resNorm, 3)}</div>
          <div className="lsp-metric-sub">SQE = ‖e‖₂² = {formatPt(sol.resNormSq, 3)}</div>
        </div>

        <div className="lsp-metric">
          <div className="lsp-metric-label">Ortogonalidade ‖Aᵀe‖₂</div>
          <div className="lsp-metric-value lsp-metric-value--ok">{formatSciPt(sol.ateNorm, 2)}</div>
          <div className="lsp-metric-sub">e ⊥ Im(A) verificado</div>
        </div>

        <div className="lsp-metric">
          <div className="lsp-metric-label">Condição κ₂(AᵀA)</div>
          <div className={`lsp-metric-value ${sol.condATA > 500 ? 'lsp-metric-value--warn' : ''}`}>
            {formatSciPt(sol.condATA, 2)}
          </div>
          <div className="lsp-metric-sub">
            {sol.condATA > 500 ? 'Mal condicionada (quadrático!)' : 'Bem condicionada'}
          </div>
        </div>
      </div>
    </div>
  );
}

export const leastSquaresProjectionLabWidget: WidgetDefinition<LeastSquaresProjectionProps> = {
  id: 'least-squares-projection-lab',
  bookSlug: 'algebra-linear',
  kind: 'interactive_lab',
  title: 'Mínimos quadrados, equações normais AᵀAx̂ = Aᵀy e projeção ortogonal',
  propsSchema: leastSquaresProjectionPropsSchema,
  defaultProps: LEAST_SQUARES_PROJECTION_DEFAULT_PROPS,
  Component: LeastSquaresProjectionLabComponent,
};

export default leastSquaresProjectionLabWidget;

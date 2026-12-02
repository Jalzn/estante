import { useEffect, useId, useMemo, useState } from 'react';
import { z } from 'zod';
import type { WidgetDefinition } from '../types';

export const ropeRotationPropsSchema = z
  .object({
    posM: z.number().int().min(0).max(64).default(1),
    posN: z.number().int().min(0).max(64).default(4),
    baseTheta: z.number().min(100).max(1000000).default(10000),
    pairIndex: z.number().int().min(0).max(3).default(0),
  })
  .strict();

export type RopeRotationProps = z.infer<typeof ropeRotationPropsSchema>;

export const ROPE_ROTATION_DEFAULT_PROPS: RopeRotationProps = {
  posM: 1,
  posN: 4,
  baseTheta: 10000,
  pairIndex: 0,
};

const DK_MODEL = 8;
const NUM_PAIRS = DK_MODEL / 2; // 4 pares: i = 0, 1, 2, 3
const BASE_Q_NORM = 1.0;
const BASE_K_NORM = 0.85;
const DECAY_DIM = 64;
const MAX_POS = 64;

interface Vec2 {
  x: number;
  y: number;
}

export interface RopePairState {
  pairIndex: number;
  theta: number;
  angleM: number;
  angleN: number;
  relAngle: number;
  rq: Vec2;
  rk: Vec2;
  normRq: number;
  normRk: number;
  dotDirect: number;
  dotRelative: number;
}

export interface RopeComputation {
  posM: number;
  posN: number;
  delta: number;
  absDelta: number;
  baseTheta: number;
  pairIndex: number;
  pairs: RopePairState[];
  activePair: RopePairState;
  totalDotDirect: number;
  totalDotRelative: number;
  totalNormQ: number;
  totalNormK: number;
  decayCurveCurrent: { d: number; val: number }[];
  decayCurveAlt: { d: number; val: number }[];
  altBaseTheta: number;
  currentDecayAtDelta: number;
  altDecayAtDelta: number;
}

function formatPt(value: number, digits = 3): string {
  const safe = Math.abs(value) < 1e-12 ? 0 : value;
  return safe.toFixed(digits).replace('.', ',');
}

function formatIntPt(value: number): string {
  return Math.round(value)
    .toString()
    .replace(/\B(?=(\d{3})+(?!\d))/g, ' ');
}

function formatTheta(theta: number): string {
  if (theta >= 0.01) return formatPt(theta, 4);
  if (theta >= 0.0001) return formatPt(theta, 5);
  return theta.toExponential(2).replace('.', ',');
}

function rotate2D(v: Vec2, angle: number): Vec2 {
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  return {
    x: v.x * c - v.y * s,
    y: v.x * s + v.y * c,
  };
}

function computeLongRangeDecay(delta: number, baseTheta: number): number {
  const halfD = DECAY_DIM / 2;
  let sum = 0;
  for (let i = 0; i < halfD; i += 1) {
    const freq = Math.pow(baseTheta, (-2 * i) / DECAY_DIM);
    sum += Math.cos(delta * freq);
  }
  return sum / halfD;
}

export function computeRopeState(
  posM: number,
  posN: number,
  baseTheta: number,
  pairIndex: number,
): RopeComputation {
  const safeM = Math.max(0, Math.min(MAX_POS, Math.round(posM)));
  const safeN = Math.max(0, Math.min(MAX_POS, Math.round(posN)));
  const safePair = Math.max(0, Math.min(NUM_PAIRS - 1, Math.round(pairIndex)));
  const delta = safeN - safeM;
  const absDelta = Math.abs(delta);

  const q0: Vec2 = { x: BASE_Q_NORM, y: 0 };
  const k0: Vec2 = { x: BASE_K_NORM, y: 0 };

  const pairs: RopePairState[] = [];
  let totalDotDirect = 0;
  let totalDotRelative = 0;

  for (let i = 0; i < NUM_PAIRS; i += 1) {
    const theta = Math.pow(baseTheta, (-2 * i) / DK_MODEL);
    const angleM = safeM * theta;
    const angleN = safeN * theta;
    const relAngle = delta * theta;

    const rq = rotate2D(q0, angleM);
    const rk = rotate2D(k0, angleN);
    const rkRel = rotate2D(k0, relAngle);

    const dotDirect = rq.x * rk.x + rq.y * rk.y;
    const dotRelative = q0.x * rkRel.x + q0.y * rkRel.y;

    totalDotDirect += dotDirect;
    totalDotRelative += dotRelative;

    pairs.push({
      pairIndex: i,
      theta,
      angleM,
      angleN,
      relAngle,
      rq,
      rk,
      normRq: Math.hypot(rq.x, rq.y),
      normRk: Math.hypot(rk.x, rk.y),
      dotDirect,
      dotRelative,
    });
  }

  const altBaseTheta = Math.abs(baseTheta - 500000) < 1 ? 10000 : 500000;
  const decayCurveCurrent: { d: number; val: number }[] = [];
  const decayCurveAlt: { d: number; val: number }[] = [];

  for (let d = 0; d <= MAX_POS; d += 1) {
    decayCurveCurrent.push({ d, val: computeLongRangeDecay(d, baseTheta) });
    decayCurveAlt.push({ d, val: computeLongRangeDecay(d, altBaseTheta) });
  }

  return {
    posM: safeM,
    posN: safeN,
    delta,
    absDelta,
    baseTheta,
    pairIndex: safePair,
    pairs,
    activePair: pairs[safePair],
    totalDotDirect,
    totalDotRelative,
    totalNormQ: Math.sqrt(NUM_PAIRS) * BASE_Q_NORM,
    totalNormK: Math.sqrt(NUM_PAIRS) * BASE_K_NORM,
    decayCurveCurrent,
    decayCurveAlt,
    altBaseTheta,
    currentDecayAtDelta: computeLongRangeDecay(absDelta, baseTheta),
    altDecayAtDelta: computeLongRangeDecay(absDelta, altBaseTheta),
  };
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function normalizeSignedAngle(rad: number): number {
  let a = ((rad + Math.PI) % (2 * Math.PI) + 2 * Math.PI) % (2 * Math.PI) - Math.PI;
  if (Math.abs(a + Math.PI) < 1e-9) a = Math.PI;
  return a;
}

function RopeRotationLabComponent(props: RopeRotationProps) {
  const uid = useId();
  const [posM, setPosM] = useState<number>(props.posM);
  const [posN, setPosN] = useState<number>(props.posN);
  const [baseTheta, setBaseTheta] = useState<number>(props.baseTheta);
  const [pairIndex, setPairIndex] = useState<number>(props.pairIndex);
  const [shiftCount, setShiftCount] = useState<number>(0);

  useEffect(() => {
    setPosM(props.posM);
    setPosN(props.posN);
    setBaseTheta(props.baseTheta);
    setPairIndex(props.pairIndex);
    setShiftCount(0);
  }, [props.posM, props.posN, props.baseTheta, props.pairIndex]);

  const state = useMemo(
    () => computeRopeState(posM, posN, baseTheta, pairIndex),
    [posM, posN, baseTheta, pairIndex],
  );

  const canShiftPlus4 = posM + 4 <= MAX_POS && posN + 4 <= MAX_POS;
  const canShiftMinus4 = posM - 4 >= 0 && posN - 4 >= 0;

  const handleShiftPlus4 = () => {
    if (!canShiftPlus4) return;
    setPosM((m) => m + 4);
    setPosN((n) => n + 4);
    setShiftCount((c) => c + 1);
  };

  const handleShiftMinus4 = () => {
    if (!canShiftMinus4) return;
    setPosM((m) => m - 4);
    setPosN((n) => n - 4);
    setShiftCount((c) => c + 1);
  };

  const handleReset = () => {
    setPosM(props.posM);
    setPosN(props.posN);
    setBaseTheta(props.baseTheta);
    setPairIndex(props.pairIndex);
    setShiftCount(0);
  };

  // Geometria do plano 2D SVG
  const planeSize = 290;
  const cx = planeSize / 2;
  const cy = planeSize / 2;
  const radius = 104;
  const toSvgX = (x: number) => cx + x * radius;
  const toSvgY = (y: number) => cy - y * radius;

  const active = state.activePair;
  const qTip = { x: toSvgX(active.rq.x), y: toSvgY(active.rq.y) };
  const kTip = { x: toSvgX(active.rk.x), y: toSvgY(active.rk.y) };

  // Arco do ângulo relativo menor entre R_m q e R_n k
  const signedRel = normalizeSignedAngle(active.relAngle);
  const arcRadius = 40;
  const arcPath = useMemo(() => {
    if (Math.abs(signedRel) < 0.015) return '';
    const steps = 28;
    const pts: string[] = [];
    for (let s = 0; s <= steps; s += 1) {
      const a = active.angleM + (signedRel * s) / steps;
      const px = cx + Math.cos(a) * arcRadius;
      const py = cy - Math.sin(a) * arcRadius;
      pts.push(`${s === 0 ? 'M' : 'L'} ${px.toFixed(2)} ${py.toFixed(2)}`);
    }
    return pts.join(' ');
  }, [active.angleM, signedRel]);

  const arcSectorPath = useMemo(() => {
    if (!arcPath) return '';
    return `M ${cx} ${cy} ${arcPath.replace(/^M/, 'L')} Z`;
  }, [arcPath]);

  const midAngle = active.angleM + signedRel / 2;
  const arcLabelPos = {
    x: clamp(cx + Math.cos(midAngle) * (arcRadius + 19), 34, planeSize - 34),
    y: clamp(cy - Math.sin(midAngle) * (arcRadius + 19), 24, planeSize - 20),
  };

  // Rótulos das pontas dos vetores com proteção contra sobreposição
  const qLabelRaw = {
    x: clamp(cx + active.rq.x * (radius + 22), 30, planeSize - 30),
    y: clamp(cy - active.rq.y * (radius + 22), 20, planeSize - 16),
  };
  let kLabelPos = {
    x: clamp(cx + active.rk.x * (radius + 22), 30, planeSize - 30),
    y: clamp(cy - active.rk.y * (radius + 22), 20, planeSize - 16),
  };
  if (Math.hypot(kLabelPos.x - qLabelRaw.x, kLabelPos.y - qLabelRaw.y) < 34) {
    // Desloca o rótulo de R_n k para o lado perpendicular do vetor
    const perpX = -active.rk.y / Math.max(0.01, active.normRk);
    const perpY = active.rk.x / Math.max(0.01, active.normRk);
    kLabelPos = {
      x: clamp(kTip.x + perpX * 26, 30, planeSize - 30),
      y: clamp(kTip.y - perpY * 26, 20, planeSize - 16),
    };
  }

  // Geometria da mini-curva de decaimento de longo alcance
  const curveW = 310;
  const curveH = 290;
  const cPadL = 44;
  const cPadR = 16;
  const cPadT = 26;
  const cPadB = 42;
  const cPlotW = curveW - cPadL - cPadR;
  const cPlotH = curveH - cPadT - cPadB;
  const yMin = -0.2;
  const yMax = 1.05;

  const mapDecayX = (d: number) => cPadL + (d / MAX_POS) * cPlotW;
  const mapDecayY = (v: number) =>
    cPadT + ((yMax - v) / (yMax - yMin)) * cPlotH;

  const toPolyline = (pts: { d: number; val: number }[]) =>
    pts
      .map((p, idx) => `${idx === 0 ? 'M' : 'L'} ${mapDecayX(p.d).toFixed(1)} ${mapDecayY(p.val).toFixed(1)}`)
      .join(' ');

  const currentCurvePath = useMemo(
    () => toPolyline(state.decayCurveCurrent),
    [state.decayCurveCurrent],
  );
  const altCurvePath = useMemo(
    () => toPolyline(state.decayCurveAlt),
    [state.decayCurveAlt],
  );

  const relDeg = (active.relAngle * 180) / Math.PI;
  const zeroY = mapDecayY(0);
  const deltaMarkerX = mapDecayX(state.absDelta);
  const deltaMarkerY = mapDecayY(state.currentDecayAtDelta);

  return (
    <div
      className="rope-root"
      role="region"
      aria-label="Laboratório interativo de Rotary Position Embedding (RoPE) e invariância relativa"
    >
      <style>{`
        .rope-root {
          background: transparent;
          color: var(--ink);
          font-family: var(--font-sans, 'DM Sans', system-ui, -apple-system, sans-serif);
          font-variant-numeric: tabular-nums;
          box-sizing: border-box;
          width: 100%;
          max-width: 100%;
          overflow-x: clip;
        }
        .rope-header {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 0.45rem;
          padding-bottom: 0.65rem;
          border-bottom: 1px solid var(--line);
        }
        .rope-btn-group {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          gap: 0.35rem;
        }
        .rope-group-label {
          font-size: 0.76rem;
          font-weight: 600;
          color: var(--muted);
          margin-right: 0.1rem;
        }
        .rope-btn {
          min-height: 44px;
          padding: 0.35rem 0.72rem;
          border-radius: 7px;
          border: 1px solid var(--border-strong);
          background: transparent;
          color: var(--ink);
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.79rem;
          font-weight: 600;
          white-space: nowrap;
          cursor: pointer;
          transition: background-color 140ms ease, border-color 140ms ease, color 140ms ease;
        }
        .rope-btn--sans {
          font-family: var(--font-sans, 'DM Sans', system-ui, -apple-system, sans-serif);
          font-weight: 500;
        }
        .rope-btn--cta {
          font-family: var(--font-sans, 'DM Sans', system-ui, -apple-system, sans-serif);
          background: var(--accent);
          color: var(--accent-ink, var(--paper));
          border-color: var(--accent);
          font-weight: 600;
        }
        .rope-btn--cta:hover:not(:disabled) {
          background: var(--accent);
          filter: brightness(1.06);
          color: var(--accent-ink, var(--paper));
        }
        .rope-btn:hover:not(:disabled):not(.rope-btn--cta) {
          background: var(--accent-soft);
          border-color: var(--accent);
          color: var(--ink);
        }
        .rope-btn:disabled {
          opacity: 0.45;
          cursor: not-allowed;
        }
        .rope-btn[data-active="true"] {
          background: var(--accent);
          color: var(--accent-ink, var(--paper));
          border-color: var(--accent);
        }
        .rope-btn--reset {
          border-color: var(--line);
          color: var(--muted);
        }
        .rope-btn:focus-visible,
        .rope-range:focus-visible {
          outline: 2px solid var(--focus-ring);
          outline-offset: 2px;
        }
        .rope-controls {
          display: grid;
          grid-template-columns: repeat(2, minmax(0, 1fr));
          gap: 0.75rem 1.2rem;
          padding: 0.75rem 0;
          border-bottom: 1px solid var(--line);
        }
        .rope-slider-box {
          min-width: 0;
        }
        .rope-slider-top {
          display: flex;
          justify-content: space-between;
          align-items: baseline;
          gap: 0.4rem;
          margin-bottom: 0.18rem;
        }
        .rope-slider-label {
          font-size: 0.8rem;
          font-weight: 600;
          color: var(--ink);
        }
        .rope-pill {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.76rem;
          font-weight: 700;
          padding: 0.08rem 0.45rem;
          border-radius: 999px;
          background: color-mix(in srgb, var(--chart-1, #006ba4) 15%, var(--paper));
          color: var(--chart-1, #006ba4);
          white-space: nowrap;
        }
        .rope-pill--k {
          background: color-mix(in srgb, var(--chart-2, #b85000) 15%, var(--paper));
          color: var(--chart-2, #b85000);
        }
        .rope-range {
          width: 100%;
          accent-color: var(--chart-1, #006ba4);
          cursor: pointer;
          margin: 0;
          height: 24px;
          display: block;
        }
        .rope-range--k {
          accent-color: var(--chart-2, #b85000);
        }
        .rope-shift-strip {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 0.55rem 0.85rem;
          padding: 0.65rem 0;
          border-bottom: 1px solid var(--line);
        }
        .rope-invariance-badge {
          display: inline-flex;
          flex-wrap: wrap;
          align-items: center;
          gap: 0.4rem;
          padding: 0.36rem 0.65rem;
          border-radius: 8px;
          background: var(--ok-soft, var(--accent-soft));
          border: 1px solid color-mix(in srgb, var(--ok) 45%, var(--line));
          font-size: 0.78rem;
          color: var(--ink);
        }
        .rope-invariance-badge strong {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          color: var(--ok);
        }
        .rope-metrics {
          display: grid;
          grid-template-columns: repeat(4, minmax(0, 1fr));
          padding: 0.7rem 0;
          border-bottom: 1px solid var(--line);
          gap: 0.5rem 0;
        }
        .rope-metric {
          padding: 0 0.75rem;
          min-width: 0;
        }
        .rope-metric:first-child {
          padding-left: 0;
        }
        .rope-metric:last-child {
          padding-right: 0;
        }
        .rope-metric + .rope-metric {
          border-left: 1px solid var(--line);
        }
        .rope-metric-label {
          font-size: 0.72rem;
          color: var(--muted);
          margin-bottom: 0.14rem;
          line-height: 1.25;
        }
        .rope-metric-value {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.96rem;
          font-weight: 700;
          color: var(--ink);
          line-height: 1.25;
        }
        .rope-metric-value--accent {
          color: var(--accent);
        }
        .rope-metric-value--ok {
          color: var(--ok);
        }
        .rope-metric-sub {
          font-size: 0.7rem;
          color: var(--muted);
          margin-top: 0.12rem;
          line-height: 1.25;
        }
        .rope-panels {
          display: grid;
          grid-template-columns: repeat(2, minmax(0, 1fr));
          gap: 0.9rem;
          padding-top: 0.8rem;
        }
        .rope-panel {
          display: flex;
          flex-direction: column;
          gap: 0.45rem;
          padding: 0.7rem;
          border-radius: 10px;
          background: var(--surface);
          border: 1px solid var(--line);
          min-width: 0;
        }
        .rope-panel-head {
          display: flex;
          flex-wrap: wrap;
          align-items: baseline;
          justify-content: space-between;
          gap: 0.35rem;
        }
        .rope-panel-title {
          font-size: 0.82rem;
          font-weight: 700;
          color: var(--ink);
        }
        .rope-panel-sub {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.72rem;
          color: var(--muted);
        }
        .rope-svg {
          width: 100%;
          height: auto;
          display: block;
          background: var(--paper);
          border: 1px solid var(--line);
          border-radius: 8px;
        }
        .rope-legend {
          display: flex;
          flex-wrap: wrap;
          gap: 0.45rem 0.9rem;
          font-size: 0.73rem;
          color: var(--muted);
        }
        .rope-legend-item {
          display: inline-flex;
          align-items: center;
          gap: 0.35rem;
        }
        .rope-swatch {
          width: 16px;
          height: 0;
          display: inline-block;
        }
        .rope-swatch--c1 {
          border-top: 2.5px solid var(--chart-1, #006ba4);
        }
        .rope-swatch--c2 {
          border-top: 2.5px solid var(--chart-2, #b85000);
        }
        .rope-swatch--dashed {
          border-top: 2px dashed var(--chart-2, #b85000);
        }
        @media (max-width: 720px) {
          .rope-controls,
          .rope-panels {
            grid-template-columns: 1fr;
          }
          .rope-metrics {
            grid-template-columns: repeat(2, minmax(0, 1fr));
            row-gap: 0.65rem;
          }
          .rope-metric:nth-child(3) {
            padding-left: 0;
            border-left: none;
          }
        }
      `}</style>

      <div className="rope-header">
        <div className="rope-btn-group" role="group" aria-label="Selecionar par de frequência i em d_k = 8">
          <span className="rope-group-label">Par i (dₖ=8):</span>
          {[0, 1, 2, 3].map((idx) => (
            <button
              key={idx}
              type="button"
              className="rope-btn"
              data-active={state.pairIndex === idx}
              aria-label={`Selecionar par de dimensões i igual a ${idx} com frequência theta_${idx}`}
              onClick={() => setPairIndex(idx)}
            >
              i={idx}
            </button>
          ))}
        </div>

        <div className="rope-btn-group" role="group" aria-label="Selecionar base de frequência b do RoPE">
          <span className="rope-group-label">Base b:</span>
          {[10000, 500000].map((b) => (
            <button
              key={b}
              type="button"
              className="rope-btn"
              data-active={Math.abs(state.baseTheta - b) < 1}
              aria-label={`Definir base b igual a ${formatIntPt(b)}`}
              onClick={() => setBaseTheta(b)}
            >
              {formatIntPt(b)}
            </button>
          ))}
          <button
            type="button"
            className="rope-btn rope-btn--sans rope-btn--reset"
            aria-label="Resetar posições, par e base do RoPE"
            onClick={handleReset}
          >
            Resetar
          </button>
        </div>
      </div>

      <div className="rope-controls">
        <div className="rope-slider-box">
          <div className="rope-slider-top">
            <label className="rope-slider-label" htmlFor={`${uid}-pos-m`}>
              Posição da consulta (m)
            </label>
            <span className="rope-pill">
              m = {state.posM} · mθᵢ = {formatPt(active.angleM, 2)} rad
            </span>
          </div>
          <input
            id={`${uid}-pos-m`}
            className="rope-range"
            type="range"
            min={0}
            max={MAX_POS}
            step={1}
            value={state.posM}
            aria-label="Posição m da consulta entre 0 e 64"
            onChange={(e) => setPosM(Number(e.target.value))}
          />
        </div>

        <div className="rope-slider-box">
          <div className="rope-slider-top">
            <label className="rope-slider-label" htmlFor={`${uid}-pos-n`}>
              Posição da chave (n)
            </label>
            <span className="rope-pill rope-pill--k">
              n = {state.posN} · nθᵢ = {formatPt(active.angleN, 2)} rad
            </span>
          </div>
          <input
            id={`${uid}-pos-n`}
            className="rope-range rope-range--k"
            type="range"
            min={0}
            max={MAX_POS}
            step={1}
            value={state.posN}
            aria-label="Posição n da chave entre 0 e 64"
            onChange={(e) => setPosN(Number(e.target.value))}
          />
        </div>
      </div>

      <div className="rope-shift-strip">
        <div className="rope-btn-group">
          <button
            type="button"
            className="rope-btn rope-btn--cta"
            disabled={!canShiftPlus4}
            aria-label="Transladar m e n juntos em mais 4 posições para testar invariância relativa"
            onClick={handleShiftPlus4}
          >
            Transladar (m, n) → (m+4, n+4)
          </button>
          <button
            type="button"
            className="rope-btn rope-btn--sans"
            disabled={!canShiftMinus4}
            aria-label="Transladar m e n juntos em menos 4 posições"
            onClick={handleShiftMinus4}
          >
            ← (−4, −4)
          </button>
        </div>

        <div className="rope-invariance-badge" aria-live="polite">
          <span>
            Distância relativa <strong>Δ = n − m = {state.delta >= 0 ? `+${state.delta}` : state.delta}</strong>
          </span>
          <span>·</span>
          <span>
            {shiftCount > 0
              ? `Transladado ${shiftCount}× — produto interno rigorosamente invariante!`
              : 'Clique em Transladar para girar ambos os vetores mantendo Δ fixo.'}
          </span>
        </div>
      </div>

      <div className="rope-metrics" aria-live="polite">
        <div className="rope-metric">
          <div className="rope-metric-label">Frequência θᵢ e ângulo relativo</div>
          <div className="rope-metric-value rope-metric-value--accent">
            {formatPt(active.relAngle, 3)} rad
          </div>
          <div className="rope-metric-sub">
            θ_{state.pairIndex} = {formatTheta(active.theta)} ({formatPt(relDeg, 1)}°)
          </div>
        </div>

        <div className="rope-metric">
          <div className="rope-metric-label">Normas preservadas (ortogonal)</div>
          <div className="rope-metric-value">
            {formatPt(active.normRq, 2)} · {formatPt(active.normRk, 2)}
          </div>
          <div className="rope-metric-sub">
            ‖Rₘq⁽ⁱ⁾‖ = ‖q⁽ⁱ⁾‖ e ‖Rₙk⁽ⁱ⁾‖ = ‖k⁽ⁱ⁾‖
          </div>
        </div>

        <div className="rope-metric">
          <div className="rope-metric-label">Produto interno no par i={state.pairIndex}</div>
          <div className="rope-metric-value rope-metric-value--ok">
            {formatPt(active.dotDirect, 4)}
          </div>
          <div className="rope-metric-sub">
            qᵀR_(n−m)k = {formatPt(active.dotRelative, 4)} (idêntico)
          </div>
        </div>

        <div className="rope-metric">
          <div className="rope-metric-label">Produto interno total (dₖ = 8)</div>
          <div className="rope-metric-value rope-metric-value--ok">
            {formatPt(state.totalDotDirect, 4)}
          </div>
          <div className="rope-metric-sub">
            Soma nos 4 pares (só depende de n − m)
          </div>
        </div>
      </div>

      <div className="rope-panels">
        {/* Painel 1: Plano 2D de rotação */}
        <div className="rope-panel">
          <div className="rope-panel-head">
            <span className="rope-panel-title">
              Plano 2D do par i = {state.pairIndex} (dims {2 * state.pairIndex}, {2 * state.pairIndex + 1})
            </span>
            <span className="rope-panel-sub">θᵢ = b^(−2i/8)</span>
          </div>

          <svg
            className="rope-svg"
            viewBox={`0 0 ${planeSize} ${planeSize}`}
            role="img"
            aria-label={`Plano bidimensional de rotação RoPE para o par ${state.pairIndex} com consulta na posição ${state.posM} e chave na posição ${state.posN}, formando ângulo relativo de ${formatPt(active.relAngle, 2)} radianos`}
          >
            <defs>
              <marker
                id={`${uid}-arr-q`}
                viewBox="0 0 10 10"
                refX="8"
                refY="5"
                markerWidth="6.5"
                markerHeight="6.5"
                orient="auto"
              >
                <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="var(--chart-1, #006ba4)" />
              </marker>
              <marker
                id={`${uid}-arr-k`}
                viewBox="0 0 10 10"
                refX="8"
                refY="5"
                markerWidth="6.5"
                markerHeight="6.5"
                orient="auto"
              >
                <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="var(--chart-2, #b85000)" />
              </marker>
            </defs>

            {/* Eixos */}
            <line
              x1={20}
              y1={cy}
              x2={planeSize - 20}
              y2={cy}
              stroke="var(--border-strong)"
              strokeWidth="1.1"
            />
            <line
              x1={cx}
              y1={20}
              x2={cx}
              y2={planeSize - 20}
              stroke="var(--border-strong)"
              strokeWidth="1.1"
            />
            <text
              x={planeSize - 18}
              y={cy - 7}
              textAnchor="end"
              fontSize="10"
              fill="var(--muted)"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              e_{2 * state.pairIndex}
            </text>
            <text
              x={cx + 7}
              y={26}
              fontSize="10"
              fill="var(--muted)"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              e_{2 * state.pairIndex + 1}
            </text>

            {/* Círculos de norma constante */}
            <circle
              cx={cx}
              cy={cy}
              r={radius * BASE_Q_NORM}
              fill="none"
              stroke="var(--line)"
              strokeWidth="1.4"
            />
            <circle
              cx={cx}
              cy={cy}
              r={radius * BASE_K_NORM}
              fill="none"
              stroke="var(--line)"
              strokeWidth="1"
              strokeDasharray="4 4"
            />

            {/* Setor e arco do ângulo relativo (n-m)*theta_i */}
            {arcSectorPath && (
              <path
                d={arcSectorPath}
                fill="var(--accent)"
                fillOpacity="0.16"
              />
            )}
            {arcPath && (
              <path
                d={arcPath}
                fill="none"
                stroke="var(--accent)"
                strokeWidth="2.2"
              />
            )}

            {/* Vetor R_m q */}
            <line
              x1={cx}
              y1={cy}
              x2={qTip.x}
              y2={qTip.y}
              stroke="var(--chart-1, #006ba4)"
              strokeWidth="2.8"
              markerEnd={`url(#${uid}-arr-q)`}
            />
            <text
              x={qLabelRaw.x}
              y={qLabelRaw.y}
              textAnchor="middle"
              fontSize="11.5"
              fontWeight="700"
              fill="var(--chart-1, #006ba4)"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              Rₘq
            </text>

            {/* Vetor R_n k */}
            <line
              x1={cx}
              y1={cy}
              x2={kTip.x}
              y2={kTip.y}
              stroke="var(--chart-2, #b85000)"
              strokeWidth="2.8"
              markerEnd={`url(#${uid}-arr-k)`}
            />
            <text
              x={kLabelPos.x}
              y={kLabelPos.y}
              textAnchor="middle"
              fontSize="11.5"
              fontWeight="700"
              fill="var(--chart-2, #b85000)"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              Rₙk
            </text>

            {/* Rótulo do arco relativo */}
            {arcPath && (
              <g>
                <rect
                  x={arcLabelPos.x - 32}
                  y={arcLabelPos.y - 10}
                  width={64}
                  height={18}
                  rx="4"
                  fill="var(--paper)"
                  fillOpacity="0.92"
                  stroke="var(--accent)"
                  strokeWidth="1"
                />
                <text
                  x={arcLabelPos.x}
                  y={arcLabelPos.y + 3}
                  textAnchor="middle"
                  fontSize="9.8"
                  fontWeight="700"
                  fill="var(--accent)"
                  fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                >
                  Δθ={formatPt(signedRel, 2)}
                </text>
              </g>
            )}

            <circle cx={cx} cy={cy} r="3.2" fill="var(--ink)" />
          </svg>

          <div className="rope-legend">
            <span className="rope-legend-item">
              <span className="rope-swatch rope-swatch--c1" aria-hidden="true" />
              <span>Rₘq (norma 1,00)</span>
            </span>
            <span className="rope-legend-item">
              <span className="rope-swatch rope-swatch--c2" aria-hidden="true" />
              <span>Rₙk (norma 0,85)</span>
            </span>
          </div>
        </div>

        {/* Painel 2: Mini-curva de decaimento de longo alcance */}
        <div className="rope-panel">
          <div className="rope-panel-head">
            <span className="rope-panel-title">Decaimento de longo alcance vs. |n − m|</span>
            <span className="rope-panel-sub">média cos(Δθᵢ) em d = 64</span>
          </div>

          <svg
            className="rope-svg"
            viewBox={`0 0 ${curveW} ${curveH}`}
            role="img"
            aria-label={`Curva de decaimento de longo alcance do RoPE em função da distância relativa de 0 a 64, comparando base ${formatIntPt(state.baseTheta)} e base ${formatIntPt(state.altBaseTheta)}`}
          >
            {/* Grade horizontal */}
            {[0, 0.25, 0.5, 0.75, 1].map((tick) => {
              const y = mapDecayY(tick);
              return (
                <g key={`gy-${tick}`}>
                  <line
                    x1={cPadL}
                    y1={y}
                    x2={curveW - cPadR}
                    y2={y}
                    stroke={tick === 0 ? 'var(--border-strong)' : 'var(--line)'}
                    strokeWidth={tick === 0 ? '1.2' : '0.9'}
                  />
                  <text
                    x={cPadL - 6}
                    y={y + 3.5}
                    textAnchor="end"
                    fontSize="9.8"
                    fill="var(--muted)"
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    {formatPt(tick, 2)}
                  </text>
                </g>
              );
            })}

            {/* Grade vertical de |n-m| */}
            {[0, 16, 32, 48, 64].map((tick) => {
              const x = mapDecayX(tick);
              return (
                <g key={`gx-${tick}`}>
                  <line
                    x1={x}
                    y1={cPadT}
                    x2={x}
                    y2={curveH - cPadB}
                    stroke="var(--line)"
                    strokeWidth="0.9"
                  />
                  <text
                    x={x}
                    y={curveH - cPadB + 15}
                    textAnchor="middle"
                    fontSize="9.8"
                    fill="var(--muted)"
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    {tick}
                  </text>
                </g>
              );
            })}

            {/* Título do eixo X */}
            <text
              x={cPadL + cPlotW / 2}
              y={curveH - 9}
              textAnchor="middle"
              fontSize="10.2"
              fill="var(--muted)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              Distância relativa |n − m| (tokens)
            </text>

            {/* Curva de base alternativa (tracejada) */}
            <path
              d={altCurvePath}
              fill="none"
              stroke="var(--chart-2, #b85000)"
              strokeWidth="2"
              strokeDasharray="5 4"
            />

            {/* Curva da base ativa (sólida) */}
            <path
              d={currentCurvePath}
              fill="none"
              stroke="var(--chart-1, #006ba4)"
              strokeWidth="2.5"
            />

            {/* Marcador vertical do deslocamento atual |n-m| */}
            <line
              x1={deltaMarkerX}
              y1={cPadT}
              x2={deltaMarkerX}
              y2={zeroY}
              stroke="var(--accent)"
              strokeWidth="1.5"
              strokeDasharray="3 3"
            />
            <circle
              cx={deltaMarkerX}
              cy={deltaMarkerY}
              r="5"
              fill="var(--accent)"
              stroke="var(--paper)"
              strokeWidth="1.8"
            />

            {/* Rótulo do ponto atual */}
            {(() => {
              const boxW = 94;
              const boxX = clamp(deltaMarkerX - boxW / 2, cPadL + 4, curveW - cPadR - boxW - 2);
              const boxY = Math.max(cPadT + 2, deltaMarkerY - 28);
              return (
                <g>
                  <rect
                    x={boxX}
                    y={boxY}
                    width={boxW}
                    height={20}
                    rx="4"
                    fill="var(--paper)"
                    stroke="var(--accent)"
                    strokeWidth="1.1"
                  />
                  <text
                    x={boxX + boxW / 2}
                    y={boxY + 13.5}
                    textAnchor="middle"
                    fontSize="9.8"
                    fontWeight="700"
                    fill="var(--accent)"
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    |Δ|={state.absDelta}: {formatPt(state.currentDecayAtDelta, 2)}
                  </text>
                </g>
              );
            })()}
          </svg>

          <div className="rope-legend">
            <span className="rope-legend-item">
              <span className="rope-swatch rope-swatch--c1" aria-hidden="true" />
              <span>Ativa: b = {formatIntPt(state.baseTheta)}</span>
            </span>
            <span className="rope-legend-item">
              <span className="rope-swatch rope-swatch--dashed" aria-hidden="true" />
              <span>Comparação: b = {formatIntPt(state.altBaseTheta)}</span>
            </span>
          </div>
        </div>
      </div>
    </div>
  );
}

export const ropeRotationLabWidget: WidgetDefinition<RopeRotationProps> = {
  id: 'rope-rotation-lab',
  bookSlug: 'transformers-llms',
  kind: 'interactive_lab',
  title: 'Rotary Position Embedding (RoPE): rotação 2D e invariância relativa',
  propsSchema: ropeRotationPropsSchema,
  defaultProps: ROPE_ROTATION_DEFAULT_PROPS,
  Component: RopeRotationLabComponent,
};

export default ropeRotationLabWidget;

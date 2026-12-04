import { useEffect, useId, useMemo, useState } from 'react';
import { z } from 'zod';
import type { WidgetDefinition } from '../types';

export const vlmAlignmentPropsSchema = z
  .object({
    beta: z.number().min(0.05).max(1.0).default(0.1),
    segmentWeight: z.number().min(1.0).max(5.0).default(2.0),
    visualMargin: z.number().min(-3.0).max(4.0).default(1.2),
  })
  .strict();

export type VlmAlignmentProps = z.infer<typeof vlmAlignmentPropsSchema>;

export const VLM_ALIGNMENT_DEFAULT_PROPS: VlmAlignmentProps = {
  beta: 0.1,
  segmentWeight: 2.0,
  visualMargin: 1.2,
};

const UNCHANGED_TOKENS = 10;
const CORRECTED_TOKENS = 4;

// Log-probabilidades de referência (π_ref) do par ilustrativo em nats
const REF_LOGP_YW_IMG = -4.2;
const REF_LOGP_YW_CROP = -5.4;
const REF_LOGP_YL_IMG = -4.2;
const REF_LOGP_YL_CROP = -4.1;

interface AlignmentScenario {
  id: string;
  label: string;
  beta: number;
  segmentWeight: number;
  visualMargin: number;
}

const SCENARIOS: ReadonlyArray<AlignmentScenario> = [
  { id: 'aligned', label: 'Alinhado', beta: 0.25, segmentWeight: 3.0, visualMargin: 1.8 },
  { id: 'hard-neg', label: 'Negativo difícil', beta: 0.15, segmentWeight: 3.0, visualMargin: -1.6 },
  {
    id: 'displacement',
    label: 'Likelihood displacement',
    beta: 0.06,
    segmentWeight: 1.0,
    visualMargin: 2.6,
  },
];

export interface AlignmentCurvePoint {
  delta: number;
  loss: number;
  gradWeight: number;
}

export interface VlmAlignmentComputation {
  beta: number;
  segmentWeight: number;
  visualMargin: number;
  scaledMargin: number;
  dpoLoss: number;
  gradWeight: number; // sigma(-beta * Delta)
  gradSlope: number; // beta * sigma(-beta * Delta)
  correctedSharePct: number;
  unchangedSharePct: number;
  baseCorrectedSharePct: number;
  deltaW: number; // log(pi_theta(y_w|I) / pi_ref(y_w|I))
  deltaL: number; // log(pi_theta(y_l|I) / pi_ref(y_l|I)), satisfaz deltaW - deltaL === visualMargin
  logpYwImg: number;
  logpYwCrop: number;
  logpYlImg: number;
  logpYlCrop: number;
  refLogpYwImg: number;
  refLogpYwCrop: number;
  refLogpYlImg: number;
  refLogpYlCrop: number;
  visualGainYw: number; // log pi_theta(y_w|I) - log pi_theta(y_w|I_corta)
  isLikelihoodDisplacement: boolean;
  isHardNegative: boolean;
  curve: AlignmentCurvePoint[];
}

export function stableDpoLoss(zVal: number): number {
  if (zVal >= 0) {
    return Math.log1p(Math.exp(-zVal));
  }
  return -zVal + Math.log1p(Math.exp(zVal));
}

export function stableGradWeight(zVal: number): number {
  if (zVal >= 0) {
    const e = Math.exp(-zVal);
    return e / (1 + e);
  }
  return 1 / (1 + Math.exp(zVal));
}

export function computeVlmAlignmentMetrics(
  beta: number,
  segmentWeight: number,
  visualMargin: number,
): VlmAlignmentComputation {
  const safeBeta = Math.max(0.05, Math.min(1.0, beta));
  const safeW = Math.max(1.0, Math.min(5.0, segmentWeight));
  const safeDelta = Math.max(-3.0, Math.min(4.0, visualMargin));

  const scaledMargin = safeBeta * safeDelta;
  const dpoLoss = stableDpoLoss(scaledMargin);
  const gradWeight = stableGradWeight(scaledMargin);
  const gradSlope = safeBeta * gradWeight;

  // Fração da massa de gradiente alocada ao segmento corrigido (RLHF-V)
  const weightedTotal = UNCHANGED_TOKENS * 1.0 + CORRECTED_TOKENS * safeW;
  const correctedShare = (CORRECTED_TOKENS * safeW) / weightedTotal;
  const correctedSharePct = correctedShare * 100;
  const unchangedSharePct = 100 - correctedSharePct;
  const baseCorrectedSharePct = (CORRECTED_TOKENS / (UNCHANGED_TOKENS + CORRECTED_TOKENS)) * 100;

  // Decomposição exata da margem Δ_vis = δ_w - δ_l sob âncora KL (β) e foco no segmento (w_corr)
  // Quando β é muito baixo e w_corr ≈ 1, a sobreposição de prefixo arrasta δ_w para baixo
  // (likelihood displacement): tanto y_w quanto y_l perdem verossimilhança, ainda que Δ_vis > 0!
  let deltaW: number;
  if (safeDelta >= 0) {
    const sharedPrefixDrag = (1 - correctedShare) / (0.35 + 4.5 * safeBeta);
    deltaW = (0.62 - 0.85 * sharedPrefixDrag) * safeDelta;
  } else {
    deltaW = 0.45 * safeDelta;
  }
  const deltaL = deltaW - safeDelta;

  const logpYwImg = REF_LOGP_YW_IMG + deltaW;
  const logpYlImg = REF_LOGP_YL_IMG + deltaL;

  // Sensibilidade à evidência visual (imagem completa I vs. imagem cortada I_corta)
  // Sob likelihood displacement, a política descola da imagem e reduz o ganho visual S_vis
  const displacementPenalty = safeDelta > 0 ? Math.max(0, -deltaW) : 0;
  const logpYwCrop = REF_LOGP_YW_CROP + 0.25 * deltaW + 0.95 * displacementPenalty;
  const logpYlCrop = REF_LOGP_YL_CROP + 0.65 * deltaL;

  const visualGainYw = logpYwImg - logpYwCrop;

  const isLikelihoodDisplacement =
    safeDelta > 0.2 && (deltaW < -0.05 || visualGainYw < 0.35);
  const isHardNegative = safeDelta < 0;

  // Amostragem da curva L_DPO(Δ) e σ(-βΔ) em Δ ∈ [-3, 4]
  const curve: AlignmentCurvePoint[] = [];
  const steps = 70;
  for (let i = 0; i <= steps; i += 1) {
    const d = -3 + (i / steps) * 7;
    const zv = safeBeta * d;
    curve.push({
      delta: d,
      loss: stableDpoLoss(zv),
      gradWeight: stableGradWeight(zv),
    });
  }

  return {
    beta: safeBeta,
    segmentWeight: safeW,
    visualMargin: safeDelta,
    scaledMargin,
    dpoLoss,
    gradWeight,
    gradSlope,
    correctedSharePct,
    unchangedSharePct,
    baseCorrectedSharePct,
    deltaW,
    deltaL,
    logpYwImg,
    logpYwCrop,
    logpYlImg,
    logpYlCrop,
    refLogpYwImg: REF_LOGP_YW_IMG,
    refLogpYwCrop: REF_LOGP_YW_CROP,
    refLogpYlImg: REF_LOGP_YL_IMG,
    refLogpYlCrop: REF_LOGP_YL_CROP,
    visualGainYw,
    isLikelihoodDisplacement,
    isHardNegative,
    curve,
  };
}

function formatPt(value: number, digits = 2): string {
  const safe = Math.abs(value) < 1e-12 ? 0 : value;
  return safe.toFixed(digits).replace('.', ',');
}

function formatSignedPt(value: number, digits = 2): string {
  const safe = Math.abs(value) < 1e-12 ? 0 : value;
  const formatted = Math.abs(safe).toFixed(digits).replace('.', ',');
  if (safe > 0) return `+${formatted}`;
  if (safe < 0) return `−${formatted}`;
  return formatted;
}

function VlmAlignmentLabComponent(props: VlmAlignmentProps) {
  const uid = useId();
  const [beta, setBeta] = useState<number>(props.beta);
  const [segmentWeight, setSegmentWeight] = useState<number>(props.segmentWeight);
  const [visualMargin, setVisualMargin] = useState<number>(props.visualMargin);

  useEffect(() => {
    setBeta(props.beta);
    setSegmentWeight(props.segmentWeight);
    setVisualMargin(props.visualMargin);
  }, [props.beta, props.segmentWeight, props.visualMargin]);

  const data = useMemo(
    () => computeVlmAlignmentMetrics(beta, segmentWeight, visualMargin),
    [beta, segmentWeight, visualMargin],
  );

  const handleReset = () => {
    setBeta(props.beta);
    setSegmentWeight(props.segmentWeight);
    setVisualMargin(props.visualMargin);
  };

  const isScenarioActive = (s: AlignmentScenario) =>
    Math.abs(data.beta - s.beta) < 0.005 &&
    Math.abs(data.segmentWeight - s.segmentWeight) < 0.05 &&
    Math.abs(data.visualMargin - s.visualMargin) < 0.05;

  // Geometria SVG Painel 1: curva L_DPO(Δ) e peso de gradiente σ(-βΔ)
  const plotSvgW = 380;
  const plotSvgH = 296;
  const pLeft = 48;
  const pRight = 332;
  const pTop = 44;
  const pBottom = 248;
  const pW = pRight - pLeft;
  const pH = pBottom - pTop;
  const maxLossAxis = 3.5;

  const xOfDelta = (d: number) => pLeft + ((d + 3) / 7) * pW;
  const yOfLoss = (l: number) => pBottom - (Math.min(maxLossAxis, Math.max(0, l)) / maxLossAxis) * pH;
  const yOfGrad = (g: number) => pBottom - Math.min(1, Math.max(0, g)) * pH;

  const lossPath = useMemo(
    () =>
      data.curve
        .map((pt, i) => `${i === 0 ? 'M' : 'L'} ${xOfDelta(pt.delta).toFixed(1)} ${yOfLoss(pt.loss).toFixed(1)}`)
        .join(' '),
    [data.curve],
  );

  const gradPath = useMemo(
    () =>
      data.curve
        .map((pt, i) => `${i === 0 ? 'M' : 'L'} ${xOfDelta(pt.delta).toFixed(1)} ${yOfGrad(pt.gradWeight).toFixed(1)}`)
        .join(' '),
    [data.curve],
  );

  const curX = xOfDelta(data.visualMargin);
  const curYLoss = yOfLoss(data.dpoLoss);
  const curYGrad = yOfGrad(data.gradWeight);
  const badgeX = Math.max(pLeft + 34, Math.min(pRight - 34, curX));

  // Geometria SVG Painel 2: barras de log-probabilidade em I vs I_corta
  const barSvgW = 380;
  const barSvgH = 196;
  const lpMin = -9.0;
  const lpMax = -1.0;
  const bLeft = 96;
  const bW = 216;
  const lpToX = (lp: number) => {
    const clamped = Math.max(lpMin, Math.min(lpMax, lp));
    return bLeft + ((clamped - lpMin) / (lpMax - lpMin)) * bW;
  };

  const logpRows = [
    {
      id: 'yw-img',
      label: 'y_w | I',
      val: data.logpYwImg,
      refVal: data.refLogpYwImg,
      color: data.isLikelihoodDisplacement ? 'var(--warn)' : 'var(--chart-3, #007556)',
      y: 34,
    },
    {
      id: 'yw-crop',
      label: 'y_w | I_corta',
      val: data.logpYwCrop,
      refVal: data.refLogpYwCrop,
      color: 'var(--chart-1, #006ba4)',
      y: 68,
    },
    {
      id: 'yl-img',
      label: 'y_l | I',
      val: data.logpYlImg,
      refVal: data.refLogpYlImg,
      color: 'var(--chart-2, #b85000)',
      y: 108,
    },
    {
      id: 'yl-crop',
      label: 'y_l | I_corta',
      val: data.logpYlCrop,
      refVal: data.refLogpYlCrop,
      color: 'var(--chart-4, #9c3a70)',
      y: 142,
    },
  ];

  return (
    <div
      className="vla-root"
      role="region"
      aria-label="Laboratório interativo de alinhamento multimodal DPO e RLHF-V com detecção de likelihood displacement visual"
    >
      <style>{`
        .vla-root {
          background: transparent;
          color: var(--ink);
          font-family: var(--font-sans, 'DM Sans', system-ui, -apple-system, sans-serif);
          font-variant-numeric: tabular-nums;
          box-sizing: border-box;
          width: 100%;
          max-width: 100%;
          overflow-x: clip;
        }
        .vla-header {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 0.5rem;
          padding-bottom: 0.65rem;
          border-bottom: 1px solid var(--line);
        }
        .vla-btn-group {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          gap: 0.38rem;
        }
        .vla-group-label {
          font-size: 0.77rem;
          font-weight: 600;
          color: var(--muted);
          margin-right: 0.15rem;
        }
        .vla-btn {
          min-height: 44px;
          padding: 0.35rem 0.74rem;
          border-radius: 7px;
          border: 1px solid var(--border-strong);
          background: transparent;
          color: var(--ink);
          font-family: var(--font-sans, 'DM Sans', system-ui, -apple-system, sans-serif);
          font-size: 0.8rem;
          font-weight: 600;
          white-space: nowrap;
          cursor: pointer;
          transition: background-color 140ms ease, border-color 140ms ease, color 140ms ease;
        }
        .vla-btn:hover {
          background: var(--accent-soft);
          border-color: var(--accent);
        }
        .vla-btn[data-active="true"] {
          background: var(--accent);
          color: var(--accent-ink, var(--paper));
          border-color: var(--accent);
        }
        .vla-btn--warn[data-active="true"] {
          background: var(--warn);
          color: var(--paper);
          border-color: var(--warn);
        }
        .vla-btn--reset {
          border-color: var(--line);
          color: var(--muted);
          font-weight: 500;
        }
        .vla-btn:focus-visible,
        .vla-range:focus-visible {
          outline: 2px solid var(--focus-ring);
          outline-offset: 2px;
        }
        .vla-controls {
          display: grid;
          grid-template-columns: repeat(3, minmax(0, 1fr));
          gap: 0.75rem 1rem;
          padding: 0.72rem 0;
          border-bottom: 1px solid var(--line);
        }
        .vla-slider-box {
          min-width: 0;
        }
        .vla-slider-top {
          display: flex;
          flex-wrap: wrap;
          justify-content: space-between;
          align-items: baseline;
          gap: 0.3rem;
          margin-bottom: 0.25rem;
        }
        .vla-slider-label {
          font-size: 0.78rem;
          font-weight: 600;
          color: var(--ink);
        }
        .vla-pill {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.74rem;
          font-weight: 700;
          padding: 0.1rem 0.45rem;
          border-radius: 999px;
          background: var(--accent-soft);
          color: var(--accent);
          white-space: nowrap;
        }
        .vla-range {
          width: 100%;
          accent-color: var(--accent);
          cursor: pointer;
          margin: 0;
          height: 28px;
          display: block;
        }
        .vla-banner {
          margin-top: 0.7rem;
          padding: 0.56rem 0.8rem;
          border-radius: 8px;
          font-size: 0.8rem;
          line-height: 1.45;
          border-left: 3.5px solid var(--ok);
          background: var(--ok-soft, var(--accent-soft));
          color: var(--ink);
        }
        .vla-banner--warn {
          border-left-color: var(--warn);
          background: var(--warn-soft, var(--surface));
        }
        .vla-banner--info {
          border-left-color: var(--accent);
          background: var(--accent-soft);
        }
        .vla-metrics {
          display: grid;
          grid-template-columns: repeat(4, minmax(0, 1fr));
          padding: 0.7rem 0;
          border-bottom: 1px solid var(--line);
          gap: 0.5rem 0;
        }
        .vla-metric {
          padding: 0 0.65rem;
          min-width: 0;
        }
        .vla-metric:first-child { padding-left: 0; }
        .vla-metric:last-child { padding-right: 0; }
        .vla-metric + .vla-metric { border-left: 1px solid var(--line); }
        .vla-metric-label {
          font-size: 0.72rem;
          color: var(--muted);
          margin-bottom: 0.14rem;
          line-height: 1.25;
        }
        .vla-metric-value {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.96rem;
          font-weight: 700;
          color: var(--ink);
          line-height: 1.25;
        }
        .vla-metric-value--ok { color: var(--ok); }
        .vla-metric-value--warn { color: var(--warn); }
        .vla-metric-value--accent { color: var(--accent); }
        .vla-metric-sub {
          font-size: 0.7rem;
          color: var(--muted);
          margin-top: 0.12rem;
          line-height: 1.25;
        }
        .vla-panels {
          display: grid;
          grid-template-columns: repeat(2, minmax(0, 1fr));
          gap: 0.9rem;
          padding-top: 0.8rem;
        }
        .vla-panel {
          display: flex;
          flex-direction: column;
          gap: 0.5rem;
          padding: 0.72rem;
          border-radius: 10px;
          background: var(--surface);
          border: 1px solid var(--line);
          min-width: 0;
        }
        .vla-panel-head {
          display: flex;
          flex-wrap: wrap;
          align-items: baseline;
          justify-content: space-between;
          gap: 0.35rem;
        }
        .vla-panel-title {
          font-size: 0.82rem;
          font-weight: 700;
          color: var(--ink);
        }
        .vla-panel-sub {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.72rem;
          color: var(--muted);
        }
        .vla-svg {
          width: 100%;
          height: auto;
          display: block;
          background: var(--paper);
          border: 1px solid var(--line);
          border-radius: 8px;
        }
        .vla-rlhfv-card {
          padding: 0.58rem 0.66rem;
          border-radius: 8px;
          background: var(--paper);
          border: 1px solid var(--line);
          display: flex;
          flex-direction: column;
          gap: 0.45rem;
        }
        .vla-rlhfv-title {
          display: flex;
          flex-wrap: wrap;
          justify-content: space-between;
          align-items: baseline;
          gap: 0.3rem;
          font-size: 0.76rem;
          font-weight: 700;
          color: var(--ink);
        }
        .vla-rlhfv-sub {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.71rem;
          color: var(--muted);
        }
        .vla-seg-row {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          gap: 0.35rem;
          font-size: 0.75rem;
          line-height: 1.35;
        }
        .vla-seg-tag {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.7rem;
          font-weight: 700;
          color: var(--muted);
          min-width: 24px;
        }
        .vla-chip {
          display: inline-block;
          padding: 0.14rem 0.42rem;
          border-radius: 5px;
          border: 1px solid var(--line);
          background: var(--surface);
          color: var(--ink);
        }
        .vla-chip--ok {
          background: var(--ok-soft, var(--accent-soft));
          border-color: var(--ok);
          color: var(--ink);
          font-weight: 600;
        }
        .vla-chip--warn {
          background: var(--warn-soft, var(--surface));
          border-color: var(--warn);
          color: var(--ink);
          font-weight: 600;
          text-decoration: line-through;
          text-decoration-color: var(--warn);
        }
        .vla-share-bar {
          display: flex;
          width: 100%;
          height: 12px;
          border-radius: 999px;
          overflow: hidden;
          border: 1px solid var(--line);
          background: var(--surface);
        }
        .vla-share-u {
          background: var(--border-strong);
          opacity: 0.5;
          transition: width 140ms ease;
        }
        .vla-share-c {
          background: var(--accent);
          transition: width 140ms ease;
        }
        .vla-share-legend {
          display: flex;
          flex-wrap: wrap;
          justify-content: space-between;
          gap: 0.3rem;
          font-size: 0.71rem;
          color: var(--muted);
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
        }
        .vla-note {
          margin: 0.1rem 0 0;
          font-size: 0.76rem;
          line-height: 1.45;
          color: var(--muted);
        }
        @media (max-width: 720px) {
          .vla-controls {
            grid-template-columns: 1fr;
          }
          .vla-metrics {
            grid-template-columns: repeat(2, minmax(0, 1fr));
            row-gap: 0.65rem;
          }
          .vla-metric:nth-child(3) {
            padding-left: 0;
            border-left: none;
          }
          .vla-panels {
            grid-template-columns: 1fr;
          }
        }
      `}</style>

      {/* Cabeçalho: Cenários rápidos + Reset */}
      <div className="vla-header">
        <div className="vla-btn-group" role="group" aria-label="Cenários rápidos de alinhamento multimodal">
          <span className="vla-group-label">Cenários rápidos:</span>
          {SCENARIOS.map((sc) => (
            <button
              key={sc.id}
              type="button"
              className={`vla-btn${sc.id === 'displacement' ? ' vla-btn--warn' : ''}`}
              data-active={isScenarioActive(sc)}
              onClick={() => {
                setBeta(sc.beta);
                setSegmentWeight(sc.segmentWeight);
                setVisualMargin(sc.visualMargin);
              }}
            >
              {sc.label}
            </button>
          ))}
        </div>

        <button
          type="button"
          className="vla-btn vla-btn--reset"
          aria-label="Resetar parâmetros do laboratório de alinhamento multimodal"
          onClick={handleReset}
        >
          Resetar
        </button>
      </div>

      {/* Sliders: beta, w_corr e Delta_vis */}
      <div className="vla-controls">
        <div className="vla-slider-box">
          <div className="vla-slider-top">
            <label className="vla-slider-label" htmlFor={`${uid}-beta`}>
              Regularização β (0,05–1,00)
            </label>
            <span className="vla-pill">β = {formatPt(data.beta, 2)}</span>
          </div>
          <input
            id={`${uid}-beta`}
            className="vla-range"
            type="range"
            min={0.05}
            max={1.0}
            step={0.01}
            value={data.beta}
            aria-label="Parâmetro beta de regularização KL do DPO multimodal"
            onChange={(e) => setBeta(Number(e.target.value))}
          />
        </div>

        <div className="vla-slider-box">
          <div className="vla-slider-top">
            <label className="vla-slider-label" htmlFor={`${uid}-wcorr`}>
              Peso RLHF-V w_corr (1,0–5,0)
            </label>
            <span className="vla-pill">w = {formatPt(data.segmentWeight, 1)}×</span>
          </div>
          <input
            id={`${uid}-wcorr`}
            className="vla-range"
            type="range"
            min={1.0}
            max={5.0}
            step={0.1}
            value={data.segmentWeight}
            aria-label="Peso do segmento corrigido no RLHF-V"
            onChange={(e) => setSegmentWeight(Number(e.target.value))}
          />
        </div>

        <div className="vla-slider-box">
          <div className="vla-slider-top">
            <label className="vla-slider-label" htmlFor={`${uid}-margin`}>
              Margem visual Δ_vis (−3,0 a +4,0)
            </label>
            <span className="vla-pill">Δ = {formatSignedPt(data.visualMargin, 1)}</span>
          </div>
          <input
            id={`${uid}-margin`}
            className="vla-range"
            type="range"
            min={-3.0}
            max={4.0}
            step={0.1}
            value={data.visualMargin}
            aria-label="Margem implícita de preferência visual delta vis"
            onChange={(e) => setVisualMargin(Number(e.target.value))}
          />
        </div>
      </div>

      {/* Alerta dinâmico de likelihood displacement / negativo difícil / alinhado */}
      <div
        className={`vla-banner${
          data.isLikelihoodDisplacement
            ? ' vla-banner--warn'
            : data.isHardNegative
              ? ' vla-banner--info'
              : ''
        }`}
        aria-live="polite"
      >
        {data.isLikelihoodDisplacement ? (
          <>
            <strong>Alerta de <em>likelihood displacement</em> visual:</strong> mesmo com margem
            positiva (Δ_vis = {formatSignedPt(data.visualMargin, 1)}), a combinação de β baixo (
            {formatPt(data.beta, 2)}) e baixo peso no segmento corrigido (w_corr ={' '}
            {formatPt(data.segmentWeight, 1)}×) empurra <strong>ambas</strong> as respostas para
            baixo (δ_w = {formatSignedPt(data.deltaW, 2)} &lt; 0) e reduz a sensibilidade à imagem
            (ganho visual I vs. I_corta em{' '}
            <strong>{formatSignedPt(data.visualGainYw, 2)} nats</strong>). Aumente β ou w_corr
            para ancorar a política na evidência visual.
          </>
        ) : data.isHardNegative ? (
          <>
            <strong>Negativo visual difícil ativo (Δ_vis = {formatSignedPt(data.visualMargin, 1)}):</strong>{' '}
            a política ainda atribui maior razão de verossimilhança à resposta alucinada y_l do que
            à correta y_w. O peso de gradiente σ(−βΔ) ={' '}
            <strong>{formatPt(data.gradWeight, 2)}</strong> aplica forte correção, direcionando{' '}
            <strong>{formatPt(data.correctedSharePct, 1)}%</strong> do gradiente ao segmento
            corrigido.
          </>
        ) : (
          <>
            <strong>Alinhamento visual ancorado:</strong> a resposta correta y_w cresce sobre π_ref
            (δ_w = {formatSignedPt(data.deltaW, 2)}), mantém vantagem clara com a imagem completa
            sobre I_corta (<strong>{formatSignedPt(data.visualGainYw, 2)} nats</strong>) e concentra{' '}
            <strong>{formatPt(data.correctedSharePct, 1)}%</strong> do gradiente na correção da
            alucinação via <em>RLHF-V</em>.
          </>
        )}
      </div>

      {/* Métricas ao vivo */}
      <div className="vla-metrics">
        <div className="vla-metric">
          <div className="vla-metric-label">Perda DPO ℒ_DPO(Δ)</div>
          <div
            className={`vla-metric-value ${data.dpoLoss > 1.0 ? 'vla-metric-value--warn' : 'vla-metric-value--accent'}`}
          >
            {formatPt(data.dpoLoss, 3)}
          </div>
          <div className="vla-metric-sub">
            −log σ(βΔ), βΔ = {formatSignedPt(data.scaledMargin, 2)}
          </div>
        </div>

        <div className="vla-metric">
          <div className="vla-metric-label">Peso do gradiente σ(−βΔ)</div>
          <div className="vla-metric-value">{formatPt(data.gradWeight, 3)}</div>
          <div className="vla-metric-sub">
            |∂ℒ/∂Δ| = β·σ(−βΔ) = {formatPt(data.gradSlope, 3)}
          </div>
        </div>

        <div className="vla-metric">
          <div className="vla-metric-label">Foco RLHF-V na correção</div>
          <div className="vla-metric-value vla-metric-value--ok">
            {formatPt(data.correctedSharePct, 1)}%
          </div>
          <div className="vla-metric-sub">
            DPO uniforme: {formatPt(data.baseCorrectedSharePct, 1)}% (4/14 tokens)
          </div>
        </div>

        <div className="vla-metric">
          <div className="vla-metric-label">Ganho visual (I vs. I_corta)</div>
          <div
            className={`vla-metric-value ${data.isLikelihoodDisplacement ? 'vla-metric-value--warn' : 'vla-metric-value--ok'}`}
          >
            {formatSignedPt(data.visualGainYw, 2)} nats
          </div>
          <div className="vla-metric-sub">
            Desvio δ_w = {formatSignedPt(data.deltaW, 2)} vs. π_ref
          </div>
        </div>
      </div>

      {/* Painéis visuais */}
      <div className="vla-panels">
        {/* Painel 1: Curvas exatas da perda DPO e peso do gradiente */}
        <div className="vla-panel">
          <div className="vla-panel-head">
            <span className="vla-panel-title">Perda DPO e peso do gradiente</span>
            <span className="vla-panel-sub">β = {formatPt(data.beta, 2)}</span>
          </div>

          <svg
            className="vla-svg"
            viewBox={`0 0 ${plotSvgW} ${plotSvgH}`}
            role="img"
            aria-label={`Gráfico da perda DPO e do peso de gradiente em função da margem visual delta para beta igual a ${formatPt(data.beta, 2)}, marcado em delta igual a ${formatSignedPt(data.visualMargin, 1)} com perda ${formatPt(data.dpoLoss, 2)} e peso ${formatPt(data.gradWeight, 2)}`}
          >
            {/* Legenda limpa no topo, fora da área de plotagem */}
            <g>
              <line
                x1={22}
                y1={14}
                x2={42}
                y2={14}
                stroke="var(--chart-1, #006ba4)"
                strokeWidth="2.4"
              />
              <text
                x={47}
                y={17.5}
                fontSize="9.8"
                fontWeight="700"
                fill="var(--ink)"
                fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
              >
                ℒ_DPO(Δ) (eixo esq.)
              </text>

              <line
                x1={202}
                y1={14}
                x2={222}
                y2={14}
                stroke="var(--chart-2, #b85000)"
                strokeWidth="2.2"
                strokeDasharray="5 3"
              />
              <text
                x={227}
                y={17.5}
                fontSize="9.8"
                fontWeight="700"
                fill="var(--ink)"
                fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
              >
                σ(−βΔ) (eixo dir.)
              </text>
            </g>

            {/* Rótulo de posição do marcador em faixa dedicada acima do gráfico */}
            <rect
              x={badgeX - 34}
              y={24}
              width={68}
              height={16}
              rx="8"
              fill="var(--accent-soft)"
              stroke="var(--accent)"
              strokeWidth="0.9"
            />
            <text
              x={badgeX}
              y={35.2}
              textAnchor="middle"
              fontSize="9.2"
              fontWeight="700"
              fill="var(--accent)"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              Δ = {formatSignedPt(data.visualMargin, 1)}
            </text>

            {/* Grade horizontal (alinhada aos ticks da perda) */}
            {[0, 1, 2, 3].map((v) => {
              const y = yOfLoss(v);
              return (
                <g key={`hy-${v}`}>
                  <line
                    x1={pLeft}
                    y1={y}
                    x2={pRight}
                    y2={y}
                    stroke="var(--line)"
                    strokeWidth="0.8"
                    strokeDasharray={v === 0 ? undefined : '3 3'}
                  />
                  <text
                    x={pLeft - 7}
                    y={y + 3.5}
                    textAnchor="end"
                    fontSize="9.2"
                    fill="var(--chart-1, #006ba4)"
                    fontWeight="600"
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    {v},0
                  </text>
                </g>
              );
            })}

            {/* Ticks do eixo direito: peso σ(-βΔ) ∈ [0, 1] */}
            {[0, 0.5, 1].map((g) => {
              const y = yOfGrad(g);
              return (
                <text
                  key={`gy-${g}`}
                  x={pRight + 7}
                  y={y + 3.5}
                  textAnchor="start"
                  fontSize="9.2"
                  fill="var(--chart-2, #b85000)"
                  fontWeight="600"
                  fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                >
                  {formatPt(g, 1)}
                </text>
              );
            })}

            {/* Eixos principais */}
            <line x1={pLeft} y1={pTop} x2={pLeft} y2={pBottom} stroke="var(--border-strong)" strokeWidth="1.1" />
            <line x1={pRight} y1={pTop} x2={pRight} y2={pBottom} stroke="var(--border-strong)" strokeWidth="1.1" />
            <line x1={pLeft} y1={pBottom} x2={pRight} y2={pBottom} stroke="var(--border-strong)" strokeWidth="1.1" />

            {/* Linha vertical de referência Δ = 0 */}
            <line
              x1={xOfDelta(0)}
              y1={pTop}
              x2={xOfDelta(0)}
              y2={pBottom}
              stroke="var(--border-strong)"
              strokeWidth="1"
              strokeDasharray="4 3"
              strokeOpacity="0.7"
            />

            {/* Linha vertical do marcador interativo */}
            <line
              x1={curX}
              y1={pTop}
              x2={curX}
              y2={pBottom}
              stroke="var(--accent)"
              strokeWidth="1.4"
              strokeDasharray="2 2"
            />

            {/* Curva L_DPO(Δ) */}
            <path
              d={lossPath}
              fill="none"
              stroke="var(--chart-1, #006ba4)"
              strokeWidth="2.4"
              strokeLinecap="round"
              strokeLinejoin="round"
            />

            {/* Curva σ(-βΔ) */}
            <path
              d={gradPath}
              fill="none"
              stroke="var(--chart-2, #b85000)"
              strokeWidth="2.2"
              strokeDasharray="5 3"
              strokeLinecap="round"
              strokeLinejoin="round"
            />

            {/* Pontos atuais sobre as duas curvas */}
            <circle
              cx={curX}
              cy={curYLoss}
              r="5.2"
              fill="var(--chart-1, #006ba4)"
              stroke="var(--paper)"
              strokeWidth="1.8"
            />
            <circle
              cx={curX}
              cy={curYGrad}
              r="5.2"
              fill="var(--chart-2, #b85000)"
              stroke="var(--paper)"
              strokeWidth="1.8"
            />

            {/* Ticks do eixo X */}
            {[-3, -2, -1, 0, 1, 2, 3, 4].map((d) => (
              <text
                key={`tx-${d}`}
                x={xOfDelta(d)}
                y={pBottom + 15}
                textAnchor="middle"
                fontSize="9.2"
                fontWeight={d === 0 ? '700' : '500'}
                fill="var(--muted)"
                fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
              >
                {d > 0 ? `+${d}` : d < 0 ? `−${Math.abs(d)}` : '0'}
              </text>
            ))}

            <text
              x={pLeft + pW / 2}
              y={plotSvgH - 12}
              textAnchor="middle"
              fontSize="9.8"
              fontWeight="600"
              fill="var(--muted)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              Margem implícita de preferência visual Δ_vis (nats)
            </text>
          </svg>

          <p className="vla-note">
            Quando Δ_vis &lt; 0 (negativo difícil), σ(−βΔ) aproxima-se de 1 e acelera a correção; já
            valores muito pequenos de β achatam a curva e enfraquecem a âncora KL em relação a
            π_ref.
          </p>
        </div>

        {/* Painel 2: Log-probabilidades I vs I_corta + Ponderação por segmento RLHF-V */}
        <div className="vla-panel">
          <div className="vla-panel-head">
            <span className="vla-panel-title">Evidência visual (I vs. I_corta) e RLHF-V</span>
            <span className="vla-panel-sub">Traço vertical = π_ref</span>
          </div>

          <svg
            className="vla-svg"
            viewBox={`0 0 ${barSvgW} ${barSvgH}`}
            role="img"
            aria-label={`Comparação de log-probabilidades em nats de y_w e y_l com imagem completa I versus imagem cortada I_corta, indicando ganho visual de ${formatSignedPt(data.visualGainYw, 2)} nats`}
          >
            <text
              x={14}
              y={19}
              fontSize="10"
              fontWeight="700"
              fill="var(--ink)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              log π_θ(y | imagem) em nats (mais à direita = maior prob.)
            </text>

            {/* Grades verticais de referência */}
            {[-9, -7, -5, -3, -1].map((v) => {
              const x = lpToX(v);
              return (
                <g key={`vgrid-${v}`}>
                  <line
                    x1={x}
                    y1={28}
                    x2={x}
                    y2={166}
                    stroke="var(--line)"
                    strokeWidth="0.8"
                    strokeDasharray="3 3"
                  />
                  <text
                    x={x}
                    y={182}
                    textAnchor="middle"
                    fontSize="9"
                    fill="var(--muted)"
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    −{Math.abs(v)}
                  </text>
                </g>
              );
            })}

            {/* Barras de log-probabilidade + marcador π_ref */}
            {logpRows.map((row) => {
              const xVal = lpToX(row.val);
              const xRef = lpToX(row.refVal);
              const barW = Math.max(3, xVal - bLeft);
              return (
                <g key={row.id}>
                  <text
                    x={bLeft - 8}
                    y={row.y + 13}
                    textAnchor="end"
                    fontSize="9.8"
                    fontWeight="700"
                    fill="var(--ink)"
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    {row.label}
                  </text>
                  <rect
                    x={bLeft}
                    y={row.y + 2}
                    width={bW}
                    height={15}
                    rx="3.5"
                    fill="var(--surface)"
                    stroke="var(--line)"
                    strokeWidth="0.8"
                  />
                  <rect
                    x={bLeft}
                    y={row.y + 2}
                    width={barW}
                    height={15}
                    rx="3.5"
                    fill={row.color}
                    fillOpacity="0.85"
                  />
                  {/* Marcador vertical da política de referência π_ref */}
                  <line
                    x1={xRef}
                    y1={row.y - 1}
                    x2={xRef}
                    y2={row.y + 20}
                    stroke="var(--ink)"
                    strokeWidth="1.7"
                    strokeDasharray="2 1.5"
                  />
                  <text
                    x={barSvgW - 10}
                    y={row.y + 13}
                    textAnchor="end"
                    fontSize="9.6"
                    fontWeight="700"
                    fill={row.id === 'yw-img' && data.isLikelihoodDisplacement ? 'var(--warn)' : 'var(--ink)'}
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    {formatSignedPt(row.val, 2)}
                  </text>
                </g>
              );
            })}
          </svg>

          {/* Painel HTML de ponderação por segmento do RLHF-V */}
          <div className="vla-rlhfv-card">
            <div className="vla-rlhfv-title">
              <span>Ponderação por segmento (RLHF-V)</span>
              <span className="vla-rlhfv-sub">
                w_base = 1,0 vs. w_corr = {formatPt(data.segmentWeight, 1)}
              </span>
            </div>

            <div className="vla-seg-row">
              <span className="vla-seg-tag">y_w:</span>
              <span className="vla-chip">“Na mesa há uma xícara azul e um prato” (10 tok · w=1,0)</span>
              <span className="vla-chip vla-chip--ok">
                “vazio sem talheres” (4 tok · w={formatPt(data.segmentWeight, 1)})
              </span>
            </div>

            <div className="vla-seg-row">
              <span className="vla-seg-tag">y_l:</span>
              <span className="vla-chip">“Na mesa há uma xícara azul e um prato” (10 tok · w=1,0)</span>
              <span className="vla-chip vla-chip--warn">
                “com dois garfos prateados” (4 tok · w={formatPt(data.segmentWeight, 1)})
              </span>
            </div>

            <div
              className="vla-share-bar"
              role="img"
              aria-label={`Distribuição de peso no gradiente: ${formatPt(data.unchangedSharePct, 1)}% nos tokens inalterados e ${formatPt(data.correctedSharePct, 1)}% no segmento corrigido`}
            >
              <div className="vla-share-u" style={{ width: `${data.unchangedSharePct}%` }} />
              <div className="vla-share-c" style={{ width: `${data.correctedSharePct}%` }} />
            </div>

            <div className="vla-share-legend">
              <span>Inalterados: {formatPt(data.unchangedSharePct, 1)}%</span>
              <span>Segmento corrigido: {formatPt(data.correctedSharePct, 1)}%</span>
            </div>
          </div>

          <p className="vla-note">
            No <em>RLHF-V</em>, elevar <strong>w_corr</strong> concentra o gradiente nos tokens em
            que a alucinação foi corrigida, evitando que o prefixo compartilhado dilua o sinal
            visual e precipite <em>likelihood displacement</em>.
          </p>
        </div>
      </div>
    </div>
  );
}

export const vlmAlignmentLabWidget: WidgetDefinition<VlmAlignmentProps> = {
  id: 'vlm-alignment-lab',
  bookSlug: 'vlms-multimodal',
  kind: 'interactive_lab',
  title: 'Alinhamento multimodal: DPO, RLHF-V e likelihood displacement',
  propsSchema: vlmAlignmentPropsSchema,
  defaultProps: VLM_ALIGNMENT_DEFAULT_PROPS,
  Component: VlmAlignmentLabComponent,
};

export default vlmAlignmentLabWidget;

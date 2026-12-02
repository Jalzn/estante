import { useEffect, useId, useMemo, useState } from 'react';
import { z } from 'zod';
import type { WidgetDefinition } from '../types';

export const dpoAlignmentPropsSchema = z
  .object({
    beta: z.number().min(0.02).max(1.0).default(0.1),
    deltaChosen: z.number().min(-6).max(6).default(1.2),
    deltaRejected: z.number().min(-6).max(6).default(-0.8),
  })
  .strict();

export type DpoAlignmentProps = z.infer<typeof dpoAlignmentPropsSchema>;

export const DPO_ALIGNMENT_DEFAULT_PROPS: DpoAlignmentProps = {
  beta: 0.1,
  deltaChosen: 1.2,
  deltaRejected: -0.8,
};

interface DpoPreset {
  readonly id: string;
  readonly label: string;
  readonly values: DpoAlignmentProps;
}

const DPO_PRESETS: readonly DpoPreset[] = [
  {
    id: 'aligned',
    label: 'Bem alinhado',
    values: { beta: 0.25, deltaChosen: 2.4, deltaRejected: -1.6 },
  },
  {
    id: 'inverted',
    label: 'Erro invertido',
    values: { beta: 0.25, deltaChosen: -1.2, deltaRejected: 2.4 },
  },
  {
    id: 'displacement',
    label: 'Likelihood displacement',
    values: { beta: 0.25, deltaChosen: -1.5, deltaRejected: -5.0 },
  },
];

export interface DpoComputation {
  beta: number;
  deltaChosen: number;
  deltaRejected: number;
  rewardChosen: number;
  rewardRejected: number;
  margin: number;
  dpoLoss: number;
  gradWeight: number;
  effectiveGradScale: number;
  winProb: number;
  ratioChosen: number;
  ratioRejected: number;
  isLikelihoodDisplacement: boolean;
  isInvertedOrder: boolean;
}

export function sigmoid(x: number): number {
  if (x >= 0) {
    const z = Math.exp(-x);
    return 1 / (1 + z);
  }
  const z = Math.exp(x);
  return z / (1 + z);
}

export function softplus(x: number): number {
  if (x > 30) return x;
  if (x < -30) return Math.exp(x);
  return Math.log1p(Math.exp(x));
}

function formatPt(value: number, digits = 2): string {
  const safe = Math.abs(value) < 1e-12 ? 0 : value;
  return safe.toFixed(digits).replace('.', ',');
}

function formatSignedPt(value: number, digits = 2): string {
  const safe = Math.abs(value) < 1e-12 ? 0 : value;
  const prefix = safe > 0 ? '+' : safe < 0 ? '−' : '';
  return `${prefix}${Math.abs(safe).toFixed(digits).replace('.', ',')}`;
}

function formatRatioPt(ratio: number): string {
  if (ratio >= 100) return `${formatPt(ratio, 0)}×`;
  if (ratio >= 10) return `${formatPt(ratio, 1)}×`;
  if (ratio >= 0.01) return `${formatPt(ratio, 2)}×`;
  return `${formatPt(ratio, 4)}×`;
}

export function computeDpoState(
  beta: number,
  deltaChosen: number,
  deltaRejected: number,
): DpoComputation {
  const safeBeta = Math.max(0.02, Math.min(1.0, beta));
  const safeDw = Math.max(-6, Math.min(6, deltaChosen));
  const safeDl = Math.max(-6, Math.min(6, deltaRejected));

  const rewardChosen = safeBeta * safeDw;
  const rewardRejected = safeBeta * safeDl;
  const margin = rewardChosen - rewardRejected;

  // L_DPO = -log(sigma(m)) = log(1 + exp(-m)) = softplus(-m)
  const dpoLoss = softplus(-margin);
  // Peso adaptativo do gradiente: w_grad = sigma(r_l - r_w) = sigma(-m)
  const gradWeight = sigmoid(-margin);
  const effectiveGradScale = safeBeta * gradWeight;
  const winProb = sigmoid(margin);

  const ratioChosen = Math.exp(safeDw);
  const ratioRejected = Math.exp(safeDl);

  // Patologia de likelihood displacement:
  // a margem é positiva (Delta_w > Delta_l), mas a probabilidade da resposta escolhida caiu (< pi_ref)!
  const isLikelihoodDisplacement = safeDw < 0 && safeDl < safeDw;
  const isInvertedOrder = margin < -1e-9;

  return {
    beta: safeBeta,
    deltaChosen: safeDw,
    deltaRejected: safeDl,
    rewardChosen,
    rewardRejected,
    margin,
    dpoLoss,
    gradWeight,
    effectiveGradScale,
    winProb,
    ratioChosen,
    ratioRejected,
    isLikelihoodDisplacement,
    isInvertedOrder,
  };
}

function DpoAlignmentLabComponent(props: DpoAlignmentProps) {
  const uid = useId();
  const [beta, setBeta] = useState<number>(props.beta);
  const [deltaChosen, setDeltaChosen] = useState<number>(props.deltaChosen);
  const [deltaRejected, setDeltaRejected] = useState<number>(props.deltaRejected);

  useEffect(() => {
    setBeta(props.beta);
    setDeltaChosen(props.deltaChosen);
    setDeltaRejected(props.deltaRejected);
  }, [props.beta, props.deltaChosen, props.deltaRejected]);

  const data = useMemo(
    () => computeDpoState(beta, deltaChosen, deltaRejected),
    [beta, deltaChosen, deltaRejected],
  );

  const applyPreset = (preset: DpoPreset) => {
    setBeta(preset.values.beta);
    setDeltaChosen(preset.values.deltaChosen);
    setDeltaRejected(preset.values.deltaRejected);
  };

  const handleReset = () => {
    setBeta(props.beta);
    setDeltaChosen(props.deltaChosen);
    setDeltaRejected(props.deltaRejected);
  };

  const activePresetId = useMemo(() => {
    const found = DPO_PRESETS.find(
      (p) =>
        Math.abs(p.values.beta - beta) < 1e-6 &&
        Math.abs(p.values.deltaChosen - deltaChosen) < 1e-6 &&
        Math.abs(p.values.deltaRejected - deltaRejected) < 1e-6,
    );
    return found?.id ?? null;
  }, [beta, deltaChosen, deltaRejected]);

  // Diagnóstico pedagógico dinâmico (com alerta explícito de likelihood displacement)
  const banner = (() => {
    if (data.isLikelihoodDisplacement) {
      return {
        tone: 'danger' as const,
        title: `Alerta de likelihood displacement (Δ_w = ${formatSignedPt(data.deltaChosen, 2)} < 0 e Δ_l = ${formatSignedPt(data.deltaRejected, 2)} < Δ_w):`,
        body: `Embora a margem seja positiva (m = ${formatSignedPt(data.margin, 2)}) e a perda pareça baixa (${formatPt(data.dpoLoss, 3)} nats), a política REDUZIU a probabilidade da resposta preferida y_w para ${formatRatioPt(data.ratioChosen)} de π_ref — a margem só cresceu porque y_l caiu ainda mais (${formatRatioPt(data.ratioRejected)}).`,
      };
    }
    if (data.isInvertedOrder) {
      return {
        tone: 'warn' as const,
        title: `Preferência invertida (m = ${formatSignedPt(data.margin, 2)} < 0):`,
        body: `A resposta rejeitada tem recompensa implícita maior que a preferida (r̂_l > r̂_w). O fator adaptativo amplifica automaticamente o gradiente para w_grad = σ(−m) = ${formatPt(data.gradWeight, 3)} (escala efetiva β·σ(−m) = ${formatPt(data.effectiveGradScale, 3)}) para corrigir o erro.`,
      };
    }
    if (Math.abs(data.margin) < 1e-9) {
      return {
        tone: 'info' as const,
        title: 'Empate de recompensas implícitas (m = 0,00):',
        body: `A política atribui a mesma recompensa relativa a y_w e y_l (P(y_w ≻ y_l) = 50,0%). A perda DPO vale exatamente ln 2 ≈ 0,693 nats e o peso do gradiente é w_grad = 0,500.`,
      };
    }
    return {
      tone: 'ok' as const,
      title: `Preferência bem alinhada (m = ${formatSignedPt(data.margin, 2)} > 0, Δ_w ≥ 0):`,
      body: `A resposta preferida y_w foi reforçada (${formatRatioPt(data.ratioChosen)} vs. π_ref) e supera y_l com P(y_w ≻ y_l) = ${formatPt(data.winProb * 100, 1)}%. O peso adaptativo amortecedor cai para σ(−m) = ${formatPt(data.gradWeight, 3)}, evitando sobreajuste sobre pares já resolvidos.`,
    };
  })();

  // --- Geometria dos 2 gráficos SVG (Curva da Perda -log(sigma(m)) e Curva do Peso sigma(-m)) ---
  const svgW = 420;
  const svgH = 250;
  const padL = 48;
  const padR = 18;
  const padT = 22;
  const padB = 42;
  const plotW = svgW - padL - padR;
  const plotH = svgH - padT - padB;

  // Janela adaptativa de margem m para nunca cortar o ponto atual mesmo se beta = 1,0 e |Dw - Dl| = 12
  const mLim = Math.abs(data.margin) > 5.4 ? 12 : 6;
  const mMin = -mLim;
  const mMax = mLim;
  const lossMax = mLim === 12 ? 12.5 : 6.5;

  const mapMX = (m: number): number => padL + ((m - mMin) / (mMax - mMin)) * plotW;
  const mapLossY = (l: number): number =>
    padT + (1 - Math.max(0, Math.min(lossMax, l)) / lossMax) * plotH;
  const mapWeightY = (w: number): number => padT + (1 - Math.max(0, Math.min(1, w))) * plotH;

  const numPts = 140;
  const lossPath = useMemo(() => {
    const pts: string[] = [];
    for (let i = 0; i <= numPts; i += 1) {
      const m = mMin + ((mMax - mMin) * i) / numPts;
      const l = softplus(-m);
      pts.push(`${i === 0 ? 'M' : 'L'} ${mapMX(m).toFixed(1)} ${mapLossY(l).toFixed(1)}`);
    }
    return pts.join(' ');
  }, [mMin, mMax, lossMax]);

  const weightPath = useMemo(() => {
    const pts: string[] = [];
    for (let i = 0; i <= numPts; i += 1) {
      const m = mMin + ((mMax - mMin) * i) / numPts;
      const w = sigmoid(-m);
      pts.push(`${i === 0 ? 'M' : 'L'} ${mapMX(m).toFixed(1)} ${mapWeightY(w).toFixed(1)}`);
    }
    return pts.join(' ');
  }, [mMin, mMax]);

  const winProbPath = useMemo(() => {
    const pts: string[] = [];
    for (let i = 0; i <= numPts; i += 1) {
      const m = mMin + ((mMax - mMin) * i) / numPts;
      const p = sigmoid(m);
      pts.push(`${i === 0 ? 'M' : 'L'} ${mapMX(m).toFixed(1)} ${mapWeightY(p).toFixed(1)}`);
    }
    return pts.join(' ');
  }, [mMin, mMax]);

  const xTicks = mLim === 12 ? [-12, -6, 0, 6, 12] : [-6, -3, 0, 3, 6];
  const lossYTicks = mLim === 12 ? [0, 3, 6, 9, 12] : [0, 1.5, 3, 4.5, 6];
  const weightYTicks = [0, 0.25, 0.5, 0.75, 1.0];

  const zeroX = mapMX(0);
  const curX = mapMX(data.margin);
  const curLossY = mapLossY(data.dpoLoss);
  const curWeightY = mapWeightY(data.gradWeight);
  const curWinY = mapWeightY(data.winProb);

  // Barras visuais de Delta_w e Delta_l em torno de 0 (pi_ref)
  const deltaToBarPct = (delta: number): { left: number; width: number } => {
    const half = 50;
    const span = (Math.abs(delta) / 6) * 50;
    return delta >= 0 ? { left: half, width: span } : { left: half - span, width: span };
  };
  const chosenBar = deltaToBarPct(data.deltaChosen);
  const rejectedBar = deltaToBarPct(data.deltaRejected);

  return (
    <div
      className="dpo-root"
      role="region"
      aria-label="Laboratório interativo de otimização direta de preferências DPO, perda logística, peso do gradiente e likelihood displacement"
    >
      <style>{`
        .dpo-root {
          background: transparent;
          color: var(--ink);
          font-family: var(--font-sans, 'DM Sans', system-ui, -apple-system, sans-serif);
          font-variant-numeric: tabular-nums;
          box-sizing: border-box;
          width: 100%;
          max-width: 100%;
          overflow-x: clip;
        }
        .dpo-header {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 0.55rem;
          padding-bottom: 0.7rem;
          border-bottom: 1px solid var(--line);
        }
        .dpo-btn-group {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          gap: 0.35rem;
        }
        .dpo-group-label {
          font-size: 0.76rem;
          font-weight: 600;
          color: var(--muted);
          margin-right: 0.15rem;
        }
        .dpo-btn {
          min-height: 44px;
          padding: 0.35rem 0.74rem;
          border-radius: 7px;
          border: 1px solid var(--border-strong);
          background: transparent;
          color: var(--ink);
          font-family: var(--font-sans, 'DM Sans', system-ui, -apple-system, sans-serif);
          font-size: 0.78rem;
          font-weight: 600;
          white-space: nowrap;
          cursor: pointer;
          transition: background-color 140ms ease, border-color 140ms ease, color 140ms ease;
        }
        .dpo-btn:hover {
          background: var(--accent-soft);
          border-color: var(--accent);
        }
        .dpo-btn[data-active="true"] {
          background: var(--accent);
          color: var(--accent-ink, var(--paper));
          border-color: var(--accent);
        }
        .dpo-btn--reset {
          border-color: var(--line);
          color: var(--muted);
          font-weight: 500;
        }
        .dpo-btn:focus-visible,
        .dpo-range:focus-visible {
          outline: 2px solid var(--focus-ring);
          outline-offset: 2px;
        }
        .dpo-sliders {
          display: grid;
          grid-template-columns: repeat(3, minmax(0, 1fr));
          gap: 0.85rem 1rem;
          padding: 0.78rem 0;
          border-bottom: 1px solid var(--line);
        }
        .dpo-slider-box {
          min-width: 0;
          display: flex;
          flex-direction: column;
          gap: 0.22rem;
        }
        .dpo-slider-top {
          display: flex;
          flex-wrap: wrap;
          justify-content: space-between;
          align-items: baseline;
          gap: 0.3rem;
        }
        .dpo-slider-label {
          font-size: 0.78rem;
          font-weight: 600;
          color: var(--ink);
        }
        .dpo-pill {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.74rem;
          font-weight: 700;
          padding: 0.12rem 0.46rem;
          border-radius: 999px;
          background: var(--accent-soft);
          color: var(--accent);
          white-space: nowrap;
        }
        .dpo-pill--warn {
          background: var(--warn-soft);
          color: var(--warn);
        }
        .dpo-range {
          width: 100%;
          min-height: 44px;
          accent-color: var(--accent);
          cursor: pointer;
          margin: 0;
          display: block;
        }
        .dpo-slider-hint {
          font-size: 0.7rem;
          color: var(--muted);
          display: flex;
          justify-content: space-between;
          gap: 0.3rem;
        }
        .dpo-banner {
          margin-top: 0.7rem;
          padding: 0.58rem 0.82rem;
          border-radius: 8px;
          font-size: 0.8rem;
          line-height: 1.45;
          border-left: 3.5px solid var(--ok);
          background: var(--ok-soft, var(--accent-soft));
          color: var(--ink);
        }
        .dpo-banner--danger {
          border-left-color: var(--danger, var(--warn));
          background: var(--danger-soft, var(--warn-soft));
        }
        .dpo-banner--warn {
          border-left-color: var(--warn);
          background: var(--warn-soft, var(--surface));
        }
        .dpo-banner--info {
          border-left-color: var(--accent);
          background: var(--accent-soft);
        }
        .dpo-metrics {
          display: grid;
          grid-template-columns: repeat(4, minmax(0, 1fr));
          padding: 0.74rem 0;
          border-bottom: 1px solid var(--line);
          gap: 0.5rem 0;
        }
        .dpo-metric {
          padding: 0 0.7rem;
          min-width: 0;
        }
        .dpo-metric:first-child {
          padding-left: 0;
        }
        .dpo-metric:last-child {
          padding-right: 0;
        }
        .dpo-metric + .dpo-metric {
          border-left: 1px solid var(--line);
        }
        .dpo-metric-label {
          font-size: 0.72rem;
          color: var(--muted);
          margin-bottom: 0.14rem;
          line-height: 1.25;
        }
        .dpo-metric-value {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.95rem;
          font-weight: 700;
          color: var(--ink);
          line-height: 1.25;
        }
        .dpo-metric-value--ok {
          color: var(--ok);
        }
        .dpo-metric-value--warn {
          color: var(--warn);
        }
        .dpo-metric-value--danger {
          color: var(--danger, var(--warn));
        }
        .dpo-metric-sub {
          font-size: 0.7rem;
          color: var(--muted);
          margin-top: 0.12rem;
          line-height: 1.25;
        }
        .dpo-shift-card {
          margin-top: 0.72rem;
          padding: 0.68rem 0.82rem;
          border-radius: 10px;
          background: var(--surface);
          border: 1px solid var(--line);
          display: flex;
          flex-direction: column;
          gap: 0.45rem;
        }
        .dpo-shift-head {
          display: flex;
          flex-wrap: wrap;
          justify-content: space-between;
          align-items: baseline;
          gap: 0.3rem;
        }
        .dpo-shift-title {
          font-size: 0.79rem;
          font-weight: 700;
          color: var(--ink);
        }
        .dpo-shift-sub {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.7rem;
          color: var(--muted);
        }
        .dpo-shift-row {
          display: grid;
          grid-template-columns: 112px 1fr 118px;
          align-items: center;
          gap: 0.6rem;
          font-size: 0.74rem;
        }
        .dpo-shift-label {
          font-weight: 600;
          color: var(--ink);
        }
        .dpo-shift-track {
          position: relative;
          height: 14px;
          border-radius: 999px;
          background: var(--paper);
          border: 1px solid var(--border-strong);
          overflow: hidden;
        }
        .dpo-shift-zero {
          position: absolute;
          left: 50%;
          top: 0;
          bottom: 0;
          width: 1.5px;
          background: var(--border-strong);
          z-index: 2;
        }
        .dpo-shift-bar {
          position: absolute;
          top: 1px;
          bottom: 1px;
          border-radius: 999px;
          transition: left 140ms ease, width 140ms ease;
        }
        .dpo-shift-val {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.73rem;
          text-align: right;
          color: var(--ink);
        }
        .dpo-panels {
          display: grid;
          grid-template-columns: repeat(2, minmax(0, 1fr));
          gap: 0.9rem;
          padding-top: 0.8rem;
        }
        .dpo-panel {
          display: flex;
          flex-direction: column;
          gap: 0.45rem;
          padding: 0.7rem;
          border-radius: 10px;
          background: var(--surface);
          border: 1px solid var(--line);
          min-width: 0;
        }
        .dpo-panel-head {
          display: flex;
          flex-wrap: wrap;
          align-items: baseline;
          justify-content: space-between;
          gap: 0.3rem;
        }
        .dpo-panel-title {
          font-size: 0.81rem;
          font-weight: 700;
          color: var(--ink);
        }
        .dpo-panel-sub {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.7rem;
          color: var(--muted);
        }
        .dpo-svg {
          width: 100%;
          height: auto;
          display: block;
          background: var(--paper);
          border: 1px solid var(--line);
          border-radius: 8px;
        }
        .dpo-legend {
          display: flex;
          flex-wrap: wrap;
          gap: 0.5rem 0.9rem;
          font-size: 0.71rem;
          color: var(--muted);
          padding-top: 0.1rem;
        }
        .dpo-legend-item {
          display: inline-flex;
          align-items: center;
          gap: 0.35rem;
        }
        .dpo-swatch {
          width: 14px;
          height: 3px;
          border-radius: 2px;
          display: inline-block;
        }
        @media (max-width: 780px) {
          .dpo-sliders {
            grid-template-columns: 1fr;
          }
          .dpo-metrics {
            grid-template-columns: repeat(2, minmax(0, 1fr));
            row-gap: 0.65rem;
          }
          .dpo-metric:nth-child(3) {
            padding-left: 0;
            border-left: none;
          }
          .dpo-shift-row {
            grid-template-columns: 1fr;
            gap: 0.25rem;
          }
          .dpo-shift-val {
            text-align: left;
          }
          .dpo-panels {
            grid-template-columns: 1fr;
          }
        }
      `}</style>

      {/* Cabeçalho: presets de cenário + reset */}
      <div className="dpo-header">
        <div className="dpo-btn-group" role="group" aria-label="Cenários pré-definidos de alinhamento DPO">
          <span className="dpo-group-label">Cenários:</span>
          {DPO_PRESETS.map((preset) => (
            <button
              key={preset.id}
              type="button"
              className="dpo-btn"
              data-active={activePresetId === preset.id ? 'true' : 'false'}
              aria-pressed={activePresetId === preset.id}
              onClick={() => applyPreset(preset)}
            >
              {preset.label}
            </button>
          ))}
        </div>

        <button
          type="button"
          className="dpo-btn dpo-btn--reset"
          onClick={handleReset}
          aria-label="Restaurar valores iniciais do laboratório DPO"
        >
          Restaurar padrão
        </button>
      </div>

      {/* Sliders: beta, Delta_w e Delta_l */}
      <div className="dpo-sliders">
        <div className="dpo-slider-box">
          <div className="dpo-slider-top">
            <label htmlFor={`${uid}-beta`} className="dpo-slider-label">
              Penalização KL (β)
            </label>
            <span className="dpo-pill">β = {formatPt(data.beta, 2)}</span>
          </div>
          <input
            id={`${uid}-beta`}
            type="range"
            className="dpo-range"
            min={0.02}
            max={1.0}
            step={0.02}
            value={data.beta}
            aria-label={`Parâmetro beta de penalização KL entre 0,02 e 1,00, atual ${formatPt(data.beta, 2)}`}
            onChange={(e) => setBeta(parseFloat(e.target.value))}
          />
          <div className="dpo-slider-hint">
            <span>0,02 (mais livre)</span>
            <span>1,00 (próximo de π_ref)</span>
          </div>
        </div>

        <div className="dpo-slider-box">
          <div className="dpo-slider-top">
            <label htmlFor={`${uid}-dw`} className="dpo-slider-label">
              Δ_w = log[π(y_w|x) / π_ref(y_w|x)]
            </label>
            <span className={`dpo-pill ${data.deltaChosen < 0 ? 'dpo-pill--warn' : ''}`}>
              {formatSignedPt(data.deltaChosen, 1)}
            </span>
          </div>
          <input
            id={`${uid}-dw`}
            type="range"
            className="dpo-range"
            min={-6}
            max={6}
            step={0.1}
            value={data.deltaChosen}
            aria-label={`Razão logarítmica Delta_w da resposta preferida entre menos 6 e 6, atual ${formatSignedPt(data.deltaChosen, 1)}`}
            onChange={(e) => setDeltaChosen(parseFloat(e.target.value))}
          />
          <div className="dpo-slider-hint">
            <span>−6,0 (reduziu y_w)</span>
            <span>+6,0 (reforçou y_w)</span>
          </div>
        </div>

        <div className="dpo-slider-box">
          <div className="dpo-slider-top">
            <label htmlFor={`${uid}-dl`} className="dpo-slider-label">
              Δ_l = log[π(y_l|x) / π_ref(y_l|x)]
            </label>
            <span className="dpo-pill">{formatSignedPt(data.deltaRejected, 1)}</span>
          </div>
          <input
            id={`${uid}-dl`}
            type="range"
            className="dpo-range"
            min={-6}
            max={6}
            step={0.1}
            value={data.deltaRejected}
            aria-label={`Razão logarítmica Delta_l da resposta rejeitada entre menos 6 e 6, atual ${formatSignedPt(data.deltaRejected, 1)}`}
            onChange={(e) => setDeltaRejected(parseFloat(e.target.value))}
          />
          <div className="dpo-slider-hint">
            <span>−6,0 (suprimiu y_l)</span>
            <span>+6,0 (reforçou y_l)</span>
          </div>
        </div>
      </div>

      {/* Banner de diagnóstico (com alerta explícito para likelihood displacement) */}
      <div
        className={`dpo-banner ${
          banner.tone === 'danger'
            ? 'dpo-banner--danger'
            : banner.tone === 'warn'
              ? 'dpo-banner--warn'
              : banner.tone === 'info'
                ? 'dpo-banner--info'
                : ''
        }`}
        role="status"
        aria-live="polite"
      >
        <strong>{banner.title}</strong> {banner.body}
      </div>

      {/* KPIs principais */}
      <div className="dpo-metrics">
        <div className="dpo-metric">
          <div className="dpo-metric-label">Recompensas implícitas</div>
          <div className="dpo-metric-value">
            r̂_w = {formatSignedPt(data.rewardChosen, 2)}
          </div>
          <div className="dpo-metric-sub">
            r̂_l = {formatSignedPt(data.rewardRejected, 2)} (β·Δ)
          </div>
        </div>

        <div className="dpo-metric">
          <div className="dpo-metric-label">Margem m = r̂_w − r̂_l</div>
          <div
            className={`dpo-metric-value ${
              data.isLikelihoodDisplacement
                ? 'dpo-metric-value--danger'
                : data.isInvertedOrder
                  ? 'dpo-metric-value--warn'
                  : 'dpo-metric-value--ok'
            }`}
          >
            {formatSignedPt(data.margin, 3)}
          </div>
          <div className="dpo-metric-sub">
            P(y_w ≻ y_l) = {formatPt(data.winProb * 100, 1)}%
          </div>
        </div>

        <div className="dpo-metric">
          <div className="dpo-metric-label">Perda L_DPO = −log σ(m)</div>
          <div
            className={`dpo-metric-value ${
              data.dpoLoss > Math.LN2 ? 'dpo-metric-value--warn' : 'dpo-metric-value--ok'
            }`}
          >
            {formatPt(data.dpoLoss, 4)} nats
          </div>
          <div className="dpo-metric-sub">Empate (m = 0): 0,6931 nats</div>
        </div>

        <div className="dpo-metric">
          <div className="dpo-metric-label">Peso do gradiente σ(−m)</div>
          <div
            className={`dpo-metric-value ${
              data.gradWeight > 0.5 ? 'dpo-metric-value--warn' : ''
            }`}
          >
            {formatPt(data.gradWeight, 4)}
          </div>
          <div className="dpo-metric-sub">
            Fator β·σ(−m) = {formatPt(data.effectiveGradScale, 4)}
          </div>
        </div>
      </div>

      {/* Faixa visual de deslocamento de log-verossimilhança vs. pi_ref */}
      <div className="dpo-shift-card">
        <div className="dpo-shift-head">
          <span className="dpo-shift-title">
            Deslocamento de probabilidade frente à referência congelada π_ref (eixo zero = 1,00×)
          </span>
          <span className="dpo-shift-sub">
            {data.isLikelihoodDisplacement
              ? 'Ambos negativos (likelihood displacement)'
              : 'Δ > 0 reforça · Δ < 0 suprime'}
          </span>
        </div>

        <div className="dpo-shift-row">
          <span className="dpo-shift-label">Preferida (y_w)</span>
          <div className="dpo-shift-track" aria-hidden="true">
            <div className="dpo-shift-zero" />
            <div
              className="dpo-shift-bar"
              style={{
                left: `${chosenBar.left}%`,
                width: `${Math.max(1, chosenBar.width)}%`,
                background:
                  data.deltaChosen < 0
                    ? 'var(--danger, #9b2c2c)'
                    : 'var(--chart-3, #007556)',
              }}
            />
          </div>
          <span className="dpo-shift-val">
            Δ_w = {formatSignedPt(data.deltaChosen, 1)} ({formatRatioPt(data.ratioChosen)})
          </span>
        </div>

        <div className="dpo-shift-row">
          <span className="dpo-shift-label">Rejeitada (y_l)</span>
          <div className="dpo-shift-track" aria-hidden="true">
            <div className="dpo-shift-zero" />
            <div
              className="dpo-shift-bar"
              style={{
                left: `${rejectedBar.left}%`,
                width: `${Math.max(1, rejectedBar.width)}%`,
                background: 'var(--chart-2, #b85000)',
              }}
            />
          </div>
          <span className="dpo-shift-val">
            Δ_l = {formatSignedPt(data.deltaRejected, 1)} ({formatRatioPt(data.ratioRejected)})
          </span>
        </div>
      </div>

      {/* Painéis SVG: Perda -log(sigma(m)) e Peso adaptativo do gradiente sigma(-m) */}
      <div className="dpo-panels">
        {/* Painel 1: Curva da perda L_DPO(m) = -log sigma(m) */}
        <div className="dpo-panel">
          <div className="dpo-panel-head">
            <span className="dpo-panel-title">Perda logística L_DPO(m) = −log σ(m)</span>
            <span className="dpo-panel-sub">m = {formatSignedPt(data.margin, 2)}</span>
          </div>

          <svg
            className="dpo-svg"
            viewBox={`0 0 ${svgW} ${svgH}`}
            role="img"
            aria-label={`Gráfico da perda DPO menos log de sigma de m em função da margem m. No ponto atual m igual a ${formatSignedPt(data.margin, 2)}, a perda vale ${formatPt(data.dpoLoss, 3)} nats.`}
          >
            {/* Grade horizontal */}
            {lossYTicks.map((tick) => {
              const y = mapLossY(tick);
              return (
                <g key={`ly-${tick}`}>
                  <line
                    x1={padL}
                    y1={y}
                    x2={svgW - padR}
                    y2={y}
                    stroke="var(--line)"
                    strokeWidth="0.85"
                  />
                  <text
                    x={padL - 6}
                    y={y + 3.5}
                    textAnchor="end"
                    fontSize="9.2"
                    fill="var(--muted)"
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    {formatPt(tick, 1)}
                  </text>
                </g>
              );
            })}

            {/* Grade vertical */}
            {xTicks.map((tick) => {
              const x = mapMX(tick);
              return (
                <g key={`lx-${tick}`}>
                  <line
                    x1={x}
                    y1={padT}
                    x2={x}
                    y2={svgH - padB}
                    stroke={tick === 0 ? 'var(--border-strong)' : 'var(--line)'}
                    strokeWidth={tick === 0 ? '1.1' : '0.75'}
                    strokeDasharray={tick === 0 ? '4 3' : '2 3'}
                  />
                  <text
                    x={x}
                    y={svgH - padB + 15}
                    textAnchor="middle"
                    fontSize="9.2"
                    fill="var(--muted)"
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    {tick > 0 ? `+${tick}` : tick < 0 ? `−${Math.abs(tick)}` : '0'}
                  </text>
                </g>
              );
            })}

            {/* Eixos */}
            <line
              x1={padL}
              y1={padT}
              x2={padL}
              y2={svgH - padB}
              stroke="var(--border-strong)"
              strokeWidth="1.2"
            />
            <line
              x1={padL}
              y1={svgH - padB}
              x2={svgW - padR}
              y2={svgH - padB}
              stroke="var(--border-strong)"
              strokeWidth="1.2"
            />

            {/* Rótulos diretos das regiões */}
            <text
              x={padL + 6}
              y={padT + 13}
              fontSize="9"
              fontWeight="600"
              fill="var(--muted)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              ← Erro (r̂_l &gt; r̂_w)
            </text>
            <text
              x={svgW - padR - 4}
              y={padT + 13}
              textAnchor="end"
              fontSize="9"
              fontWeight="600"
              fill="var(--muted)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              Alinhado (r̂_w &gt; r̂_l) →
            </text>

            {/* Marca de referência ln(2) em m = 0 (à esquerda da linha m = 0) */}
            {(() => {
              const yLn2 = mapLossY(Math.LN2);
              const refPillW = 66;
              const refPillH = 15;
              const refPillX = zeroX - refPillW - 10;
              const refPillY = Math.min(svgH - padB - refPillH - 1, yLn2 - 1);
              return (
                <>
                  <circle
                    cx={zeroX}
                    cy={yLn2}
                    r="3.2"
                    fill="var(--muted)"
                    stroke="var(--paper)"
                    strokeWidth="1.2"
                  />
                  <rect
                    x={refPillX}
                    y={refPillY}
                    width={refPillW}
                    height={refPillH}
                    rx="3"
                    fill="var(--paper)"
                    fillOpacity="0.92"
                  />
                  <text
                    x={zeroX - 13}
                    y={refPillY + 10.5}
                    textAnchor="end"
                    fontSize="8.6"
                    fill="var(--muted)"
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    ln 2 ≈ 0,69
                  </text>
                </>
              );
            })()}

            {/* Curva -log sigma(m) */}
            <path
              d={lossPath}
              fill="none"
              stroke="var(--chart-1, #006ba4)"
              strokeWidth="2.6"
              strokeLinecap="round"
            />

            {/* Projeção e ponto atual */}
            <line
              x1={curX}
              y1={curLossY}
              x2={curX}
              y2={svgH - padB}
              stroke="var(--chart-2, #b85000)"
              strokeWidth="1.2"
              strokeDasharray="3 2.5"
            />
            <circle
              cx={curX}
              cy={curLossY}
              r="6"
              fill="var(--chart-2, #b85000)"
              stroke="var(--paper)"
              strokeWidth="1.8"
            />
            <g>
              {(() => {
                const pillW = 88;
                const pillH = 18;
                const isNearTop = curLossY < padT + 44;
                const rawX = isNearTop ? curX + 28 : curX + 10;
                const pillX = Math.max(
                  padL + 4,
                  Math.min(svgW - padR - pillW - 4, rawX),
                );
                const pillY = isNearTop
                  ? Math.max(padT + 18, curLossY - 6)
                  : Math.max(padT + 18, curLossY - 28);
                return (
                  <>
                    <rect
                      x={pillX}
                      y={pillY}
                      width={pillW}
                      height={pillH}
                      rx="4"
                      fill="var(--paper)"
                      stroke="var(--chart-2, #b85000)"
                      strokeWidth="1.15"
                    />
                    <text
                      x={pillX + pillW / 2}
                      y={pillY + 12.5}
                      textAnchor="middle"
                      fontSize="9"
                      fontWeight="700"
                      fill="var(--chart-2, #b85000)"
                      fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                    >
                      L = {formatPt(data.dpoLoss, 3)}
                    </text>
                  </>
                );
              })()}
            </g>

            {/* Títulos dos eixos */}
            <text
              x={padL + plotW / 2}
              y={svgH - 8}
              textAnchor="middle"
              fontSize="9.8"
              fontWeight="600"
              fill="var(--ink)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              Margem implícita m = β(Δ_w − Δ_l)
            </text>
            <text
              x={13}
              y={padT + plotH / 2}
              textAnchor="middle"
              fontSize="9.8"
              fontWeight="600"
              fill="var(--ink)"
              transform={`rotate(-90, 13, ${padT + plotH / 2})`}
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              Perda L_DPO (nats)
            </text>
          </svg>

          <div className="dpo-legend">
            <span className="dpo-legend-item">
              <span className="dpo-swatch" style={{ background: 'var(--chart-1, #006ba4)' }} />
              Curva −log σ(m)
            </span>
            <span className="dpo-legend-item">
              <span className="dpo-swatch" style={{ background: 'var(--chart-2, #b85000)' }} />
              Ponto atual
            </span>
          </div>
        </div>

        {/* Painel 2: Curva de peso adaptativo do gradiente sigma(-m) e prob. sigma(m) */}
        <div className="dpo-panel">
          <div className="dpo-panel-head">
            <span className="dpo-panel-title">Peso do gradiente w_grad = σ(−m)</span>
            <span className="dpo-panel-sub">w = {formatPt(data.gradWeight, 3)}</span>
          </div>

          <svg
            className="dpo-svg"
            viewBox={`0 0 ${svgW} ${svgH}`}
            role="img"
            aria-label={`Gráfico do peso adaptativo do gradiente sigma de menos m e da probabilidade de preferência sigma de m. Em m igual a ${formatSignedPt(data.margin, 2)}, o peso do gradiente é ${formatPt(data.gradWeight, 3)}.`}
          >
            {/* Grade horizontal (0 a 1) */}
            {weightYTicks.map((tick) => {
              const y = mapWeightY(tick);
              return (
                <g key={`wy-${tick}`}>
                  <line
                    x1={padL}
                    y1={y}
                    x2={svgW - padR}
                    y2={y}
                    stroke={tick === 0.5 ? 'var(--border-strong)' : 'var(--line)'}
                    strokeWidth={tick === 0.5 ? '1' : '0.85'}
                    strokeDasharray={tick === 0.5 ? '3 3' : undefined}
                  />
                  <text
                    x={padL - 6}
                    y={y + 3.5}
                    textAnchor="end"
                    fontSize="9.2"
                    fill="var(--muted)"
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    {formatPt(tick, 2)}
                  </text>
                </g>
              );
            })}

            {/* Grade vertical */}
            {xTicks.map((tick) => {
              const x = mapMX(tick);
              return (
                <g key={`wx-${tick}`}>
                  <line
                    x1={x}
                    y1={padT}
                    x2={x}
                    y2={svgH - padB}
                    stroke={tick === 0 ? 'var(--border-strong)' : 'var(--line)'}
                    strokeWidth={tick === 0 ? '1.1' : '0.75'}
                    strokeDasharray={tick === 0 ? '4 3' : '2 3'}
                  />
                  <text
                    x={x}
                    y={svgH - padB + 15}
                    textAnchor="middle"
                    fontSize="9.2"
                    fill="var(--muted)"
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    {tick > 0 ? `+${tick}` : tick < 0 ? `−${Math.abs(tick)}` : '0'}
                  </text>
                </g>
              );
            })}

            {/* Eixos */}
            <line
              x1={padL}
              y1={padT}
              x2={padL}
              y2={svgH - padB}
              stroke="var(--border-strong)"
              strokeWidth="1.2"
            />
            <line
              x1={padL}
              y1={svgH - padB}
              x2={svgW - padR}
              y2={svgH - padB}
              stroke="var(--border-strong)"
              strokeWidth="1.2"
            />

            {/* Rótulos diretos das regiões (em bolsos livres das curvas σ(−m) e σ(m)) */}
            <text
              x={padL + 6}
              y={mapWeightY(0.36)}
              fontSize="8.8"
              fontWeight="600"
              fill="var(--muted)"
              stroke="var(--paper)"
              strokeWidth="3"
              strokeLinejoin="round"
              paintOrder="stroke"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              ← Gradiente amplificado
            </text>
            <text
              x={svgW - padR - 6}
              y={mapWeightY(0.61)}
              textAnchor="end"
              fontSize="8.8"
              fontWeight="600"
              fill="var(--muted)"
              stroke="var(--paper)"
              strokeWidth="3"
              strokeLinejoin="round"
              paintOrder="stroke"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              Gradiente amortecido →
            </text>

            {/* Curva auxiliar: P(y_w > y_l) = sigma(m) (tracejada) */}
            <path
              d={winProbPath}
              fill="none"
              stroke="var(--chart-3, #007556)"
              strokeWidth="1.8"
              strokeDasharray="5 3.5"
            />

            {/* Curva principal: peso do gradiente w_grad = sigma(-m) (contínua) */}
            <path
              d={weightPath}
              fill="none"
              stroke="var(--chart-4, #9c3a70)"
              strokeWidth="2.6"
              strokeLinecap="round"
            />

            {/* Linha guia vertical no ponto atual */}
            <line
              x1={curX}
              y1={padT}
              x2={curX}
              y2={svgH - padB}
              stroke="var(--chart-4, #9c3a70)"
              strokeWidth="1.15"
              strokeDasharray="3 2.5"
            />

            {/* Marcador auxiliar em P(y_w > y_l) */}
            <polygon
              points={`${curX},${curWinY - 4.8} ${curX + 4.8},${curWinY} ${curX},${curWinY + 4.8} ${curX - 4.8},${curWinY}`}
              fill="var(--chart-3, #007556)"
              stroke="var(--paper)"
              strokeWidth="1.4"
            />

            {/* Marcador principal em w_grad = sigma(-m) */}
            <circle
              cx={curX}
              cy={curWeightY}
              r="6"
              fill="var(--chart-4, #9c3a70)"
              stroke="var(--paper)"
              strokeWidth="1.8"
            />
            <g>
              {(() => {
                const pillW = 98;
                const pillX = Math.max(
                  padL + 4,
                  Math.min(svgW - padR - pillW - 2, curX - pillW / 2),
                );
                const pillY =
                  curWeightY < padT + 42
                    ? curWeightY + 11
                    : Math.max(padT + 20, curWeightY - 28);
                return (
                  <>
                    <rect
                      x={pillX}
                      y={pillY}
                      width={pillW}
                      height={18}
                      rx="4"
                      fill="var(--paper)"
                      stroke="var(--chart-4, #9c3a70)"
                      strokeWidth="1.15"
                    />
                    <text
                      x={pillX + pillW / 2}
                      y={pillY + 12.5}
                      textAnchor="middle"
                      fontSize="9"
                      fontWeight="700"
                      fill="var(--chart-4, #9c3a70)"
                      fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                    >
                      σ(−m) = {formatPt(data.gradWeight, 3)}
                    </text>
                  </>
                );
              })()}
            </g>

            {/* Títulos dos eixos */}
            <text
              x={padL + plotW / 2}
              y={svgH - 8}
              textAnchor="middle"
              fontSize="9.8"
              fontWeight="600"
              fill="var(--ink)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              Margem implícita m = β(Δ_w − Δ_l)
            </text>
            <text
              x={13}
              y={padT + plotH / 2}
              textAnchor="middle"
              fontSize="9.8"
              fontWeight="600"
              fill="var(--ink)"
              transform={`rotate(-90, 13, ${padT + plotH / 2})`}
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              Peso / Probabilidade
            </text>
          </svg>

          <div className="dpo-legend">
            <span className="dpo-legend-item">
              <span className="dpo-swatch" style={{ background: 'var(--chart-4, #9c3a70)' }} />
              Peso do gradiente σ(−m)
            </span>
            <span className="dpo-legend-item">
              <span
                className="dpo-swatch"
                style={{
                  background: 'transparent',
                  borderTop: '2px dashed var(--chart-3, #007556)',
                  height: 0,
                }}
              />
              Prob. Bradley–Terry σ(m)
            </span>
          </div>
        </div>
      </div>
    </div>
  );
}

export const dpoAlignmentLabWidget: WidgetDefinition<DpoAlignmentProps> = {
  id: 'dpo-alignment-lab',
  bookSlug: 'transformers-llms',
  kind: 'interactive_lab',
  title: 'Perda DPO, margem implícita, peso do gradiente e likelihood displacement',
  propsSchema: dpoAlignmentPropsSchema,
  defaultProps: DPO_ALIGNMENT_DEFAULT_PROPS,
  Component: DpoAlignmentLabComponent,
};

export default dpoAlignmentLabWidget;

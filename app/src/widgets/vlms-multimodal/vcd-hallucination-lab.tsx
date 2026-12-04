import { useEffect, useId, useMemo, useState } from 'react';
import { z } from 'zod';
import type { WidgetDefinition } from '../types';

export const vcdHallucinationPropsSchema = z
  .object({
    alpha: z.number().min(0).max(2.5).default(1.0),
    betaCutoff: z.number().min(0.01).max(0.5).default(0.1),
    priorStrength: z.number().min(0.1).max(1.0).default(0.75),
  })
  .strict();

export type VcdHallucinationProps = z.infer<typeof vcdHallucinationPropsSchema>;

export const VCD_HALLUCINATION_DEFAULT_PROPS: VcdHallucinationProps = {
  alpha: 1.0,
  betaCutoff: 0.1,
  priorStrength: 0.75,
};

export type CandidateRole = 'target' | 'present' | 'hallucination' | 'implausible';

interface CandidateSpec {
  id: string;
  token: string;
  role: CandidateRole;
  roleLabel: string;
  visualOriginal: number;
  visualDistorted: number;
  priorWeight: number;
}

// Cena de cozinha: cafeteira (alvo principal), torradeira e tigela estão presentes;
// micro-ondas NÃO está na imagem (forte language prior); submarino é implausível com ruído.
const CANDIDATES: ReadonlyArray<CandidateSpec> = [
  {
    id: 'cafeteira',
    token: 'cafeteira',
    role: 'target',
    roleLabel: 'Presente (alvo)',
    visualOriginal: 3.15,
    visualDistorted: 1.15,
    priorWeight: 1.50,
  },
  {
    id: 'micro-ondas',
    token: 'micro-ondas',
    role: 'hallucination',
    roleLabel: 'Ausente (prior)',
    visualOriginal: 0.95,
    visualDistorted: 1.05,
    priorWeight: 4.90,
  },
  {
    id: 'torradeira',
    token: 'torradeira',
    role: 'present',
    roleLabel: 'Presente (fundo)',
    visualOriginal: 2.15,
    visualDistorted: 0.95,
    priorWeight: 1.20,
  },
  {
    id: 'tigela',
    token: 'tigela',
    role: 'present',
    roleLabel: 'Presente (mesa)',
    visualOriginal: 1.45,
    visualDistorted: 0.65,
    priorWeight: 0.90,
  },
  {
    id: 'submarino',
    token: 'submarino',
    role: 'implausible',
    roleLabel: 'Implausível',
    visualOriginal: 1.00,
    visualDistorted: -3.40,
    priorWeight: 0.0,
  },
];

interface VcdPreset {
  id: string;
  label: string;
  alpha: number;
  betaCutoff: number;
  priorStrength: number;
}

const PRESETS: ReadonlyArray<VcdPreset> = [
  { id: 'balanced', label: 'Padrão equilibrado', alpha: 0.5, betaCutoff: 0.10, priorStrength: 0.50 },
  { id: 'strong-no-cut', label: 'Prior forte sem corte', alpha: 1.8, betaCutoff: 0.01, priorStrength: 0.90 },
  { id: 'calibrated', label: 'VCD calibrado', alpha: 1.0, betaCutoff: 0.10, priorStrength: 0.75 },
  { id: 'no-vcd', label: 'Sem VCD (α = 0)', alpha: 0.0, betaCutoff: 0.10, priorStrength: 0.75 },
];

export interface VcdTokenResult {
  id: string;
  token: string;
  role: CandidateRole;
  roleLabel: string;
  logitOrig: number;
  logitDist: number;
  logitDiff: number;
  logitVcdRaw: number;
  pOrig: number;
  pDist: number;
  pVcdUncapped: number;
  pVcd: number;
  inHead: boolean;
  ratioToMaxOrig: number;
}

export interface VcdComputation {
  alpha: number;
  betaCutoff: number;
  priorStrength: number;
  maxPOrig: number;
  headThreshold: number;
  tokens: VcdTokenResult[];
  winnerOrig: VcdTokenResult;
  winnerVcd: VcdTokenResult;
  keptCount: number;
  truncatedCount: number;
  hallucinationCanceled: boolean;
  implausibleLeak: boolean;
  forwardPasses: number;
}

function clamp(v: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, v));
}

function softmax(logits: number[]): number[] {
  const maxLogit = Math.max(...logits);
  const exps = logits.map((z) => (Number.isFinite(z) ? Math.exp(z - maxLogit) : 0));
  const sum = exps.reduce((acc, x) => acc + x, 0);
  if (sum <= 0) {
    return logits.map(() => 0);
  }
  return exps.map((x) => x / sum);
}

export function computeVcdMetrics(
  alpha: number,
  betaCutoff: number,
  priorStrength: number,
): VcdComputation {
  const safeAlpha = clamp(alpha, 0, 2.5);
  const safeBeta = clamp(betaCutoff, 0.01, 0.5);
  const safePrior = clamp(priorStrength, 0.1, 1.0);

  const logitsOrig = CANDIDATES.map((c) => c.visualOriginal + c.priorWeight * safePrior);
  const logitsDist = CANDIDATES.map((c) => c.visualDistorted + c.priorWeight * safePrior);
  const pOrigArr = softmax(logitsOrig);
  const pDistArr = softmax(logitsDist);

  const maxPOrig = Math.max(...pOrigArr);
  const headThreshold = safeBeta * maxPOrig;

  const logitsVcdRaw = logitsOrig.map((zo, i) => (1 + safeAlpha) * zo - safeAlpha * logitsDist[i]);
  const pVcdUncappedArr = softmax(logitsVcdRaw);

  const inHeadFlags = pOrigArr.map((p) => p >= headThreshold - 1e-12);
  const maskedVcdLogits = logitsVcdRaw.map((zv, i) => (inHeadFlags[i] ? zv : Number.NEGATIVE_INFINITY));
  const pVcdArr = softmax(maskedVcdLogits);

  const tokens: VcdTokenResult[] = CANDIDATES.map((c, i) => ({
    id: c.id,
    token: c.token,
    role: c.role,
    roleLabel: c.roleLabel,
    logitOrig: logitsOrig[i],
    logitDist: logitsDist[i],
    logitDiff: logitsOrig[i] - logitsDist[i],
    logitVcdRaw: logitsVcdRaw[i],
    pOrig: pOrigArr[i],
    pDist: pDistArr[i],
    pVcdUncapped: pVcdUncappedArr[i],
    pVcd: pVcdArr[i],
    inHead: inHeadFlags[i],
    ratioToMaxOrig: maxPOrig > 0 ? pOrigArr[i] / maxPOrig : 0,
  }));

  const winnerOrig = tokens.reduce((best, cur) => (cur.pOrig > best.pOrig ? cur : best), tokens[0]);
  const winnerVcd = tokens.reduce((best, cur) => (cur.pVcd > best.pVcd ? cur : best), tokens[0]);

  const keptCount = tokens.filter((t) => t.inHead).length;
  const truncatedCount = tokens.length - keptCount;
  const hallucinationCanceled =
    winnerOrig.role === 'hallucination' && winnerVcd.role === 'target';
  const implausibleLeak = winnerVcd.role === 'implausible';
  const forwardPasses = safeAlpha > 1e-9 ? 2 : 1;

  return {
    alpha: safeAlpha,
    betaCutoff: safeBeta,
    priorStrength: safePrior,
    maxPOrig,
    headThreshold,
    tokens,
    winnerOrig,
    winnerVcd,
    keptCount,
    truncatedCount,
    hallucinationCanceled,
    implausibleLeak,
    forwardPasses,
  };
}

function formatPt(value: number, digits = 2): string {
  const safe = Math.abs(value) < 1e-12 ? 0 : value;
  return safe.toFixed(digits).replace('.', ',');
}

function formatPctPt(prob: number, digits = 1): string {
  return `${formatPt(prob * 100, digits)}%`;
}

function formatSignedPt(value: number, digits = 2): string {
  const safe = Math.abs(value) < 1e-12 ? 0 : value;
  const absStr = Math.abs(safe).toFixed(digits).replace('.', ',');
  if (safe > 0) return `+${absStr}`;
  if (safe < 0) return `−${absStr}`;
  return absStr;
}

// Coordenadas determinísticas de grãos de ruído gaussiano sobre a imagem distorcida I'
const NOISE_SPECKS: ReadonlyArray<{ x: number; y: number; r: number; o: number }> = [
  { x: 204, y: 34, r: 2.2, o: 0.55 }, { x: 218, y: 42, r: 3.0, o: 0.48 },
  { x: 235, y: 31, r: 2.5, o: 0.60 }, { x: 252, y: 45, r: 2.8, o: 0.52 },
  { x: 268, y: 36, r: 2.2, o: 0.58 }, { x: 286, y: 40, r: 3.1, o: 0.45 },
  { x: 304, y: 33, r: 2.6, o: 0.56 }, { x: 320, y: 48, r: 2.4, o: 0.50 },
  { x: 334, y: 35, r: 2.9, o: 0.62 }, { x: 208, y: 60, r: 3.2, o: 0.52 },
  { x: 226, y: 58, r: 2.3, o: 0.60 }, { x: 244, y: 66, r: 3.0, o: 0.48 },
  { x: 262, y: 56, r: 2.6, o: 0.55 }, { x: 280, y: 65, r: 2.8, o: 0.58 },
  { x: 298, y: 58, r: 3.1, o: 0.50 }, { x: 316, y: 64, r: 2.4, o: 0.62 },
  { x: 332, y: 60, r: 2.7, o: 0.46 }, { x: 214, y: 84, r: 2.8, o: 0.58 },
  { x: 232, y: 78, r: 3.1, o: 0.50 }, { x: 250, y: 86, r: 2.5, o: 0.62 },
  { x: 270, y: 80, r: 2.9, o: 0.54 }, { x: 288, y: 88, r: 2.3, o: 0.58 },
  { x: 308, y: 82, r: 3.2, o: 0.48 }, { x: 326, y: 87, r: 2.6, o: 0.56 },
  { x: 205, y: 102, r: 2.4, o: 0.52 }, { x: 224, y: 104, r: 2.9, o: 0.60 },
  { x: 246, y: 100, r: 2.7, o: 0.46 }, { x: 266, y: 105, r: 3.0, o: 0.56 },
  { x: 290, y: 101, r: 2.5, o: 0.58 }, { x: 312, y: 106, r: 2.8, o: 0.50 },
  { x: 334, y: 102, r: 2.3, o: 0.60 },
];

function VcdHallucinationLabComponent(props: VcdHallucinationProps) {
  const uid = useId();
  const [alpha, setAlpha] = useState<number>(props.alpha);
  const [betaCutoff, setBetaCutoff] = useState<number>(props.betaCutoff);
  const [priorStrength, setPriorStrength] = useState<number>(props.priorStrength);

  useEffect(() => {
    setAlpha(props.alpha);
    setBetaCutoff(props.betaCutoff);
    setPriorStrength(props.priorStrength);
  }, [props.alpha, props.betaCutoff, props.priorStrength]);

  const data = useMemo(
    () => computeVcdMetrics(alpha, betaCutoff, priorStrength),
    [alpha, betaCutoff, priorStrength],
  );

  const handleReset = () => {
    setAlpha(props.alpha);
    setBetaCutoff(props.betaCutoff);
    setPriorStrength(props.priorStrength);
  };

  const isPresetActive = (p: VcdPreset) =>
    Math.abs(alpha - p.alpha) < 0.02 &&
    Math.abs(betaCutoff - p.betaCutoff) < 0.004 &&
    Math.abs(priorStrength - p.priorStrength) < 0.02;

  const bannerTone = data.implausibleLeak
    ? 'warn'
    : data.winnerVcd.role === 'target'
      ? 'ok'
      : 'warn';

  return (
    <div
      className="vcd-root"
      role="region"
      aria-label="Simulador interativo de Decodificação Contrastiva Visual (VCD) para mitigação de alucinação"
    >
      <style>{`
        .vcd-root {
          background: transparent;
          color: var(--ink);
          font-family: var(--font-sans, 'DM Sans', system-ui, -apple-system, sans-serif);
          font-variant-numeric: tabular-nums;
          box-sizing: border-box;
          width: 100%;
          max-width: 100%;
          overflow-x: clip;
        }
        .vcd-header {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 0.5rem;
          padding-bottom: 0.65rem;
          border-bottom: 1px solid var(--line);
        }
        .vcd-btn-group {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          gap: 0.38rem;
        }
        .vcd-group-label {
          font-size: 0.77rem;
          font-weight: 600;
          color: var(--muted);
          margin-right: 0.12rem;
        }
        .vcd-btn {
          min-height: 44px;
          padding: 0.35rem 0.72rem;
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
        .vcd-btn:hover {
          background: var(--accent-soft);
          border-color: var(--accent);
        }
        .vcd-btn[data-active="true"] {
          background: var(--accent);
          color: var(--accent-ink, var(--paper));
          border-color: var(--accent);
        }
        .vcd-btn--reset {
          border-color: var(--line);
          color: var(--muted);
          font-weight: 500;
        }
        .vcd-btn:focus-visible,
        .vcd-range:focus-visible {
          outline: 2px solid var(--focus-ring);
          outline-offset: 2px;
        }
        .vcd-sliders {
          display: grid;
          grid-template-columns: repeat(3, minmax(0, 1fr));
          gap: 0.65rem 1rem;
          padding: 0.65rem 0;
          border-bottom: 1px solid var(--line);
        }
        .vcd-slider-item {
          display: flex;
          flex-direction: column;
          gap: 0.12rem;
          min-width: 0;
        }
        .vcd-slider-head {
          display: flex;
          justify-content: space-between;
          align-items: baseline;
          gap: 0.35rem;
          font-size: 0.77rem;
        }
        .vcd-slider-label {
          font-weight: 600;
          color: var(--ink);
        }
        .vcd-slider-val {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-weight: 700;
          color: var(--accent);
        }
        .vcd-range {
          width: 100%;
          min-height: 44px;
          margin: 0;
          accent-color: var(--accent);
          cursor: pointer;
        }
        .vcd-slider-hint {
          font-size: 0.69rem;
          color: var(--muted);
          line-height: 1.25;
        }
        .vcd-banner {
          margin-top: 0.7rem;
          padding: 0.56rem 0.78rem;
          border-radius: 8px;
          font-size: 0.8rem;
          line-height: 1.46;
          border-left: 3.5px solid var(--ok);
          background: var(--ok-soft, var(--accent-soft));
          color: var(--ink);
        }
        .vcd-banner--warn {
          border-left-color: var(--warn);
          background: var(--warn-soft, var(--surface));
        }
        .vcd-metrics {
          display: grid;
          grid-template-columns: repeat(4, minmax(0, 1fr));
          padding: 0.7rem 0;
          border-bottom: 1px solid var(--line);
          gap: 0.5rem 0;
        }
        .vcd-metric {
          padding: 0 0.65rem;
          min-width: 0;
        }
        .vcd-metric:first-child { padding-left: 0; }
        .vcd-metric:last-child { padding-right: 0; }
        .vcd-metric + .vcd-metric { border-left: 1px solid var(--line); }
        .vcd-metric-label {
          font-size: 0.72rem;
          color: var(--muted);
          margin-bottom: 0.14rem;
          line-height: 1.25;
        }
        .vcd-metric-value {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.94rem;
          font-weight: 700;
          color: var(--ink);
          line-height: 1.25;
        }
        .vcd-metric-value--ok { color: var(--ok); }
        .vcd-metric-value--warn { color: var(--warn); }
        .vcd-metric-value--accent { color: var(--accent); }
        .vcd-metric-sub {
          font-size: 0.7rem;
          color: var(--muted);
          margin-top: 0.12rem;
          line-height: 1.25;
        }
        .vcd-panels {
          display: grid;
          grid-template-columns: minmax(0, 0.86fr) minmax(0, 1.14fr);
          gap: 0.9rem;
          padding-top: 0.8rem;
        }
        .vcd-panel {
          display: flex;
          flex-direction: column;
          gap: 0.55rem;
          padding: 0.74rem;
          border-radius: 10px;
          background: var(--surface);
          border: 1px solid var(--line);
          min-width: 0;
        }
        .vcd-panel-head {
          display: flex;
          flex-wrap: wrap;
          align-items: baseline;
          justify-content: space-between;
          gap: 0.35rem;
        }
        .vcd-panel-title {
          font-size: 0.82rem;
          font-weight: 700;
          color: var(--ink);
        }
        .vcd-panel-sub {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.72rem;
          color: var(--muted);
        }
        .vcd-svg {
          width: 100%;
          height: auto;
          display: block;
          background: var(--paper);
          border: 1px solid var(--line);
          border-radius: 8px;
        }
        .vcd-prompt-box {
          padding: 0.5rem 0.62rem;
          border-radius: 7px;
          background: var(--paper);
          border: 1px solid var(--line);
          font-size: 0.76rem;
          line-height: 1.4;
          color: var(--ink);
        }
        .vcd-cost-pill {
          display: inline-flex;
          align-items: center;
          gap: 0.35rem;
          padding: 0.34rem 0.58rem;
          border-radius: 7px;
          font-size: 0.74rem;
          font-weight: 600;
          background: var(--warn-soft, var(--paper));
          border: 1px solid var(--warn);
          color: var(--ink);
        }
        .vcd-cost-pill--single {
          background: var(--paper);
          border-color: var(--border-strong);
        }
        .vcd-legend {
          display: flex;
          flex-wrap: wrap;
          gap: 0.4rem 0.85rem;
          font-size: 0.73rem;
          color: var(--muted);
          align-items: center;
        }
        .vcd-legend-item {
          display: inline-flex;
          align-items: center;
          gap: 0.32rem;
        }
        .vcd-swatch {
          width: 11px;
          height: 11px;
          border-radius: 3px;
          display: inline-block;
        }
        .vcd-token-list {
          display: flex;
          flex-direction: column;
          gap: 0.55rem;
        }
        .vcd-token-card {
          padding: 0.52rem 0.62rem;
          border-radius: 8px;
          background: var(--paper);
          border: 1px solid var(--line);
          display: flex;
          flex-direction: column;
          gap: 0.32rem;
        }
        .vcd-token-card--winner {
          border-color: var(--ok);
          box-shadow: inset 3px 0 0 var(--ok);
        }
        .vcd-token-card--danger {
          border-color: var(--warn);
          box-shadow: inset 3px 0 0 var(--warn);
        }
        .vcd-token-card--truncated {
          opacity: 0.82;
          border-style: dashed;
        }
        .vcd-token-top {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 0.3rem;
        }
        .vcd-token-name-wrap {
          display: inline-flex;
          align-items: center;
          gap: 0.42rem;
          flex-wrap: wrap;
        }
        .vcd-token-name {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.84rem;
          font-weight: 700;
          color: var(--ink);
        }
        .vcd-badge {
          font-size: 0.67rem;
          font-weight: 700;
          padding: 0.12rem 0.42rem;
          border-radius: 999px;
          border: 1px solid var(--line);
          background: var(--surface);
          color: var(--muted);
        }
        .vcd-badge--ok {
          background: var(--ok-soft, var(--accent-soft));
          border-color: var(--ok);
          color: var(--ok);
        }
        .vcd-badge--warn {
          background: var(--warn-soft, var(--surface));
          border-color: var(--warn);
          color: var(--warn);
        }
        .vcd-badge--cut {
          background: var(--surface);
          border-color: var(--border-strong);
          color: var(--muted);
        }
        .vcd-lift {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.7rem;
          color: var(--muted);
        }
        .vcd-bars {
          display: flex;
          flex-direction: column;
          gap: 0.22rem;
        }
        .vcd-bar-row {
          display: grid;
          grid-template-columns: 60px minmax(0, 1fr) 48px;
          align-items: center;
          gap: 0.45rem;
          font-size: 0.71rem;
        }
        .vcd-bar-lbl {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          color: var(--muted);
          font-weight: 600;
          white-space: nowrap;
        }
        .vcd-bar-track {
          position: relative;
          height: 11px;
          border-radius: 4px;
          background: var(--surface);
          border: 1px solid var(--line);
          overflow: visible;
        }
        .vcd-bar-fill {
          height: 100%;
          border-radius: 3px;
          transition: width 150ms ease;
        }
        .vcd-cut-marker {
          position: absolute;
          top: -3px;
          bottom: -3px;
          width: 2px;
          background: var(--ink);
          pointer-events: none;
        }
        .vcd-bar-pct {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-weight: 700;
          text-align: right;
          color: var(--ink);
          white-space: nowrap;
        }
        .vcd-bar-pct--muted {
          color: var(--muted);
          font-weight: 500;
        }
        .vcd-note {
          margin: 0.08rem 0 0;
          font-size: 0.76rem;
          line-height: 1.46;
          color: var(--muted);
        }
        @media (max-width: 780px) {
          .vcd-sliders {
            grid-template-columns: 1fr;
            gap: 0.45rem;
          }
          .vcd-metrics {
            grid-template-columns: repeat(2, minmax(0, 1fr));
            row-gap: 0.65rem;
          }
          .vcd-metric:nth-child(3) {
            padding-left: 0;
            border-left: none;
          }
          .vcd-panels {
            grid-template-columns: 1fr;
          }
        }
      `}</style>

      {/* Cabeçalho: Presets + Reset */}
      <div className="vcd-header">
        <div className="vcd-btn-group" role="group" aria-label="Cenários rápidos de decodificação VCD">
          <span className="vcd-group-label">Cenários rápidos:</span>
          {PRESETS.map((preset) => (
            <button
              key={preset.id}
              type="button"
              className="vcd-btn"
              data-active={isPresetActive(preset)}
              onClick={() => {
                setAlpha(preset.alpha);
                setBetaCutoff(preset.betaCutoff);
                setPriorStrength(preset.priorStrength);
              }}
            >
              {preset.label}
            </button>
          ))}
        </div>

        <button
          type="button"
          className="vcd-btn vcd-btn--reset"
          aria-label="Resetar parâmetros do laboratório de VCD"
          onClick={handleReset}
        >
          Resetar
        </button>
      </div>

      {/* Sliders de controle */}
      <div className="vcd-sliders">
        <div className="vcd-slider-item">
          <div className="vcd-slider-head">
            <label htmlFor={`${uid}-alpha`} className="vcd-slider-label">
              Intensidade contrastiva α_VCD
            </label>
            <span className="vcd-slider-val">{formatPt(alpha, 2)}</span>
          </div>
          <input
            id={`${uid}-alpha`}
            type="range"
            className="vcd-range"
            min={0}
            max={2.5}
            step={0.05}
            value={alpha}
            aria-label="Intensidade contrastiva alfa do VCD"
            onChange={(e) => setAlpha(Number(e.target.value))}
          />
          <span className="vcd-slider-hint">
            α = 0 desliga o contraste; α maior amplifica z − z′.
          </span>
        </div>

        <div className="vcd-slider-item">
          <div className="vcd-slider-head">
            <label htmlFor={`${uid}-beta`} className="vcd-slider-label">
              Corte adaptativo β_VCD
            </label>
            <span className="vcd-slider-val">{formatPt(betaCutoff, 2)}</span>
          </div>
          <input
            id={`${uid}-beta`}
            type="range"
            className="vcd-range"
            min={0.01}
            max={0.5}
            step={0.01}
            value={betaCutoff}
            aria-label="Limiar de plausibilidade adaptativa beta do VCD"
            onChange={(e) => setBetaCutoff(Number(e.target.value))}
          />
          <span className="vcd-slider-hint">
            Mantém apenas tokens com p(y | I) ≥ β · max p(w | I).
          </span>
        </div>

        <div className="vcd-slider-item">
          <div className="vcd-slider-head">
            <label htmlFor={`${uid}-prior`} className="vcd-slider-label">
              Força do language prior
            </label>
            <span className="vcd-slider-val">{formatPt(priorStrength, 2)}</span>
          </div>
          <input
            id={`${uid}-prior`}
            type="range"
            className="vcd-range"
            min={0.1}
            max={1.0}
            step={0.05}
            value={priorStrength}
            aria-label="Força do language prior de cozinha"
            onChange={(e) => setPriorStrength(Number(e.target.value))}
          />
          <span className="vcd-slider-hint">
            Quanto maior o viés textual “cozinha → micro-ondas”, mais forte o erro sem VCD.
          </span>
        </div>
      </div>

      {/* Banner pedagógico */}
      <div
        className={`vcd-banner${bannerTone === 'warn' ? ' vcd-banner--warn' : ''}`}
        aria-live="polite"
      >
        {data.implausibleLeak ? (
          <>
            <strong>Vazamento de token implausível (“{data.winnerVcd.token}”):</strong> com corte
            muito baixo (β = {formatPt(data.betaCutoff, 2)}) e α = {formatPt(data.alpha, 2)}, o
            token “submarino” escapou do filtro 𝒱_head e teve sua diferença de ruído (z − z′ = +4,40)
            amplificada até vencer com <strong>{formatPctPt(data.winnerVcd.pVcd)}</strong>! Eleve{' '}
            <strong>β_VCD</strong> para ≥ 0,05 para restaurar a plausibilidade.
          </>
        ) : data.hallucinationCanceled ? (
          <>
            <strong>Alucinação cancelada pelo VCD:</strong> sem contraste, o <em>language prior</em>{' '}
            elegeria <strong>“{data.winnerOrig.token}”</strong> ({formatPctPt(data.winnerOrig.pOrig)}
            ), que também domina na imagem ruidosa ({formatPctPt(data.winnerOrig.pDist)}). Ao
            subtrair α · z′, “micro-ondas” despenca e <strong>“cafeteira”</strong> vence com{' '}
            <strong>{formatPctPt(data.winnerVcd.pVcd)}</strong>, mantendo “submarino” truncado fora
            de 𝒱_head.
          </>
        ) : data.winnerVcd.role === 'hallucination' ? (
          <>
            <strong>Alucinação ativa (“{data.winnerVcd.token}”):</strong> o <em>language prior</em>{' '}
            supera a evidência visual em p(y | I) ({formatPctPt(data.winnerOrig.pOrig)}) e o valor
            atual de α_VCD ({formatPt(data.alpha, 2)}) ainda não cancela o viés. Aumente{' '}
            <strong>α_VCD</strong> para ≈ 1,00.
          </>
        ) : (
          <>
            <strong>Ancoragem visual preservada (“{data.winnerVcd.token}”):</strong> a evidência
            visual sustenta “cafeteira” com <strong>{formatPctPt(data.winnerVcd.pVcd)}</strong> no
            VCD ({formatPctPt(data.winnerOrig.pOrig)} em p(y | I)), enquanto {data.truncatedCount}{' '}
            candidato(s) de baixa plausibilidade foram truncados por β_VCD ={' '}
            {formatPt(data.betaCutoff, 2)}.
          </>
        )}
      </div>

      {/* 4 métricas ao vivo */}
      <div className="vcd-metrics">
        <div className="vcd-metric">
          <div className="vcd-metric-label">Top-1 original p(y | I)</div>
          <div
            className={`vcd-metric-value ${data.winnerOrig.role === 'target' ? 'vcd-metric-value--ok' : 'vcd-metric-value--warn'}`}
          >
            {data.winnerOrig.token}
          </div>
          <div className="vcd-metric-sub">
            {formatPctPt(data.winnerOrig.pOrig)} ({data.winnerOrig.roleLabel})
          </div>
        </div>

        <div className="vcd-metric">
          <div className="vcd-metric-label">Top-1 com VCD (p_VCD)</div>
          <div
            className={`vcd-metric-value ${data.winnerVcd.role === 'target' ? 'vcd-metric-value--ok' : 'vcd-metric-value--warn'}`}
          >
            {data.winnerVcd.token}
          </div>
          <div className="vcd-metric-sub">
            {formatPctPt(data.winnerVcd.pVcd)} ({data.winnerVcd.roleLabel})
          </div>
        </div>

        <div className="vcd-metric">
          <div className="vcd-metric-label">Corte 𝒱_head (β · p_max)</div>
          <div className="vcd-metric-value vcd-metric-value--accent">
            {formatPctPt(data.headThreshold, 2)}
          </div>
          <div className="vcd-metric-sub">
            {data.keptCount}/5 mantidos · {data.truncatedCount} truncado(s)
          </div>
        </div>

        <div className="vcd-metric">
          <div className="vcd-metric-label">Custo por token</div>
          <div
            className={`vcd-metric-value ${data.forwardPasses === 2 ? 'vcd-metric-value--warn' : 'vcd-metric-value--ok'}`}
          >
            {data.forwardPasses}× forward
          </div>
          <div className="vcd-metric-sub">
            {data.forwardPasses === 2
              ? 'Passadas paralelas em I e I′'
              : 'VCD desligado (α = 0)'}
          </div>
        </div>
      </div>

      {/* Painéis principais */}
      <div className="vcd-panels">
        {/* Painel 1: Cena ambígua (I vs I') e custo 2x */}
        <div className="vcd-panel">
          <div className="vcd-panel-head">
            <span className="vcd-panel-title">Cena de cozinha: I vs. I′ (ruído)</span>
            <span className="vcd-panel-sub">Sem micro-ondas!</span>
          </div>

          <div className="vcd-prompt-box">
            <strong>Prompt:</strong> “Na bancada desta cozinha, qual eletrodoméstico aparece em
            destaque à esquerda?”
          </div>

          <svg
            className="vcd-svg"
            viewBox="0 0 360 172"
            role="img"
            aria-label="Comparação esquemática entre a imagem original I da cozinha contendo cafeteira, torradeira e tigela sem micro-ondas, e a imagem distorcida por ruído gaussiano I linha"
          >
            {/* Moldura Imagem I (original) */}
            <rect
              x={12}
              y={24}
              width={154}
              height={94}
              rx="6"
              fill="var(--surface)"
              stroke="var(--chart-1, #006ba4)"
              strokeWidth="1.6"
            />
            <text
              x={89}
              y={16}
              textAnchor="middle"
              fontSize="10.2"
              fontWeight="700"
              fill="var(--chart-1, #006ba4)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              Imagem original I
            </text>

            {/* Bancada em I */}
            <line x1={20} y1={104} x2={158} y2={104} stroke="var(--border-strong)" strokeWidth="1.5" />
            {/* Cafeteira à esquerda (alvo) */}
            <rect
              x={30}
              y={52}
              width={36}
              height={52}
              rx="4"
              fill="var(--ok)"
              fillOpacity="0.22"
              stroke="var(--ok)"
              strokeWidth="1.8"
            />
            <rect x={36} y={72} width={22} height={24} rx="3" fill="var(--paper)" stroke="var(--ok)" strokeWidth="1.2" />
            <text
              x={48}
              y={46}
              textAnchor="middle"
              fontSize="8.5"
              fontWeight="700"
              fill="var(--ok)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              cafeteira
            </text>

            {/* Tigela no centro */}
            <path
              d="M 78 90 Q 93 108 108 90 Z"
              fill="var(--chart-1, #006ba4)"
              fillOpacity="0.24"
              stroke="var(--chart-1, #006ba4)"
              strokeWidth="1.4"
            />
            <text
              x={93}
              y={84}
              textAnchor="middle"
              fontSize="8.2"
              fill="var(--muted)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              tigela
            </text>

            {/* Torradeira à direita */}
            <rect
              x={118}
              y={78}
              width={30}
              height={26}
              rx="4"
              fill="var(--chart-1, #006ba4)"
              fillOpacity="0.18"
              stroke="var(--chart-1, #006ba4)"
              strokeWidth="1.4"
            />
            <text
              x={133}
              y={72}
              textAnchor="middle"
              fontSize="8.2"
              fill="var(--muted)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              torradeira
            </text>

            {/* Moldura Imagem I' (distorcida) */}
            <rect
              x={194}
              y={24}
              width={154}
              height={94}
              rx="6"
              fill="var(--surface)"
              stroke="var(--chart-2, #b85000)"
              strokeWidth="1.6"
              strokeDasharray="5 3"
            />
            <text
              x={271}
              y={16}
              textAnchor="middle"
              fontSize="10.2"
              fontWeight="700"
              fill="var(--chart-2, #b85000)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              Imagem distorcida I′
            </text>

            {/* Silhuetas quase apagadas em I' */}
            <g opacity="0.22">
              <line x1={202} y1={104} x2={340} y2={104} stroke="var(--border-strong)" strokeWidth="1.5" />
              <rect x={212} y={52} width={36} height={52} rx="4" fill="var(--muted)" />
              <path d="M 260 90 Q 275 108 290 90 Z" fill="var(--muted)" />
              <rect x={300} y={78} width={30} height={26} rx="4" fill="var(--muted)" />
            </g>

            {/* Ruído gaussiano em I' */}
            {NOISE_SPECKS.map((s, idx) => (
              <circle
                key={`noise-${idx}`}
                cx={s.x}
                cy={s.y}
                r={s.r}
                fill="var(--chart-2, #b85000)"
                fillOpacity={s.o}
              />
            ))}

            {/* Setas de fluxo para fórmula contrastiva */}
            <line x1={89} y1={118} x2={89} y2={136} stroke="var(--chart-1, #006ba4)" strokeWidth="1.4" />
            <line x1={271} y1={118} x2={271} y2={136} stroke="var(--chart-2, #b85000)" strokeWidth="1.4" />
            <line x1={89} y1={136} x2={271} y2={136} stroke="var(--border-strong)" strokeWidth="1.2" />

            {/* Caixa da equação VCD */}
            <rect
              x={22}
              y={140}
              width={316}
              height={24}
              rx="5"
              fill="var(--accent-soft)"
              stroke="var(--accent)"
              strokeWidth="1.1"
            />
            <text
              x={180}
              y={156}
              textAnchor="middle"
              fontSize="9.8"
              fontWeight="700"
              fill="var(--ink)"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              z_VCD = (1 + α)·z(I) − α·z(I′), filtrado em 𝒱_head
            </text>
          </svg>

          <div className={`vcd-cost-pill${data.forwardPasses === 1 ? ' vcd-cost-pill--single' : ''}`}>
            <span>
              <strong>Trade-off real:</strong>{' '}
              {data.forwardPasses === 2
                ? 'VCD executa 2 passadas forward por token (imagem original I e distorcida I′), dobrando o custo de decodificação.'
                : 'Com α = 0, apenas 1 passada forward é necessária, porém sem cancelamento do language prior.'}
            </span>
          </div>

          <p className="vcd-note">
            Como <strong>“micro-ondas”</strong> depende quase apenas da palavra “cozinha” no texto,
            seu <em>logit</em> permanece alto em <em>I′</em> (Δz ≈ −0,10). Já{' '}
            <strong>“cafeteira”</strong> perde suporte sob ruído (Δz = +2,00) e ganha reforço
            contrastivo.
          </p>
        </div>

        {/* Painel 2: Barras agrupadas de distribuição para os 5 candidatos */}
        <div className="vcd-panel">
          <div className="vcd-panel-head">
            <span className="vcd-panel-title">Distribuições por candidato (5 tokens)</span>
            <span className="vcd-panel-sub">Traço vertical = limiar β · p_max</span>
          </div>

          <div className="vcd-legend">
            <span className="vcd-legend-item">
              <span className="vcd-swatch" style={{ background: 'var(--chart-1, #006ba4)' }} />
              p(y | I) original
            </span>
            <span className="vcd-legend-item">
              <span className="vcd-swatch" style={{ background: 'var(--chart-2, #b85000)' }} />
              p(y | I′) distorcida
            </span>
            <span className="vcd-legend-item">
              <span className="vcd-swatch" style={{ background: 'var(--ok)' }} />
              p_VCD (com corte 𝒱_head)
            </span>
          </div>

          <div className="vcd-token-list">
            {data.tokens.map((tok) => {
              const isVcdWinner = tok.id === data.winnerVcd.id;
              const isDangerWinner = isVcdWinner && tok.role !== 'target';
              const cardCls = [
                'vcd-token-card',
                isVcdWinner && tok.role === 'target' ? 'vcd-token-card--winner' : '',
                isDangerWinner ? 'vcd-token-card--danger' : '',
                !tok.inHead ? 'vcd-token-card--truncated' : '',
              ]
                .filter(Boolean)
                .join(' ');

              const vcdFillColor = !tok.inHead
                ? 'var(--muted)'
                : tok.role === 'target'
                  ? 'var(--ok)'
                  : tok.role === 'hallucination' || tok.role === 'implausible'
                    ? 'var(--warn)'
                    : 'var(--accent)';

              const cutLeftPct = Math.min(98, Math.max(0.5, data.headThreshold * 100));

              return (
                <div key={tok.id} className={cardCls}>
                  <div className="vcd-token-top">
                    <div className="vcd-token-name-wrap">
                      <span className="vcd-token-name">“{tok.token}”</span>
                      <span
                        className={`vcd-badge ${tok.role === 'target' ? 'vcd-badge--ok' : tok.role === 'hallucination' || tok.role === 'implausible' ? 'vcd-badge--warn' : ''}`}
                      >
                        {tok.roleLabel}
                      </span>
                      {!tok.inHead && (
                        <span className="vcd-badge vcd-badge--cut">Truncado ∉ 𝒱_head</span>
                      )}
                    </div>
                    <span className="vcd-lift">
                      z − z′ = {formatSignedPt(tok.logitDiff, 2)}
                    </span>
                  </div>

                  <div className="vcd-bars">
                    {/* Barra p(y | I) com marcador de corte beta * max p */}
                    <div className="vcd-bar-row">
                      <span className="vcd-bar-lbl">p(y | I)</span>
                      <div className="vcd-bar-track">
                        <div
                          className="vcd-bar-fill"
                          style={{
                            width: `${(tok.pOrig * 100).toFixed(1)}%`,
                            background: 'var(--chart-1, #006ba4)',
                          }}
                        />
                        <span
                          className="vcd-cut-marker"
                          style={{ left: `${cutLeftPct.toFixed(1)}%` }}
                          title={`Limiar β·p_max = ${formatPctPt(data.headThreshold, 2)}`}
                        />
                      </div>
                      <span className="vcd-bar-pct">{formatPctPt(tok.pOrig, 1)}</span>
                    </div>

                    {/* Barra p(y | I') */}
                    <div className="vcd-bar-row">
                      <span className="vcd-bar-lbl">p(y | I′)</span>
                      <div className="vcd-bar-track">
                        <div
                          className="vcd-bar-fill"
                          style={{
                            width: `${(tok.pDist * 100).toFixed(1)}%`,
                            background: 'var(--chart-2, #b85000)',
                          }}
                        />
                      </div>
                      <span className="vcd-bar-pct">{formatPctPt(tok.pDist, 1)}</span>
                    </div>

                    {/* Barra p_VCD */}
                    <div className="vcd-bar-row">
                      <span className="vcd-bar-lbl">p_VCD</span>
                      <div className="vcd-bar-track">
                        <div
                          className="vcd-bar-fill"
                          style={{
                            width: `${(tok.pVcd * 100).toFixed(1)}%`,
                            background: vcdFillColor,
                          }}
                        />
                      </div>
                      <span className={`vcd-bar-pct${!tok.inHead ? ' vcd-bar-pct--muted' : ''}`}>
                        {tok.inHead ? formatPctPt(tok.pVcd, 1) : '0,0%'}
                      </span>
                    </div>
                  </div>
                </div>
              );
            })}
          </div>

          <p className="vcd-note">
            O traço vertical em <strong>p(y | I)</strong> indica o corte adaptativo{' '}
            <strong>β_VCD · max p(w | I)</strong>: qualquer candidato à esquerda desse traço é
            excluído de 𝒱_head antes da <em>softmax</em> contrastiva, impedindo que ruído em tokens
            implausíveis domine o resultado.
          </p>
        </div>
      </div>
    </div>
  );
}

export const vcdHallucinationLabWidget: WidgetDefinition<VcdHallucinationProps> = {
  id: 'vcd-hallucination-lab',
  bookSlug: 'vlms-multimodal',
  kind: 'interactive_lab',
  title: 'Decodificação Contrastiva Visual (VCD) e corte adaptativo',
  propsSchema: vcdHallucinationPropsSchema,
  defaultProps: VCD_HALLUCINATION_DEFAULT_PROPS,
  Component: VcdHallucinationLabComponent,
};

export default vcdHallucinationLabWidget;

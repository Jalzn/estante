import { useEffect, useId, useMemo, useState } from 'react';
import { z } from 'zod';
import type { WidgetDefinition } from '../types';

export const loraRankPropsSchema = z
  .object({
    hiddenDim: z.number().int().min(512).max(8192).default(4096),
    rank: z.number().int().min(1).max(64).default(16),
    alpha: z.number().min(1).max(128).default(32),
    targetScope: z.enum(['qv', 'qkv_o', 'all_linear']).default('qkv_o'),
  })
  .strict();

export type LoraRankProps = z.infer<typeof loraRankPropsSchema>;

export const LORA_RANK_DEFAULT_PROPS: LoraRankProps = {
  hiddenDim: 4096,
  rank: 16,
  alpha: 32,
  targetScope: 'qkv_o',
};

export type LoraTargetScope = LoraRankProps['targetScope'];

export interface ScopeMeta {
  readonly id: LoraTargetScope;
  readonly label: string;
  readonly shortLabel: string;
  readonly modulesDesc: string;
  readonly matricesPerLayer: number;
}

export const LORA_SCOPES: Record<LoraTargetScope, ScopeMeta> = {
  qv: {
    id: 'qv',
    label: 'Q + V',
    shortLabel: 'Q, V',
    modulesDesc: 'Projeções W_Q (d×d) e W_V (d×d/4)',
    matricesPerLayer: 2,
  },
  qkv_o: {
    id: 'qkv_o',
    label: 'Q + K + V + O',
    shortLabel: 'Q, K, V, O',
    modulesDesc: 'Todas as projeções de atenção (W_Q, W_K, W_V, W_O)',
    matricesPerLayer: 4,
  },
  all_linear: {
    id: 'all_linear',
    label: 'Todas lineares (incl. SwiGLU)',
    shortLabel: 'Atenção + SwiGLU',
    modulesDesc: 'Atenção (Q, K, V, O) + MLP SwiGLU (W_gate, W_up, W_down)',
    matricesPerLayer: 7,
  },
};

const QUICK_RANKS = [1, 4, 8, 16, 32, 64] as const;
const QUICK_DIMS = [1024, 2048, 4096, 8192] as const;

// Arquitetura base de referência: L = 32 blocos com GQA 4:1 (d_kv = d/4) e SwiGLU d_ff = 3,5 d
// Em d = 4096, reproduz exatamente os 32 blocos do modelo-7B (d_ff = 14 336, ~6,98 B params lineares).
export const BASE_LAYERS = 32;
export const MAX_SPECTRAL_DIM = 64;
const GIB = 1024 ** 3;
const MIB = 1024 ** 2;

// Espectro sintético determinístico de uma atualização Delta W de baixa dimensão intrínseca
export const SYNTHETIC_SINGULAR_VALUES: readonly number[] = Array.from(
  { length: MAX_SPECTRAL_DIM },
  (_, idx) => {
    const i = idx + 1;
    return Math.exp(-0.18 * (i - 1)) + 0.045 * Math.pow(i, -0.65);
  },
);

export interface SpectralRankPoint {
  rank: number;
  sigma: number;
  capturedEnergyPct: number;
  frobeniusRelErrorPct: number;
}

export interface LoraComputation {
  hiddenDim: number;
  kvDim: number;
  ffnDim: number;
  rank: number;
  alpha: number;
  effectiveScale: number;
  targetScope: LoraTargetScope;
  scopeMeta: ScopeMeta;
  // Parâmetros nos L = 32 blocos Transformer
  fullLinearParamsPerLayer: number;
  fullLinearParamsTotal: number;
  loraParamsPerLayer: number;
  loraParamsTotal: number;
  trainablePct: number;
  savingsPct: number;
  reductionFactor: number;
  // Memória de estados AdamW + gradientes (14 B/param treinável: 2 B grad BF16 + 12 B FP32 master/m/v)
  // e memória estática total (pesos base BF16 + estados treináveis)
  fullAdamWBytes: number;
  loraAdamWBytes: number;
  baseWeightsBf16Bytes: number;
  fullStaticTotalBytes: number;
  loraStaticTotalBytes: number;
  adamWSavingsPct: number;
  // Aproximação espectral (teorema de Eckart-Young-Mirsky)
  spectralCurve: SpectralRankPoint[];
  currentSpectral: SpectralRankPoint;
  totalSpectralEnergy: number;
}

function formatPt(value: number, digits = 2): string {
  const safe = Math.abs(value) < 1e-12 ? 0 : value;
  return safe.toFixed(digits).replace('.', ',');
}

function formatIntPt(value: number): string {
  return Math.round(value)
    .toString()
    .replace(/\B(?=(\d{3})+(?!\d))/g, ' ');
}

function formatParamsPt(params: number): string {
  if (params >= 1e9) return `${formatPt(params / 1e9, 2)} B`;
  if (params >= 1e6) return `${formatPt(params / 1e6, 2)} M`;
  if (params >= 1e3) return `${formatPt(params / 1e3, 1)} k`;
  return formatIntPt(params);
}

function formatMemPt(bytes: number): string {
  if (bytes >= GIB) return `${formatPt(bytes / GIB, 2)} GiB`;
  return `${formatPt(bytes / MIB, 1)} MiB`;
}

export function computeLoraState(
  hiddenDim: number,
  rank: number,
  alpha: number,
  targetScope: LoraTargetScope,
): LoraComputation {
  const safeD = Math.max(512, Math.min(8192, Math.round(hiddenDim)));
  const safeR = Math.max(1, Math.min(64, Math.round(rank)));
  const safeAlpha = Math.max(1, Math.min(128, alpha));

  const kvDim = safeD / 4;
  const ffnDim = Math.round(3.5 * safeD);

  // Parâmetros lineares por camada:
  // W_Q (d x d), W_K (d x d_kv), W_V (d x d_kv), W_O (d x d), SwiGLU: 3 * (d x d_ff)
  const attnFullPerLayer = 2 * safeD * safeD + 2 * safeD * kvDim;
  const ffnFullPerLayer = 3 * safeD * ffnDim;
  const fullLinearParamsPerLayer = attnFullPerLayer + ffnFullPerLayer;
  const fullLinearParamsTotal = BASE_LAYERS * fullLinearParamsPerLayer;

  // Parâmetros LoRA para uma matriz W in R^{out x in}: r * (in + out)
  const loraQ = safeR * (safeD + safeD);
  const loraK = safeR * (safeD + kvDim);
  const loraV = safeR * (safeD + kvDim);
  const loraO = safeR * (safeD + safeD);
  const loraSwiGlu = 3 * safeR * (safeD + ffnDim);

  let loraParamsPerLayer = 0;
  if (targetScope === 'qv') {
    loraParamsPerLayer = loraQ + loraV;
  } else if (targetScope === 'qkv_o') {
    loraParamsPerLayer = loraQ + loraK + loraV + loraO;
  } else {
    loraParamsPerLayer = loraQ + loraK + loraV + loraO + loraSwiGlu;
  }

  const loraParamsTotal = BASE_LAYERS * loraParamsPerLayer;
  const trainablePct = (loraParamsTotal / fullLinearParamsTotal) * 100;
  const savingsPct = Math.max(0, 100 - trainablePct);
  const reductionFactor = fullLinearParamsTotal / loraParamsTotal;
  const effectiveScale = safeAlpha / safeR;

  // Orçamento AdamW misto (Cap. 16):
  // Pesos base congelados em BF16 = 2 B/param
  // Por parâmetro treinável: 2 B gradiente (BF16) + 12 B estados FP32 (cópia mestre + m + v) = 14 B/param
  // (e +2 B para os próprios pesos BF16 treináveis -> 16 B/param no ajuste fino completo)
  const baseWeightsBf16Bytes = 2 * fullLinearParamsTotal;
  const fullAdamWBytes = 14 * fullLinearParamsTotal;
  const loraAdamWBytes = 14 * loraParamsTotal;
  const fullStaticTotalBytes = 16 * fullLinearParamsTotal;
  const loraStaticTotalBytes = baseWeightsBf16Bytes + 16 * loraParamsTotal;
  const adamWSavingsPct = ((fullAdamWBytes - loraAdamWBytes) / fullAdamWBytes) * 100;

  // Decomposição espectral SVD (norma de Frobenius via soma dos quadrados dos valores singulares)
  const sqValues = SYNTHETIC_SINGULAR_VALUES.map((s) => s * s);
  const totalSpectralEnergy = sqValues.reduce((acc, v) => acc + v, 0);

  let cumEnergy = 0;
  const spectralCurve: SpectralRankPoint[] = [];
  for (let i = 0; i < MAX_SPECTRAL_DIM; i += 1) {
    cumEnergy += sqValues[i];
    const residualEnergy = Math.max(0, totalSpectralEnergy - cumEnergy);
    const capturedEnergyPct = (cumEnergy / totalSpectralEnergy) * 100;
    const frobeniusRelErrorPct = Math.sqrt(residualEnergy / totalSpectralEnergy) * 100;
    spectralCurve.push({
      rank: i + 1,
      sigma: SYNTHETIC_SINGULAR_VALUES[i],
      capturedEnergyPct,
      frobeniusRelErrorPct,
    });
  }

  const currentSpectral = spectralCurve[safeR - 1];

  return {
    hiddenDim: safeD,
    kvDim,
    ffnDim,
    rank: safeR,
    alpha: safeAlpha,
    effectiveScale,
    targetScope,
    scopeMeta: LORA_SCOPES[targetScope],
    fullLinearParamsPerLayer,
    fullLinearParamsTotal,
    loraParamsPerLayer,
    loraParamsTotal,
    trainablePct,
    savingsPct,
    reductionFactor,
    fullAdamWBytes,
    loraAdamWBytes,
    baseWeightsBf16Bytes,
    fullStaticTotalBytes,
    loraStaticTotalBytes,
    adamWSavingsPct,
    spectralCurve,
    currentSpectral,
    totalSpectralEnergy,
  };
}

function LoraRankLabComponent(props: LoraRankProps) {
  const uid = useId();
  const [hiddenDim, setHiddenDim] = useState<number>(props.hiddenDim);
  const [rank, setRank] = useState<number>(props.rank);
  const [alpha, setAlpha] = useState<number>(props.alpha);
  const [targetScope, setTargetScope] = useState<LoraTargetScope>(props.targetScope);

  useEffect(() => {
    setHiddenDim(props.hiddenDim);
    setRank(props.rank);
    setAlpha(props.alpha);
    setTargetScope(props.targetScope);
  }, [props.hiddenDim, props.rank, props.alpha, props.targetScope]);

  const data = useMemo(
    () => computeLoraState(hiddenDim, rank, alpha, targetScope),
    [hiddenDim, rank, alpha, targetScope],
  );

  const handleReset = () => {
    setHiddenDim(props.hiddenDim);
    setRank(props.rank);
    setAlpha(props.alpha);
    setTargetScope(props.targetScope);
  };

  // Diagnóstico pedagógico da escala efetiva alpha/r e do posto r
  const diagnostic = (() => {
    if (data.effectiveScale > 4) {
      return {
        tone: 'warn' as const,
        title: `Escala efetiva elevada (α/r = ${formatPt(data.effectiveScale, 2)}):`,
        body: `O termo (α/r)·B·A amplifica a atualização por ${formatPt(data.effectiveScale, 2)}×. Sem reduzir a taxa de aprendizado proporcionalmente, o ajuste pode desestabilizar a representação congelada W₀.`,
      };
    }
    if (data.effectiveScale < 0.5) {
      return {
        tone: 'warn' as const,
        title: `Escala efetiva muito baixa (α/r = ${formatPt(data.effectiveScale, 2)}):`,
        body: `Quando r cresce mantendo α fixo, o fator α/r cai linearmente — atenuando a contribuição do adaptador. Na prática, costuma-se calibrar α ≈ r ou α ≈ 2r (ou usar rsLoRA com α/√r).`,
      };
    }
    if (data.currentSpectral.frobeniusRelErrorPct > 25) {
      return {
        tone: 'info' as const,
        title: `Posto muito compacto (r = ${data.rank} — erro de Frobenius ${formatPt(data.currentSpectral.frobeniusRelErrorPct, 1)}%):`,
        body: `LoRA treina apenas ${formatPt(data.trainablePct, 3)}% dos parâmetros (${formatPt(data.reductionFactor, 0)}× menos), mas descarta ${formatPt(100 - data.currentSpectral.capturedEnergyPct, 1)}% da energia espectral de ΔW. Útil para estilo simples; tarefas complexas pedem r ≥ 8.`,
      };
    }
    return {
      tone: 'ok' as const,
      title: `Equilíbrio eficiente (r = ${data.rank}, α/r = ${formatPt(data.effectiveScale, 2)}):`,
      body: `Com apenas ${formatPt(data.trainablePct, 3)}% dos pesos treináveis (${formatParamsPt(data.loraParamsTotal)}), o truncamento de posto ${data.rank} já captura ${formatPt(data.currentSpectral.capturedEnergyPct, 2)}% da energia espectral (erro relativo ${formatPt(data.currentSpectral.frobeniusRelErrorPct, 2)}%) e reduz os estados AdamW de ${formatMemPt(data.fullAdamWBytes)} para ${formatMemPt(data.loraAdamWBytes)}.`,
    };
  })();

  // --- Geometria dos 2 gráficos SVG (Espectro de valores singulares + Curva Energia/Erro) ---
  const svgW = 420;
  const svgH = 248;
  const padL = 46;
  const padR = 18;
  const padT = 22;
  const padB = 40;
  const plotW = svgW - padL - padR;
  const plotH = svgH - padT - padB;

  const sigmaMax = SYNTHETIC_SINGULAR_VALUES[0] * 1.06;
  const barSlotW = plotW / MAX_SPECTRAL_DIM;
  const barW = Math.max(2.2, barSlotW - 1.3);

  const mapRankX = (rVal: number): number =>
    padL + ((rVal - 1) / (MAX_SPECTRAL_DIM - 1)) * plotW;

  const mapSigmaY = (s: number): number => padT + (1 - s / sigmaMax) * plotH;
  const mapPctY = (pct: number): number => padT + (1 - pct / 100) * plotH;

  const cutoffBarX = padL + data.rank * barSlotW;

  const energyPath = data.spectralCurve
    .map(
      (pt, idx) =>
        `${idx === 0 ? 'M' : 'L'} ${mapRankX(pt.rank).toFixed(1)} ${mapPctY(pt.capturedEnergyPct).toFixed(1)}`,
    )
    .join(' ');

  const errorPath = data.spectralCurve
    .map(
      (pt, idx) =>
        `${idx === 0 ? 'M' : 'L'} ${mapRankX(pt.rank).toFixed(1)} ${mapPctY(pt.frobeniusRelErrorPct).toFixed(1)}`,
    )
    .join(' ');

  const curRankX = mapRankX(data.rank);
  const curEnergyY = mapPctY(data.currentSpectral.capturedEnergyPct);
  const curErrorY = mapPctY(data.currentSpectral.frobeniusRelErrorPct);

  const rankTicks = [1, 8, 16, 32, 48, 64];

  return (
    <div
      className="lrl-root"
      role="region"
      aria-label="Laboratório interativo de posto LoRA, orçamento de parâmetros e decomposição espectral SVD"
    >
      <style>{`
        .lrl-root {
          background: transparent;
          color: var(--ink);
          font-family: var(--font-sans, 'DM Sans', system-ui, -apple-system, sans-serif);
          font-variant-numeric: tabular-nums;
          box-sizing: border-box;
          width: 100%;
          max-width: 100%;
          overflow-x: clip;
        }
        .lrl-header {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 0.55rem;
          padding-bottom: 0.7rem;
          border-bottom: 1px solid var(--line);
        }
        .lrl-btn-group {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          gap: 0.35rem;
        }
        .lrl-group-label {
          font-size: 0.76rem;
          font-weight: 600;
          color: var(--muted);
          margin-right: 0.15rem;
        }
        .lrl-btn {
          min-height: 44px;
          padding: 0.35rem 0.72rem;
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
        .lrl-btn:hover {
          background: var(--accent-soft);
          border-color: var(--accent);
        }
        .lrl-btn[data-active="true"] {
          background: var(--accent);
          color: var(--accent-ink, var(--paper));
          border-color: var(--accent);
        }
        .lrl-btn--reset {
          border-color: var(--line);
          color: var(--muted);
          font-weight: 500;
        }
        .lrl-btn:focus-visible,
        .lrl-chip:focus-visible,
        .lrl-range:focus-visible {
          outline: 2px solid var(--focus-ring);
          outline-offset: 2px;
        }
        .lrl-sliders {
          display: grid;
          grid-template-columns: repeat(3, minmax(0, 1fr));
          gap: 0.85rem 1rem;
          padding: 0.78rem 0;
          border-bottom: 1px solid var(--line);
        }
        .lrl-slider-box {
          min-width: 0;
          display: flex;
          flex-direction: column;
          gap: 0.25rem;
        }
        .lrl-slider-top {
          display: flex;
          flex-wrap: wrap;
          justify-content: space-between;
          align-items: baseline;
          gap: 0.3rem;
        }
        .lrl-slider-label {
          font-size: 0.78rem;
          font-weight: 600;
          color: var(--ink);
        }
        .lrl-pill {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.74rem;
          font-weight: 700;
          padding: 0.12rem 0.46rem;
          border-radius: 999px;
          background: var(--accent-soft);
          color: var(--accent);
          white-space: nowrap;
        }
        .lrl-range {
          width: 100%;
          min-height: 44px;
          accent-color: var(--accent);
          cursor: pointer;
          margin: 0;
          display: block;
        }
        .lrl-shortcuts {
          display: flex;
          flex-wrap: wrap;
          gap: 0.28rem;
        }
        .lrl-chip {
          min-height: 44px;
          min-width: 44px;
          padding: 0.2rem 0.48rem;
          border-radius: 7px;
          border: 1px solid var(--border-strong);
          background: var(--surface);
          color: var(--ink);
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.73rem;
          font-weight: 600;
          cursor: pointer;
        }
        .lrl-chip:hover {
          background: var(--accent-soft);
          border-color: var(--accent);
        }
        .lrl-chip[data-active="true"] {
          background: var(--accent);
          color: var(--accent-ink, var(--paper));
          border-color: var(--accent);
        }
        .lrl-slider-hint {
          font-size: 0.7rem;
          color: var(--muted);
          display: flex;
          justify-content: space-between;
          gap: 0.35rem;
        }
        .lrl-banner {
          margin-top: 0.7rem;
          padding: 0.56rem 0.8rem;
          border-radius: 8px;
          font-size: 0.8rem;
          line-height: 1.44;
          border-left: 3.5px solid var(--ok);
          background: var(--ok-soft, var(--accent-soft));
          color: var(--ink);
        }
        .lrl-banner--warn {
          border-left-color: var(--warn);
          background: var(--warn-soft, var(--surface));
        }
        .lrl-banner--info {
          border-left-color: var(--accent);
          background: var(--accent-soft);
        }
        .lrl-metrics {
          display: grid;
          grid-template-columns: repeat(4, minmax(0, 1fr));
          padding: 0.74rem 0;
          border-bottom: 1px solid var(--line);
          gap: 0.5rem 0;
        }
        .lrl-metric {
          padding: 0 0.7rem;
          min-width: 0;
        }
        .lrl-metric:first-child {
          padding-left: 0;
        }
        .lrl-metric:last-child {
          padding-right: 0;
        }
        .lrl-metric + .lrl-metric {
          border-left: 1px solid var(--line);
        }
        .lrl-metric-label {
          font-size: 0.72rem;
          color: var(--muted);
          margin-bottom: 0.14rem;
          line-height: 1.25;
        }
        .lrl-metric-value {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.95rem;
          font-weight: 700;
          color: var(--ink);
          line-height: 1.25;
        }
        .lrl-metric-value--ok {
          color: var(--ok);
        }
        .lrl-metric-value--warn {
          color: var(--warn);
        }
        .lrl-metric-value--accent {
          color: var(--accent);
        }
        .lrl-metric-sub {
          font-size: 0.7rem;
          color: var(--muted);
          margin-top: 0.12rem;
          line-height: 1.25;
        }
        .lrl-mem-compare {
          margin-top: 0.72rem;
          padding: 0.68rem 0.82rem;
          border-radius: 10px;
          background: var(--surface);
          border: 1px solid var(--line);
          display: grid;
          grid-template-columns: repeat(2, minmax(0, 1fr));
          gap: 0.65rem 1rem;
        }
        .lrl-mem-item {
          display: flex;
          flex-direction: column;
          gap: 0.25rem;
          min-width: 0;
        }
        .lrl-mem-row {
          display: flex;
          justify-content: space-between;
          align-items: baseline;
          gap: 0.4rem;
          font-size: 0.76rem;
        }
        .lrl-mem-row strong {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.78rem;
        }
        .lrl-bar-bg {
          height: 10px;
          border-radius: 999px;
          background: var(--paper);
          border: 1px solid var(--border-strong);
          overflow: hidden;
        }
        .lrl-bar-fill {
          height: 100%;
          border-radius: 999px;
          transition: width 160ms ease;
        }
        .lrl-panels {
          display: grid;
          grid-template-columns: repeat(2, minmax(0, 1fr));
          gap: 0.9rem;
          padding-top: 0.8rem;
        }
        .lrl-panel {
          display: flex;
          flex-direction: column;
          gap: 0.45rem;
          padding: 0.7rem;
          border-radius: 10px;
          background: var(--surface);
          border: 1px solid var(--line);
          min-width: 0;
        }
        .lrl-panel-head {
          display: flex;
          flex-wrap: wrap;
          align-items: baseline;
          justify-content: space-between;
          gap: 0.3rem;
        }
        .lrl-panel-title {
          font-size: 0.81rem;
          font-weight: 700;
          color: var(--ink);
        }
        .lrl-panel-sub {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.7rem;
          color: var(--muted);
        }
        .lrl-svg {
          width: 100%;
          height: auto;
          display: block;
          background: var(--paper);
          border: 1px solid var(--line);
          border-radius: 8px;
        }
        .lrl-legend {
          display: flex;
          flex-wrap: wrap;
          gap: 0.5rem 0.9rem;
          font-size: 0.71rem;
          color: var(--muted);
          padding-top: 0.1rem;
        }
        .lrl-legend-item {
          display: inline-flex;
          align-items: center;
          gap: 0.35rem;
        }
        .lrl-swatch {
          width: 14px;
          height: 3px;
          border-radius: 2px;
          display: inline-block;
        }
        .lrl-footnote {
          margin-top: 0.55rem;
          font-size: 0.71rem;
          color: var(--muted);
          line-height: 1.4;
        }
        @media (max-width: 780px) {
          .lrl-sliders {
            grid-template-columns: 1fr;
          }
          .lrl-metrics {
            grid-template-columns: repeat(2, minmax(0, 1fr));
            row-gap: 0.65rem;
          }
          .lrl-metric:nth-child(3) {
            padding-left: 0;
            border-left: none;
          }
          .lrl-mem-compare,
          .lrl-panels {
            grid-template-columns: 1fr;
          }
        }
      `}</style>

      {/* Cabeçalho: seletor de módulos-alvo + reset */}
      <div className="lrl-header">
        <div className="lrl-btn-group" role="group" aria-label="Módulos lineares adaptados por LoRA">
          <span className="lrl-group-label">Módulos-alvo:</span>
          {(['qv', 'qkv_o', 'all_linear'] as const).map((scopeKey) => (
            <button
              key={scopeKey}
              type="button"
              className="lrl-btn"
              data-active={targetScope === scopeKey ? 'true' : 'false'}
              aria-pressed={targetScope === scopeKey}
              onClick={() => setTargetScope(scopeKey)}
            >
              {LORA_SCOPES[scopeKey].label}
            </button>
          ))}
        </div>

        <button
          type="button"
          className="lrl-btn lrl-btn--reset"
          onClick={handleReset}
          aria-label="Restaurar parâmetros iniciais do laboratório LoRA"
        >
          Restaurar padrão
        </button>
      </div>

      {/* Sliders: Dimensão d, Posto r e Escala alpha */}
      <div className="lrl-sliders">
        <div className="lrl-slider-box">
          <div className="lrl-slider-top">
            <label htmlFor={`${uid}-dim`} className="lrl-slider-label">
              Dimensão oculta d
            </label>
            <span className="lrl-pill">d = {formatIntPt(data.hiddenDim)}</span>
          </div>
          <input
            id={`${uid}-dim`}
            type="range"
            className="lrl-range"
            min={512}
            max={8192}
            step={256}
            value={data.hiddenDim}
            aria-label={`Dimensão oculta d do modelo, atual ${formatIntPt(data.hiddenDim)}`}
            onChange={(e) => setHiddenDim(parseInt(e.target.value, 10))}
          />
          <div className="lrl-shortcuts" role="group" aria-label="Atalhos de dimensão d">
            {QUICK_DIMS.map((dVal) => (
              <button
                key={dVal}
                type="button"
                className="lrl-chip"
                data-active={data.hiddenDim === dVal ? 'true' : 'false'}
                aria-pressed={data.hiddenDim === dVal}
                onClick={() => setHiddenDim(dVal)}
              >
                {dVal >= 1024 ? `${dVal / 1024}k` : dVal}
              </button>
            ))}
          </div>
        </div>

        <div className="lrl-slider-box">
          <div className="lrl-slider-top">
            <label htmlFor={`${uid}-rank`} className="lrl-slider-label">
              Posto LoRA r
            </label>
            <span className="lrl-pill">r = {data.rank}</span>
          </div>
          <input
            id={`${uid}-rank`}
            type="range"
            className="lrl-range"
            min={1}
            max={64}
            step={1}
            value={data.rank}
            aria-label={`Posto r da fatoração LoRA entre 1 e 64, atual ${data.rank}`}
            onChange={(e) => setRank(parseInt(e.target.value, 10))}
          />
          <div className="lrl-shortcuts" role="group" aria-label="Atalhos de posto r">
            {QUICK_RANKS.map((rVal) => (
              <button
                key={rVal}
                type="button"
                className="lrl-chip"
                data-active={data.rank === rVal ? 'true' : 'false'}
                aria-pressed={data.rank === rVal}
                onClick={() => setRank(rVal)}
              >
                {rVal}
              </button>
            ))}
          </div>
        </div>

        <div className="lrl-slider-box">
          <div className="lrl-slider-top">
            <label htmlFor={`${uid}-alpha`} className="lrl-slider-label">
              Fator de escala α
            </label>
            <span className="lrl-pill">
              α = {formatPt(data.alpha, 0)} (α/r = {formatPt(data.effectiveScale, 2)})
            </span>
          </div>
          <input
            id={`${uid}-alpha`}
            type="range"
            className="lrl-range"
            min={1}
            max={128}
            step={1}
            value={data.alpha}
            aria-label={`Escala alfa de LoRA entre 1 e 128, atual ${data.alpha}`}
            onChange={(e) => setAlpha(parseFloat(e.target.value))}
          />
          <div className="lrl-shortcuts" role="group" aria-label="Atalhos de calibração de alfa">
            <button
              type="button"
              className="lrl-chip"
              data-active={Math.abs(data.alpha - data.rank) < 1e-6 ? 'true' : 'false'}
              onClick={() => setAlpha(Math.min(128, data.rank))}
            >
              α = r
            </button>
            <button
              type="button"
              className="lrl-chip"
              data-active={Math.abs(data.alpha - 2 * data.rank) < 1e-6 ? 'true' : 'false'}
              onClick={() => setAlpha(Math.min(128, 2 * data.rank))}
            >
              α = 2r
            </button>
            <button
              type="button"
              className="lrl-chip"
              data-active={data.alpha === 32 ? 'true' : 'false'}
              onClick={() => setAlpha(32)}
            >
              α = 32
            </button>
          </div>
        </div>
      </div>

      {/* Banner pedagógico */}
      <div
        className={`lrl-banner ${
          diagnostic.tone === 'warn'
            ? 'lrl-banner--warn'
            : diagnostic.tone === 'info'
              ? 'lrl-banner--info'
              : ''
        }`}
        role="status"
        aria-live="polite"
      >
        <strong>{diagnostic.title}</strong> {diagnostic.body}
      </div>

      {/* KPIs */}
      <div className="lrl-metrics">
        <div className="lrl-metric">
          <div className="lrl-metric-label">Parâmetros treináveis (LoRA)</div>
          <div className="lrl-metric-value lrl-metric-value--accent">
            {formatParamsPt(data.loraParamsTotal)}
          </div>
          <div className="lrl-metric-sub">
            vs. {formatParamsPt(data.fullLinearParamsTotal)} (ajuste completo)
          </div>
        </div>

        <div className="lrl-metric">
          <div className="lrl-metric-label">Economia / Fator de redução</div>
          <div className="lrl-metric-value lrl-metric-value--ok">
            {formatPt(data.savingsPct, 2)}%
          </div>
          <div className="lrl-metric-sub">
            {formatPt(data.reductionFactor, 1)}× menos params ({formatPt(data.trainablePct, 3)}%)
          </div>
        </div>

        <div className="lrl-metric">
          <div className="lrl-metric-label">Escala efetiva α / r</div>
          <div
            className={`lrl-metric-value ${
              data.effectiveScale > 4 || data.effectiveScale < 0.5 ? 'lrl-metric-value--warn' : ''
            }`}
          >
            {formatPt(data.effectiveScale, 2)}×
          </div>
          <div className="lrl-metric-sub">W&apos; = W₀ + (α/r)·B·A</div>
        </div>

        <div className="lrl-metric">
          <div className="lrl-metric-label">Erro de Frobenius (posto r)</div>
          <div
            className={`lrl-metric-value ${
              data.currentSpectral.frobeniusRelErrorPct <= 10
                ? 'lrl-metric-value--ok'
                : 'lrl-metric-value--warn'
            }`}
          >
            {formatPt(data.currentSpectral.frobeniusRelErrorPct, 2)}%
          </div>
          <div className="lrl-metric-sub">
            Energia capturada: {formatPt(data.currentSpectral.capturedEnergyPct, 2)}%
          </div>
        </div>
      </div>

      {/* Comparativo de memória de estados AdamW + gradientes (14 B/param) */}
      <div className="lrl-mem-compare">
        <div className="lrl-mem-item">
          <div className="lrl-mem-row">
            <span>Ajuste fino completo — Estados AdamW + grad (14 B/param)</span>
            <strong>{formatMemPt(data.fullAdamWBytes)}</strong>
          </div>
          <div className="lrl-bar-bg">
            <div
              className="lrl-bar-fill"
              style={{ width: '100%', background: 'var(--chart-2, #b85000)' }}
            />
          </div>
          <span className="lrl-metric-sub">
            Memória estática total (pesos BF16 + AdamW): {formatMemPt(data.fullStaticTotalBytes)}
          </span>
        </div>

        <div className="lrl-mem-item">
          <div className="lrl-mem-row">
            <span>LoRA ({data.scopeMeta.shortLabel}) — Estados AdamW + grad</span>
            <strong style={{ color: 'var(--ok)' }}>{formatMemPt(data.loraAdamWBytes)}</strong>
          </div>
          <div className="lrl-bar-bg">
            <div
              className="lrl-bar-fill"
              style={{
                width: `${Math.max(1.2, (data.loraAdamWBytes / data.fullAdamWBytes) * 100)}%`,
                background: 'var(--chart-3, #007556)',
              }}
            />
          </div>
          <span className="lrl-metric-sub">
            Total com W₀ congelado em BF16: {formatMemPt(data.loraStaticTotalBytes)} (economia de{' '}
            {formatPt(data.adamWSavingsPct, 2)}% no otimizador)
          </span>
        </div>
      </div>

      {/* Painéis SVG de Decomposição Espectral SVD */}
      <div className="lrl-panels">
        {/* Painel 1: Espectro de valores singulares sigma_i de Delta W */}
        <div className="lrl-panel">
          <div className="lrl-panel-head">
            <span className="lrl-panel-title">Espectro singular de ΔW (SVD sintético)</span>
            <span className="lrl-panel-sub">Corte em r = {data.rank} / 64</span>
          </div>

          <svg
            className="lrl-svg"
            viewBox={`0 0 ${svgW} ${svgH}`}
            role="img"
            aria-label={`Gráfico de barras dos 64 valores singulares de uma atualização sintética Delta W. Os primeiros ${data.rank} valores singulares são retidos pelo adaptador LoRA e os restantes ${64 - data.rank} são descartados no resíduo.`}
          >
            {/* Grade horizontal */}
            {[0, 0.25, 0.5, 0.75, 1.0].map((v) => {
              const y = mapSigmaY(v);
              return (
                <g key={`sy-${v}`}>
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
                    {formatPt(v, 2)}
                  </text>
                </g>
              );
            })}

            {/* Barras dos valores singulares */}
            {SYNTHETIC_SINGULAR_VALUES.map((sigma, idx) => {
              const i = idx + 1;
              const retained = i <= data.rank;
              const x = padL + idx * barSlotW + 0.6;
              const y = mapSigmaY(sigma);
              const h = Math.max(1, svgH - padB - y);
              return (
                <rect
                  key={`sv-${i}`}
                  x={x}
                  y={y}
                  width={barW}
                  height={h}
                  rx="1"
                  fill={retained ? 'var(--chart-1, #006ba4)' : 'var(--chart-2, #b85000)'}
                  opacity={retained ? 0.92 : 0.34}
                />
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

            {/* Ticks X */}
            {rankTicks.map((t) => {
              const tx = padL + (t - 0.5) * barSlotW;
              return (
                <text
                  key={`sx-${t}`}
                  x={tx}
                  y={svgH - padB + 14}
                  textAnchor="middle"
                  fontSize="9.2"
                  fill="var(--muted)"
                  fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                >
                  {t}
                </text>
              );
            })}

            {/* Linha vertical de truncamento de posto r */}
            <line
              x1={cutoffBarX}
              y1={padT}
              x2={cutoffBarX}
              y2={svgH - padB}
              stroke="var(--accent)"
              strokeWidth="1.6"
              strokeDasharray="4 3"
            />
            <g>
              {(() => {
                const pillW = 74;
                const pillX = Math.max(
                  padL + 4,
                  Math.min(svgW - padR - pillW - 2, cutoffBarX - pillW / 2),
                );
                return (
                  <>
                    <rect
                      x={pillX}
                      y={padT + 3}
                      width={pillW}
                      height={18}
                      rx="4"
                      fill="var(--paper)"
                      stroke="var(--accent)"
                      strokeWidth="1.15"
                    />
                    <text
                      x={pillX + pillW / 2}
                      y={padT + 15}
                      textAnchor="middle"
                      fontSize="9.2"
                      fontWeight="700"
                      fill="var(--accent)"
                      fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                    >
                      Posto r = {data.rank}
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
              Índice do valor singular i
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
              Valor singular σᵢ
            </text>
          </svg>

          <div className="lrl-legend">
            <span className="lrl-legend-item">
              <span className="lrl-swatch" style={{ background: 'var(--chart-1, #006ba4)' }} />
              Retidos (i ≤ {data.rank})
            </span>
            <span className="lrl-legend-item">
              <span
                className="lrl-swatch"
                style={{ background: 'var(--chart-2, #b85000)', opacity: 0.45 }}
              />
              Descartados no resíduo (i &gt; {data.rank})
            </span>
          </div>
        </div>

        {/* Painel 2: Erro relativo de Frobenius e Energia espectral capturada vs. posto r */}
        <div className="lrl-panel">
          <div className="lrl-panel-head">
            <span className="lrl-panel-title">Energia capturada vs. Erro de Frobenius</span>
            <span className="lrl-panel-sub">Eckart–Young–Mirsky</span>
          </div>

          <svg
            className="lrl-svg"
            viewBox={`0 0 ${svgW} ${svgH}`}
            role="img"
            aria-label={`Curvas de energia espectral capturada e erro relativo de Frobenius em função do posto r. Em r = ${data.rank}, a energia capturada é ${formatPt(data.currentSpectral.capturedEnergyPct, 2)}% e o erro relativo de Frobenius é ${formatPt(data.currentSpectral.frobeniusRelErrorPct, 2)}%.`}
          >
            {/* Grade horizontal (0% a 100%) */}
            {[0, 25, 50, 75, 100].map((pct) => {
              const y = mapPctY(pct);
              return (
                <g key={`py-${pct}`}>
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
                    {pct}%
                  </text>
                </g>
              );
            })}

            {/* Grade vertical */}
            {rankTicks.map((t) => {
              const x = mapRankX(t);
              return (
                <g key={`px-${t}`}>
                  <line
                    x1={x}
                    y1={padT}
                    x2={x}
                    y2={svgH - padB}
                    stroke="var(--line)"
                    strokeWidth="0.7"
                    strokeDasharray="2 3"
                  />
                  <text
                    x={x}
                    y={svgH - padB + 14}
                    textAnchor="middle"
                    fontSize="9.2"
                    fill="var(--muted)"
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    {t}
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

            {/* Guia vertical no posto atual */}
            <line
              x1={curRankX}
              y1={padT}
              x2={curRankX}
              y2={svgH - padB}
              stroke="var(--border-strong)"
              strokeWidth="1.2"
              strokeDasharray="3 3"
            />

            {/* Curva de Energia capturada (contínua) */}
            <path
              d={energyPath}
              fill="none"
              stroke="var(--chart-3, #007556)"
              strokeWidth="2.5"
              strokeLinecap="round"
            />

            {/* Curva de Erro relativo de Frobenius (tracejada) */}
            <path
              d={errorPath}
              fill="none"
              stroke="var(--chart-2, #b85000)"
              strokeWidth="2.4"
              strokeDasharray="6 3.5"
              strokeLinecap="round"
            />

            {/* Marcador de Energia capturada */}
            <circle
              cx={curRankX}
              cy={curEnergyY}
              r="5.5"
              fill="var(--chart-3, #007556)"
              stroke="var(--paper)"
              strokeWidth="1.6"
            />
            <g>
              {(() => {
                const pillW = 92;
                const pillX = Math.max(
                  padL + 4,
                  Math.min(svgW - padR - pillW - 2, curRankX + 8),
                );
                const pillY = Math.max(padT + 3, curEnergyY - 22);
                const adjustedY =
                  curEnergyY < padT + 26 ? curEnergyY + 10 : pillY;
                return (
                  <>
                    <rect
                      x={pillX}
                      y={adjustedY}
                      width={pillW}
                      height={17}
                      rx="4"
                      fill="var(--paper)"
                      stroke="var(--chart-3, #007556)"
                      strokeWidth="1.1"
                    />
                    <text
                      x={pillX + pillW / 2}
                      y={adjustedY + 12}
                      textAnchor="middle"
                      fontSize="8.8"
                      fontWeight="700"
                      fill="var(--chart-3, #007556)"
                      fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                    >
                      Energ.: {formatPt(data.currentSpectral.capturedEnergyPct, 1)}%
                    </text>
                  </>
                );
              })()}
            </g>

            {/* Marcador de Erro de Frobenius (losango) */}
            <polygon
              points={`${curRankX},${curErrorY - 6} ${curRankX + 6},${curErrorY} ${curRankX},${curErrorY + 6} ${curRankX - 6},${curErrorY}`}
              fill="var(--chart-2, #b85000)"
              stroke="var(--paper)"
              strokeWidth="1.6"
            />
            <g>
              {(() => {
                const pillW = 88;
                const pillX = Math.max(
                  padL + 4,
                  Math.min(svgW - padR - pillW - 2, curRankX + 8),
                );
                let pillY = curErrorY - 22;
                if (curErrorY > svgH - padB - 24) {
                  pillY = curErrorY - 25;
                } else if (Math.abs(curErrorY - curEnergyY) < 34) {
                  pillY = curErrorY + 11;
                }
                return (
                  <>
                    <rect
                      x={pillX}
                      y={pillY}
                      width={pillW}
                      height={17}
                      rx="4"
                      fill="var(--paper)"
                      stroke="var(--chart-2, #b85000)"
                      strokeWidth="1.1"
                    />
                    <text
                      x={pillX + pillW / 2}
                      y={pillY + 12}
                      textAnchor="middle"
                      fontSize="8.8"
                      fontWeight="700"
                      fill="var(--chart-2, #b85000)"
                      fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                    >
                      Erro: {formatPt(data.currentSpectral.frobeniusRelErrorPct, 1)}%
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
              Posto r da adaptação LoRA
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
              Percentual (%)
            </text>
          </svg>

          <div className="lrl-legend">
            <span className="lrl-legend-item">
              <span className="lrl-swatch" style={{ background: 'var(--chart-3, #007556)' }} />
              Energia capturada (∑σᵢ² / ‖ΔW‖²_F)
            </span>
            <span className="lrl-legend-item">
              <span
                className="lrl-swatch"
                style={{
                  background: 'transparent',
                  borderTop: '2px dashed var(--chart-2, #b85000)',
                  height: 0,
                }}
              />
              Erro relativo ‖ΔW − ΔWᵣ‖_F / ‖ΔW‖_F
            </span>
          </div>
        </div>
      </div>

      <p className="lrl-footnote">
        Arquitetura base: L = {BASE_LAYERS} blocos (GQA 4:1 com d_kv = {formatIntPt(data.kvDim)} e
        SwiGLU com d_ff = {formatIntPt(data.ffnDim)}; {data.scopeMeta.modulesDesc}). Espectro
        singular sintético ilustrativo de uma atualização ΔW com baixa dimensão intrínseca.
      </p>
    </div>
  );
}

export const loraRankLabWidget: WidgetDefinition<LoraRankProps> = {
  id: 'lora-rank-lab',
  bookSlug: 'transformers-llms',
  kind: 'interactive_lab',
  title: 'Orçamento paramétrico, memória AdamW e aproximação espectral em LoRA',
  propsSchema: loraRankPropsSchema,
  defaultProps: LORA_RANK_DEFAULT_PROPS,
  Component: LoraRankLabComponent,
};

export default loraRankLabWidget;

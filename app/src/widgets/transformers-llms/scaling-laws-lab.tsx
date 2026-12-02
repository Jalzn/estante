import { useEffect, useId, useMemo, useState } from 'react';
import { z } from 'zod';
import type { WidgetDefinition } from '../types';

export const scalingLawsPropsSchema = z
  .object({
    computeExp: z.number().min(18).max(26).default(23),
    tokensPerParam: z.number().min(2).max(2000).default(20),
    inferenceTokensB: z.number().min(0).max(10000).default(0),
  })
  .strict();

export type ScalingLawsProps = z.infer<typeof scalingLawsPropsSchema>;

export const SCALING_LAWS_DEFAULT_PROPS: ScalingLawsProps = {
  computeExp: 23,
  tokensPerParam: 20,
  inferenceTokensB: 0,
};

// Parâmetros publicados de Chinchilla (Hoffmann et al., 2022 — Abordagem 3)
export const CHINCHILLA_PARAMS = {
  E: 1.69,
  A: 406.4,
  B: 410.7,
  alpha: 0.34,
  beta: 0.28,
} as const;

const MIN_RATIO = 2;
const MAX_RATIO = 2000;
const LOG10_MIN_RATIO = Math.log10(MIN_RATIO);
const LOG10_MAX_RATIO = Math.log10(MAX_RATIO);

const QUICK_RATIOS = [
  { value: 5, label: '5×', sub: 'Subtreinado' },
  { value: 20, label: '20×', sub: 'Chinchilla (regra)' },
  { value: 200, label: '200×', sub: 'Sobretreino' },
  { value: 1500, label: '1 500×', sub: 'LLaMA-3' },
] as const;

const QUICK_INF_TOKENS = [0, 500, 2000, 10000] as const;

export interface IsoLossPoint {
  ratio: number;
  n: number;
  d: number;
  trainFlops: number;
  infFlops: number;
  totalFlops: number;
}

export interface ScalingComputation {
  computeExp: number;
  computeFlops: number;
  ratio: number;
  inferenceTokensB: number;
  inferenceTokens: number;
  // Ponto escolhido sob orçamento fixo de treino C = 6ND
  nUser: number;
  dUser: number;
  lossUser: number;
  trainFlopsUser: number;
  infFlopsUser: number;
  totalFlopsUser: number;
  // Ótimo exato de Chinchilla por Lagrange sob o mesmo C = 6ND
  nOpt: number;
  dOpt: number;
  ratioOpt: number;
  lossOpt: number;
  infFlopsOpt: number;
  totalFlopsOpt: number;
  deltaLoss: number;
  // Curva de isocomputação L(N(rho), D(rho)) para C fixo
  isoComputeCurve: { ratio: number; loss: number }[];
  // Análise de ciclo de vida a perda fixa L = lossOpt (mesma qualidade que Chinchilla)
  isoLossCurve: IsoLossPoint[];
  isoLossChinchilla: IsoLossPoint;
  isoLossUser: IsoLossPoint;
  isoLossBest: IsoLossPoint;
  userBeatsChinchillaIsoLoss: boolean;
  isoLossSavingsPct: number;
  bestSavingsPct: number;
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

export function formatCountPt(value: number): string {
  if (value >= 1e12) return `${formatPt(value / 1e12, 2)} T`;
  if (value >= 1e9) return `${formatPt(value / 1e9, 2)} B`;
  if (value >= 1e6) return `${formatPt(value / 1e6, 1)} M`;
  if (value >= 1e3) return `${formatPt(value / 1e3, 1)} k`;
  return formatPt(value, 0);
}

const SUPERSCRIPT_MAP: Record<string, string> = {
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

function toSuperscript(exp: number): string {
  return String(exp)
    .split('')
    .map((ch) => SUPERSCRIPT_MAP[ch] ?? ch)
    .join('');
}

export function formatFlopsPt(flops: number): string {
  if (flops <= 0 || !Number.isFinite(flops)) return '0';
  const exp = Math.floor(Math.log10(flops));
  const mantissa = flops / Math.pow(10, exp);
  return `${formatPt(mantissa, 2)} × 10${toSuperscript(exp)}`;
}

export function chinchillaLoss(n: number, d: number): number {
  const { E, A, B, alpha, beta } = CHINCHILLA_PARAMS;
  return E + A / Math.pow(n, alpha) + B / Math.pow(d, beta);
}

/**
 * Resolve E + A * N^(-alpha) + B * (rho * N)^(-beta) = targetLoss por bisseção exata.
 */
export function solveIsoLossN(targetLoss: number, ratio: number): number {
  const { E, A, B, alpha, beta } = CHINCHILLA_PARAMS;
  const excess = Math.max(1e-7, targetLoss - E);
  // Limite inferior e superior analíticos garantidos:
  // A * N^-alpha < excess => N > (A / excess)^(1/alpha)
  // B * (rho*N)^-beta < excess => N > (B / excess)^(1/beta) / rho
  const lbA = Math.pow(A / excess, 1 / alpha);
  const lbB = Math.pow(B / excess, 1 / beta) / ratio;
  let lo = Math.max(lbA, lbB) * 0.98;
  let hi = Math.max(lbA, lbB) * 2.5;
  while (chinchillaLoss(hi, ratio * hi) > targetLoss) {
    hi *= 2;
    if (hi > 1e20) break;
  }
  while (chinchillaLoss(lo, ratio * lo) < targetLoss) {
    lo *= 0.5;
    if (lo < 1) break;
  }

  for (let iter = 0; iter < 56; iter += 1) {
    const mid = 0.5 * (lo + hi);
    const lMid = chinchillaLoss(mid, ratio * mid);
    if (lMid > targetLoss) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  return 0.5 * (lo + hi);
}

export function computeScalingState(
  computeExp: number,
  tokensPerParam: number,
  inferenceTokensB: number,
): ScalingComputation {
  const safeExp = Math.max(18, Math.min(26, computeExp));
  const safeRatio = Math.max(MIN_RATIO, Math.min(MAX_RATIO, tokensPerParam));
  const safeInfB = Math.max(0, Math.min(10000, inferenceTokensB));

  const computeFlops = Math.pow(10, safeExp);
  const inferenceTokens = safeInfB * 1e9;
  const { A, B, alpha, beta } = CHINCHILLA_PARAMS;

  // Ponto escolhido sob orçamento de treino fixo C = 6ND
  const nUser = Math.sqrt(computeFlops / (6 * safeRatio));
  const dUser = safeRatio * nUser;
  const lossUser = chinchillaLoss(nUser, dUser);
  const trainFlopsUser = computeFlops;
  const infFlopsUser = 2 * nUser * inferenceTokens;
  const totalFlopsUser = trainFlopsUser + infFlopsUser;

  // Ótimo analítico de Chinchilla (multiplicadores de Lagrange) sob C = 6ND
  const aExp = beta / (alpha + beta);
  const bExp = alpha / (alpha + beta);
  const G = Math.pow((alpha * A) / (beta * B), 1 / (alpha + beta));
  const cOver6 = computeFlops / 6;
  const nOpt = G * Math.pow(cOver6, aExp);
  const dOpt = (1 / G) * Math.pow(cOver6, bExp);
  const ratioOpt = dOpt / nOpt;
  const lossOpt = chinchillaLoss(nOpt, dOpt);
  const infFlopsOpt = 2 * nOpt * inferenceTokens;
  const totalFlopsOpt = computeFlops + infFlopsOpt;

  const evalIsoLossPoint = (r: number): IsoLossPoint => {
    const n = solveIsoLossN(lossOpt, r);
    const d = r * n;
    const trainFlops = 6 * n * d;
    const infFlops = 2 * n * inferenceTokens;
    return {
      ratio: r,
      n,
      d,
      trainFlops,
      infFlops,
      totalFlops: trainFlops + infFlops,
    };
  };

  const numPts = 120;
  const isoComputeCurve: { ratio: number; loss: number }[] = [];
  const isoLossCurve: IsoLossPoint[] = [];

  for (let i = 0; i <= numPts; i += 1) {
    const logR = LOG10_MIN_RATIO + ((LOG10_MAX_RATIO - LOG10_MIN_RATIO) * i) / numPts;
    const r = Math.pow(10, logR);
    const n = Math.sqrt(computeFlops / (6 * r));
    const d = r * n;
    isoComputeCurve.push({ ratio: r, loss: chinchillaLoss(n, d) });
    isoLossCurve.push(evalIsoLossPoint(r));
  }

  const isoLossChinchilla = evalIsoLossPoint(ratioOpt);
  const isoLossUser = evalIsoLossPoint(safeRatio);

  let isoLossBest = isoLossCurve[0];
  for (let i = 1; i < isoLossCurve.length; i += 1) {
    if (isoLossCurve[i].totalFlops < isoLossBest.totalFlops) {
      isoLossBest = isoLossCurve[i];
    }
  }
  if (isoLossChinchilla.totalFlops < isoLossBest.totalFlops) {
    isoLossBest = isoLossChinchilla;
  }

  const isoLossSavingsPct =
    isoLossChinchilla.totalFlops > 0
      ? ((isoLossChinchilla.totalFlops - isoLossUser.totalFlops) /
          isoLossChinchilla.totalFlops) *
        100
      : 0;

  const bestSavingsPct =
    isoLossChinchilla.totalFlops > 0
      ? ((isoLossChinchilla.totalFlops - isoLossBest.totalFlops) /
          isoLossChinchilla.totalFlops) *
        100
      : 0;

  return {
    computeExp: safeExp,
    computeFlops,
    ratio: safeRatio,
    inferenceTokensB: safeInfB,
    inferenceTokens,
    nUser,
    dUser,
    lossUser,
    trainFlopsUser,
    infFlopsUser,
    totalFlopsUser,
    nOpt,
    dOpt,
    ratioOpt,
    lossOpt,
    infFlopsOpt,
    totalFlopsOpt,
    deltaLoss: lossUser - lossOpt,
    isoComputeCurve,
    isoLossCurve,
    isoLossChinchilla,
    isoLossUser,
    isoLossBest,
    userBeatsChinchillaIsoLoss:
      safeInfB > 0 && isoLossUser.totalFlops < isoLossChinchilla.totalFlops * 0.999,
    isoLossSavingsPct,
    bestSavingsPct,
  };
}

function ScalingLawsLabComponent(props: ScalingLawsProps) {
  const uid = useId();
  const [computeExp, setComputeExp] = useState<number>(props.computeExp);
  const [tokensPerParam, setTokensPerParam] = useState<number>(props.tokensPerParam);
  const [inferenceTokensB, setInferenceTokensB] = useState<number>(props.inferenceTokensB);

  useEffect(() => {
    setComputeExp(props.computeExp);
    setTokensPerParam(props.tokensPerParam);
    setInferenceTokensB(props.inferenceTokensB);
  }, [props.computeExp, props.tokensPerParam, props.inferenceTokensB]);

  const data = useMemo(
    () => computeScalingState(computeExp, tokensPerParam, inferenceTokensB),
    [computeExp, tokensPerParam, inferenceTokensB],
  );

  const handleReset = () => {
    setComputeExp(props.computeExp);
    setTokensPerParam(props.tokensPerParam);
    setInferenceTokensB(props.inferenceTokensB);
  };

  // Mapeamento suave em escala log10 para o slider de razão D/N
  const ratioSliderVal = Math.log10(data.ratio);
  const handleRatioSlider = (logVal: number) => {
    const raw = Math.pow(10, logVal);
    const rounded = raw >= 100 ? Math.round(raw / 5) * 5 : raw >= 20 ? Math.round(raw) : Math.round(raw * 2) / 2;
    setTokensPerParam(Math.max(MIN_RATIO, Math.min(MAX_RATIO, rounded)));
  };

  // Dimensões comuns dos 2 gráficos SVG
  const svgW = 356;
  const svgH = 296;
  const padL = 50;
  const padR = 16;
  const padT = 30;
  const padB = 46;
  const plotW = svgW - padL - padR;
  const plotH = svgH - padT - padB;

  const mapRatioX = (r: number) =>
    padL + ((Math.log10(r) - LOG10_MIN_RATIO) / (LOG10_MAX_RATIO - LOG10_MIN_RATIO)) * plotW;

  const xTicks = [2, 5, 20, 100, 500, 2000];

  // Escala Y do Painel 1 (Curva de isocomputação L(N, D))
  const lossValues = data.isoComputeCurve.map((p) => p.loss);
  const minLossData = Math.min(data.lossOpt, ...lossValues);
  const maxLossData = Math.max(...lossValues);
  const lossSpan = Math.max(0.08, maxLossData - minLossData);
  const yLossMin = Math.max(CHINCHILLA_PARAMS.E - 0.02, minLossData - lossSpan * 0.16);
  const yLossMax = maxLossData + lossSpan * 0.14;
  const mapLossY = (l: number) =>
    padT + ((yLossMax - l) / (yLossMax - yLossMin)) * plotH;

  const isoComputePath = data.isoComputeCurve
    .map(
      (pt, idx) =>
        `${idx === 0 ? 'M' : 'L'} ${mapRatioX(pt.ratio).toFixed(1)} ${mapLossY(pt.loss).toFixed(1)}`,
    )
    .join(' ');

  const optX1 = mapRatioX(data.ratioOpt);
  const optY1 = mapLossY(data.lossOpt);
  const userX1 = mapRatioX(data.ratio);
  const userY1 = mapLossY(data.lossUser);

  // Escala Y do Painel 2 (FLOPs totais a mesma perda L*, em escala log10 relativa a C)
  const normBase = data.computeFlops;
  const relCurve = data.isoLossCurve.map((pt) => ({
    ratio: pt.ratio,
    trainRel: pt.trainFlops / normBase,
    infRel: pt.infFlops / normBase,
    totalRel: pt.totalFlops / normBase,
  }));
  const maxRelCap = Math.max(
    4,
    Math.min(
      60,
      Math.max(
        data.isoLossChinchilla.totalFlops / normBase,
        data.isoLossUser.totalFlops / normBase,
        ...relCurve.map((p) => p.totalRel),
      ) * 1.15,
    ),
  );
  const minRelFloor = Math.max(
    0.25,
    Math.min(
      0.85,
      (data.isoLossBest.totalFlops / normBase) * 0.72,
    ),
  );
  const logYMin2 = Math.log10(minRelFloor);
  const logYMax2 = Math.log10(maxRelCap);
  const mapFlopRelY = (rel: number) => {
    const clamped = Math.max(minRelFloor, Math.min(maxRelCap, rel));
    return padT + ((logYMax2 - Math.log10(clamped)) / (logYMax2 - logYMin2)) * plotH;
  };

  const totalPath2 = relCurve
    .map(
      (pt, idx) =>
        `${idx === 0 ? 'M' : 'L'} ${mapRatioX(pt.ratio).toFixed(1)} ${mapFlopRelY(pt.totalRel).toFixed(1)}`,
    )
    .join(' ');
  const trainPath2 = relCurve
    .map(
      (pt, idx) =>
        `${idx === 0 ? 'M' : 'L'} ${mapRatioX(pt.ratio).toFixed(1)} ${mapFlopRelY(pt.trainRel).toFixed(1)}`,
    )
    .join(' ');
  const infPath2 =
    data.inferenceTokensB > 0
      ? relCurve
          .filter((pt) => pt.infRel >= minRelFloor * 0.5)
          .map(
            (pt, idx) =>
              `${idx === 0 ? 'M' : 'L'} ${mapRatioX(pt.ratio).toFixed(1)} ${mapFlopRelY(pt.infRel).toFixed(1)}`,
          )
          .join(' ')
      : '';

  const chinRel2 = data.isoLossChinchilla.totalFlops / normBase;
  const userRel2 = data.isoLossUser.totalFlops / normBase;
  const bestRel2 = data.isoLossBest.totalFlops / normBase;

  const y2TickCandidates = [0.5, 1, 2, 5, 10, 25, 50].filter(
    (v) => v >= minRelFloor * 0.95 && v <= maxRelCap * 1.02,
  );

  // Diagnóstico textual
  const statusBanner = (() => {
    if (data.inferenceTokensB === 0) {
      if (Math.abs(Math.log10(data.ratio / data.ratioOpt)) < 0.08) {
        return {
          tone: 'ok' as const,
          title: 'Ótimo de Chinchilla (foco em treino):',
          body: `Sem demanda de inferência (D_inf = 0), a razão D/N ≈ ${formatPt(data.ratioOpt, 1)}× minimiza a perda em L* = ${formatPt(data.lossOpt, 3)} nats para C = ${formatFlopsPt(data.computeFlops)} FLOPs. Aumente D_inf para ver o ótimo migrar para sobretreinamento.`,
        };
      }
      const regime =
        data.ratio < data.ratioOpt
          ? `subtreinado (N grande demais, ${formatPt(data.nUser / data.nOpt, 2)}× o ótimo)`
          : `sobretreinado (N compacto, ${formatPt(data.nOpt / data.nUser, 2)}× menor que Chinchilla)`;
      return {
        tone: 'warn' as const,
        title: `Fora do ótimo de treino (D/N = ${formatPt(data.ratio, 0)}×):`,
        body: `O modelo está ${regime}, pagando +${formatPt(data.deltaLoss, 3)} nats de perda sob o mesmo orçamento de treino. Com D_inf = 0, Chinchilla vence; eleve D_inf para avaliar o custo total com inferência.`,
      };
    }

    if (data.userBeatsChinchillaIsoLoss) {
      return {
        tone: 'ok' as const,
        title: 'Sobretreinamento vence Chinchilla no ciclo de vida!',
        body: `Para atingir a mesma perda L* = ${formatPt(data.lossOpt, 3)} nats servindo ${formatIntPt(data.inferenceTokensB)} B tokens, o ponto D/N = ${formatPt(data.ratio, 0)}× reduz os FLOPs totais em ${formatPt(data.isoLossSavingsPct, 1)}% frente a Chinchilla (ótimo global com inferência em ${formatPt(data.isoLossBest.ratio, 0)}×, economia máx. ${formatPt(data.bestSavingsPct, 1)}%).`,
      };
    }

    return {
      tone: 'warn' as const,
      title: `Demanda de inferência alta (${formatIntPt(data.inferenceTokensB)} B tokens):`,
      body: `Para a mesma perda L* = ${formatPt(data.lossOpt, 3)} nats, o custo de inferência deslocou o ótimo total de ${formatPt(data.ratioOpt, 1)}× (Chinchilla) para ${formatPt(data.isoLossBest.ratio, 0)}× (economia de até ${formatPt(data.bestSavingsPct, 1)}% em FLOPs totais). Experimente aumentar D/N.`,
    };
  })();

  const infShareUserPct =
    data.totalFlopsUser > 0 ? (data.infFlopsUser / data.totalFlopsUser) * 100 : 0;

  return (
    <div
      className="scl-root"
      role="region"
      aria-label="Laboratório interativo de leis de escala de Chinchilla e escalonamento ótimo para inferência"
    >
      <style>{`
        .scl-root {
          background: transparent;
          color: var(--ink);
          font-family: var(--font-sans, 'DM Sans', system-ui, -apple-system, sans-serif);
          font-variant-numeric: tabular-nums;
          box-sizing: border-box;
          width: 100%;
          max-width: 100%;
          overflow-x: clip;
        }
        .scl-header {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 0.5rem;
          padding-bottom: 0.65rem;
          border-bottom: 1px solid var(--line);
        }
        .scl-quick-group {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          gap: 0.35rem;
        }
        .scl-group-label {
          font-size: 0.77rem;
          font-weight: 600;
          color: var(--muted);
          margin-right: 0.15rem;
        }
        .scl-btn {
          min-height: 44px;
          padding: 0.3rem 0.72rem;
          border-radius: 7px;
          border: 1px solid var(--border-strong);
          background: transparent;
          color: var(--ink);
          font-family: var(--font-sans, 'DM Sans', system-ui, -apple-system, sans-serif);
          font-size: 0.79rem;
          font-weight: 600;
          white-space: nowrap;
          cursor: pointer;
          transition: background-color 140ms ease, border-color 140ms ease, color 140ms ease;
        }
        .scl-btn:hover {
          background: var(--accent-soft);
          border-color: var(--accent);
        }
        .scl-btn[data-active="true"] {
          background: var(--accent);
          color: var(--accent-ink, var(--paper));
          border-color: var(--accent);
        }
        .scl-btn--reset {
          border-color: var(--line);
          color: var(--muted);
          font-weight: 500;
        }
        .scl-btn:focus-visible,
        .scl-range:focus-visible {
          outline: 2px solid var(--focus-ring);
          outline-offset: 2px;
        }
        .scl-sliders {
          display: grid;
          grid-template-columns: repeat(3, minmax(0, 1fr));
          gap: 0.75rem 1rem;
          padding: 0.75rem 0;
          border-bottom: 1px solid var(--line);
        }
        .scl-slider-box {
          min-width: 0;
          display: flex;
          flex-direction: column;
          gap: 0.22rem;
        }
        .scl-slider-top {
          display: flex;
          flex-wrap: wrap;
          justify-content: space-between;
          align-items: baseline;
          gap: 0.3rem;
        }
        .scl-slider-label {
          font-size: 0.78rem;
          font-weight: 600;
          color: var(--ink);
        }
        .scl-pill {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.74rem;
          font-weight: 700;
          padding: 0.1rem 0.46rem;
          border-radius: 999px;
          background: var(--accent-soft);
          color: var(--accent);
          white-space: nowrap;
        }
        .scl-range {
          width: 100%;
          accent-color: var(--accent);
          cursor: pointer;
          margin: 0;
          height: 26px;
          display: block;
        }
        .scl-slider-hint {
          font-size: 0.69rem;
          color: var(--muted);
          display: flex;
          justify-content: space-between;
        }
        .scl-inf-shortcuts {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          gap: 0.35rem;
          padding-top: 0.55rem;
        }
        .scl-chip {
          min-height: 44px;
          padding: 0.25rem 0.65rem;
          border-radius: 999px;
          border: 1px solid var(--border-strong);
          background: var(--surface);
          color: var(--ink);
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.75rem;
          font-weight: 600;
          cursor: pointer;
        }
        .scl-chip[data-active="true"] {
          background: var(--accent);
          color: var(--accent-ink, var(--paper));
          border-color: var(--accent);
        }
        .scl-chip:focus-visible {
          outline: 2px solid var(--focus-ring);
          outline-offset: 2px;
        }
        .scl-banner {
          margin-top: 0.65rem;
          padding: 0.52rem 0.78rem;
          border-radius: 8px;
          font-size: 0.8rem;
          line-height: 1.42;
          border-left: 3.5px solid var(--ok);
          background: var(--ok-soft, var(--accent-soft));
          color: var(--ink);
        }
        .scl-banner--warn {
          border-left-color: var(--warn);
          background: var(--warn-soft, var(--surface));
        }
        .scl-metrics {
          display: grid;
          grid-template-columns: repeat(4, minmax(0, 1fr));
          padding: 0.72rem 0;
          border-bottom: 1px solid var(--line);
          gap: 0.5rem 0;
        }
        .scl-metric {
          padding: 0 0.72rem;
          min-width: 0;
        }
        .scl-metric:first-child {
          padding-left: 0;
        }
        .scl-metric:last-child {
          padding-right: 0;
        }
        .scl-metric + .scl-metric {
          border-left: 1px solid var(--line);
        }
        .scl-metric-label {
          font-size: 0.72rem;
          color: var(--muted);
          margin-bottom: 0.14rem;
          line-height: 1.25;
        }
        .scl-metric-value {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.95rem;
          font-weight: 700;
          color: var(--ink);
          line-height: 1.25;
        }
        .scl-metric-value--ok {
          color: var(--ok);
        }
        .scl-metric-value--warn {
          color: var(--warn);
        }
        .scl-metric-value--accent {
          color: var(--accent);
        }
        .scl-metric-sub {
          font-size: 0.7rem;
          color: var(--muted);
          margin-top: 0.12rem;
          line-height: 1.25;
        }
        .scl-panels {
          display: grid;
          grid-template-columns: repeat(2, minmax(0, 1fr));
          gap: 0.9rem;
          padding-top: 0.8rem;
        }
        .scl-panel {
          display: flex;
          flex-direction: column;
          gap: 0.45rem;
          padding: 0.7rem;
          border-radius: 10px;
          background: var(--surface);
          border: 1px solid var(--line);
          min-width: 0;
        }
        .scl-panel-head {
          display: flex;
          flex-wrap: wrap;
          align-items: baseline;
          justify-content: space-between;
          gap: 0.3rem;
        }
        .scl-panel-title {
          font-size: 0.82rem;
          font-weight: 700;
          color: var(--ink);
        }
        .scl-panel-sub {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.71rem;
          color: var(--muted);
        }
        .scl-svg {
          width: 100%;
          height: auto;
          display: block;
          background: var(--paper);
          border: 1px solid var(--line);
          border-radius: 8px;
        }
        .scl-legend {
          display: flex;
          flex-wrap: wrap;
          gap: 0.55rem 0.9rem;
          font-size: 0.72rem;
          color: var(--muted);
          padding-top: 0.15rem;
        }
        .scl-legend-item {
          display: inline-flex;
          align-items: center;
          gap: 0.35rem;
        }
        .scl-swatch {
          width: 14px;
          height: 3px;
          border-radius: 2px;
          display: inline-block;
        }
        @media (max-width: 760px) {
          .scl-sliders {
            grid-template-columns: 1fr;
          }
          .scl-metrics {
            grid-template-columns: repeat(2, minmax(0, 1fr));
            row-gap: 0.65rem;
          }
          .scl-metric:nth-child(3) {
            padding-left: 0;
            border-left: none;
          }
          .scl-panels {
            grid-template-columns: 1fr;
          }
        }
      `}</style>

      {/* Cabeçalho: botões rápidos de razão D/N + reset */}
      <div className="scl-header">
        <div className="scl-quick-group" role="group" aria-label="Razões rápidas tokens por parâmetro D/N">
          <span className="scl-group-label">Regime D/N:</span>
          {QUICK_RATIOS.map((q) => (
            <button
              key={q.value}
              type="button"
              className="scl-btn"
              data-active={Math.abs(data.ratio - q.value) < 0.5}
              aria-label={`Definir razão D sobre N para ${q.label} (${q.sub})`}
              onClick={() => setTokensPerParam(q.value)}
            >
              {q.label} · {q.sub}
            </button>
          ))}
        </div>

        <button
          type="button"
          className="scl-btn scl-btn--reset"
          aria-label="Resetar parâmetros do laboratório de leis de escala"
          onClick={handleReset}
        >
          Resetar
        </button>
      </div>

      {/* Três sliders principais */}
      <div className="scl-sliders">
        <div className="scl-slider-box">
          <div className="scl-slider-top">
            <label className="scl-slider-label" htmlFor={`${uid}-cexp`}>
              Orçamento de treino C
            </label>
            <span className="scl-pill">10^{formatPt(data.computeExp, 1)} FLOPs</span>
          </div>
          <input
            id={`${uid}-cexp`}
            className="scl-range"
            type="range"
            min={18}
            max={26}
            step={0.2}
            value={data.computeExp}
            aria-label="Expoente do orçamento computacional de treino C igual a 10 elevado ao expoente em FLOPs"
            onChange={(e) => setComputeExp(Number(e.target.value))}
          />
          <div className="scl-slider-hint">
            <span>10¹⁸ (pequeno)</span>
            <span>10²⁶ (fronteira)</span>
          </div>
        </div>

        <div className="scl-slider-box">
          <div className="scl-slider-top">
            <label className="scl-slider-label" htmlFor={`${uid}-ratio`}>
              Razão D/N (escala log)
            </label>
            <span className="scl-pill">
              {data.ratio >= 100 ? formatIntPt(data.ratio) : formatPt(data.ratio, 1)} tok/param
            </span>
          </div>
          <input
            id={`${uid}-ratio`}
            className="scl-range"
            type="range"
            min={LOG10_MIN_RATIO}
            max={LOG10_MAX_RATIO}
            step={0.01}
            value={ratioSliderVal}
            aria-label="Razão tokens de treino por parâmetro D sobre N em escala logarítmica"
            onChange={(e) => handleRatioSlider(Number(e.target.value))}
          />
          <div className="scl-slider-hint">
            <span>2×</span>
            <span>Ótimo: {formatPt(data.ratioOpt, 1)}×</span>
            <span>2 000×</span>
          </div>
        </div>

        <div className="scl-slider-box">
          <div className="scl-slider-top">
            <label className="scl-slider-label" htmlFor={`${uid}-inf`}>
              Demanda de inferência D_inf
            </label>
            <span className="scl-pill">{formatIntPt(data.inferenceTokensB)} B tok</span>
          </div>
          <input
            id={`${uid}-inf`}
            className="scl-range"
            type="range"
            min={0}
            max={10000}
            step={50}
            value={data.inferenceTokensB}
            aria-label="Demanda total de tokens servidos em inferência, em bilhões de tokens"
            onChange={(e) => setInferenceTokensB(Number(e.target.value))}
          />
          <div className="scl-slider-hint">
            <span>0 (só treino)</span>
            <span>10 000 B (10 T)</span>
          </div>
        </div>
      </div>

      {/* Atalhos rápidos de demanda de inferência */}
      <div className="scl-inf-shortcuts" role="group" aria-label="Atalhos de demanda de inferência">
        <span className="scl-group-label">Cenário de inferência D_inf:</span>
        {QUICK_INF_TOKENS.map((val) => (
          <button
            key={val}
            type="button"
            className="scl-chip"
            data-active={data.inferenceTokensB === val}
            aria-label={`Definir demanda de inferência para ${val} bilhões de tokens`}
            onClick={() => setInferenceTokensB(val)}
          >
            {val === 0 ? '0 B (só treino)' : val === 10000 ? '10 T tok' : `${formatIntPt(val)} B tok`}
          </button>
        ))}
      </div>

      {/* Banner de diagnóstico ao vivo */}
      <div
        className={`scl-banner${statusBanner.tone === 'warn' ? ' scl-banner--warn' : ''}`}
        aria-live="polite"
      >
        <strong>{statusBanner.title}</strong> {statusBanner.body}
      </div>

      {/* Painel de 4 métricas (N, D, L, FLOPs treino vs. totais) */}
      <div className="scl-metrics">
        <div className="scl-metric">
          <div className="scl-metric-label">Parâmetros do modelo (N)</div>
          <div className="scl-metric-value scl-metric-value--accent">
            {formatCountPt(data.nUser)}
          </div>
          <div className="scl-metric-sub">
            Chinchilla N*: {formatCountPt(data.nOpt)}
          </div>
        </div>

        <div className="scl-metric">
          <div className="scl-metric-label">Tokens de treino (D)</div>
          <div className="scl-metric-value">
            {formatCountPt(data.dUser)}
          </div>
          <div className="scl-metric-sub">
            Chinchilla D*: {formatCountPt(data.dOpt)}
          </div>
        </div>

        <div className="scl-metric">
          <div className="scl-metric-label">Perda Chinchilla L(N, D)</div>
          <div
            className={`scl-metric-value ${
              data.deltaLoss < 0.015 ? 'scl-metric-value--ok' : 'scl-metric-value--warn'
            }`}
          >
            {formatPt(data.lossUser, 3)} nats
          </div>
          <div className="scl-metric-sub">
            Ótimo L*: {formatPt(data.lossOpt, 3)} (+{formatPt(data.deltaLoss, 3)})
          </div>
        </div>

        <div className="scl-metric">
          <div className="scl-metric-label">FLOPs totais (Treino + Inf.)</div>
          <div
            className={`scl-metric-value ${
              data.userBeatsChinchillaIsoLoss
                ? 'scl-metric-value--ok'
                : data.inferenceTokensB > 0
                  ? 'scl-metric-value--warn'
                  : ''
            }`}
          >
            {formatFlopsPt(data.totalFlopsUser)}
          </div>
          <div className="scl-metric-sub">
            Treino: {formatFlopsPt(data.trainFlopsUser)} · Inf.: {formatPt(infShareUserPct, 1)}%
          </div>
        </div>
      </div>

      {/* Dois painéis SVG sincronizados */}
      <div className="scl-panels">
        {/* Painel 1: Curva de isocomputação L(N, D) sob C fixo */}
        <div className="scl-panel">
          <div className="scl-panel-head">
            <span className="scl-panel-title">Curva de isocomputação L(N, D)</span>
            <span className="scl-panel-sub">C = 6ND = 10^{formatPt(data.computeExp, 1)}</span>
          </div>

          <svg
            className="scl-svg"
            viewBox={`0 0 ${svgW} ${svgH}`}
            role="img"
            aria-label={`Curva de isocomputação da perda de Chinchilla em função da razão D sobre N para C igual a 10 elevado a ${formatPt(data.computeExp, 1)} FLOPs. O ótimo ocorre em ${formatPt(data.ratioOpt, 1)} tokens por parâmetro com perda ${formatPt(data.lossOpt, 3)} nats; o ponto escolhido em ${formatPt(data.ratio, 1)} tem perda ${formatPt(data.lossUser, 3)} nats.`}
          >
            {/* Grade horizontal de perda */}
            {[0, 0.25, 0.5, 0.75, 1].map((frac) => {
              const val = yLossMin + frac * (yLossMax - yLossMin);
              const y = mapLossY(val);
              return (
                <g key={`yl1-${frac}`}>
                  <line
                    x1={padL}
                    y1={y}
                    x2={svgW - padR}
                    y2={y}
                    stroke="var(--line)"
                    strokeWidth="0.9"
                  />
                  <text
                    x={padL - 6}
                    y={y + 3.5}
                    textAnchor="end"
                    fontSize="9.5"
                    fill="var(--muted)"
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    {formatPt(val, 2)}
                  </text>
                </g>
              );
            })}

            {/* Piso irredutível E = 1,69 se estiver na janela */}
            {CHINCHILLA_PARAMS.E >= yLossMin && CHINCHILLA_PARAMS.E <= yLossMax && (
              <g>
                <line
                  x1={padL}
                  y1={mapLossY(CHINCHILLA_PARAMS.E)}
                  x2={svgW - padR}
                  y2={mapLossY(CHINCHILLA_PARAMS.E)}
                  stroke="var(--border-strong)"
                  strokeWidth="1"
                  strokeDasharray="3 3"
                />
                <text
                  x={svgW - padR - 4}
                  y={mapLossY(CHINCHILLA_PARAMS.E) - 4}
                  textAnchor="end"
                  fontSize="9"
                  fill="var(--muted)"
                  fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                >
                  E = 1,69
                </text>
              </g>
            )}

            {/* Grade vertical e ticks log10(D/N) */}
            {xTicks.map((tick) => {
              const x = mapRatioX(tick);
              return (
                <g key={`xt1-${tick}`}>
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
                    y={svgH - padB + 15}
                    textAnchor="middle"
                    fontSize="9.2"
                    fill="var(--muted)"
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    {tick >= 1000 ? '2k' : `${tick}×`}
                  </text>
                </g>
              );
            })}

            {/* Eixos */}
            <line x1={padL} y1={padT} x2={padL} y2={svgH - padB} stroke="var(--border-strong)" strokeWidth="1.2" />
            <line x1={padL} y1={svgH - padB} x2={svgW - padR} y2={svgH - padB} stroke="var(--border-strong)" strokeWidth="1.2" />

            {/* Rótulos de região (zero split-attention) */}
            <text
              x={padL + 6}
              y={padT + 13}
              fontSize="9.2"
              fontWeight="600"
              fill="var(--muted)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              ← Subtreinado
            </text>
            <text
              x={svgW - padR - 4}
              y={padT + 13}
              textAnchor="end"
              fontSize="9.2"
              fontWeight="600"
              fill="var(--muted)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              Sobretreinado →
            </text>

            {/* Curva L(N, D) */}
            <path
              d={isoComputePath}
              fill="none"
              stroke="var(--chart-1, #006ba4)"
              strokeWidth="2.6"
              strokeLinecap="round"
            />

            {/* Linha guia vertical do ótimo Chinchilla */}
            <line
              x1={optX1}
              y1={optY1}
              x2={optX1}
              y2={svgH - padB}
              stroke="var(--chart-3, #007556)"
              strokeWidth="1.3"
              strokeDasharray="3 3"
            />

            {/* Marcador Ótimo Chinchilla (losango) */}
            <polygon
              points={`${optX1},${optY1 - 6.5} ${optX1 + 6.5},${optY1} ${optX1},${optY1 + 6.5} ${optX1 - 6.5},${optY1}`}
              fill="var(--chart-3, #007556)"
              stroke="var(--paper)"
              strokeWidth="1.5"
            />
            <text
              x={Math.max(padL + 44, Math.min(svgW - padR - 48, optX1))}
              y={Math.min(svgH - padB - 8, optY1 + 20)}
              textAnchor="middle"
              fontSize="9.1"
              fontWeight="700"
              fill="var(--chart-3, #007556)"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              Ótimo L* ({formatPt(data.ratioOpt, 0)}×)
            </text>

            {/* Marcador do ponto escolhido pelo leitor */}
            <circle
              cx={userX1}
              cy={userY1}
              r="6"
              fill="var(--chart-2, #b85000)"
              stroke="var(--paper)"
              strokeWidth="1.8"
            />
            <g>
              {(() => {
                const pillW = 86;
                const pillX = Math.max(padL + 4, Math.min(svgW - padR - pillW - 2, userX1 - pillW / 2));
                const pillY = Math.max(padT + 20, userY1 - 28);
                return (
                  <>
                    <rect
                      x={pillX}
                      y={pillY}
                      width={pillW}
                      height={18}
                      rx="4"
                      fill="var(--paper)"
                      stroke="var(--chart-2, #b85000)"
                      strokeWidth="1.1"
                    />
                    <text
                      x={pillX + pillW / 2}
                      y={pillY + 12.5}
                      textAnchor="middle"
                      fontSize="9.3"
                      fontWeight="700"
                      fill="var(--chart-2, #b85000)"
                      fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                    >
                      L = {formatPt(data.lossUser, 3)}
                    </text>
                  </>
                );
              })()}
            </g>

            {/* Títulos dos eixos */}
            <text
              x={padL + plotW / 2}
              y={svgH - 10}
              textAnchor="middle"
              fontSize="10"
              fontWeight="600"
              fill="var(--ink)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              Razão D/N (tokens por parâmetro, escala log)
            </text>
            <text
              x={13}
              y={padT + plotH / 2}
              textAnchor="middle"
              fontSize="10"
              fontWeight="600"
              fill="var(--ink)"
              transform={`rotate(-90, 13, ${padT + plotH / 2})`}
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              Perda L (nats)
            </text>
          </svg>

          <div className="scl-legend">
            <span className="scl-legend-item">
              <span className="scl-swatch" style={{ background: 'var(--chart-1, #006ba4)' }} />
              Curva L(N, D)
            </span>
            <span className="scl-legend-item">
              <span className="scl-swatch" style={{ background: 'var(--chart-3, #007556)' }} />
              Ótimo Chinchilla
            </span>
            <span className="scl-legend-item">
              <span className="scl-swatch" style={{ background: 'var(--chart-2, #b85000)' }} />
              Ponto escolhido
            </span>
          </div>
        </div>

        {/* Painel 2: Custo total de ciclo de vida (Treino + Inferência) para atingir a MESMA perda L* */}
        <div className="scl-panel">
          <div className="scl-panel-head">
            <span className="scl-panel-title">FLOPs totais para a mesma perda L*</span>
            <span className="scl-panel-sub">
              {data.inferenceTokensB > 0
                ? `D_inf = ${formatIntPt(data.inferenceTokensB)} B tok`
                : 'D_inf = 0 (apenas treino)'}
            </span>
          </div>

          <svg
            className="scl-svg"
            viewBox={`0 0 ${svgW} ${svgH}`}
            role="img"
            aria-label={`Gráfico de FLOPs totais de ciclo de vida, somando treino 6ND e inferência 2ND_inf, necessários para alcançar a mesma perda ótima ${formatPt(data.lossOpt, 3)} nats em função de D sobre N.`}
          >
            {/* Grade horizontal (múltiplos do treino Chinchilla C) */}
            {y2TickCandidates.map((tick) => {
              const y = mapFlopRelY(tick);
              return (
                <g key={`yt2-${tick}`}>
                  <line
                    x1={padL}
                    y1={y}
                    x2={svgW - padR}
                    y2={y}
                    stroke={tick === 1 ? 'var(--border-strong)' : 'var(--line)'}
                    strokeWidth={tick === 1 ? '1' : '0.8'}
                    strokeDasharray={tick === 1 ? '4 3' : undefined}
                  />
                  <text
                    x={padL - 6}
                    y={y + 3.5}
                    textAnchor="end"
                    fontSize="9.3"
                    fill="var(--muted)"
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    {tick < 1 ? formatPt(tick, 1) : tick}×C
                  </text>
                </g>
              );
            })}

            {/* Grade vertical */}
            {xTicks.map((tick) => {
              const x = mapRatioX(tick);
              return (
                <g key={`xt2-${tick}`}>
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
                    y={svgH - padB + 15}
                    textAnchor="middle"
                    fontSize="9.2"
                    fill="var(--muted)"
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    {tick >= 1000 ? '2k' : `${tick}×`}
                  </text>
                </g>
              );
            })}

            {/* Eixos */}
            <line x1={padL} y1={padT} x2={padL} y2={svgH - padB} stroke="var(--border-strong)" strokeWidth="1.2" />
            <line x1={padL} y1={svgH - padB} x2={svgW - padR} y2={svgH - padB} stroke="var(--border-strong)" strokeWidth="1.2" />

            {/* Curva de FLOPs de treino iso-perda (tracejada) */}
            <path
              d={trainPath2}
              fill="none"
              stroke="var(--chart-1, #006ba4)"
              strokeWidth="1.7"
              strokeDasharray="5 3"
            />

            {/* Curva de FLOPs de inferência iso-perda (pontilhada, quando D_inf > 0) */}
            {infPath2 && (
              <path
                d={infPath2}
                fill="none"
                stroke="var(--chart-4, #9c3a70)"
                strokeWidth="1.7"
                strokeDasharray="2 3"
              />
            )}

            {/* Curva de FLOPs totais (Treino + Inferência) */}
            <path
              d={totalPath2}
              fill="none"
              stroke="var(--chart-2, #b85000)"
              strokeWidth="2.6"
              strokeLinecap="round"
            />

            {/* Marcador Chinchilla na curva total */}
            {(() => {
              const cx = mapRatioX(data.ratioOpt);
              const cy = mapFlopRelY(chinRel2);
              return (
                <g>
                  <polygon
                    points={`${cx},${cy - 6} ${cx + 6},${cy} ${cx},${cy + 6} ${cx - 6},${cy}`}
                    fill="var(--chart-3, #007556)"
                    stroke="var(--paper)"
                    strokeWidth="1.4"
                  />
                </g>
              );
            })()}

            {/* Marcador Ótimo com inferência (estrela / anel verde-ok) quando difere de Chinchilla */}
            {data.inferenceTokensB > 0 && Math.abs(data.isoLossBest.ratio - data.ratioOpt) > 2 && (
              (() => {
                const bx = mapRatioX(data.isoLossBest.ratio);
                const by = mapFlopRelY(bestRel2);
                return (
                  <g>
                    <line
                      x1={bx}
                      y1={by}
                      x2={bx}
                      y2={svgH - padB}
                      stroke="var(--ok)"
                      strokeWidth="1.3"
                      strokeDasharray="3 2.5"
                    />
                    <circle
                      cx={bx}
                      cy={by}
                      r="6.5"
                      fill="var(--ok)"
                      stroke="var(--paper)"
                      strokeWidth="1.6"
                    />
                    <rect
                      x={Math.max(padL + 4, Math.min(svgW - padR - 110, bx - 55))}
                      y={Math.min(svgH - padB - 24, by + 10)}
                      width={110}
                      height={17}
                      rx="4"
                      fill="var(--paper)"
                      stroke="var(--ok)"
                      strokeWidth="1"
                    />
                    <text
                      x={Math.max(padL + 59, Math.min(svgW - padR - 55, bx))}
                      y={Math.min(svgH - padB - 12, by + 22)}
                      textAnchor="middle"
                      fontSize="8.8"
                      fontWeight="700"
                      fill="var(--ok)"
                      fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                    >
                      Ótimo inf.: {formatPt(data.isoLossBest.ratio, 0)}×
                    </text>
                  </g>
                );
              })()
            )}

            {/* Marcador do ponto escolhido na curva total */}
            {(() => {
              const ux = mapRatioX(data.ratio);
              const uy = mapFlopRelY(userRel2);
              const pillW = 104;
              const pillX = Math.max(padL + 4, Math.min(svgW - padR - pillW - 2, ux - pillW / 2));
              const pillY = Math.max(padT + 4, uy - 28);
              const deltaTxt =
                data.inferenceTokensB > 0
                  ? `${data.isoLossSavingsPct >= 0 ? '−' : '+'}${formatPt(Math.abs(data.isoLossSavingsPct), 1)}% vs Chin.`
                  : `${formatPt(userRel2, 2)}×C`;
              return (
                <g>
                  <circle
                    cx={ux}
                    cy={uy}
                    r="5.8"
                    fill="var(--chart-2, #b85000)"
                    stroke="var(--paper)"
                    strokeWidth="1.8"
                  />
                  <rect
                    x={pillX}
                    y={pillY}
                    width={pillW}
                    height={18}
                    rx="4"
                    fill="var(--paper)"
                    stroke={data.userBeatsChinchillaIsoLoss ? 'var(--ok)' : 'var(--chart-2, #b85000)'}
                    strokeWidth="1.1"
                  />
                  <text
                    x={pillX + pillW / 2}
                    y={pillY + 12.5}
                    textAnchor="middle"
                    fontSize="8.9"
                    fontWeight="700"
                    fill={data.userBeatsChinchillaIsoLoss ? 'var(--ok)' : 'var(--chart-2, #b85000)'}
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    {deltaTxt}
                  </text>
                </g>
              );
            })()}

            {/* Títulos dos eixos */}
            <text
              x={padL + plotW / 2}
              y={svgH - 10}
              textAnchor="middle"
              fontSize="10"
              fontWeight="600"
              fill="var(--ink)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              Razão D/N para a mesma perda L* = {formatPt(data.lossOpt, 3)}
            </text>
            <text
              x={13}
              y={padT + plotH / 2}
              textAnchor="middle"
              fontSize="10"
              fontWeight="600"
              fill="var(--ink)"
              transform={`rotate(-90, 13, ${padT + plotH / 2})`}
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              FLOPs totais (× C, log)
            </text>
          </svg>

          <div className="scl-legend">
            <span className="scl-legend-item">
              <span className="scl-swatch" style={{ background: 'var(--chart-2, #b85000)' }} />
              Total (6ND + 2ND_inf)
            </span>
            <span className="scl-legend-item">
              <span
                className="scl-swatch"
                style={{
                  background: 'transparent',
                  borderTop: '2px dashed var(--chart-1, #006ba4)',
                  height: 0,
                }}
              />
              Treino (6ND)
            </span>
            {data.inferenceTokensB > 0 && (
              <span className="scl-legend-item">
                <span
                  className="scl-swatch"
                  style={{
                    background: 'transparent',
                    borderTop: '2px dotted var(--chart-4, #9c3a70)',
                    height: 0,
                  }}
                />
                Inferência (2ND_inf)
              </span>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}

export const scalingLawsLabWidget: WidgetDefinition<ScalingLawsProps> = {
  id: 'scaling-laws-lab',
  bookSlug: 'transformers-llms',
  kind: 'interactive_lab',
  title: 'Leis de escala de Chinchilla e escalonamento ótimo para inferência',
  propsSchema: scalingLawsPropsSchema,
  defaultProps: SCALING_LAWS_DEFAULT_PROPS,
  Component: ScalingLawsLabComponent,
};

export default scalingLawsLabWidget;

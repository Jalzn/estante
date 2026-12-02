import { useEffect, useId, useMemo, useState } from 'react';
import { z } from 'zod';
import type { WidgetDefinition } from '../types';

export const initVariancePropsSchema = z
  .object({
    initScheme: z.enum(['fixed', 'glorot', 'he']).default('glorot'),
    activation: z.enum(['tanh', 'relu']).default('relu'),
    depth: z.number().int().min(2).max(30).default(20),
    sigmaScale: z.number().min(0.4).max(2.0).default(1.0),
    residual: z.boolean().default(false),
  })
  .strict();

export type InitVarianceProps = z.infer<typeof initVariancePropsSchema>;
export type InitSchemeId = InitVarianceProps['initScheme'];
export type ActivationId = InitVarianceProps['activation'];

export const INIT_VARIANCE_DEFAULT_PROPS: InitVarianceProps = {
  initScheme: 'glorot',
  activation: 'relu',
  depth: 20,
  sigmaScale: 1.0,
  residual: false,
};

const WIDTH = 48;
const BATCH = 16;
const MAX_DEPTH = 30;
const LOG_MIN = -10;
const LOG_MAX = 10;

// PRNG determinístico (Mulberry32) + Box-Muller para simulação reproduzível
function createRng(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function createStandardNormalMatrix(rows: number, cols: number, rng: () => number): Float64Array {
  const total = rows * cols;
  const arr = new Float64Array(total);
  let i = 0;
  while (i < total) {
    const u1 = Math.max(1e-12, rng());
    const u2 = rng();
    const mag = Math.sqrt(-2 * Math.log(u1));
    const theta = 2 * Math.PI * u2;
    arr[i] = mag * Math.cos(theta);
    if (i + 1 < total) {
      arr[i + 1] = mag * Math.sin(theta);
    }
    i += 2;
  }

  // Centraliza e normaliza exatamente para média 0 e variância 1 (evita ruído finito espúrio)
  let mean = 0;
  for (let k = 0; k < total; k += 1) {
    mean += arr[k];
  }
  mean /= total;

  let variance = 0;
  for (let k = 0; k < total; k += 1) {
    const d = arr[k] - mean;
    arr[k] = d;
    variance += d * d;
  }
  const std = Math.sqrt(variance / total) || 1;
  for (let k = 0; k < total; k += 1) {
    arr[k] /= std;
  }

  return arr;
}

interface NetworkTemplates {
  x0: Float64Array; // (BATCH x WIDTH)
  gTop: Float64Array; // (BATCH x WIDTH)
  weights: Float64Array[]; // MAX_DEPTH matrizes (WIDTH x WIDTH) padronizadas
}

// Pré-gera os tensores base uma única vez para respostas instantâneas (< 3 ms) e determinísticas
const NETWORK_TEMPLATES: NetworkTemplates = (() => {
  const rng = createRng(20261201);
  const x0 = createStandardNormalMatrix(BATCH, WIDTH, rng);
  const gTop = createStandardNormalMatrix(BATCH, WIDTH, rng);
  const weights: Float64Array[] = [];
  for (let l = 0; l < MAX_DEPTH; l += 1) {
    weights.push(createStandardNormalMatrix(WIDTH, WIDTH, rng));
  }
  return { x0, gTop, weights };
})();

function computeSecondMoment(arr: Float64Array): number {
  let sumSq = 0;
  for (let i = 0; i < arr.length; i += 1) {
    sumSq += arr[i] * arr[i];
  }
  return sumSq / arr.length;
}

export interface VarianceSimulationResult {
  sigmaW: number;
  logActVars: number[]; // comprimento depth + 1 (camadas 0..depth)
  logGradVars: number[]; // comprimento depth + 1 (camadas 0..depth; índice 0 = gradiente em h^(0))
  actRatioLog10: number;
  gradRatioLog10: number;
  diagnosis: {
    status: 'stable' | 'vanishing' | 'exploding' | 'mixed';
    title: string;
    detail: string;
  };
}

function simulateVariancePropagation(params: InitVarianceProps): VarianceSimulationResult {
  const { initScheme, activation, depth, sigmaScale, residual } = params;
  const L = Math.max(2, Math.min(MAX_DEPTH, Math.round(depth)));

  let baseSigma: number;
  if (initScheme === 'fixed') {
    baseSigma = 0.25;
  } else if (initScheme === 'glorot') {
    baseSigma = Math.sqrt(1 / WIDTH);
  } else {
    baseSigma = Math.sqrt(2 / WIDTH);
  }
  const sigmaW = baseSigma * sigmaScale;
  const resScale = residual ? 1 / Math.sqrt(L) : 1;

  // Forward pass: H^(l) em R^{BATCH x WIDTH}
  const logActVars = new Array<number>(L + 1);
  const masks: Float64Array[] = new Array<Float64Array>(L);

  let hCurr = new Float64Array(NETWORK_TEMPLATES.x0);
  let logScaleFwd = 0; // log10 do fator multiplicativo de amplitude acumulado
  logActVars[0] = Math.log10(Math.max(1e-30, computeSecondMoment(hCurr)));

  for (let l = 0; l < L; l += 1) {
    const wBase = NETWORK_TEMPLATES.weights[l];
    const hNext = new Float64Array(BATCH * WIDTH);
    const phiPrime = new Float64Array(BATCH * WIDTH);

    for (let b = 0; b < BATCH; b += 1) {
      const rowOffset = b * WIDTH;
      for (let o = 0; o < WIDTH; o += 1) {
        const wRowOffset = o * WIDTH;
        let z = 0;
        for (let k = 0; k < WIDTH; k += 1) {
          z += wBase[wRowOffset + k] * hCurr[rowOffset + k];
        }
        z *= sigmaW;

        let actVal: number;
        if (activation === 'relu') {
          if (z > 0) {
            actVal = z;
            phiPrime[rowOffset + o] = 1;
          } else {
            actVal = 0;
            phiPrime[rowOffset + o] = 0;
          }
        } else {
          const th = Math.tanh(z);
          actVal = th;
          phiPrime[rowOffset + o] = 1 - th * th;
        }

        hNext[rowOffset + o] = residual ? hCurr[rowOffset + o] + resScale * actVal : actVal;
      }
    }

    masks[l] = phiPrime;
    let m2 = computeSecondMoment(hNext);

    // Para ReLU (homogênea de grau 1), renormaliza para impedir overflow/underflow em float64
    if (activation === 'relu' && m2 > 0 && (m2 > 1e10 || m2 < 1e-10)) {
      const rms = Math.sqrt(m2);
      const inv = 1 / rms;
      for (let idx = 0; idx < hNext.length; idx += 1) {
        hNext[idx] *= inv;
      }
      logScaleFwd += Math.log10(rms);
      m2 = 1;
    }

    const logVar = m2 > 0 ? Math.log10(m2) + 2 * logScaleFwd : -30;
    logActVars[l + 1] = logVar;
    hCurr = hNext;
  }

  // Backward pass: G^(l) = dL / dh^(l) em R^{BATCH x WIDTH}
  const logGradVars = new Array<number>(L + 1);
  let gCurr = new Float64Array(NETWORK_TEMPLATES.gTop);
  let logScaleBwd = 0;
  logGradVars[L] = Math.log10(Math.max(1e-30, computeSecondMoment(gCurr)));

  for (let l = L - 1; l >= 0; l -= 1) {
    const wBase = NETWORK_TEMPLATES.weights[l];
    const phiPrime = masks[l];
    const gMasked = new Float64Array(BATCH * WIDTH);
    for (let idx = 0; idx < gCurr.length; idx += 1) {
      gMasked[idx] = gCurr[idx] * phiPrime[idx];
    }

    const gPrev = new Float64Array(BATCH * WIDTH);
    for (let b = 0; b < BATCH; b += 1) {
      const rowOffset = b * WIDTH;
      for (let k = 0; k < WIDTH; k += 1) {
        let acc = 0;
        for (let o = 0; o < WIDTH; o += 1) {
          acc += wBase[o * WIDTH + k] * gMasked[rowOffset + o];
        }
        const branchGrad = sigmaW * acc;
        gPrev[rowOffset + k] = residual ? gCurr[rowOffset + k] + resScale * branchGrad : branchGrad;
      }
    }

    let m2 = computeSecondMoment(gPrev);
    if (m2 > 0 && (m2 > 1e10 || m2 < 1e-10)) {
      const rms = Math.sqrt(m2);
      const inv = 1 / rms;
      for (let idx = 0; idx < gPrev.length; idx += 1) {
        gPrev[idx] *= inv;
      }
      logScaleBwd += Math.log10(rms);
      m2 = 1;
    }

    logGradVars[l] = m2 > 0 ? Math.log10(m2) + 2 * logScaleBwd : -30;
    gCurr = gPrev;
  }

  const actRatioLog10 = logActVars[L] - logActVars[0];
  const gradRatioLog10 = logGradVars[1] - logGradVars[L];

  // Diagnóstico automático
  let diagnosis: VarianceSimulationResult['diagnosis'];
  if (Math.abs(actRatioLog10) <= 1.1 && Math.abs(gradRatioLog10) <= 1.1) {
    diagnosis = {
      status: 'stable',
      title: 'Estável',
      detail: residual
        ? 'O atalho residual preserva a escala de ativações e gradientes em toda a profundidade.'
        : 'A variância permanece próxima de 10⁰ ao longo da rede, mantendo o fluxo de sinal saudável.',
    };
  } else if (actRatioLog10 < -1.2 && gradRatioLog10 < -1.2) {
    diagnosis = {
      status: 'vanishing',
      title: 'Desvanecimento exponencial',
      detail: 'Tanto ativações quanto gradientes encolhem exponencialmente camada a camada.',
    };
  } else if (actRatioLog10 > 1.2 && gradRatioLog10 > 1.2) {
    diagnosis = {
      status: 'exploding',
      title: 'Explosão exponencial',
      detail: 'A variância cresce exponencialmente em profundidade, tornando o treino numericamente instável.',
    };
  } else if (gradRatioLog10 < -1.5) {
    diagnosis = {
      status: 'vanishing',
      title: 'Desvanecimento de gradientes',
      detail: 'A saturação da não linearidade comprime φ′(z) e atenua drasticamente o gradiente inicial.',
    };
  } else if (gradRatioLog10 > 1.5 || actRatioLog10 > 1.5) {
    diagnosis = {
      status: 'exploding',
      title: 'Explosão de sinais',
      detail: 'Os produtos de Jacobianos amplificam perturbações exponencialmente através das camadas.',
    };
  } else {
    diagnosis = {
      status: 'mixed',
      title: 'Desequilíbrio moderado',
      detail: 'Há deriva gradual de escala entre as camadas iniciais e finais.',
    };
  }

  return {
    sigmaW,
    logActVars,
    logGradVars,
    actRatioLog10,
    gradRatioLog10,
    diagnosis,
  };
}

function formatPt(value: number, digits = 2): string {
  const safe = Math.abs(value) < 1e-12 ? 0 : value;
  return safe.toFixed(digits).replace('.', ',');
}

function formatLogRatioPt(log10Val: number): string {
  if (!Number.isFinite(log10Val) || log10Val <= -25) {
    return '< 10⁻²⁵';
  }
  if (log10Val >= 25) {
    return '> 10²⁵';
  }
  if (log10Val >= -2 && log10Val <= 2.5) {
    const val = Math.pow(10, log10Val);
    return val < 0.1 ? formatPt(val, 3) : formatPt(val, 2);
  }
  const exp = Math.floor(log10Val);
  const mantissa = Math.pow(10, log10Val - exp);
  const superscript = formatSuperscript(exp);
  return `${formatPt(mantissa, 1)}×10${superscript}`;
}

function formatSuperscript(n: number): string {
  const map: Record<string, string> = {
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
  return String(n)
    .split('')
    .map((ch) => map[ch] ?? ch)
    .join('');
}

function clampLog(v: number): number {
  return Math.max(LOG_MIN, Math.min(LOG_MAX, v));
}

const PRESETS: {
  id: string;
  label: string;
  ariaLabel: string;
  values: InitVarianceProps;
}[] = [
  {
    id: 'glorot-relu',
    label: 'Glorot + ReLU',
    ariaLabel: 'Preset Glorot com ReLU em 20 camadas: desvanecimento exponencial',
    values: { initScheme: 'glorot', activation: 'relu', depth: 20, sigmaScale: 1.0, residual: false },
  },
  {
    id: 'he-relu',
    label: 'He + ReLU',
    ariaLabel: 'Preset He com ReLU em 20 camadas: variância estável',
    values: { initScheme: 'he', activation: 'relu', depth: 20, sigmaScale: 1.0, residual: false },
  },
  {
    id: 'fixed-explode',
    label: 'Fixa σ = 0,25',
    ariaLabel: 'Preset desvio-padrão fixo 0,25 com ReLU: explosão exponencial',
    values: { initScheme: 'fixed', activation: 'relu', depth: 20, sigmaScale: 1.0, residual: false },
  },
  {
    id: 'residual-glorot',
    label: 'Residual + Glorot',
    ariaLabel: 'Preset conexão residual com Glorot e ReLU: fluxo estabilizado',
    values: { initScheme: 'glorot', activation: 'relu', depth: 20, sigmaScale: 1.0, residual: true },
  },
];

function InitVarianceLabComponent(props: InitVarianceProps) {
  const uid = useId();
  const [initScheme, setInitScheme] = useState<InitSchemeId>(props.initScheme);
  const [activation, setActivation] = useState<ActivationId>(props.activation);
  const [depth, setDepth] = useState<number>(props.depth);
  const [sigmaScale, setSigmaScale] = useState<number>(props.sigmaScale);
  const [residual, setResidual] = useState<boolean>(props.residual);

  useEffect(() => {
    setInitScheme(props.initScheme);
  }, [props.initScheme]);

  useEffect(() => {
    setActivation(props.activation);
  }, [props.activation]);

  useEffect(() => {
    setDepth(props.depth);
  }, [props.depth]);

  useEffect(() => {
    setSigmaScale(props.sigmaScale);
  }, [props.sigmaScale]);

  useEffect(() => {
    setResidual(props.residual);
  }, [props.residual]);

  const sim = useMemo(
    () =>
      simulateVariancePropagation({
        initScheme,
        activation,
        depth,
        sigmaScale,
        residual,
      }),
    [initScheme, activation, depth, sigmaScale, residual],
  );

  const handleReset = () => {
    setInitScheme(props.initScheme);
    setActivation(props.activation);
    setDepth(props.depth);
    setSigmaScale(props.sigmaScale);
    setResidual(props.residual);
  };

  const applyPreset = (values: InitVarianceProps) => {
    setInitScheme(values.initScheme);
    setActivation(values.activation);
    setDepth(values.depth);
    setSigmaScale(values.sigmaScale);
    setResidual(values.residual);
  };

  // Geometria do gráfico SVG
  const width = 680;
  const height = 305;
  const padLeft = 62;
  const padRight = 24;
  const padTop = 24;
  const padBottom = 42;
  const plotW = width - padLeft - padRight;
  const plotH = height - padTop - padBottom;

  const toSvgX = (layer: number) => padLeft + (layer / depth) * plotW;
  const toSvgY = (logVal: number) =>
    padTop + ((LOG_MAX - clampLog(logVal)) / (LOG_MAX - LOG_MIN)) * plotH;

  const actPath = useMemo(() => {
    return sim.logActVars
      .map((lv, idx) => `${idx === 0 ? 'M' : 'L'}${toSvgX(idx).toFixed(2)},${toSvgY(lv).toFixed(2)}`)
      .join(' ');
  }, [sim.logActVars, depth]);

  // Plota gradientes das camadas 1..depth (e opcionalmente 0..depth; usar 1..depth destaca g^(1) vs g^(L))
  const gradPath = useMemo(() => {
    return sim.logGradVars
      .slice(1)
      .map(
        (lv, idx) =>
          `${idx === 0 ? 'M' : 'L'}${toSvgX(idx + 1).toFixed(2)},${toSvgY(lv).toFixed(2)}`,
      )
      .join(' ');
  }, [sim.logGradVars, depth]);

  const yTicks = [-10, -5, 0, 5, 10];
  const xStep = depth <= 10 ? 2 : depth <= 20 ? 4 : 5;
  const xTicks: number[] = [];
  for (let l = 0; l <= depth; l += xStep) {
    xTicks.push(l);
  }
  if (xTicks[xTicks.length - 1] !== depth) {
    xTicks.push(depth);
  }

  const clippedAny =
    sim.logActVars.some((v) => v < LOG_MIN || v > LOG_MAX) ||
    sim.logGradVars.slice(1).some((v) => v < LOG_MIN || v > LOG_MAX);

  const schemeFormulaRhs =
    initScheme === 'fixed'
      ? `${formatPt(sigmaScale, 2)} · 0,25`
      : initScheme === 'glorot'
        ? `${formatPt(sigmaScale, 2)} · √(1/${WIDTH})`
        : `${formatPt(sigmaScale, 2)} · √(2/${WIDTH})`;

  return (
    <div
      className="ivl-root"
      role="region"
      aria-label="Laboratório interativo de propagação de variância de ativações e gradientes"
    >
      <style>{`
        .ivl-root {
          background: transparent;
          color: var(--ink);
          font-family: var(--font-sans, 'DM Sans', system-ui, -apple-system, sans-serif);
          font-variant-numeric: tabular-nums;
          box-sizing: border-box;
          width: 100%;
          max-width: 100%;
          overflow-x: clip;
        }
        .ivl-header {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 0.5rem;
          padding-bottom: 0.65rem;
          border-bottom: 1px solid var(--line);
        }
        .ivl-group {
          display: flex;
          flex-wrap: wrap;
          gap: 0.35rem;
          align-items: center;
        }
        .ivl-btn {
          min-height: 36px;
          padding: 0.3rem 0.65rem;
          border-radius: 6px;
          border: 1px solid var(--line);
          background: transparent;
          color: var(--ink);
          font-family: var(--font-sans, 'DM Sans', system-ui, -apple-system, sans-serif);
          font-size: 0.79rem;
          font-weight: 500;
          white-space: nowrap;
          cursor: pointer;
          transition: background-color 140ms ease, border-color 140ms ease, color 140ms ease;
        }
        .ivl-btn--reset {
          color: var(--muted);
        }
        .ivl-btn:hover {
          background: var(--accent-soft);
          border-color: var(--accent);
          color: var(--ink);
        }
        .ivl-btn[data-active="true"] {
          background: var(--accent);
          color: var(--accent-ink, var(--paper));
          border-color: var(--accent);
        }
        .ivl-btn:focus-visible,
        .ivl-range:focus-visible {
          outline: 2px solid var(--focus-ring);
          outline-offset: 2px;
        }
        .ivl-selectors {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          gap: 0.65rem 1.2rem;
          padding: 0.7rem 0;
          border-bottom: 1px solid var(--line);
        }
        .ivl-selector-block {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          gap: 0.35rem;
        }
        .ivl-field-label {
          font-size: 0.76rem;
          font-weight: 600;
          color: var(--muted);
          margin-right: 0.15rem;
        }
        .ivl-sliders {
          display: grid;
          grid-template-columns: repeat(2, minmax(0, 1fr));
          gap: 0.7rem 1.4rem;
          padding: 0.7rem 0;
          border-bottom: 1px solid var(--line);
        }
        .ivl-control {
          min-width: 0;
        }
        .ivl-control-top {
          display: flex;
          justify-content: space-between;
          align-items: baseline;
          gap: 0.5rem;
          margin-bottom: 0.22rem;
        }
        .ivl-label {
          font-size: 0.81rem;
          font-weight: 600;
          color: var(--ink);
        }
        .ivl-pill {
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-size: 0.78rem;
          font-weight: 600;
          color: var(--accent);
          background: var(--accent-soft);
          padding: 0.08rem 0.45rem;
          border-radius: 999px;
          white-space: nowrap;
        }
        .ivl-range {
          width: 100%;
          accent-color: var(--accent);
          cursor: pointer;
          margin: 0;
          height: 24px;
          display: block;
        }
        .ivl-metrics {
          display: grid;
          grid-template-columns: minmax(0, 1fr) minmax(0, 1fr) minmax(0, 1.35fr);
          padding: 0.65rem 0;
          border-bottom: 1px solid var(--line);
        }
        .ivl-metric {
          padding: 0 0.8rem;
          min-width: 0;
        }
        .ivl-metric:first-child {
          padding-left: 0;
        }
        .ivl-metric:last-child {
          padding-right: 0;
        }
        .ivl-metric + .ivl-metric {
          border-left: 1px solid var(--line);
        }
        .ivl-metric-label {
          font-size: 0.72rem;
          font-weight: 500;
          color: var(--muted);
          margin-bottom: 0.14rem;
          line-height: 1.25;
        }
        .ivl-metric-value {
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-size: 0.96rem;
          font-weight: 700;
          color: var(--ink);
          line-height: 1.25;
        }
        .ivl-metric-sub {
          font-size: 0.71rem;
          color: var(--muted);
          margin-top: 0.15rem;
          line-height: 1.3;
        }
        .ivl-badge {
          display: inline-flex;
          align-items: center;
          padding: 0.12rem 0.5rem;
          border-radius: 999px;
          font-size: 0.75rem;
          font-weight: 700;
          border: 1px solid transparent;
          line-height: 1.3;
        }
        .ivl-badge[data-status="stable"] {
          background: var(--ok-soft, var(--accent-soft));
          color: var(--ok);
          border-color: var(--ok);
        }
        .ivl-badge[data-status="vanishing"],
        .ivl-badge[data-status="exploding"] {
          background: var(--warn-soft, transparent);
          color: var(--warn);
          border-color: var(--warn);
        }
        .ivl-badge[data-status="mixed"] {
          background: var(--surface);
          color: var(--ink);
          border-color: var(--border-strong);
        }
        .ivl-chart-wrap {
          margin-top: 0.75rem;
          background: var(--surface);
          border: 1px solid var(--line);
          border-radius: 8px;
          padding: 0.65rem 0.75rem 0.5rem;
        }
        .ivl-legend {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 0.4rem 0.85rem;
          margin-bottom: 0.35rem;
          font-size: 0.75rem;
          color: var(--muted);
        }
        .ivl-legend-items {
          display: flex;
          flex-wrap: wrap;
          gap: 0.4rem 0.9rem;
          align-items: center;
        }
        .ivl-legend-item {
          display: inline-flex;
          align-items: center;
          gap: 0.35rem;
          white-space: nowrap;
        }
        .ivl-legend-item sup,
        .ivl-sigma-tag sub {
          font-size: 0.78em;
          line-height: 0;
        }
        .ivl-sigma-tag {
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-size: 0.73rem;
          color: var(--ink);
          background: var(--paper);
          border: 1px solid var(--line);
          border-radius: 5px;
          padding: 0.12rem 0.45rem;
          white-space: nowrap;
        }
        .ivl-svg {
          width: 100%;
          height: auto;
          display: block;
        }
        .ivl-axis-text {
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-size: 10.5px;
          fill: var(--muted);
        }
        .ivl-axis-title {
          font-family: var(--font-sans, 'DM Sans', system-ui, sans-serif);
          font-size: 11.5px;
          font-weight: 600;
          fill: var(--muted);
        }
        .ivl-zone-label {
          font-family: var(--font-sans, 'DM Sans', system-ui, sans-serif);
          font-size: 10px;
          font-weight: 600;
          fill: var(--ok);
        }
        .ivl-footnote {
          margin-top: 0.45rem;
          font-size: 0.74rem;
          color: var(--muted);
          line-height: 1.45;
        }
        @media (max-width: 680px) {
          .ivl-sliders {
            grid-template-columns: 1fr;
            gap: 0.55rem;
          }
          .ivl-metrics {
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 0.6rem 0;
          }
          .ivl-metric:nth-child(3) {
            grid-column: 1 / -1;
            padding-left: 0;
            padding-top: 0.55rem;
            border-left: none;
            border-top: 1px solid var(--line);
          }
        }
        @media (max-width: 480px) {
          .ivl-btn {
            min-height: 40px;
            padding: 0.35rem 0.58rem;
          }
          .ivl-chart-wrap {
            padding: 0.5rem 0.4rem 0.4rem;
          }
        }
      `}</style>

      <div className="ivl-header">
        <div className="ivl-group" role="group" aria-label="Cenários rápidos de inicialização">
          {PRESETS.map((preset) => {
            const isActive =
              preset.values.initScheme === initScheme &&
              preset.values.activation === activation &&
              preset.values.depth === depth &&
              Math.abs(preset.values.sigmaScale - sigmaScale) < 0.01 &&
              preset.values.residual === residual;
            return (
              <button
                key={preset.id}
                type="button"
                className="ivl-btn"
                data-active={isActive}
                aria-label={preset.ariaLabel}
                onClick={() => applyPreset(preset.values)}
              >
                {preset.label}
              </button>
            );
          })}
        </div>
        <button type="button" className="ivl-btn ivl-btn--reset" onClick={handleReset}>
          Resetar
        </button>
      </div>

      <div className="ivl-selectors">
        <div className="ivl-selector-block" role="group" aria-label="Esquema de inicialização">
          <span className="ivl-field-label">Inicialização:</span>
          {(
            [
              ['fixed', 'Fixa (0,25)'],
              ['glorot', 'Glorot'],
              ['he', 'He'],
            ] as const
          ).map(([id, label]) => (
            <button
              key={id}
              type="button"
              className="ivl-btn"
              data-active={initScheme === id}
              onClick={() => setInitScheme(id)}
            >
              {label}
            </button>
          ))}
        </div>

        <div className="ivl-selector-block" role="group" aria-label="Função de ativação">
          <span className="ivl-field-label">Ativação:</span>
          {(
            [
              ['relu', 'ReLU'],
              ['tanh', 'tanh'],
            ] as const
          ).map(([id, label]) => (
            <button
              key={id}
              type="button"
              className="ivl-btn"
              data-active={activation === id}
              onClick={() => setActivation(id)}
            >
              {label}
            </button>
          ))}
        </div>

        <div className="ivl-selector-block">
          <span className="ivl-field-label">Arquitetura:</span>
          <button
            type="button"
            className="ivl-btn"
            data-active={residual}
            aria-pressed={residual}
            onClick={() => setResidual((prev) => !prev)}
          >
            {residual ? 'Residual ligada (1/√L)' : 'MLP plano (sem atalho)'}
          </button>
        </div>
      </div>

      <div className="ivl-sliders">
        <div className="ivl-control">
          <div className="ivl-control-top">
            <label className="ivl-label" htmlFor={`${uid}-depth`}>
              Profundidade da rede (L)
            </label>
            <span className="ivl-pill">L = {depth} camadas</span>
          </div>
          <input
            id={`${uid}-depth`}
            className="ivl-range"
            type="range"
            min={2}
            max={30}
            step={1}
            value={depth}
            onChange={(e) => setDepth(Number(e.target.value))}
          />
        </div>

        <div className="ivl-control">
          <div className="ivl-control-top">
            <label className="ivl-label" htmlFor={`${uid}-sigma`}>
              Fator multiplicativo de escala (σ)
            </label>
            <span className="ivl-pill">×{formatPt(sigmaScale, 2)}</span>
          </div>
          <input
            id={`${uid}-sigma`}
            className="ivl-range"
            type="range"
            min={0.4}
            max={2.0}
            step={0.05}
            value={sigmaScale}
            onChange={(e) => setSigmaScale(Number(e.target.value))}
          />
        </div>
      </div>

      <div className="ivl-metrics" aria-live="polite">
        <div className="ivl-metric">
          <div className="ivl-metric-label">Razão das ativações (L / 0)</div>
          <div className="ivl-metric-value">{formatLogRatioPt(sim.actRatioLog10)}</div>
          <div className="ivl-metric-sub">
            log₁₀ = {formatPt(sim.actRatioLog10, 2)}
          </div>
        </div>

        <div className="ivl-metric">
          <div className="ivl-metric-label">Razão dos gradientes (1 / L)</div>
          <div className="ivl-metric-value">{formatLogRatioPt(sim.gradRatioLog10)}</div>
          <div className="ivl-metric-sub">
            log₁₀ = {formatPt(sim.gradRatioLog10, 2)}
          </div>
        </div>

        <div className="ivl-metric">
          <div className="ivl-metric-label">Diagnóstico dinâmico</div>
          <div>
            <span className="ivl-badge" data-status={sim.diagnosis.status}>
              {sim.diagnosis.title}
            </span>
          </div>
          <div className="ivl-metric-sub">{sim.diagnosis.detail}</div>
        </div>
      </div>

      <div className="ivl-chart-wrap">
        <div className="ivl-legend">
          <div className="ivl-legend-items">
            <span className="ivl-legend-item">
              <svg width="24" height="10" aria-hidden="true">
                <line x1="1" y1="5" x2="23" y2="5" stroke="var(--chart-1)" strokeWidth="2.4" />
                <circle cx="12" cy="5" r="2.7" fill="var(--chart-1)" />
              </svg>
              <span>
                Ativações Var(h<sup>(ℓ)</sup>)
              </span>
            </span>
            <span className="ivl-legend-item">
              <svg width="24" height="10" aria-hidden="true">
                <line
                  x1="1"
                  y1="5"
                  x2="23"
                  y2="5"
                  stroke="var(--chart-2)"
                  strokeWidth="2.4"
                  strokeDasharray="5 3"
                />
                <rect
                  x="9.5"
                  y="2.5"
                  width="5"
                  height="5"
                  transform="rotate(45 12 5)"
                  fill="var(--chart-2)"
                />
              </svg>
              <span>
                Gradientes Var(g<sup>(ℓ)</sup>)
              </span>
            </span>
          </div>
          <span className="ivl-sigma-tag">
            σ<sub>w</sub> = {schemeFormulaRhs} = {formatPt(sim.sigmaW, 3)}
          </span>
        </div>

        <svg
          className="ivl-svg"
          viewBox={`0 0 ${width} ${height}`}
          role="img"
          aria-label={`Propagação de variância em escala logarítmica para MLP de ${depth} camadas com inicialização ${initScheme}, ativação ${activation}${residual ? ' e conexões residuais' : ''}. Diagnóstico: ${sim.diagnosis.title}.`}
        >
          {/* Faixa de estabilidade [10^-1, 10^+1] */}
          <rect
            x={padLeft}
            y={toSvgY(1)}
            width={plotW}
            height={toSvgY(-1) - toSvgY(1)}
            fill="var(--ok)"
            fillOpacity={0.1}
          />
          <text x={padLeft + plotW - 6} y={toSvgY(1) - 4} textAnchor="end" className="ivl-zone-label">
            Faixa estável [10⁻¹, 10¹]
          </text>

          {/* Grade horizontal */}
          {yTicks.map((exp) => {
            const py = toSvgY(exp);
            const isUnity = exp === 0;
            return (
              <g key={`y-${exp}`}>
                <line
                  x1={padLeft}
                  y1={py}
                  x2={padLeft + plotW}
                  y2={py}
                  stroke={isUnity ? 'var(--border-strong)' : 'var(--line)'}
                  strokeWidth={isUnity ? 1.3 : 0.85}
                  strokeDasharray={isUnity ? undefined : '3 3'}
                />
                <text x={padLeft - 8} y={py + 4} textAnchor="end" className="ivl-axis-text">
                  10{formatSuperscript(exp)}
                </text>
              </g>
            );
          })}

          {/* Grade vertical */}
          {xTicks.map((layer) => {
            const px = toSvgX(layer);
            return (
              <g key={`x-${layer}`}>
                <line
                  x1={px}
                  y1={padTop}
                  x2={px}
                  y2={padTop + plotH}
                  stroke="var(--line)"
                  strokeWidth={0.85}
                  strokeDasharray="3 3"
                />
                <text x={px} y={padTop + plotH + 17} textAnchor="middle" className="ivl-axis-text">
                  {layer}
                </text>
              </g>
            );
          })}

          {/* Moldura */}
          <rect
            x={padLeft}
            y={padTop}
            width={plotW}
            height={plotH}
            fill="none"
            stroke="var(--border-strong)"
            strokeWidth={1.1}
          />

          {/* Rótulos dos eixos */}
          <text x={padLeft + plotW / 2} y={height - 6} textAnchor="middle" className="ivl-axis-title">
            Camada{' '}
            <tspan fontFamily="var(--font-serif, 'Source Serif 4', Georgia, serif)" fontStyle="italic">
              ℓ
            </tspan>{' '}
            (largura m = {WIDTH}, lote B = {BATCH})
          </text>
          <text
            x={16}
            y={padTop + plotH / 2}
            textAnchor="middle"
            transform={`rotate(-90 16 ${padTop + plotH / 2})`}
            className="ivl-axis-title"
          >
            Variância (escala log₁₀)
          </text>

          {/* Curva de ativações */}
          <path
            d={actPath}
            fill="none"
            stroke="var(--chart-1)"
            strokeWidth={2.5}
            strokeLinejoin="round"
            strokeLinecap="round"
          />

          {/* Curva de gradientes */}
          <path
            d={gradPath}
            fill="none"
            stroke="var(--chart-2)"
            strokeWidth={2.5}
            strokeDasharray="6 4"
            strokeLinejoin="round"
            strokeLinecap="round"
          />

          {/* Marcadores de ativações */}
          {sim.logActVars.map((lv, idx) => (
            <circle
              key={`a-${idx}`}
              cx={toSvgX(idx)}
              cy={toSvgY(lv)}
              r={depth <= 16 ? 3.2 : 2.5}
              fill="var(--paper)"
              stroke="var(--chart-1)"
              strokeWidth={1.8}
            />
          ))}

          {/* Marcadores losangulares de gradientes */}
          {sim.logGradVars.slice(1).map((lv, idx) => {
            const cx = toSvgX(idx + 1);
            const cy = toSvgY(lv);
            const s = depth <= 16 ? 3.2 : 2.5;
            return (
              <polygon
                key={`g-${idx + 1}`}
                points={`${cx},${cy - s} ${cx + s},${cy} ${cx},${cy + s} ${cx - s},${cy}`}
                fill="var(--paper)"
                stroke="var(--chart-2)"
                strokeWidth={1.6}
              />
            );
          })}
        </svg>

        <div className="ivl-footnote">
          Simulação direta em MLP real ({WIDTH} neurônios por camada, {BATCH} amostras i.i.d. com
          variância inicial 1,0).
          {clippedAny
            ? ' Valores fora de [10⁻¹⁰, 10¹⁰] foram limitados visualmente às bordas do eixo.'
            : ' Eixo Y limitado com segurança em [10⁻¹⁰, 10¹⁰].'}
        </div>
      </div>
    </div>
  );
}

export const initVarianceLabWidget: WidgetDefinition<InitVarianceProps> = {
  id: 'init-variance-lab',
  bookSlug: 'fundamentos-dl-mlp',
  kind: 'interactive_lab',
  title: 'Propagação de variâncias e inicialização (Glorot, He e Residuais)',
  propsSchema: initVariancePropsSchema,
  defaultProps: INIT_VARIANCE_DEFAULT_PROPS,
  Component: InitVarianceLabComponent,
};

export default initVarianceLabWidget;

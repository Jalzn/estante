import { useEffect, useId, useMemo, useState } from 'react';
import { z } from 'zod';
import type { WidgetDefinition } from '../types';

export const doubleDescentPropsSchema = z
  .object({
    nSamples: z.number().int().min(12).max(30).default(20),
    noiseStd: z.number().min(0).max(0.5).default(0.18),
    ridgeLambda: z.number().min(0).max(1.0).default(0.0001),
  })
  .strict();

export type DoubleDescentProps = z.infer<typeof doubleDescentPropsSchema>;

export const DOUBLE_DESCENT_DEFAULT_PROPS: DoubleDescentProps = {
  nSamples: 20,
  noiseStd: 0.18,
  ridgeLambda: 0.0001,
};

const MAX_WIDTH = 120;
const N_TEST = 80;
const LOG_MSE_MIN = -4.5;
const LOG_MSE_MAX = 2.0;

// PRNG determinístico (Mulberry32)
function createRng(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

interface RandomFeature {
  w0: number;
  w1: number;
  w2: number;
  w3: number;
  w4: number;
  b: number;
}

const BANK_SEEDS = [101, 202, 303, 404] as const;

// Pré-gera 4 bancos determinísticos de características aleatórias ReLU (média esperada sem ruído de sorteio único)
const FEATURE_BANKS: RandomFeature[][] = BANK_SEEDS.map((seed) => {
  const rng = createRng(seed);
  const gauss = () => {
    const u1 = Math.max(1e-12, rng());
    const u2 = rng();
    return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  };
  const bank: RandomFeature[] = [];
  for (let j = 0; j < MAX_WIDTH; j += 1) {
    bank.push({
      w0: gauss() * 2.5,
      w1: gauss() * 2.5,
      w2: gauss() * 2.5,
      w3: gauss() * 2.0,
      w4: gauss() * 2.0,
      b: gauss() * 1.2,
    });
  }
  return bank;
});

function evalRawFeature(f: RandomFeature, x: number): number {
  const px = Math.PI * x;
  const z =
    f.w0 * x +
    f.w1 * Math.cos(px) +
    f.w2 * Math.sin(px) +
    f.w3 * Math.cos(2 * px) +
    f.w4 * Math.sin(2 * px) +
    f.b;
  return z > 0 ? z : 0;
}

// Pré-gera ruído padrão determinístico para até 30 pontos de treino
const BASE_NOISE: number[] = (() => {
  const rng = createRng(135792468);
  const arr: number[] = [];
  for (let i = 0; i < 30; i += 2) {
    const u1 = Math.max(1e-12, rng());
    const u2 = rng();
    const r = Math.sqrt(-2 * Math.log(u1));
    arr.push(r * Math.cos(2 * Math.PI * u2), r * Math.sin(2 * Math.PI * u2));
  }
  return arr;
})();

// Grade de teste fixa (80 pontos em [-0,96, 0,96])
const TEST_GRID: { x: number[]; yTrue: number[] } = (() => {
  const x: number[] = [];
  const yTrue: number[] = [];
  for (let i = 0; i < N_TEST; i += 1) {
    const xi = -0.96 + (1.92 * i) / (N_TEST - 1);
    x.push(xi);
    yTrue.push(Math.sin(Math.PI * xi));
  }
  return { x, yTrue };
})();

/**
 * Resolve A x = b (A simétrica / geral k x k) por eliminação gaussiana com pivoteamento parcial.
 */
function solveLinearSystem(A: Float64Array, b: Float64Array, k: number): Float64Array {
  const M = new Float64Array(A);
  const rhs = new Float64Array(b);

  for (let col = 0; col < k; col += 1) {
    // Pivoteamento parcial
    let pivotRow = col;
    let pivotAbs = Math.abs(M[col * k + col]);
    for (let r = col + 1; r < k; r += 1) {
      const valAbs = Math.abs(M[r * k + col]);
      if (valAbs > pivotAbs) {
        pivotAbs = valAbs;
        pivotRow = r;
      }
    }

    if (pivotRow !== col) {
      for (let c = col; c < k; c += 1) {
        const tmp = M[col * k + c];
        M[col * k + c] = M[pivotRow * k + c];
        M[pivotRow * k + c] = tmp;
      }
      const tmpB = rhs[col];
      rhs[col] = rhs[pivotRow];
      rhs[pivotRow] = tmpB;
    }

    const diag = M[col * k + col];
    const safeDiag = Math.abs(diag) < 1e-14 ? (diag >= 0 ? 1e-14 : -1e-14) : diag;

    for (let r = col + 1; r < k; r += 1) {
      const factor = M[r * k + col] / safeDiag;
      if (factor === 0) continue;
      for (let c = col + 1; c < k; c += 1) {
        M[r * k + c] -= factor * M[col * k + c];
      }
      rhs[r] -= factor * rhs[col];
    }
  }

  // Substituição regressiva
  const sol = new Float64Array(k);
  for (let r = k - 1; r >= 0; r -= 1) {
    let sum = rhs[r];
    for (let c = r + 1; c < k; c += 1) {
      sum -= M[r * k + c] * sol[c];
    }
    const diag = M[r * k + r];
    const safeDiag = Math.abs(diag) < 1e-14 ? (diag >= 0 ? 1e-14 : -1e-14) : diag;
    sol[r] = sum / safeDiag;
  }

  return sol;
}

export interface DoubleDescentPoint {
  m: number;
  trainMse: number;
  testMse: number;
  weightNorm: number;
}

export interface DoubleDescentSimulation {
  points: DoubleDescentPoint[];
  bestClassical: DoubleDescentPoint;
  peakPoint: DoubleDescentPoint;
  overparamPoint: DoubleDescentPoint;
  maxNorm: number;
}

function buildWidthGrid(n: number): number[] {
  const set = new Set<number>();
  for (let m = 2; m < Math.max(4, n - 4); m += 2) {
    set.add(m);
  }
  for (let m = Math.max(2, n - 4); m <= Math.min(MAX_WIDTH, n + 6); m += 1) {
    set.add(m);
  }
  const extraSteps = [n + 10, n + 15, n + 22, n + 30, n + 42, n + 56, n + 72, 90, 105, MAX_WIDTH];
  for (const m of extraSteps) {
    if (m > n + 6 && m <= MAX_WIDTH) {
      set.add(m);
    }
  }
  return Array.from(set).sort((a, b) => a - b);
}

// Pré-calcula as ativações brutas ReLU no conjunto de teste para os 4 bancos (uma única vez)
const RAW_TEST_PHI_BANKS: Float64Array[] = FEATURE_BANKS.map((bank) => {
  const mat = new Float64Array(N_TEST * MAX_WIDTH);
  for (let i = 0; i < N_TEST; i += 1) {
    const xi = TEST_GRID.x[i];
    const rowOff = i * MAX_WIDTH;
    for (let j = 0; j < MAX_WIDTH; j += 1) {
      mat[rowOff + j] = evalRawFeature(bank[j], xi);
    }
  }
  return mat;
});

export function simulateDoubleDescent(params: DoubleDescentProps): DoubleDescentSimulation {
  const n = Math.max(12, Math.min(30, Math.round(params.nSamples)));
  const noiseStd = Math.max(0, Math.min(0.5, params.noiseStd));
  const lambdaEff = Math.max(1e-10, params.ridgeLambda);

  // Gera pontos de treino determinísticos em [-0,94, 0,94]
  const trainX = new Float64Array(n);
  const trainY = new Float64Array(n);
  for (let i = 0; i < n; i += 1) {
    const xi = -0.94 + (1.88 * i) / (n - 1);
    trainX[i] = xi;
    trainY[i] = Math.sin(Math.PI * xi) + noiseStd * BASE_NOISE[i];
  }

  // Pré-calcula ativações brutas ReLU para os n pontos de treino em cada banco
  const rawTrainPhiBanks: Float64Array[] = FEATURE_BANKS.map((bank) => {
    const mat = new Float64Array(n * MAX_WIDTH);
    for (let i = 0; i < n; i += 1) {
      const xi = trainX[i];
      const rowOff = i * MAX_WIDTH;
      for (let j = 0; j < MAX_WIDTH; j += 1) {
        mat[rowOff + j] = evalRawFeature(bank[j], xi);
      }
    }
    return mat;
  });

  const widths = buildWidthGrid(n);
  const points: DoubleDescentPoint[] = [];
  const numBanks = FEATURE_BANKS.length;

  for (const m of widths) {
    const invSqrtM = 1 / Math.sqrt(m);
    const invM = 1 / m;
    let trainMseAcc = 0;
    let testMseAcc = 0;
    let weightNormAcc = 0;

    for (let bIdx = 0; bIdx < numBanks; bIdx += 1) {
      const rawTrainPhi = rawTrainPhiBanks[bIdx];
      const rawTestPhi = RAW_TEST_PHI_BANKS[bIdx];
      let w: Float64Array;

      if (m <= n) {
        // Forma primal: (Phi^T Phi + lambda I_m) w = Phi^T y
        const A = new Float64Array(m * m);
        const rhs = new Float64Array(m);

        for (let j = 0; j < m; j += 1) {
          let bAcc = 0;
          for (let i = 0; i < n; i += 1) {
            bAcc += rawTrainPhi[i * MAX_WIDTH + j] * trainY[i];
          }
          rhs[j] = bAcc * invSqrtM;

          for (let k = j; k < m; k += 1) {
            let sum = 0;
            for (let i = 0; i < n; i += 1) {
              const rOff = i * MAX_WIDTH;
              sum += rawTrainPhi[rOff + j] * rawTrainPhi[rOff + k];
            }
            const val = sum * invM + (j === k ? lambdaEff : 0);
            A[j * m + k] = val;
            A[k * m + j] = val;
          }
        }

        w = solveLinearSystem(A, rhs, m);
      } else {
        // Forma dual / Woodbury: (Phi Phi^T + lambda I_n) alpha = y, w = Phi^T alpha
        const K = new Float64Array(n * n);
        for (let i = 0; i < n; i += 1) {
          const offI = i * MAX_WIDTH;
          for (let r = i; r < n; r += 1) {
            const offR = r * MAX_WIDTH;
            let dot = 0;
            for (let j = 0; j < m; j += 1) {
              dot += rawTrainPhi[offI + j] * rawTrainPhi[offR + j];
            }
            const val = dot * invM + (i === r ? lambdaEff : 0);
            K[i * n + r] = val;
            K[r * n + i] = val;
          }
        }

        const alpha = solveLinearSystem(K, trainY, n);
        w = new Float64Array(m);
        for (let j = 0; j < m; j += 1) {
          let acc = 0;
          for (let i = 0; i < n; i += 1) {
            acc += rawTrainPhi[i * MAX_WIDTH + j] * alpha[i];
          }
          w[j] = acc * invSqrtM;
        }
      }

      // Erro de treino MSE
      let trainErrSq = 0;
      for (let i = 0; i < n; i += 1) {
        const rOff = i * MAX_WIDTH;
        let pred = 0;
        for (let j = 0; j < m; j += 1) {
          pred += rawTrainPhi[rOff + j] * w[j];
        }
        pred *= invSqrtM;
        const diff = pred - trainY[i];
        trainErrSq += diff * diff;
      }
      trainMseAcc += trainErrSq / n;

      // Erro de teste MSE (risco em excesso sobre f(x) = sin(pi x))
      let testErrSq = 0;
      for (let i = 0; i < N_TEST; i += 1) {
        const rOff = i * MAX_WIDTH;
        let pred = 0;
        for (let j = 0; j < m; j += 1) {
          pred += rawTestPhi[rOff + j] * w[j];
        }
        pred *= invSqrtM;
        const diff = pred - TEST_GRID.yTrue[i];
        testErrSq += diff * diff;
      }
      testMseAcc += testErrSq / N_TEST;

      // Norma L2 dos pesos ||w||_2
      let normSq = 0;
      for (let j = 0; j < m; j += 1) {
        normSq += w[j] * w[j];
      }
      weightNormAcc += Math.sqrt(normSq);
    }

    points.push({
      m,
      trainMse: trainMseAcc / numBanks,
      testMse: testMseAcc / numBanks,
      weightNorm: weightNormAcc / numBanks,
    });
  }

  // Estatísticas resumidas
  const classicalPoints = points.filter((p) => p.m <= n - 3);
  const bestClassical = classicalPoints.reduce(
    (best, curr) => (curr.testMse < best.testMse ? curr : best),
    classicalPoints[0] ?? points[0],
  );

  const nearThreshold = points.filter((p) => p.m >= n - 2 && p.m <= n + 4);
  const peakPoint = nearThreshold.reduce(
    (worst, curr) => (curr.testMse > worst.testMse ? curr : worst),
    nearThreshold[0] ?? points[0],
  );

  const overparamPoint = points[points.length - 1];
  const maxNorm = points.reduce((acc, p) => Math.max(acc, p.weightNorm), 1e-6);

  return {
    points,
    bestClassical,
    peakPoint,
    overparamPoint,
    maxNorm,
  };
}

function formatPt(value: number, digits = 3): string {
  const safe = Math.abs(value) < 1e-12 ? 0 : value;
  return safe.toFixed(digits).replace('.', ',');
}

function formatMsePt(value: number): string {
  if (!Number.isFinite(value)) return '∞';
  if (value < 1e-4 && value > 0) {
    return value.toExponential(1).replace('.', ',').replace('e', '×10^');
  }
  if (value >= 100) {
    return formatPt(value, 1);
  }
  if (value >= 10) {
    return formatPt(value, 2);
  }
  return formatPt(value, 3);
}

function formatLambdaPt(lambda: number): string {
  if (lambda <= 0) return '0';
  if (lambda >= 0.01) return formatPt(lambda, 3);
  const exp = Math.round(Math.log10(lambda));
  const mantissa = lambda / Math.pow(10, exp);
  if (Math.abs(mantissa - 1) < 0.08) {
    return `10${formatSuperscript(exp)}`;
  }
  return `${formatPt(mantissa, 1)}×10${formatSuperscript(exp)}`;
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

function lambdaToLogSlider(lambda: number): number {
  if (lambda <= 1e-6) return -6;
  return Math.max(-6, Math.min(0, Math.log10(lambda)));
}

const PRESETS: {
  id: string;
  label: string;
  ariaLabel: string;
  values: DoubleDescentProps;
}[] = [
  {
    id: 'classic-dd',
    label: 'Double descent clássico (λ = 10⁻⁵)',
    ariaLabel: 'Preset double descent clássico com lambda 10 elevado a menos 5 e ruído 0,18',
    values: { nSamples: 20, noiseStd: 0.18, ridgeLambda: 1e-5 },
  },
  {
    id: 'noiseless',
    label: 'Sem ruído (σε = 0)',
    ariaLabel: 'Preset sem ruído nos dados de treino',
    values: { nSamples: 20, noiseStd: 0, ridgeLambda: 1e-5 },
  },
  {
    id: 'ridge-strong',
    label: 'Regularização L₂ forte (λ = 0,05)',
    ariaLabel: 'Preset com regularização L2 forte igual a 0,05 amortecendo o pico de interpolação',
    values: { nSamples: 20, noiseStd: 0.18, ridgeLambda: 0.05 },
  },
];

function DoubleDescentLabComponent(props: DoubleDescentProps) {
  const uid = useId();
  const clipErrId = `${uid}-clip-err`;
  const clipNormId = `${uid}-clip-norm`;

  const [nSamples, setNSamples] = useState<number>(props.nSamples);
  const [noiseStd, setNoiseStd] = useState<number>(props.noiseStd);
  const [ridgeLambda, setRidgeLambda] = useState<number>(props.ridgeLambda);

  useEffect(() => {
    setNSamples(props.nSamples);
  }, [props.nSamples]);

  useEffect(() => {
    setNoiseStd(props.noiseStd);
  }, [props.noiseStd]);

  useEffect(() => {
    setRidgeLambda(props.ridgeLambda);
  }, [props.ridgeLambda]);

  const sim = useMemo(
    () => simulateDoubleDescent({ nSamples, noiseStd, ridgeLambda }),
    [nSamples, noiseStd, ridgeLambda],
  );

  const handleReset = () => {
    setNSamples(props.nSamples);
    setNoiseStd(props.noiseStd);
    setRidgeLambda(props.ridgeLambda);
  };

  const applyPreset = (values: DoubleDescentProps) => {
    setNSamples(values.nSamples);
    setNoiseStd(values.noiseStd);
    setRidgeLambda(values.ridgeLambda);
  };

  // Geometria compartilhada dos 2 gráficos alinhados pelo eixo X (m em [2, 120])
  const width = 680;
  const padLeft = 60;
  const padRight = 22;
  const plotW = width - padLeft - padRight;

  const errH = 248;
  const errPadT = 26;
  const errPadB = 34;
  const errPlotH = errH - errPadT - errPadB;

  const normH = 148;
  const normPadT = 20;
  const normPadB = 38;
  const normPlotH = normH - normPadT - normPadB;

  const toX = (m: number) => padLeft + ((m - 2) / (MAX_WIDTH - 2)) * plotW;

  const toErrY = (mse: number) => {
    const lv = Math.log10(Math.max(1e-6, mse));
    const c = Math.max(LOG_MSE_MIN, Math.min(LOG_MSE_MAX, lv));
    return errPadT + ((LOG_MSE_MAX - c) / (LOG_MSE_MAX - LOG_MSE_MIN)) * errPlotH;
  };

  const normLogBounds = useMemo(() => {
    const maxLog = Math.min(3.5, Math.max(1.2, Math.ceil(Math.log10(Math.max(1, sim.maxNorm)) + 0.25)));
    return { min: -0.5, max: maxLog };
  }, [sim.maxNorm]);

  const toNormY = (normVal: number) => {
    const lv = Math.log10(Math.max(1e-3, normVal));
    const c = Math.max(normLogBounds.min, Math.min(normLogBounds.max, lv));
    return (
      normPadT + ((normLogBounds.max - c) / (normLogBounds.max - normLogBounds.min)) * normPlotH
    );
  };

  const testPath = useMemo(() => {
    return sim.points
      .map((p, idx) => `${idx === 0 ? 'M' : 'L'}${toX(p.m).toFixed(2)},${toErrY(p.testMse).toFixed(2)}`)
      .join(' ');
  }, [sim.points]);

  const trainPath = useMemo(() => {
    return sim.points
      .map(
        (p, idx) => `${idx === 0 ? 'M' : 'L'}${toX(p.m).toFixed(2)},${toErrY(p.trainMse).toFixed(2)}`,
      )
      .join(' ');
  }, [sim.points]);

  const normPath = useMemo(() => {
    return sim.points
      .map(
        (p, idx) =>
          `${idx === 0 ? 'M' : 'L'}${toX(p.m).toFixed(2)},${toNormY(p.weightNorm).toFixed(2)}`,
      )
      .join(' ');
  }, [sim.points, normLogBounds]);

  const thresholdX = toX(nSamples);
  const xTicks = [2, 20, 40, 60, 80, 100, 120];
  const errYTicks = [-4, -3, -2, -1, 0, 1, 2];
  const normYTicks = useMemo(() => {
    const arr: number[] = [];
    for (let e = 0; e <= Math.floor(normLogBounds.max); e += 1) {
      arr.push(e);
    }
    return arr;
  }, [normLogBounds]);

  const logLambdaSlider = lambdaToLogSlider(ridgeLambda);

  return (
    <div
      className="ddl-root"
      role="region"
      aria-label="Laboratório interativo de double descent em regressão de características aleatórias ReLU"
    >
      <style>{`
        .ddl-root {
          background: transparent;
          color: var(--ink);
          font-family: var(--font-sans, 'DM Sans', system-ui, -apple-system, sans-serif);
          font-variant-numeric: tabular-nums;
          box-sizing: border-box;
          width: 100%;
          max-width: 100%;
          overflow-x: clip;
        }
        .ddl-header {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 0.5rem;
          padding-bottom: 0.65rem;
          border-bottom: 1px solid var(--line);
        }
        .ddl-group {
          display: flex;
          flex-wrap: wrap;
          gap: 0.35rem;
          align-items: center;
        }
        .ddl-btn {
          min-height: 36px;
          padding: 0.28rem 0.62rem;
          border-radius: 6px;
          border: 1px solid var(--line);
          background: transparent;
          color: var(--ink);
          font-family: var(--font-sans, 'DM Sans', system-ui, -apple-system, sans-serif);
          font-size: 0.77rem;
          font-weight: 500;
          white-space: nowrap;
          cursor: pointer;
          transition: background-color 140ms ease, border-color 140ms ease, color 140ms ease;
        }
        .ddl-btn--reset {
          color: var(--muted);
        }
        .ddl-btn:hover {
          background: var(--accent-soft);
          border-color: var(--accent);
        }
        .ddl-btn[data-active="true"] {
          background: var(--accent);
          color: var(--accent-ink, var(--paper));
          border-color: var(--accent);
        }
        .ddl-btn:focus-visible,
        .ddl-range:focus-visible {
          outline: 2px solid var(--focus-ring);
          outline-offset: 2px;
        }
        .ddl-sliders {
          display: grid;
          grid-template-columns: repeat(3, minmax(0, 1fr));
          gap: 0.7rem 1.15rem;
          padding: 0.7rem 0;
          border-bottom: 1px solid var(--line);
        }
        .ddl-control {
          min-width: 0;
        }
        .ddl-control-top {
          display: flex;
          justify-content: space-between;
          align-items: baseline;
          gap: 0.4rem;
          margin-bottom: 0.22rem;
        }
        .ddl-label {
          font-size: 0.79rem;
          font-weight: 600;
          color: var(--ink);
        }
        .ddl-pill {
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-size: 0.76rem;
          font-weight: 600;
          color: var(--accent);
          background: var(--accent-soft);
          padding: 0.06rem 0.42rem;
          border-radius: 999px;
          white-space: nowrap;
        }
        .ddl-range {
          width: 100%;
          accent-color: var(--accent);
          cursor: pointer;
          margin: 0;
          height: 24px;
          display: block;
        }
        .ddl-metrics {
          display: grid;
          grid-template-columns: repeat(4, minmax(0, 1fr));
          padding: 0.65rem 0;
          border-bottom: 1px solid var(--line);
        }
        .ddl-metric {
          padding: 0 0.7rem;
          min-width: 0;
        }
        .ddl-metric:first-child {
          padding-left: 0;
        }
        .ddl-metric:last-child {
          padding-right: 0;
        }
        .ddl-metric + .ddl-metric {
          border-left: 1px solid var(--line);
        }
        .ddl-metric-label {
          font-size: 0.71rem;
          font-weight: 500;
          color: var(--muted);
          margin-bottom: 0.14rem;
          line-height: 1.25;
        }
        .ddl-metric-value {
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-size: 0.94rem;
          font-weight: 700;
          color: var(--ink);
          line-height: 1.25;
        }
        .ddl-metric-value--warn {
          color: var(--warn);
        }
        .ddl-metric-value--ok {
          color: var(--ok);
        }
        .ddl-metric-sub {
          font-size: 0.7rem;
          color: var(--muted);
          margin-top: 0.14rem;
          line-height: 1.25;
        }
        .ddl-chart-wrap {
          margin-top: 0.75rem;
          background: var(--surface);
          border: 1px solid var(--line);
          border-radius: 8px;
          padding: 0.65rem 0.7rem 0.5rem;
        }
        .ddl-legend {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 0.4rem 0.9rem;
          margin-bottom: 0.35rem;
          font-size: 0.75rem;
          color: var(--muted);
        }
        .ddl-legend-items {
          display: flex;
          flex-wrap: wrap;
          gap: 0.4rem 0.85rem;
          align-items: center;
        }
        .ddl-legend-item {
          display: inline-flex;
          align-items: center;
          gap: 0.35rem;
          white-space: nowrap;
        }
        .ddl-svg {
          width: 100%;
          height: auto;
          display: block;
        }
        .ddl-svg + .ddl-svg {
          margin-top: 0.35rem;
          border-top: 1px dashed var(--line);
          padding-top: 0.25rem;
        }
        .ddl-axis-text {
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-size: 10.5px;
          fill: var(--muted);
        }
        .ddl-axis-title {
          font-family: var(--font-sans, 'DM Sans', system-ui, sans-serif);
          font-size: 11px;
          font-weight: 600;
          fill: var(--muted);
        }
        .ddl-zone-tag {
          font-family: var(--font-sans, 'DM Sans', system-ui, sans-serif);
          font-size: 10.5px;
          font-weight: 600;
          fill: var(--muted);
        }
        .ddl-thresh-tag {
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-size: 10.5px;
          font-weight: 700;
          fill: var(--warn);
        }
        .ddl-footnote {
          margin-top: 0.45rem;
          font-size: 0.74rem;
          color: var(--muted);
          line-height: 1.45;
        }
        @media (max-width: 700px) {
          .ddl-sliders {
            grid-template-columns: 1fr;
            gap: 0.55rem;
          }
          .ddl-metrics {
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 0.6rem 0;
          }
          .ddl-metric:nth-child(3) {
            padding-left: 0;
            border-left: none;
          }
          .ddl-metric:nth-child(3),
          .ddl-metric:nth-child(4) {
            padding-top: 0.55rem;
            border-top: 1px solid var(--line);
          }
        }
        @media (max-width: 480px) {
          .ddl-btn {
            min-height: 40px;
            padding: 0.35rem 0.55rem;
          }
          .ddl-chart-wrap {
            padding: 0.5rem 0.35rem 0.4rem;
          }
        }
      `}</style>

      <div className="ddl-header">
        <div className="ddl-group" role="group" aria-label="Cenários rápidos de double descent">
          {PRESETS.map((preset) => {
            const isActive =
              preset.values.nSamples === nSamples &&
              Math.abs(preset.values.noiseStd - noiseStd) < 0.005 &&
              Math.abs(preset.values.ridgeLambda - ridgeLambda) <=
                Math.max(1e-6, preset.values.ridgeLambda * 0.2);
            return (
              <button
                key={preset.id}
                type="button"
                className="ddl-btn"
                data-active={isActive}
                aria-label={preset.ariaLabel}
                onClick={() => applyPreset(preset.values)}
              >
                {preset.label}
              </button>
            );
          })}
        </div>
        <button type="button" className="ddl-btn ddl-btn--reset" onClick={handleReset}>
          Resetar
        </button>
      </div>

      <div className="ddl-sliders">
        <div className="ddl-control">
          <div className="ddl-control-top">
            <label className="ddl-label" htmlFor={`${uid}-nsamples`}>
              Amostras de treino (n)
            </label>
            <span className="ddl-pill">n = {nSamples}</span>
          </div>
          <input
            id={`${uid}-nsamples`}
            className="ddl-range"
            type="range"
            min={12}
            max={30}
            step={1}
            value={nSamples}
            onChange={(e) => setNSamples(Number(e.target.value))}
          />
        </div>

        <div className="ddl-control">
          <div className="ddl-control-top">
            <label className="ddl-label" htmlFor={`${uid}-noise`}>
              Ruído nos rótulos (σε)
            </label>
            <span className="ddl-pill">σε = {formatPt(noiseStd, 2)}</span>
          </div>
          <input
            id={`${uid}-noise`}
            className="ddl-range"
            type="range"
            min={0}
            max={0.5}
            step={0.02}
            value={noiseStd}
            onChange={(e) => setNoiseStd(Number(e.target.value))}
          />
        </div>

        <div className="ddl-control">
          <div className="ddl-control-top">
            <label className="ddl-label" htmlFor={`${uid}-lambda`}>
              Regularização ridge (log₁₀ λ)
            </label>
            <span className="ddl-pill">λ = {formatLambdaPt(ridgeLambda)}</span>
          </div>
          <input
            id={`${uid}-lambda`}
            className="ddl-range"
            type="range"
            min={-6}
            max={0}
            step={0.2}
            value={logLambdaSlider}
            onChange={(e) => setRidgeLambda(Math.pow(10, Number(e.target.value)))}
          />
        </div>
      </div>

      <div className="ddl-metrics" aria-live="polite">
        <div className="ddl-metric">
          <div className="ddl-metric-label">Melhor clássico (m &lt; n)</div>
          <div className="ddl-metric-value">{formatMsePt(sim.bestClassical.testMse)}</div>
          <div className="ddl-metric-sub">em m = {sim.bestClassical.m}</div>
        </div>

        <div className="ddl-metric">
          <div className="ddl-metric-label">Pico de interpolação (m ≈ n)</div>
          <div className="ddl-metric-value ddl-metric-value--warn">
            {formatMsePt(sim.peakPoint.testMse)}
          </div>
          <div className="ddl-metric-sub">em m = {sim.peakPoint.m}</div>
        </div>

        <div className="ddl-metric">
          <div className="ddl-metric-label">Superparametrizado (m = {MAX_WIDTH})</div>
          <div className="ddl-metric-value ddl-metric-value--ok">
            {formatMsePt(sim.overparamPoint.testMse)}
          </div>
          <div className="ddl-metric-sub">
            norma ‖w‖₂ = {formatPt(sim.overparamPoint.weightNorm, 2)}
          </div>
        </div>

        <div className="ddl-metric">
          <div className="ddl-metric-label">Pico de norma ‖w‖₂</div>
          <div className="ddl-metric-value">{formatMsePt(sim.peakPoint.weightNorm)}</div>
          <div className="ddl-metric-sub">explosão perto de m = n</div>
        </div>
      </div>

      <div className="ddl-chart-wrap">
        <div className="ddl-legend">
          <div className="ddl-legend-items">
            <span className="ddl-legend-item">
              <svg width="24" height="10" aria-hidden="true">
                <line x1="1" y1="5" x2="23" y2="5" stroke="var(--chart-2)" strokeWidth="2.5" />
                <circle cx="12" cy="5" r="2.6" fill="var(--chart-2)" />
              </svg>
              <span>MSE de teste</span>
            </span>
            <span className="ddl-legend-item">
              <svg width="24" height="10" aria-hidden="true">
                <line
                  x1="1"
                  y1="5"
                  x2="23"
                  y2="5"
                  stroke="var(--chart-1)"
                  strokeWidth="2.2"
                  strokeDasharray="5 3"
                />
              </svg>
              <span>MSE de treino</span>
            </span>
            <span className="ddl-legend-item">
              <svg width="24" height="10" aria-hidden="true">
                <line x1="1" y1="5" x2="23" y2="5" stroke="var(--chart-3)" strokeWidth="2.2" />
              </svg>
              <span>Norma ‖w‖₂</span>
            </span>
            <span className="ddl-legend-item">
              <svg width="18" height="10" aria-hidden="true">
                <line
                  x1="9"
                  y1="1"
                  x2="9"
                  y2="9"
                  stroke="var(--warn)"
                  strokeWidth="2"
                  strokeDasharray="3 2"
                />
              </svg>
              <span>Limiar m = n</span>
            </span>
          </div>
        </div>

        {/* Gráfico 1: MSE de teste e treino */}
        <svg
          className="ddl-svg"
          viewBox={`0 0 ${width} ${errH}`}
          role="img"
          aria-label={`Curva de double descent com n = ${nSamples} amostras, ruído ${formatPt(noiseStd, 2)} e regularização ${formatLambdaPt(ridgeLambda)}. Pico de MSE de teste em m = ${sim.peakPoint.m} igual a ${formatMsePt(sim.peakPoint.testMse)}, caindo para ${formatMsePt(sim.overparamPoint.testMse)} em m = ${MAX_WIDTH}.`}
        >
          <defs>
            <clipPath id={clipErrId}>
              <rect x={padLeft} y={errPadT} width={plotW} height={errPlotH} />
            </clipPath>
          </defs>

          {/* Sombreamento do regime superparametrizado (m > n) */}
          <rect
            x={thresholdX}
            y={errPadT}
            width={Math.max(0, padLeft + plotW - thresholdX)}
            height={errPlotH}
            fill="var(--accent)"
            fillOpacity={0.05}
          />

          {/* Rótulos de regime */}
          <text
            x={padLeft + Math.max(4, (thresholdX - padLeft) / 2)}
            y={errPadT - 8}
            textAnchor="middle"
            className="ddl-zone-tag"
          >
            Clássico (m &lt; n)
          </text>
          <text
            x={thresholdX + (padLeft + plotW - thresholdX) / 2}
            y={errPadT - 8}
            textAnchor="middle"
            className="ddl-zone-tag"
          >
            Superparametrizado (m &gt; n)
          </text>

          {/* Grade horizontal log10 */}
          {errYTicks.map((exp) => {
            const py = toErrY(Math.pow(10, exp));
            return (
              <g key={`ey-${exp}`}>
                <line
                  x1={padLeft}
                  y1={py}
                  x2={padLeft + plotW}
                  y2={py}
                  stroke="var(--line)"
                  strokeWidth={0.85}
                  strokeDasharray="3 3"
                />
                <text x={padLeft - 8} y={py + 3.5} textAnchor="end" className="ddl-axis-text">
                  10{formatSuperscript(exp)}
                </text>
              </g>
            );
          })}

          {/* Grade vertical */}
          {xTicks.map((mt) => {
            const px = toX(mt);
            return (
              <line
                key={`ex-${mt}`}
                x1={px}
                y1={errPadT}
                x2={px}
                y2={errPadT + errPlotH}
                stroke="var(--line)"
                strokeWidth={0.85}
                strokeDasharray="3 3"
              />
            );
          })}

          {/* Linha vertical do limiar de interpolação m = n */}
          <line
            x1={thresholdX}
            y1={errPadT}
            x2={thresholdX}
            y2={errPadT + errPlotH}
            stroke="var(--warn)"
            strokeWidth={1.7}
            strokeDasharray="5 3"
          />
          <text
            x={thresholdX + 6}
            y={errPadT + 15}
            textAnchor="start"
            className="ddl-thresh-tag"
          >
            m = n = {nSamples}
          </text>

          {/* Curvas */}
          <g clipPath={`url(#${clipErrId})`}>
            <path
              d={trainPath}
              fill="none"
              stroke="var(--chart-1)"
              strokeWidth={2.2}
              strokeDasharray="6 4"
              strokeLinejoin="round"
            />
            <path
              d={testPath}
              fill="none"
              stroke="var(--chart-2)"
              strokeWidth={2.6}
              strokeLinejoin="round"
            />
            {/* Destaque no pico de interpolação */}
            <circle
              cx={toX(sim.peakPoint.m)}
              cy={toErrY(sim.peakPoint.testMse)}
              r={4.2}
              fill="var(--warn)"
              stroke="var(--paper)"
              strokeWidth={1.6}
            />
            {/* Destaque no regime superparametrizado */}
            <circle
              cx={toX(sim.overparamPoint.m)}
              cy={toErrY(sim.overparamPoint.testMse)}
              r={3.8}
              fill="var(--ok)"
              stroke="var(--paper)"
              strokeWidth={1.5}
            />
          </g>

          {/* Moldura e eixo Y */}
          <rect
            x={padLeft}
            y={errPadT}
            width={plotW}
            height={errPlotH}
            fill="none"
            stroke="var(--border-strong)"
            strokeWidth={1.1}
          />
          <text
            x={16}
            y={errPadT + errPlotH / 2}
            textAnchor="middle"
            transform={`rotate(-90 16 ${errPadT + errPlotH / 2})`}
            className="ddl-axis-title"
          >
            MSE (log₁₀)
          </text>
        </svg>

        {/* Gráfico 2: Norma dos pesos ||w||_2 alinhada no mesmo eixo m */}
        <svg
          className="ddl-svg"
          viewBox={`0 0 ${width} ${normH}`}
          role="img"
          aria-label={`Norma euclidiana dos pesos L2 em função da largura m, atingindo pico de ${formatMsePt(sim.peakPoint.weightNorm)} perto do limiar de interpolação m = ${nSamples}.`}
        >
          <defs>
            <clipPath id={clipNormId}>
              <rect x={padLeft} y={normPadT} width={plotW} height={normPlotH} />
            </clipPath>
          </defs>

          <rect
            x={thresholdX}
            y={normPadT}
            width={Math.max(0, padLeft + plotW - thresholdX)}
            height={normPlotH}
            fill="var(--accent)"
            fillOpacity={0.05}
          />

          {normYTicks.map((exp) => {
            const py = toNormY(Math.pow(10, exp));
            return (
              <g key={`ny-${exp}`}>
                <line
                  x1={padLeft}
                  y1={py}
                  x2={padLeft + plotW}
                  y2={py}
                  stroke="var(--line)"
                  strokeWidth={0.85}
                  strokeDasharray="3 3"
                />
                <text x={padLeft - 8} y={py + 3.5} textAnchor="end" className="ddl-axis-text">
                  10{formatSuperscript(exp)}
                </text>
              </g>
            );
          })}

          {xTicks.map((mt) => {
            const px = toX(mt);
            return (
              <g key={`nx-${mt}`}>
                <line
                  x1={px}
                  y1={normPadT}
                  x2={px}
                  y2={normPadT + normPlotH}
                  stroke="var(--line)"
                  strokeWidth={0.85}
                  strokeDasharray="3 3"
                />
                <text
                  x={px}
                  y={normPadT + normPlotH + 16}
                  textAnchor="middle"
                  className="ddl-axis-text"
                >
                  {mt}
                </text>
              </g>
            );
          })}

          <line
            x1={thresholdX}
            y1={normPadT}
            x2={thresholdX}
            y2={normPadT + normPlotH}
            stroke="var(--warn)"
            strokeWidth={1.7}
            strokeDasharray="5 3"
          />

          <g clipPath={`url(#${clipNormId})`}>
            <path
              d={normPath}
              fill="none"
              stroke="var(--chart-3)"
              strokeWidth={2.4}
              strokeLinejoin="round"
            />
          </g>

          <rect
            x={padLeft}
            y={normPadT}
            width={plotW}
            height={normPlotH}
            fill="none"
            stroke="var(--border-strong)"
            strokeWidth={1.1}
          />

          <text
            x={padLeft + plotW / 2}
            y={normH - 5}
            textAnchor="middle"
            className="ddl-axis-title"
          >
            Largura / número de features aleatórias ReLU (m)
          </text>
          <text
            x={16}
            y={normPadT + normPlotH / 2}
            textAnchor="middle"
            transform={`rotate(-90 16 ${normPadT + normPlotH / 2})`}
            className="ddl-axis-title"
          >
            ‖w‖₂ (log₁₀)
          </text>
        </svg>

        <div className="ddl-footnote">
          Regressão ridge exata com características aleatórias ReLU Φᵢⱼ = ReLU(wⱼᵀu(xᵢ) + bⱼ)/√m
          sobre y = sen(πx) + ε em [−1, 1] (média de 4 sorteios fixos; solução primal para m ≤ n e
          dual de norma mínima via Woodbury para m &gt; n).
        </div>
      </div>
    </div>
  );
}

export const doubleDescentLabWidget: WidgetDefinition<DoubleDescentProps> = {
  id: 'double-descent-lab',
  bookSlug: 'fundamentos-dl-mlp',
  kind: 'interactive_lab',
  title: 'Double descent em regressão de características aleatórias ReLU',
  propsSchema: doubleDescentPropsSchema,
  defaultProps: DOUBLE_DESCENT_DEFAULT_PROPS,
  Component: DoubleDescentLabComponent,
};

export default doubleDescentLabWidget;

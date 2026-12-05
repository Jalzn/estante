import { useEffect, useId, useMemo, useState } from 'react';
import { z } from 'zod';
import type { WidgetDefinition } from '../types';

export const qrStabilityPropsSchema = z
  .object({
    logEpsilon: z.number().finite().default(-6),
  })
  .strict();

export type QrStabilityProps = z.infer<typeof qrStabilityPropsSchema>;

export const QR_STABILITY_DEFAULT_PROPS: QrStabilityProps = {
  logEpsilon: -6,
};

type Mat = number[][];

export interface QrMethodResult {
  Q: Mat; // 4x3
  R: Mat; // 3x3
  qtq: Mat; // 3x3
  orthoError: number; // ||Q^T Q - I_3||_F
  reconError: number; // ||A - Q R||_F
}

export interface LauchliComparison {
  logEpsilon: number;
  epsilon: number;
  condApprox: number;
  cgs: QrMethodResult;
  mgs: QrMethodResult;
  householder: QrMethodResult;
}

const LOG_MIN = -8;
const LOG_MAX = -1;
const EPS_PRESETS: ReadonlyArray<{ logEps: number; label: string; ariaLabel: string }> = [
  { logEps: -1, label: '10⁻¹', ariaLabel: 'Épsilon igual a 10 elevado a menos 1' },
  { logEps: -4, label: '10⁻⁴', ariaLabel: 'Épsilon igual a 10 elevado a menos 4' },
  { logEps: -6, label: '10⁻⁶', ariaLabel: 'Épsilon igual a 10 elevado a menos 6' },
  { logEps: -7, label: '10⁻⁷', ariaLabel: 'Épsilon igual a 10 elevado a menos 7' },
  { logEps: -8, label: '10⁻⁸', ariaLabel: 'Épsilon igual a 10 elevado a menos 8' },
];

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

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function formatPt(value: number, digits = 2): string {
  if (!Number.isFinite(value)) return '—';
  const safe = Math.abs(value) < 1e-16 ? 0 : value;
  return safe.toFixed(digits).replace('.', ',').replace('-', '−');
}

function formatSciPt(value: number, digits = 2): string {
  if (!Number.isFinite(value)) return '—';
  const absVal = Math.abs(value);
  if (absVal === 0) return '0,00';
  if (absVal >= 1e-2 && absVal < 1e3) {
    return formatPt(value, digits);
  }
  const exp = Math.floor(Math.log10(absVal));
  const mant = value / Math.pow(10, exp);
  return `${mant.toFixed(digits).replace('.', ',').replace('-', '−')} × 10${toSuperscript(exp)}`;
}

function formatMatrixCell(value: number): string {
  const absVal = Math.abs(value);
  if (absVal < 1e-13) return '0,00';
  if (absVal < 1e-2) {
    const exp = Math.floor(Math.log10(absVal));
    const mant = value / Math.pow(10, exp);
    return `${mant.toFixed(1).replace('.', ',').replace('-', '−')}·10${toSuperscript(exp)}`;
  }
  return value.toFixed(3).replace('.', ',').replace('-', '−');
}

function buildLauchli(epsilon: number): Mat {
  return [
    [1, 1, 1],
    [epsilon, 0, 0],
    [0, epsilon, 0],
    [0, 0, epsilon],
  ];
}

function dot4(a: number[], b: number[]): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
}

function norm4(v: number[]): number {
  return Math.sqrt(dot4(v, v));
}

function computeErrors(A: Mat, Q: Mat, R: Mat): { qtq: Mat; orthoError: number; reconError: number } {
  // qtq = Q^T Q (3x3)
  const qtq: Mat = [
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
  ];
  let orthoSum = 0;
  for (let i = 0; i < 3; i += 1) {
    for (let j = 0; j < 3; j += 1) {
      let s = 0;
      for (let r = 0; r < 4; r += 1) {
        s += Q[r][i] * Q[r][j];
      }
      qtq[i][j] = s;
      const target = i === j ? 1 : 0;
      const diff = s - target;
      orthoSum += diff * diff;
    }
  }

  // reconError = ||A - Q R||_F
  let reconSum = 0;
  for (let r = 0; r < 4; r += 1) {
    for (let c = 0; c < 3; c += 1) {
      let qr = 0;
      for (let k = 0; k < 3; k += 1) {
        qr += Q[r][k] * R[k][c];
      }
      const diff = A[r][c] - qr;
      reconSum += diff * diff;
    }
  }

  return {
    qtq,
    orthoError: Math.sqrt(orthoSum),
    reconError: Math.sqrt(reconSum),
  };
}

/** Gram-Schmidt Clássico (CGS) em Float64 real */
export function qrClassicalGramSchmidt(A: Mat): QrMethodResult {
  const colsQ: number[][] = [];
  const R: Mat = [
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
  ];

  for (let j = 0; j < 3; j += 1) {
    const aj = [A[0][j], A[1][j], A[2][j], A[3][j]];
    const v = [...aj];
    // CGS projeta o vetor original a_j simultaneamente sobre q_0..q_{j-1}
    for (let i = 0; i < j; i += 1) {
      R[i][j] = dot4(colsQ[i], aj);
    }
    for (let i = 0; i < j; i += 1) {
      const rij = R[i][j];
      for (let r = 0; r < 4; r += 1) {
        v[r] -= rij * colsQ[i][r];
      }
    }
    const rjj = norm4(v);
    R[j][j] = rjj;
    colsQ.push(rjj > 0 ? v.map((val) => val / rjj) : [0, 0, 0, 0]);
  }

  const Q: Mat = [0, 1, 2, 3].map((r) => [colsQ[0][r], colsQ[1][r], colsQ[2][r]]);
  const { qtq, orthoError, reconError } = computeErrors(A, Q, R);
  return { Q, R, qtq, orthoError, reconError };
}

/** Gram-Schmidt Modificado (MGS) em Float64 real */
export function qrModifiedGramSchmidt(A: Mat): QrMethodResult {
  const colsQ: number[][] = [];
  const R: Mat = [
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
  ];

  for (let j = 0; j < 3; j += 1) {
    const v = [A[0][j], A[1][j], A[2][j], A[3][j]];
    // MGS atualiza v sequencialmente após cada projeção
    for (let i = 0; i < j; i += 1) {
      const rij = dot4(colsQ[i], v);
      R[i][j] = rij;
      for (let r = 0; r < 4; r += 1) {
        v[r] -= rij * colsQ[i][r];
      }
    }
    const rjj = norm4(v);
    R[j][j] = rjj;
    colsQ.push(rjj > 0 ? v.map((val) => val / rjj) : [0, 0, 0, 0]);
  }

  const Q: Mat = [0, 1, 2, 3].map((r) => [colsQ[0][r], colsQ[1][r], colsQ[2][r]]);
  const { qtq, orthoError, reconError } = computeErrors(A, Q, R);
  return { Q, R, qtq, orthoError, reconError };
}

/** QR por Reflexões de Householder em Float64 real */
export function qrHouseholder(A: Mat): QrMethodResult {
  const m = 4;
  const n = 3;
  const Rfull: Mat = A.map((row) => [...row]);
  const Qfull: Mat = [
    [1, 0, 0, 0],
    [0, 1, 0, 0],
    [0, 0, 1, 0],
    [0, 0, 0, 1],
  ];

  for (let k = 0; k < n; k += 1) {
    const x: number[] = [];
    for (let i = k; i < m; i += 1) {
      x.push(Rfull[i][k]);
    }
    let normSq = 0;
    for (let i = 0; i < x.length; i += 1) {
      normSq += x[i] * x[i];
    }
    const normX = Math.sqrt(normSq);
    if (normX === 0) continue;

    const sign = x[0] >= 0 ? 1 : -1;
    const v = [...x];
    v[0] = x[0] + sign * normX;
    let vNormSq = 0;
    for (let i = 0; i < v.length; i += 1) {
      vNormSq += v[i] * v[i];
    }
    if (vNormSq === 0) continue;
    const beta = 2 / vNormSq;

    // Aplica H_k à esquerda em Rfull[k..m-1, k..n-1]
    for (let j = k; j < n; j += 1) {
      let dot = 0;
      for (let i = 0; i < v.length; i += 1) {
        dot += v[i] * Rfull[k + i][j];
      }
      const factor = beta * dot;
      for (let i = 0; i < v.length; i += 1) {
        Rfull[k + i][j] -= factor * v[i];
      }
    }
    // Zera exatamente subdiagonal na coluna k
    for (let i = k + 1; i < m; i += 1) {
      Rfull[i][k] = 0;
    }

    // Acumula Qfull <- Qfull * H_k (pela direita em colunas k..m-1)
    for (let row = 0; row < m; row += 1) {
      let dot = 0;
      for (let i = 0; i < v.length; i += 1) {
        dot += Qfull[row][k + i] * v[i];
      }
      const factor = beta * dot;
      for (let i = 0; i < v.length; i += 1) {
        Qfull[row][k + i] -= factor * v[i];
      }
    }
  }

  const Q: Mat = [0, 1, 2, 3].map((r) => [Qfull[r][0], Qfull[r][1], Qfull[r][2]]);
  const R: Mat = [0, 1, 2].map((r) => [Rfull[r][0], Rfull[r][1], Rfull[r][2]]);
  const { qtq, orthoError, reconError } = computeErrors(A, Q, R);
  return { Q, R, qtq, orthoError, reconError };
}

export function evaluateLauchli(logEpsilon: number): LauchliComparison {
  const epsilon = Math.pow(10, logEpsilon);
  const A = buildLauchli(epsilon);
  const cgs = qrClassicalGramSchmidt(A);
  const mgs = qrModifiedGramSchmidt(A);
  const householder = qrHouseholder(A);
  // Valores singulares exatos de Läuchli: sqrt(3 + eps^2), eps, eps -> cond = sqrt(3 + eps^2)/eps
  const condApprox = Math.sqrt(3 + epsilon * epsilon) / epsilon;
  return {
    logEpsilon,
    epsilon,
    condApprox,
    cgs,
    mgs,
    householder,
  };
}

function QrStabilityLabComponent(props: QrStabilityProps) {
  const uid = useId();
  const [logEps, setLogEps] = useState<number>(() => clamp(props.logEpsilon, LOG_MIN, LOG_MAX));
  const [chartMetric, setChartMetric] = useState<'ortho' | 'recon'>('ortho');

  useEffect(() => {
    setLogEps(clamp(props.logEpsilon, LOG_MIN, LOG_MAX));
  }, [props.logEpsilon]);

  // Curva completa ao vivo em 71 pontos Float64 de log10(eps) = -1 até -8
  const sweepData = useMemo(() => {
    const pts: LauchliComparison[] = [];
    for (let step = 0; step <= 70; step += 1) {
      const le = -1 - step * 0.1;
      pts.push(evaluateLauchli(Number(le.toFixed(2))));
    }
    return pts;
  }, []);

  const current = useMemo(() => evaluateLauchli(logEps), [logEps]);

  // Geometria SVG do gráfico log-log
  const width = 560;
  const height = 310;
  const padL = 56;
  const padR = 26;
  const padT = 24;
  const padB = 42;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  const yLogMin = -17.3;
  const yLogMax = 1;

  // Eixo X: da esquerda (-1, bem condicionada) para direita (-8, mal condicionada)
  const toX = (le: number) => padL + ((LOG_MAX - le) / (LOG_MAX - LOG_MIN)) * plotW;
  const toYLog = (errVal: number) => {
    const clampedLog = clamp(Math.log10(Math.max(errVal, 1e-17)), yLogMin, yLogMax);
    return padT + ((yLogMax - clampedLog) / (yLogMax - yLogMin)) * plotH;
  };

  const buildPath = (getter: (d: LauchliComparison) => number) =>
    sweepData
      .map((d, idx) => `${idx === 0 ? 'M' : 'L'} ${toX(d.logEpsilon).toFixed(1)} ${toYLog(getter(d)).toFixed(1)}`)
      .join(' ');

  const getMetric = (m: QrMethodResult) => (chartMetric === 'ortho' ? m.orthoError : m.reconError);

  const cgsPath = useMemo(
    () => buildPath((d) => getMetric(d.cgs)),
    [sweepData, chartMetric],
  );
  const mgsPath = useMemo(
    () => buildPath((d) => getMetric(d.mgs)),
    [sweepData, chartMetric],
  );
  const hhPath = useMemo(
    () => buildPath((d) => getMetric(d.householder)),
    [sweepData, chartMetric],
  );

  const curX = toX(logEps);
  const curYCgs = toYLog(getMetric(current.cgs));
  const curYMgs = toYLog(getMetric(current.mgs));
  const curYHh = toYLog(getMetric(current.householder));

  // Evita sobreposição dos 3 rótulos diretos próximos à linha vertical
  const labelAlignRight = logEps < -5.8;
  const labelOffsetX = labelAlignRight ? -10 : 10;
  const labelAnchor = labelAlignRight ? 'end' : 'start';

  const adjustedLabelYs = useMemo(() => {
    // Mantém o rótulo de Householder 17 px acima da curva verde e evita colisão entre os 3 rótulos
    const hhCeiling = curYHh - 17;
    const items = [
      { key: 'cgs', y: curYCgs < padT + 22 ? curYCgs + 14 : curYCgs - 8 },
      { key: 'mgs', y: curYMgs - 8 },
      { key: 'hh', y: hhCeiling },
    ].sort((a, b) => a.y - b.y);
    const minGap = 15;
    // Resolve colisões empurrando rótulos superiores para cima para manter Householder acima da curva verde
    for (let i = items.length - 2; i >= 0; i -= 1) {
      if (items[i + 1].y - items[i].y < minGap) {
        items[i].y = items[i + 1].y - minGap;
      }
    }
    // Caso algum rótulo ultrapasse o topo, ajusta para baixo respeitando o limite superior
    for (let i = 0; i < items.length; i += 1) {
      const minY = padT + 13 + i * minGap;
      if (items[i].y < minY) {
        items[i].y = minY;
      }
    }
    const map: Record<string, number> = {};
    for (const it of items) {
      const upperBound = it.key === 'hh' ? Math.min(hhCeiling, height - padB - 18) : height - padB - 14;
      map[it.key] = clamp(it.y, padT + 13, upperBound);
    }
    return map;
  }, [curYCgs, curYMgs, curYHh]);

  const handleReset = () => {
    setLogEps(clamp(props.logEpsilon, LOG_MIN, LOG_MAX));
    setChartMetric('ortho');
  };

  return (
    <div
      className="qsl-root"
      role="region"
      aria-label="Laboratório de estabilidade numérica QR na matriz de Läuchli: CGS versus MGS versus Householder em Float64"
    >
      <style>{`
        .qsl-root {
          background: transparent;
          color: var(--ink);
          font-family: var(--font-sans, 'DM Sans', system-ui, -apple-system, sans-serif);
          font-variant-numeric: tabular-nums;
          box-sizing: border-box;
          width: 100%;
          max-width: 100%;
          overflow-x: clip;
        }
        .qsl-root sub,
        .qsl-root sup {
          line-height: 0;
          font-size: 0.72em;
        }
        .qsl-header {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 0.45rem;
          padding-bottom: 0.65rem;
          border-bottom: 1px solid var(--line);
        }
        .qsl-presets,
        .qsl-actions {
          display: flex;
          flex-wrap: wrap;
          gap: 0.35rem;
          align-items: center;
        }
        .qsl-btn {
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
        .qsl-btn--reset {
          border-color: var(--line);
          color: var(--muted);
        }
        .qsl-btn:hover {
          background: var(--accent-soft);
          border-color: var(--accent);
          color: var(--ink);
        }
        .qsl-btn[data-active="true"] {
          background: var(--accent);
          color: var(--accent-ink, var(--paper));
          border-color: var(--accent);
        }
        .qsl-btn:focus-visible,
        .qsl-range:focus-visible {
          outline: 2px solid var(--focus-ring);
          outline-offset: 2px;
        }
        .qsl-slider-bar {
          margin: 0.7rem 0;
          padding: 0.65rem 0.8rem;
          border-radius: 10px;
          background: var(--surface);
          border: 1px solid var(--line);
          display: flex;
          flex-direction: column;
          gap: 0.3rem;
        }
        .qsl-control-top {
          display: flex;
          flex-wrap: wrap;
          justify-content: space-between;
          align-items: baseline;
          gap: 0.45rem;
        }
        .qsl-label {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.78rem;
          font-weight: 700;
          color: var(--ink);
        }
        .qsl-pill {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.76rem;
          font-weight: 600;
          color: var(--accent);
          background: var(--accent-soft);
          padding: 0.08rem 0.48rem;
          border-radius: 999px;
        }
        .qsl-range {
          width: 100%;
          accent-color: var(--accent);
          cursor: pointer;
          margin: 0;
          height: 24px;
          display: block;
        }
        .qsl-card {
          display: flex;
          flex-direction: column;
          gap: 0.5rem;
          padding: 0.65rem 0.75rem;
          border-radius: 10px;
          background: var(--surface);
          border: 1px solid var(--line);
          min-width: 0;
        }
        .qsl-head {
          display: flex;
          flex-wrap: wrap;
          align-items: baseline;
          justify-content: space-between;
          gap: 0.45rem;
        }
        .qsl-title {
          font-size: 0.82rem;
          font-weight: 700;
          color: var(--ink);
        }
        .qsl-sub {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.72rem;
          color: var(--muted);
        }
        .qsl-svg {
          width: 100%;
          height: auto;
          display: block;
          background: var(--paper);
          border: 1px solid var(--line);
          border-radius: 8px;
        }
        .qsl-legend {
          display: flex;
          flex-wrap: wrap;
          gap: 0.45rem 0.9rem;
          font-size: 0.73rem;
          color: var(--muted);
        }
        .qsl-legend-item {
          display: inline-flex;
          align-items: center;
          gap: 0.35rem;
        }
        .qsl-qtq-grid {
          display: grid;
          grid-template-columns: repeat(3, minmax(0, 1fr));
          gap: 0.65rem;
          margin-top: 0.75rem;
          padding-bottom: 0.75rem;
          border-bottom: 1px solid var(--line);
        }
        .qsl-mat3-wrap {
          display: flex;
          justify-content: center;
          overflow-x: auto;
          max-width: 100%;
        }
        .qsl-mat3 {
          display: grid;
          grid-template-columns: repeat(3, minmax(3.1rem, 1fr));
          gap: 0.2rem;
          padding: 0.25rem 0.36rem;
          border-left: 2px solid var(--border-strong);
          border-right: 2px solid var(--border-strong);
          border-radius: 4px;
          background: var(--paper);
          width: 100%;
          box-sizing: border-box;
        }
        .qsl-cell {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.7rem;
          text-align: center;
          padding: 0.2rem 0.1rem;
          border-radius: 4px;
          color: var(--ink);
          white-space: nowrap;
        }
        .qsl-cell--diag {
          font-weight: 700;
          color: var(--muted);
        }
        .qsl-cell--bad {
          background: var(--warn-soft, var(--surface));
          color: var(--warn);
          font-weight: 700;
          border: 1px solid var(--warn);
        }
        .qsl-cell--ok {
          color: var(--ok);
          font-weight: 600;
        }
        .qsl-metrics {
          display: grid;
          grid-template-columns: repeat(5, minmax(0, 1fr));
          padding-top: 0.7rem;
          gap: 0.5rem 0;
        }
        .qsl-metric {
          padding: 0 0.6rem;
          min-width: 0;
        }
        .qsl-metric:first-child { padding-left: 0; }
        .qsl-metric:last-child { padding-right: 0; }
        .qsl-metric + .qsl-metric { border-left: 1px solid var(--line); }
        .qsl-metric-label {
          font-size: 0.72rem;
          font-weight: 500;
          color: var(--muted);
          margin-bottom: 0.12rem;
        }
        .qsl-metric-value {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.9rem;
          font-weight: 700;
          color: var(--ink);
          word-break: break-word;
        }
        .qsl-metric-value--ok { color: var(--ok); }
        .qsl-metric-value--warn { color: var(--warn); }
        .qsl-metric-sub {
          font-size: 0.7rem;
          color: var(--muted);
          margin-top: 0.1rem;
        }
        @media (max-width: 820px) {
          .qsl-qtq-grid {
            grid-template-columns: 1fr;
          }
          .qsl-metrics {
            grid-template-columns: repeat(3, minmax(0, 1fr));
            row-gap: 0.65rem;
          }
          .qsl-metric:nth-child(4) {
            padding-left: 0;
            border-left: none;
          }
        }
        @media (max-width: 480px) {
          .qsl-btn {
            min-height: 44px;
            padding: 0.4rem 0.68rem;
          }
          .qsl-metrics {
            grid-template-columns: repeat(2, minmax(0, 1fr));
          }
          .qsl-metric:nth-child(3),
          .qsl-metric:nth-child(5) {
            padding-left: 0;
            border-left: none;
          }
          .qsl-metric:nth-child(4) {
            padding-left: 0.6rem;
            border-left: 1px solid var(--line);
          }
        }
      `}</style>

      {/* Cabeçalho com presets de epsilon e alternador de métrica */}
      <div className="qsl-header">
        <div className="qsl-presets" role="group" aria-label="Valores pré-definidos de épsilon na matriz de Läuchli">
          {EPS_PRESETS.map((p) => (
            <button
              key={p.logEps}
              type="button"
              className="qsl-btn"
              data-active={Math.abs(logEps - p.logEps) < 0.05}
              aria-label={p.ariaLabel}
              onClick={() => setLogEps(p.logEps)}
            >
              ε = {p.label}
            </button>
          ))}
        </div>
        <div className="qsl-actions">
          <button
            type="button"
            className="qsl-btn"
            data-active={chartMetric === 'ortho'}
            onClick={() => setChartMetric('ortho')}
          >
            Ortogonalidade ‖QᵀQ − I‖<sub>F</sub>
          </button>
          <button
            type="button"
            className="qsl-btn"
            data-active={chartMetric === 'recon'}
            onClick={() => setChartMetric('recon')}
          >
            Reconstrução ‖A − QR‖<sub>F</sub>
          </button>
          <button type="button" className="qsl-btn qsl-btn--reset" onClick={handleReset}>
            Resetar
          </button>
        </div>
      </div>

      {/* Slider contínuo para log10(ε) */}
      <div className="qsl-slider-bar">
        <div className="qsl-control-top">
          <label className="qsl-label" htmlFor={`${uid}-logeps`}>
            Parâmetro da matriz de Läuchli 4×3: log₁₀(ε)
          </label>
          <span className="qsl-pill">
            log₁₀(ε) = {formatPt(logEps, 1)} · ε = {formatSciPt(current.epsilon, 2)} · κ₂(A) ≈ {formatSciPt(current.condApprox, 2)}
          </span>
        </div>
        <input
          id={`${uid}-logeps`}
          className="qsl-range"
          type="range"
          min={LOG_MIN}
          max={LOG_MAX}
          step={0.1}
          value={logEps}
          aria-label="Expoente logaritmo base 10 de épsilon entre menos 8 e menos 1"
          onChange={(e) => setLogEps(Number(e.target.value))}
        />
        <div className="qsl-sub">
          A(ε) = [[1, 1, 1], [ε, 0, 0], [0, ε, 0], [0, 0, ε]] · Executado ao vivo em IEEE-754 Float64 (ε<sub>maq</sub> ≈ 2,22 × 10⁻¹⁶)
        </div>
      </div>

      {/* Gráfico SVG em escala logarítmica */}
      <div className="qsl-card">
        <div className="qsl-head">
          <span className="qsl-title">
            {chartMetric === 'ortho' ? (
              <>
                Perda de ortogonalidade ‖QᵀQ − I₃‖<sub>F</sub> vs. ε (escala log₁₀)
              </>
            ) : (
              <>
                Erro de reconstrução ‖A − QR‖<sub>F</sub> vs. ε (escala log₁₀)
              </>
            )}
          </span>
          <span className="qsl-sub">
            {chartMetric === 'ortho'
              ? 'CGS ~ ε⁻²u  ·  MGS ~ ε⁻¹u  ·  Householder ~ u'
              : 'Todos mantêm estabilidade backward ~ 10⁻¹⁶'}
          </span>
        </div>

        <svg
          className="qsl-svg"
          viewBox={`0 0 ${width} ${height}`}
          role="img"
          aria-label={`Gráfico logarítmico comparando CGS, MGS e Householder QR na matriz de Läuchli. Para épsilon igual a ${formatSciPt(current.epsilon, 2)}, perda de ortogonalidade: CGS ${formatSciPt(current.cgs.orthoError, 2)}, MGS ${formatSciPt(current.mgs.orthoError, 2)}, Householder ${formatSciPt(current.householder.orthoError, 2)}`}
        >
          <rect
            x={padL}
            y={padT}
            width={plotW}
            height={plotH}
            fill="var(--paper)"
            stroke="var(--line)"
            strokeWidth="1"
          />

          {/* Grade horizontal (potências de 10 no eixo Y) */}
          {[0, -4, -8, -12, -16].map((exp) => {
            const yPos = toYLog(Math.pow(10, exp));
            return (
              <g key={`yh-${exp}`}>
                <line
                  x1={padL}
                  y1={yPos}
                  x2={width - padR}
                  y2={yPos}
                  stroke={exp === 0 ? 'var(--warn)' : exp === -16 ? 'var(--ok)' : 'var(--line)'}
                  strokeWidth={exp === 0 || exp === -16 ? 1.1 : 0.85}
                  strokeDasharray={exp === 0 || exp === -16 ? '4 3' : undefined}
                  opacity={exp === 0 || exp === -16 ? 0.7 : 1}
                />
                <text
                  x={padL - 8}
                  y={yPos + 3.5}
                  textAnchor="end"
                  fontSize="10"
                  fill="var(--muted)"
                  fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                >
                  10{toSuperscript(exp)}
                </text>
              </g>
            );
          })}

          {/* Grade vertical (log10(eps) de -1 a -8) */}
          {[-1, -2, -3, -4, -5, -6, -7, -8].map((le) => {
            const xPos = toX(le);
            return (
              <g key={`xv-${le}`}>
                <line x1={xPos} y1={padT} x2={xPos} y2={height - padB} stroke="var(--line)" strokeWidth="0.85" />
                <text
                  x={xPos}
                  y={height - padB + 16}
                  textAnchor="middle"
                  fontSize="10"
                  fill="var(--muted)"
                  fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                >
                  10{toSuperscript(le)}
                </text>
              </g>
            );
          })}

          {/* Rótulos dos eixos */}
          <text x={padL + plotW / 2} y={height - 6} textAnchor="middle" fontSize="10.5" fontWeight="600" fill="var(--muted)">
            Parâmetro ε (da esquerda para a direita: condicionamento piora κ₂ ≈ √3/ε)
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
            {chartMetric === 'ortho' ? (
              <>
                ‖QᵀQ − I‖<tspan baselineShift="sub" fontSize="8">F</tspan>
              </>
            ) : (
              <>
                ‖A − QR‖<tspan baselineShift="sub" fontSize="8">F</tspan>
              </>
            )}
          </text>

          {/* Rótulo de referência ε_maq posicionado à direita abaixo da linha tracejada de precisão de máquina */}
          <text
            x={width - padR - 6}
            y={toYLog(1e-16) + 12}
            textAnchor="end"
            fontSize="9.2"
            fontWeight="600"
            fill="var(--ok)"
            stroke="var(--paper)"
            strokeWidth={3.5}
            strokeLinejoin="round"
            paintOrder="stroke"
            fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
          >
            ε<tspan baselineShift="sub" fontSize="8">maq</tspan> ≈ 2,22 × 10⁻¹⁶
          </text>

          {/* Curvas em Float64 real (cor + padrão de traço distintos!) */}
          <path
            d={cgsPath}
            fill="none"
            stroke="var(--chart-2, #b85000)"
            strokeWidth="2.4"
            strokeDasharray="8 4"
          />
          <path
            d={mgsPath}
            fill="none"
            stroke="var(--chart-1, #006ba4)"
            strokeWidth="2.4"
            strokeDasharray="3.5 3"
          />
          <path
            d={hhPath}
            fill="none"
            stroke="var(--chart-3, #007556)"
            strokeWidth="2.8"
          />

          {/* Linha vertical no ε atual */}
          <line
            x1={curX}
            y1={padT}
            x2={curX}
            y2={height - padB}
            stroke="var(--border-strong)"
            strokeWidth="1.2"
            strokeDasharray="3 3"
          />

          {/* Marcadores distintos na posição atual */}
          {/* CGS: quadrado */}
          <rect
            x={curX - 4.5}
            y={curYCgs - 4.5}
            width="9"
            height="9"
            fill="var(--chart-2, #b85000)"
            stroke="var(--paper)"
            strokeWidth="1.5"
          />
          {/* MGS: círculo vazado */}
          <circle
            cx={curX}
            cy={curYMgs}
            r="5"
            fill="var(--paper)"
            stroke="var(--chart-1, #006ba4)"
            strokeWidth="2.4"
          />
          {/* Householder: círculo preenchido */}
          <circle
            cx={curX}
            cy={curYHh}
            r="5"
            fill="var(--chart-3, #007556)"
            stroke="var(--paper)"
            strokeWidth="1.5"
          />

          {/* Rótulos diretos com paintOrder="stroke" */}
          <text
            x={curX + labelOffsetX}
            y={adjustedLabelYs.cgs}
            textAnchor={labelAnchor}
            fontSize="10.2"
            fontWeight="700"
            fill="var(--chart-2, #b85000)"
            stroke="var(--paper)"
            strokeWidth={4}
            strokeLinejoin="round"
            paintOrder="stroke"
            fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
          >
            CGS: {formatSciPt(getMetric(current.cgs), 1)}
          </text>
          <text
            x={curX + labelOffsetX}
            y={adjustedLabelYs.mgs}
            textAnchor={labelAnchor}
            fontSize="10.2"
            fontWeight="700"
            fill="var(--chart-1, #006ba4)"
            stroke="var(--paper)"
            strokeWidth={4}
            strokeLinejoin="round"
            paintOrder="stroke"
            fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
          >
            MGS: {formatSciPt(getMetric(current.mgs), 1)}
          </text>
          <text
            x={curX + labelOffsetX}
            y={adjustedLabelYs.hh}
            textAnchor={labelAnchor}
            fontSize="10.2"
            fontWeight="700"
            fill="var(--chart-3, #007556)"
            stroke="var(--paper)"
            strokeWidth={4}
            strokeLinejoin="round"
            paintOrder="stroke"
            fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
          >
            Householder: {formatSciPt(getMetric(current.householder), 1)}
          </text>
        </svg>

        {/* Legenda com swatches SVG (flexShrink: 0, minWidth: 20) */}
        <div className="qsl-legend">
          <span className="qsl-legend-item">
            <svg width="22" height="10" viewBox="0 0 22 10" style={{ flexShrink: 0, minWidth: 22 }} aria-hidden="true">
              <line x1="0" y1="5" x2="22" y2="5" stroke="var(--chart-2, #b85000)" strokeWidth="2.4" strokeDasharray="6 3" />
              <rect x="8" y="2" width="6" height="6" fill="var(--chart-2, #b85000)" />
            </svg>
            <span>Gram–Schmidt Clássico (CGS)</span>
          </span>
          <span className="qsl-legend-item">
            <svg width="22" height="10" viewBox="0 0 22 10" style={{ flexShrink: 0, minWidth: 22 }} aria-hidden="true">
              <line x1="0" y1="5" x2="22" y2="5" stroke="var(--chart-1, #006ba4)" strokeWidth="2.4" strokeDasharray="3 2.5" />
              <circle cx="11" cy="5" r="3.2" fill="var(--paper)" stroke="var(--chart-1, #006ba4)" strokeWidth="1.8" />
            </svg>
            <span>Gram–Schmidt Modificado (MGS)</span>
          </span>
          <span className="qsl-legend-item">
            <svg width="22" height="10" viewBox="0 0 22 10" style={{ flexShrink: 0, minWidth: 22 }} aria-hidden="true">
              <line x1="0" y1="5" x2="22" y2="5" stroke="var(--chart-3, #007556)" strokeWidth="2.8" />
              <circle cx="11" cy="5" r="3.2" fill="var(--chart-3, #007556)" />
            </svg>
            <span>Reflexões de Householder</span>
          </span>
        </div>
      </div>

      {/* Inspeção ao vivo das matrizes Q^T Q */}
      <div className="qsl-qtq-grid">
        {(
          [
            { key: 'cgs', title: 'CGS: QᵀQ', res: current.cgs, accent: 'var(--chart-2, #b85000)' },
            { key: 'mgs', title: 'MGS: QᵀQ', res: current.mgs, accent: 'var(--chart-1, #006ba4)' },
            { key: 'hh', title: 'Householder: QᵀQ', res: current.householder, accent: 'var(--chart-3, #007556)' },
          ] as const
        ).map((item) => (
          <div key={item.key} className="qsl-card">
            <div className="qsl-head">
              <span className="qsl-title" style={{ color: item.accent }}>
                {item.title}
              </span>
              <span className="qsl-sub">
                ‖QᵀQ − I‖<sub>F</sub> = {formatSciPt(item.res.orthoError, 2)}
              </span>
            </div>
            <div className="qsl-mat3-wrap">
              <div className="qsl-mat3" role="table" aria-label={`Matriz Q transposta Q para ${item.title}`}>
                {item.res.qtq.map((row, r) =>
                  row.map((val, c) => {
                    const isDiag = r === c;
                    const offDiagBad = !isDiag && Math.abs(val) > 1e-4;
                    const offDiagOk = !isDiag && Math.abs(val) <= 1e-13;
                    return (
                      <span
                        key={`${item.key}-${r}-${c}`}
                        className={`qsl-cell ${
                          isDiag
                            ? 'qsl-cell--diag'
                            : offDiagBad
                              ? 'qsl-cell--bad'
                              : offDiagOk
                                ? 'qsl-cell--ok'
                                : ''
                        }`}
                      >
                        {formatMatrixCell(val)}
                      </span>
                    );
                  }),
                )}
              </div>
            </div>
          </div>
        ))}
      </div>

      {/* Faixa de métricas ao vivo */}
      <div className="qsl-metrics" aria-live="polite">
        <div className="qsl-metric">
          <div className="qsl-metric-label">Condição κ₂(A(ε))</div>
          <div className="qsl-metric-value">{formatSciPt(current.condApprox, 2)}</div>
          <div className="qsl-metric-sub">ε = {formatSciPt(current.epsilon, 2)}</div>
        </div>

        <div className="qsl-metric">
          <div className="qsl-metric-label">
            CGS: ‖QᵀQ − I‖<sub>F</sub>
          </div>
          <div
            className={`qsl-metric-value ${
              current.cgs.orthoError > 1e-4 ? 'qsl-metric-value--warn' : ''
            }`}
          >
            {formatSciPt(current.cgs.orthoError, 2)}
          </div>
          <div className="qsl-metric-sub">Perda ~ ε⁻² u</div>
        </div>

        <div className="qsl-metric">
          <div className="qsl-metric-label">
            MGS: ‖QᵀQ − I‖<sub>F</sub>
          </div>
          <div
            className={`qsl-metric-value ${
              current.mgs.orthoError > 1e-6 ? 'qsl-metric-value--warn' : ''
            }`}
          >
            {formatSciPt(current.mgs.orthoError, 2)}
          </div>
          <div className="qsl-metric-sub">Perda ~ κ₂(A) u</div>
        </div>

        <div className="qsl-metric">
          <div className="qsl-metric-label">
            Householder: ‖QᵀQ − I‖<sub>F</sub>
          </div>
          <div className="qsl-metric-value qsl-metric-value--ok">
            {formatSciPt(current.householder.orthoError, 2)}
          </div>
          <div className="qsl-metric-sub">Precisão de máquina</div>
        </div>

        <div className="qsl-metric">
          <div className="qsl-metric-label">
            Reconstrução ‖A − QR‖<sub>F</sub>
          </div>
          <div className="qsl-metric-value qsl-metric-value--ok">
            {formatSciPt(
              Math.max(
                current.cgs.reconError,
                current.mgs.reconError,
                current.householder.reconError,
              ),
              2,
            )}
          </div>
          <div className="qsl-metric-sub">Máx. entre os 3 métodos</div>
        </div>
      </div>
    </div>
  );
}

export const qrStabilityLabWidget: WidgetDefinition<QrStabilityProps> = {
  id: 'qr-stability-lab',
  bookSlug: 'algebra-linear',
  kind: 'interactive_lab',
  title: 'Estabilidade numérica da fatoração QR (CGS vs. MGS vs. Householder)',
  propsSchema: qrStabilityPropsSchema,
  defaultProps: QR_STABILITY_DEFAULT_PROPS,
  Component: QrStabilityLabComponent,
};

export default qrStabilityLabWidget;

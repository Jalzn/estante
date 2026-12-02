import { useEffect, useId, useMemo, useState } from 'react';
import { z } from 'zod';
import type { WidgetDefinition } from '../types';

export const universalApproxPropsSchema = z
  .object({
    target: z.enum(['sine', 'quadratic', 'step']).default('sine'),
    neurons: z.number().int().min(2).max(40).default(8),
  })
  .strict();

export type UniversalApproxProps = z.infer<typeof universalApproxPropsSchema>;
export type TargetFunctionId = UniversalApproxProps['target'];

export const UNIVERSAL_APPROX_DEFAULT_PROPS: UniversalApproxProps = {
  target: 'sine',
  neurons: 8,
};

interface TargetMeta {
  id: TargetFunctionId;
  label: string;
  formula: string;
  ariaLabel: string;
  fn: (x: number) => number;
}

const TARGETS: Record<TargetFunctionId, TargetMeta> = {
  sine: {
    id: 'sine',
    label: 'Senoide',
    formula: 'f(x) = sen(2πx)',
    ariaLabel: 'Função senoide suave em [0, 1]',
    fn: (x: number) => Math.sin(2 * Math.PI * x),
  },
  quadratic: {
    id: 'quadratic',
    label: 'Quadrática',
    formula: 'f(x) = 4(x − 0,5)² − 0,5',
    ariaLabel: 'Função quadrática convexa em [0, 1]',
    fn: (x: number) => 4 * (x - 0.5) * (x - 0.5) - 0.5,
  },
  step: {
    id: 'step',
    label: 'Degrau abrupto',
    formula: 'f(x) = tanh(18(x − 0,5))',
    ariaLabel: 'Função degrau abrupto suave centrada em 0,5',
    fn: (x: number) => Math.tanh(18 * (x - 0.5)),
  },
};

const TARGET_ORDER: TargetFunctionId[] = ['sine', 'quadratic', 'step'];
const NEURON_PRESETS = [4, 8, 16, 32] as const;

function formatPt(value: number, digits = 3): string {
  const safe = Math.abs(value) < 1e-12 ? 0 : value;
  return safe.toFixed(digits).replace('.', ',');
}

function formatSuperscript(expStr: string): string {
  const map: Record<string, string> = {
    '-': '⁻',
    '+': '',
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
  return expStr
    .split('')
    .map((ch) => map[ch] ?? ch)
    .join('');
}

function formatErrorPt(value: number): string {
  if (value < 0.0005 && value > 0) {
    const [mantissa, exp] = value.toExponential(2).split('e');
    return `${mantissa.replace('.', ',')}×10${formatSuperscript(exp)}`;
  }
  if (value < 0.01) {
    return formatPt(value, 4);
  }
  return formatPt(value, 3);
}

interface ReLUApproximation {
  c0: number;
  knots: number[];
  weights: number[];
  knotValues: number[];
  sampleX: number[];
  targetY: number[];
  approxY: number[];
  maxError: number;
  maxErrorX: number;
  maxErrorTargetY: number;
  maxErrorApproxY: number;
  rmse: number;
}

/**
 * Constrói exatamente a interpolante linear por partes
 *   f_hat(x) = c_0 + sum_{j=0}^{m-1} a_j * ReLU(x - t_j)
 * com m = neurons nós uniformes t_j = j / m em [0, 1].
 */
function buildReluApproximation(target: TargetFunctionId, neurons: number): ReLUApproximation {
  const f = TARGETS[target].fn;
  const m = Math.max(2, Math.min(40, Math.round(neurons)));
  const h = 1 / m;

  // Nós t_0, ..., t_m (os m primeiros definem as m unidades ReLU)
  const allKnots: number[] = [];
  const knotValues: number[] = [];
  for (let j = 0; j <= m; j += 1) {
    const t = j / m;
    allKnots.push(t);
    knotValues.push(f(t));
  }

  // Inclinações s_j em cada intervalo [t_j, t_{j+1}] e diferenças a_j = s_j - s_{j-1}
  const slopes: number[] = [];
  for (let j = 0; j < m; j += 1) {
    slopes.push((knotValues[j + 1] - knotValues[j]) / h);
  }

  const c0 = knotValues[0];
  const knots = allKnots.slice(0, m);
  const weights: number[] = slopes.map((s, j) => (j === 0 ? s : s - slopes[j - 1]));

  const evaluateApprox = (x: number): number => {
    let acc = c0;
    for (let j = 0; j < m; j += 1) {
      const d = x - knots[j];
      if (d > 0) {
        acc += weights[j] * d;
      }
    }
    return acc;
  };

  const numSamples = 400;
  const sampleX: number[] = [];
  const targetY: number[] = [];
  const approxY: number[] = [];

  let maxError = -1;
  let maxErrorX = 0;
  let maxErrorTargetY = 0;
  let maxErrorApproxY = 0;
  let sqErrSum = 0;

  for (let i = 0; i <= numSamples; i += 1) {
    const x = i / numSamples;
    const yTrue = f(x);
    const yHat = evaluateApprox(x);
    const err = Math.abs(yTrue - yHat);

    sampleX.push(x);
    targetY.push(yTrue);
    approxY.push(yHat);

    sqErrSum += err * err;
    if (err > maxError) {
      maxError = err;
      maxErrorX = x;
      maxErrorTargetY = yTrue;
      maxErrorApproxY = yHat;
    }
  }

  const rmse = Math.sqrt(sqErrSum / (numSamples + 1));

  return {
    c0,
    knots: allKnots,
    weights,
    knotValues,
    sampleX,
    targetY,
    approxY,
    maxError,
    maxErrorX,
    maxErrorTargetY,
    maxErrorApproxY,
    rmse,
  };
}

function UniversalApproxLabComponent(props: UniversalApproxProps) {
  const uid = useId();
  const [target, setTarget] = useState<TargetFunctionId>(props.target);
  const [neurons, setNeurons] = useState<number>(props.neurons);

  useEffect(() => {
    setTarget(props.target);
  }, [props.target]);

  useEffect(() => {
    setNeurons(props.neurons);
  }, [props.neurons]);

  const approx = useMemo(() => buildReluApproximation(target, neurons), [target, neurons]);

  // Compara com m_ref = max(2, floor(m / 2)) para medir taxa empírica de redução ao dobrar largura
  const refStats = useMemo(() => {
    const halfM = Math.max(2, Math.floor(neurons / 2));
    if (neurons < 4 || halfM === neurons) {
      const baseRef = buildReluApproximation(target, 2);
      return {
        canCompare: false,
        halfM: 2,
        factor: 1,
        exponent: 0,
        baseMaxError: baseRef.maxError,
      };
    }
    const halfApprox = buildReluApproximation(target, halfM);
    const factor =
      approx.maxError > 1e-12 ? halfApprox.maxError / approx.maxError : Number.POSITIVE_INFINITY;
    const exponent =
      approx.maxError > 1e-12 && halfApprox.maxError > 1e-12
        ? Math.log(halfApprox.maxError / approx.maxError) / Math.log(neurons / halfM)
        : 2;
    return {
      canCompare: true,
      halfM,
      factor,
      exponent,
      baseMaxError: halfApprox.maxError,
    };
  }, [target, neurons, approx.maxError]);

  const handleReset = () => {
    setTarget(props.target);
    setNeurons(props.neurons);
  };

  // Geometria do gráfico SVG
  const width = 680;
  const height = 310;
  const padLeft = 56;
  const padRight = 24;
  const padTop = 28;
  const padBottom = 42;
  const plotW = width - padLeft - padRight;
  const plotH = height - padTop - padBottom;

  const yMin = -1.25;
  const yMax = 1.25;

  const toSvgX = (x: number) => padLeft + x * plotW;
  const toSvgY = (y: number) => padTop + ((yMax - y) / (yMax - yMin)) * plotH;

  const targetPath = useMemo(() => {
    return approx.sampleX
      .map((x, idx) => `${idx === 0 ? 'M' : 'L'}${toSvgX(x).toFixed(2)},${toSvgY(approx.targetY[idx]).toFixed(2)}`)
      .join(' ');
  }, [approx]);

  const approxPath = useMemo(() => {
    return approx.knots
      .map((x, idx) => `${idx === 0 ? 'M' : 'L'}${toSvgX(x).toFixed(2)},${toSvgY(approx.knotValues[idx]).toFixed(2)}`)
      .join(' ');
  }, [approx]);

  // Área sombreada do erro |f - f_hat| entre as duas curvas
  const errorAreaPath = useMemo(() => {
    const upper = approx.sampleX
      .map((x, idx) => `${idx === 0 ? 'M' : 'L'}${toSvgX(x).toFixed(2)},${toSvgY(approx.targetY[idx]).toFixed(2)}`)
      .join(' ');
    const lower = [...approx.sampleX]
      .reverse()
      .map((x, revIdx) => {
        const idx = approx.sampleX.length - 1 - revIdx;
        return `L${toSvgX(x).toFixed(2)},${toSvgY(approx.approxY[idx]).toFixed(2)}`;
      })
      .join(' ');
    return `${upper} ${lower} Z`;
  }, [approx]);

  const errXSvg = toSvgX(approx.maxErrorX);
  const errY1Svg = toSvgY(approx.maxErrorTargetY);
  const errY2Svg = toSvgY(approx.maxErrorApproxY);
  const errTopY = Math.min(errY1Svg, errY2Svg);
  const errBotY = Math.max(errY1Svg, errY2Svg);
  const errLabelText = `|Δ| = ${formatErrorPt(approx.maxError)}`;

  const errBadge = useMemo(() => {
    const pillW = Math.max(82, Math.round(errLabelText.length * 6.9 + 14));
    const pillH = 20;
    const halfW = pillW / 2;
    const halfH = pillH / 2;
    const margin = 6;
    const minCx = padLeft + margin + halfW;
    const maxCx = padLeft + plotW - margin - halfW;
    const minCy = padTop + margin + halfH;
    const maxCy = padTop + plotH - margin - halfH;
    const clampCx = (v: number) => Math.max(minCx, Math.min(maxCx, v));
    const clampCy = (v: number) => Math.max(minCy, Math.min(maxCy, v));

    // Pico (curva côncava para baixo: alvo acima da corda) -> lado livre abaixo
    // Vale (curva côncava para cima: alvo abaixo da corda) -> lado livre acima
    const isPeak = approx.maxErrorTargetY > approx.maxErrorApproxY;
    const cyBelow = clampCy(errBotY + halfH + 14);
    const cyAbove = clampCy(errTopY - halfH - 14);
    const preferredCy = isPeak ? cyBelow : cyAbove;
    const fallbackCy = isPeak ? cyAbove : cyBelow;

    const candidates: { cx: number; cy: number; preferredSide: boolean; distBias: number }[] = [
      { cx: clampCx(errXSvg), cy: preferredCy, preferredSide: true, distBias: 0 },
      { cx: clampCx(errXSvg + halfW + 10), cy: preferredCy, preferredSide: true, distBias: 1 },
      { cx: clampCx(errXSvg - halfW - 10), cy: preferredCy, preferredSide: true, distBias: 1 },
      { cx: clampCx(errXSvg), cy: fallbackCy, preferredSide: false, distBias: 2 },
      { cx: clampCx(errXSvg + halfW + 10), cy: fallbackCy, preferredSide: false, distBias: 3 },
      { cx: clampCx(errXSvg - halfW - 10), cy: fallbackCy, preferredSide: false, distBias: 3 },
    ];

    let best = candidates[0];
    let bestScore = Number.NEGATIVE_INFINITY;

    for (const cand of candidates) {
      const left = cand.cx - halfW - 3;
      const right = cand.cx + halfW + 3;
      const top = cand.cy - halfH - 3;
      const bottom = cand.cy + halfH + 3;

      let minClearance = 40;
      let overlapCount = 0;

      for (let i = 0; i < approx.sampleX.length; i += 2) {
        const px = toSvgX(approx.sampleX[i]);
        const ys = [toSvgY(approx.targetY[i]), toSvgY(approx.approxY[i])];
        for (const py of ys) {
          const dx = px < left ? left - px : px > right ? px - right : 0;
          const dy = py < top ? top - py : py > bottom ? py - bottom : 0;
          if (dx === 0 && dy === 0) {
            overlapCount += 1;
            minClearance = 0;
          } else {
            const d = Math.hypot(dx, dy);
            if (d < minClearance) minClearance = d;
          }
        }
      }

      const score =
        -overlapCount * 1000 +
        Math.min(minClearance, 22) * 8 +
        (cand.preferredSide ? 30 : 0) -
        cand.distBias * 4;

      if (score > bestScore) {
        bestScore = score;
        best = cand;
      }
    }

    const anchorY = best.cy >= (errTopY + errBotY) / 2 ? errBotY : errTopY;
    const edgeY = best.cy >= anchorY ? best.cy - halfH : best.cy + halfH;

    return {
      cx: best.cx,
      cy: best.cy,
      x: best.cx - halfW,
      y: best.cy - halfH,
      w: pillW,
      h: pillH,
      anchorY,
      edgeY,
    };
  }, [approx, errLabelText, errXSvg, errTopY, errBotY]);

  const xTicks = [0, 0.25, 0.5, 0.75, 1];
  const yTicks = [-1, -0.5, 0, 0.5, 1];
  const activeMeta = TARGETS[target];

  return (
    <div
      className="ual-root"
      role="region"
      aria-label="Laboratório interativo de aproximação universal por unidades ReLU"
    >
      <style>{`
        .ual-root {
          background: transparent;
          color: var(--ink);
          font-family: var(--font-sans, 'DM Sans', system-ui, -apple-system, sans-serif);
          font-variant-numeric: tabular-nums;
          box-sizing: border-box;
          width: 100%;
          max-width: 100%;
          overflow-x: clip;
        }
        .ual-header {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 0.5rem;
          padding-bottom: 0.65rem;
          border-bottom: 1px solid var(--line);
        }
        .ual-group {
          display: flex;
          flex-wrap: wrap;
          gap: 0.35rem;
          align-items: center;
        }
        .ual-btn {
          min-height: 36px;
          padding: 0.3rem 0.68rem;
          border-radius: 6px;
          border: 1px solid var(--line);
          background: transparent;
          color: var(--ink);
          font-family: var(--font-sans, 'DM Sans', system-ui, -apple-system, sans-serif);
          font-size: 0.8rem;
          font-weight: 500;
          white-space: nowrap;
          cursor: pointer;
          transition: background-color 140ms ease, border-color 140ms ease, color 140ms ease;
        }
        .ual-btn--mono {
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-size: 0.78rem;
        }
        .ual-btn--reset {
          color: var(--muted);
        }
        .ual-btn:hover {
          background: var(--accent-soft);
          border-color: var(--accent);
          color: var(--ink);
        }
        .ual-btn[data-active="true"] {
          background: var(--accent);
          color: var(--accent-ink, var(--paper));
          border-color: var(--accent);
        }
        .ual-btn:focus-visible,
        .ual-range:focus-visible {
          outline: 2px solid var(--focus-ring);
          outline-offset: 2px;
        }
        .ual-controls {
          display: grid;
          grid-template-columns: minmax(0, 1.3fr) auto;
          align-items: center;
          gap: 0.75rem 1.25rem;
          padding: 0.75rem 0;
          border-bottom: 1px solid var(--line);
        }
        .ual-control {
          min-width: 0;
        }
        .ual-control-top {
          display: flex;
          justify-content: space-between;
          align-items: baseline;
          gap: 0.5rem;
          margin-bottom: 0.25rem;
        }
        .ual-label {
          font-size: 0.82rem;
          font-weight: 600;
          color: var(--ink);
        }
        .ual-pill {
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-size: 0.8rem;
          font-weight: 600;
          color: var(--accent);
          background: var(--accent-soft);
          padding: 0.08rem 0.48rem;
          border-radius: 999px;
          white-space: nowrap;
        }
        .ual-range {
          width: 100%;
          accent-color: var(--accent);
          cursor: pointer;
          margin: 0;
          height: 24px;
          display: block;
        }
        .ual-metrics {
          display: grid;
          grid-template-columns: repeat(4, minmax(0, 1fr));
          padding: 0.65rem 0;
          border-bottom: 1px solid var(--line);
        }
        .ual-metric {
          padding: 0 0.75rem;
          min-width: 0;
        }
        .ual-metric:first-child {
          padding-left: 0;
        }
        .ual-metric:last-child {
          padding-right: 0;
        }
        .ual-metric + .ual-metric {
          border-left: 1px solid var(--line);
        }
        .ual-metric-label {
          font-size: 0.72rem;
          font-weight: 500;
          color: var(--muted);
          margin-bottom: 0.14rem;
          line-height: 1.25;
        }
        .ual-metric-value {
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-size: 0.96rem;
          font-weight: 700;
          color: var(--ink);
          line-height: 1.25;
        }
        .ual-metric-value--warn {
          color: var(--warn);
        }
        .ual-metric-sub {
          font-size: 0.7rem;
          color: var(--muted);
          margin-top: 0.14rem;
          line-height: 1.25;
        }
        .ual-chart-wrap {
          margin-top: 0.75rem;
          background: var(--surface);
          border: 1px solid var(--line);
          border-radius: 8px;
          padding: 0.65rem 0.75rem 0.5rem;
        }
        .ual-legend {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 0.4rem 0.9rem;
          margin-bottom: 0.35rem;
          font-size: 0.75rem;
          color: var(--muted);
        }
        .ual-legend-items {
          display: flex;
          flex-wrap: wrap;
          gap: 0.4rem 0.9rem;
          align-items: center;
        }
        .ual-legend-item {
          display: inline-flex;
          align-items: center;
          gap: 0.35rem;
          white-space: nowrap;
        }
        .ual-formula-tag {
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-size: 0.74rem;
          color: var(--ink);
          background: var(--paper);
          border: 1px solid var(--line);
          border-radius: 5px;
          padding: 0.12rem 0.45rem;
          white-space: nowrap;
        }
        .ual-svg {
          width: 100%;
          height: auto;
          display: block;
        }
        .ual-axis-text {
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-size: 11px;
          fill: var(--muted);
        }
        .ual-axis-title {
          font-family: var(--font-sans, 'DM Sans', system-ui, sans-serif);
          font-size: 11.5px;
          font-weight: 600;
          fill: var(--muted);
        }
        .ual-metric-sub sup {
          font-size: 0.78em;
          line-height: 0;
        }
        .ual-err-tag {
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-size: 11px;
          font-weight: 600;
          fill: var(--warn);
          paint-order: stroke;
          stroke: var(--surface, #efede6);
          stroke-width: 3px;
          stroke-linejoin: round;
        }
        .ual-footnote {
          margin-top: 0.45rem;
          font-size: 0.74rem;
          color: var(--muted);
          line-height: 1.45;
        }
        .ual-footnote code {
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-size: 0.73rem;
          color: var(--ink);
        }
        @media (max-width: 680px) {
          .ual-controls {
            grid-template-columns: 1fr;
            gap: 0.55rem;
          }
          .ual-metrics {
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 0.65rem 0;
          }
          .ual-metric:nth-child(3) {
            padding-left: 0;
            border-left: none;
          }
          .ual-metric:nth-child(3),
          .ual-metric:nth-child(4) {
            padding-top: 0.55rem;
            border-top: 1px solid var(--line);
          }
        }
        @media (max-width: 480px) {
          .ual-btn {
            min-height: 40px;
            padding: 0.35rem 0.6rem;
          }
          .ual-chart-wrap {
            padding: 0.5rem 0.4rem 0.4rem;
          }
        }
      `}</style>

      <div className="ual-header">
        <div className="ual-group" role="group" aria-label="Escolha da função alvo">
          {TARGET_ORDER.map((id) => {
            const meta = TARGETS[id];
            return (
              <button
                key={id}
                type="button"
                className="ual-btn"
                data-active={target === id}
                aria-label={meta.ariaLabel}
                onClick={() => setTarget(id)}
              >
                {meta.label}
              </button>
            );
          })}
        </div>
        <button type="button" className="ual-btn ual-btn--reset" onClick={handleReset}>
          Resetar
        </button>
      </div>

      <div className="ual-controls">
        <div className="ual-control">
          <div className="ual-control-top">
            <label className="ual-label" htmlFor={`${uid}-neurons`}>
              Largura da camada oculta ReLU (m)
            </label>
            <span className="ual-pill">m = {neurons} neurônios</span>
          </div>
          <input
            id={`${uid}-neurons`}
            className="ual-range"
            type="range"
            min={2}
            max={40}
            step={1}
            value={neurons}
            onChange={(e) => setNeurons(Number(e.target.value))}
          />
        </div>

        <div className="ual-group" role="group" aria-label="Atalhos de número de neurônios">
          {NEURON_PRESETS.map((presetM) => (
            <button
              key={presetM}
              type="button"
              className="ual-btn ual-btn--mono"
              data-active={neurons === presetM}
              aria-label={`Definir ${presetM} neurônios ReLU`}
              onClick={() => setNeurons(presetM)}
            >
              m = {presetM}
            </button>
          ))}
        </div>
      </div>

      <div className="ual-metrics" aria-live="polite">
        <div className="ual-metric">
          <div className="ual-metric-label">Neurônios ReLU (m)</div>
          <div className="ual-metric-value">{neurons}</div>
          <div className="ual-metric-sub">
            Passo h = {formatPt(1 / neurons, 3)}
          </div>
        </div>

        <div className="ual-metric">
          <div className="ual-metric-label">Erro uniforme ‖f − f̂‖∞</div>
          <div className="ual-metric-value ual-metric-value--warn">
            {formatErrorPt(approx.maxError)}
          </div>
          <div className="ual-metric-sub">
            em x* = {formatPt(approx.maxErrorX, 2)}
          </div>
        </div>

        <div className="ual-metric">
          <div className="ual-metric-label">Erro quadrático (RMSE)</div>
          <div className="ual-metric-value">{formatErrorPt(approx.rmse)}</div>
          <div className="ual-metric-sub">média em [0, 1]</div>
        </div>

        <div className="ual-metric">
          <div className="ual-metric-label">Taxa empírica (m/2 → m)</div>
          <div className="ual-metric-value">
            {refStats.canCompare ? `${formatPt(refStats.factor, 2)}×` : '—'}
          </div>
          <div className="ual-metric-sub">
            {refStats.canCompare ? (
              <>
                ≈ O(m<sup>−{formatPt(refStats.exponent, 2)}</sup>) vs. m = {refStats.halfM}
              </>
            ) : (
              'Aumente para m ≥ 4'
            )}
          </div>
        </div>
      </div>

      <div className="ual-chart-wrap">
        <div className="ual-legend">
          <div className="ual-legend-items">
            <span className="ual-legend-item">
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
              <span>Alvo f(x)</span>
            </span>
            <span className="ual-legend-item">
              <svg width="24" height="10" aria-hidden="true">
                <line x1="1" y1="5" x2="23" y2="5" stroke="var(--accent)" strokeWidth="2.4" />
                <circle cx="12" cy="5" r="2.8" fill="var(--accent)" />
              </svg>
              <span>MLP ReLU f̂(x) e nós</span>
            </span>
            <span className="ual-legend-item">
              <svg width="20" height="10" aria-hidden="true">
                <line x1="10" y1="1" x2="10" y2="9" stroke="var(--warn)" strokeWidth="2.2" />
                <circle cx="10" cy="5" r="2.6" fill="var(--warn)" />
              </svg>
              <span>Erro máx. ‖f − f̂‖∞</span>
            </span>
          </div>
          <span className="ual-formula-tag">{activeMeta.formula}</span>
        </div>

        <svg
          className="ual-svg"
          viewBox={`0 0 ${width} ${height}`}
          role="img"
          aria-label={`Gráfico de ${activeMeta.label} em [0, 1] aproximada por ${neurons} neurônios ReLU com erro máximo ${formatErrorPt(approx.maxError)}`}
        >
          {/* Grade horizontal */}
          {yTicks.map((yt) => {
            const py = toSvgY(yt);
            const isZero = yt === 0;
            return (
              <g key={`y-${yt}`}>
                <line
                  x1={padLeft}
                  y1={py}
                  x2={padLeft + plotW}
                  y2={py}
                  stroke={isZero ? 'var(--border-strong)' : 'var(--line)'}
                  strokeWidth={isZero ? 1.15 : 0.9}
                  strokeDasharray={isZero ? undefined : '3 3'}
                />
                <text x={padLeft - 8} y={py + 4} textAnchor="end" className="ual-axis-text">
                  {formatPt(yt, 1)}
                </text>
              </g>
            );
          })}

          {/* Grade vertical */}
          {xTicks.map((xt) => {
            const px = toSvgX(xt);
            return (
              <g key={`x-${xt}`}>
                <line
                  x1={px}
                  y1={padTop}
                  x2={px}
                  y2={padTop + plotH}
                  stroke="var(--line)"
                  strokeWidth={0.85}
                  strokeDasharray="3 3"
                />
                <text x={px} y={padTop + plotH + 17} textAnchor="middle" className="ual-axis-text">
                  {formatPt(xt, 2)}
                </text>
              </g>
            );
          })}

          {/* Moldura dos eixos */}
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
          <text x={padLeft + plotW / 2} y={height - 6} textAnchor="middle" className="ual-axis-title">
            Entrada x ∈ [0, 1]
          </text>
          <text
            x={15}
            y={padTop + plotH / 2}
            textAnchor="middle"
            transform={`rotate(-90 15 ${padTop + plotH / 2})`}
            className="ual-axis-title"
          >
            Saída y
          </text>

          {/* Região sombreada de erro */}
          <path d={errorAreaPath} fill="var(--warn)" fillOpacity={0.14} />

          {/* Curva alvo f(x) */}
          <path
            d={targetPath}
            fill="none"
            stroke="var(--chart-1)"
            strokeWidth={2.2}
            strokeDasharray="6 4"
            strokeLinecap="round"
          />

          {/* Aproximação linear por partes ReLU */}
          <path
            d={approxPath}
            fill="none"
            stroke="var(--accent)"
            strokeWidth={2.5}
            strokeLinejoin="round"
            strokeLinecap="round"
          />

          {/* Marcadores nos nós de quebra (knots) */}
          {approx.knots.map((tx, idx) => (
            <circle
              key={`knot-${idx}`}
              cx={toSvgX(tx)}
              cy={toSvgY(approx.knotValues[idx])}
              r={neurons <= 16 ? 3.4 : neurons <= 28 ? 2.6 : 2.1}
              fill="var(--paper)"
              stroke="var(--accent)"
              strokeWidth={1.8}
            />
          ))}

          {/* Destaque do erro máximo |f(x*) - f_hat(x*)| */}
          <g>
            <line
              x1={errXSvg}
              y1={errY1Svg}
              x2={errXSvg}
              y2={errY2Svg}
              stroke="var(--warn)"
              strokeWidth={2.6}
              strokeLinecap="round"
            />
            <circle cx={errXSvg} cy={errY1Svg} r={3.5} fill="var(--warn)" />
            <circle
              cx={errXSvg}
              cy={errY2Svg}
              r={3.5}
              fill="var(--paper)"
              stroke="var(--warn)"
              strokeWidth={2}
            />
            <line
              x1={errXSvg}
              y1={errBadge.anchorY}
              x2={errBadge.cx}
              y2={errBadge.edgeY}
              stroke="var(--warn)"
              strokeOpacity={0.65}
              strokeWidth={1.1}
              strokeDasharray="2.5 2.5"
            />
            <rect
              x={errBadge.x}
              y={errBadge.y}
              width={errBadge.w}
              height={errBadge.h}
              rx={5}
              fill="var(--surface, #efede6)"
              fillOpacity={0.96}
              stroke="var(--warn)"
              strokeOpacity={0.48}
              strokeWidth={1}
            />
            <text
              x={errBadge.cx}
              y={errBadge.cy + 3.8}
              textAnchor="middle"
              className="ual-err-tag"
            >
              {errLabelText}
            </text>
          </g>
        </svg>

        <div className="ual-footnote">
          Construção exata: <code>f̂(x) = c₀ + Σ aⱼ·ReLU(x − tⱼ)</code> com{' '}
          <code>c₀ = {formatPt(approx.c0, 2)}</code>, nós uniformes <code>tⱼ = j/{neurons}</code> e
          pesos <code>aⱼ = sⱼ − sⱼ₋₁</code> (variação exata de inclinação em cada nó).
        </div>
      </div>
    </div>
  );
}

export const universalApproxLabWidget: WidgetDefinition<UniversalApproxProps> = {
  id: 'universal-approx-lab',
  bookSlug: 'fundamentos-dl-mlp',
  kind: 'interactive_lab',
  title: 'Aproximação universal 1D por unidades ReLU',
  propsSchema: universalApproxPropsSchema,
  defaultProps: UNIVERSAL_APPROX_DEFAULT_PROPS,
  Component: UniversalApproxLabComponent,
};

export default universalApproxLabWidget;

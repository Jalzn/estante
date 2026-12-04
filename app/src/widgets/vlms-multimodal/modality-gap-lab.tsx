import { useEffect, useId, useMemo, useState } from 'react';
import { z } from 'zod';
import type { WidgetDefinition } from '../types';

export const modalityGapPropsSchema = z
  .object({
    gapAngleDeg: z.number().min(0).max(150).default(48),
    temperature: z.number().min(0.02).max(1.0).default(0.07),
    shiftAlign: z.boolean().default(false),
  })
  .strict();

export type ModalityGapProps = z.infer<typeof modalityGapPropsSchema>;

export const MODALITY_GAP_DEFAULT_PROPS: ModalityGapProps = {
  gapAngleDeg: 48,
  temperature: 0.07,
  shiftAlign: false,
};

const GAP_PRESETS: ReadonlyArray<{ deg: number; label: string }> = [
  { deg: 0, label: '0°' },
  { deg: 48, label: '48° (CLIP)' },
  { deg: 90, label: '90°' },
  { deg: 135, label: '135°' },
];

// 6 conceitos distribuídos em um cone estreito típico de inicialização profunda
const NUM_CONCEPTS = 6;
const CONCEPT_OFFSETS_DEG = [-20, -12, -4, 4, 12, 20] as const;
const IMG_JITTER_DEG = [0.9, -0.7, 0.6, -0.8, 0.7, -0.6] as const;
const TXT_JITTER_DEG = [-0.7, 0.8, -0.5, 0.7, -0.6, 0.8] as const;

export interface Vec2 {
  x: number;
  y: number;
}

export interface ModalityMetricsSnapshot {
  images: Vec2[];
  texts: Vec2[];
  centroidImg: Vec2;
  centroidTxt: Vec2;
  gapNorm: number; // ||u_bar - v_bar||_2
  meanIntraDist: number; // distância euclidiana média intra-modal
  meanInterDist: number; // distância euclidiana média inter-modal (todos os pares)
  meanPosDist: number; // distância média dos pares positivos (i, i)
  infoNceLoss: number; // perda InfoNCE simétrica
  top1I2T: number; // fração [0, 1]
  top1T2I: number; // fração [0, 1]
  top1Mean: number; // média simétrica [0, 1]
}

export interface ModalityGapComputation {
  gapAngleDeg: number;
  temperature: number;
  shiftAlign: boolean;
  raw: ModalityMetricsSnapshot;
  shifted: ModalityMetricsSnapshot;
  active: ModalityMetricsSnapshot;
  coneImgMinRad: number;
  coneImgMaxRad: number;
  coneTxtMinRad: number;
  coneTxtMaxRad: number;
}

function formatPt(value: number, digits = 2): string {
  const safe = Math.abs(value) < 1e-12 ? 0 : value;
  return safe.toFixed(digits).replace('.', ',');
}

function logSumExp(values: number[]): number {
  let maxVal = -Infinity;
  for (let i = 0; i < values.length; i += 1) {
    if (values[i] > maxVal) maxVal = values[i];
  }
  let sum = 0;
  for (let i = 0; i < values.length; i += 1) {
    sum += Math.exp(values[i] - maxVal);
  }
  return maxVal + Math.log(sum);
}

function normalizeVec(v: Vec2): Vec2 {
  const n = Math.hypot(v.x, v.y);
  if (n < 1e-12) return { x: 0, y: 1 };
  return { x: v.x / n, y: v.y / n };
}

function computeCentroid(vecs: Vec2[]): Vec2 {
  let sx = 0;
  let sy = 0;
  for (let i = 0; i < vecs.length; i += 1) {
    sx += vecs[i].x;
    sy += vecs[i].y;
  }
  return { x: sx / vecs.length, y: sy / vecs.length };
}

function evaluateSnapshot(
  images: Vec2[],
  texts: Vec2[],
  temperature: number,
): ModalityMetricsSnapshot {
  const centroidImg = computeCentroid(images);
  const centroidTxt = computeCentroid(texts);
  const gapNorm = Math.hypot(centroidImg.x - centroidTxt.x, centroidImg.y - centroidTxt.y);

  // Distância média intra-modal (pares distintos dentro de imagem e dentro de texto)
  let intraSum = 0;
  let intraCount = 0;
  for (let i = 0; i < NUM_CONCEPTS; i += 1) {
    for (let j = i + 1; j < NUM_CONCEPTS; j += 1) {
      intraSum += Math.hypot(images[i].x - images[j].x, images[i].y - images[j].y);
      intraSum += Math.hypot(texts[i].x - texts[j].x, texts[i].y - texts[j].y);
      intraCount += 2;
    }
  }
  const meanIntraDist = intraSum / Math.max(1, intraCount);

  // Distância média inter-modal (todos os pares imagem-texto) e distância de positivos
  let interSum = 0;
  let posSum = 0;
  const sim: number[][] = [];
  for (let i = 0; i < NUM_CONCEPTS; i += 1) {
    const row: number[] = [];
    for (let j = 0; j < NUM_CONCEPTS; j += 1) {
      const d = Math.hypot(images[i].x - texts[j].x, images[i].y - texts[j].y);
      interSum += d;
      if (i === j) posSum += d;
      row.push(images[i].x * texts[j].x + images[i].y * texts[j].y);
    }
    sim.push(row);
  }
  const meanInterDist = interSum / (NUM_CONCEPTS * NUM_CONCEPTS);
  const meanPosDist = posSum / NUM_CONCEPTS;

  // Perda InfoNCE simétrica e recuperação top-1
  let lossI2T = 0;
  let lossT2I = 0;
  let hitsI2T = 0;
  let hitsT2I = 0;

  for (let i = 0; i < NUM_CONCEPTS; i += 1) {
    const rowLogits = sim[i].map((s) => s / temperature);
    lossI2T += logSumExp(rowLogits) - rowLogits[i];

    let bestJ = 0;
    for (let j = 1; j < NUM_CONCEPTS; j += 1) {
      if (sim[i][j] > sim[i][bestJ]) bestJ = j;
    }
    if (bestJ === i) hitsI2T += 1;

    const colLogits = sim.map((r) => r[i] / temperature);
    lossT2I += logSumExp(colLogits) - colLogits[i];

    let bestK = 0;
    for (let k = 1; k < NUM_CONCEPTS; k += 1) {
      if (sim[k][i] > sim[bestK][i]) bestK = k;
    }
    if (bestK === i) hitsT2I += 1;
  }

  const infoNceLoss = 0.5 * (lossI2T / NUM_CONCEPTS + lossT2I / NUM_CONCEPTS);
  const top1I2T = hitsI2T / NUM_CONCEPTS;
  const top1T2I = hitsT2I / NUM_CONCEPTS;

  return {
    images,
    texts,
    centroidImg,
    centroidTxt,
    gapNorm,
    meanIntraDist,
    meanInterDist,
    meanPosDist,
    infoNceLoss,
    top1I2T,
    top1T2I,
    top1Mean: 0.5 * (top1I2T + top1T2I),
  };
}

export function computeModalityGapMetrics(
  gapAngleDeg: number,
  temperature: number,
  shiftAlign: boolean,
): ModalityGapComputation {
  const safeDeg = Math.max(0, Math.min(150, gapAngleDeg));
  const safeTau = Math.max(0.02, Math.min(1.0, temperature));

  const imgCenterDeg = 90 + safeDeg / 2;
  const txtCenterDeg = 90 - safeDeg / 2;

  const rawImages: Vec2[] = [];
  const texts: Vec2[] = [];

  for (let i = 0; i < NUM_CONCEPTS; i += 1) {
    const th = ((imgCenterDeg + CONCEPT_OFFSETS_DEG[i] + IMG_JITTER_DEG[i]) * Math.PI) / 180;
    const ph = ((txtCenterDeg + CONCEPT_OFFSETS_DEG[i] + TXT_JITTER_DEG[i]) * Math.PI) / 180;
    rawImages.push({ x: Math.cos(th), y: Math.sin(th) });
    texts.push({ x: Math.cos(ph), y: Math.sin(ph) });
  }

  const raw = evaluateSnapshot(rawImages, texts, safeTau);

  // Centralização pós-hoc: u_i' = norm(u_i - u_bar + v_bar)
  const shiftedImages: Vec2[] = rawImages.map((u) =>
    normalizeVec({
      x: u.x - raw.centroidImg.x + raw.centroidTxt.x,
      y: u.y - raw.centroidImg.y + raw.centroidTxt.y,
    }),
  );
  const shifted = evaluateSnapshot(shiftedImages, texts, safeTau);

  const coneHalfSpan = 22;
  return {
    gapAngleDeg: safeDeg,
    temperature: safeTau,
    shiftAlign,
    raw,
    shifted,
    active: shiftAlign ? shifted : raw,
    coneImgMinRad: ((imgCenterDeg - coneHalfSpan) * Math.PI) / 180,
    coneImgMaxRad: ((imgCenterDeg + coneHalfSpan) * Math.PI) / 180,
    coneTxtMinRad: ((txtCenterDeg - coneHalfSpan) * Math.PI) / 180,
    coneTxtMaxRad: ((txtCenterDeg + coneHalfSpan) * Math.PI) / 180,
  };
}

function buildConePath(
  cx: number,
  cy: number,
  r: number,
  startRad: number,
  endRad: number,
): string {
  const x1 = cx + Math.cos(startRad) * r;
  const y1 = cy - Math.sin(startRad) * r;
  const x2 = cx + Math.cos(endRad) * r;
  const y2 = cy - Math.sin(endRad) * r;
  // Em coordenadas SVG (y cresce para baixo), sentido anti-horário matemático = sweep 0
  return `M ${cx} ${cy} L ${x1} ${y1} A ${r} ${r} 0 0 0 ${x2} ${y2} Z`;
}

// Espalha ângulos de rótulos próximos (ex.: sob curvatura extrema na centralização pós-hoc)
// preservando a ordem angular e a média do grupo, sem mover os pontos reais na circunferência.
export function spreadLabelAngles(angles: number[], minGapRad: number): number[] {
  if (angles.length <= 1) return [...angles];
  const ref = angles[0];
  const unwrapped = angles.map((a) => {
    let d = a - ref;
    while (d > Math.PI) d -= 2 * Math.PI;
    while (d < -Math.PI) d += 2 * Math.PI;
    return ref + d;
  });
  const meanOrig = unwrapped.reduce((acc, v) => acc + v, 0) / unwrapped.length;
  const order = unwrapped
    .map((val, idx) => ({ val, idx }))
    .sort((a, b) => a.val - b.val);

  for (let pass = 0; pass < 12; pass += 1) {
    let moved = false;
    for (let i = 1; i < order.length; i += 1) {
      const gap = order[i].val - order[i - 1].val;
      if (gap < minGapRad) {
        const delta = 0.5 * (minGapRad - gap);
        order[i - 1].val -= delta;
        order[i].val += delta;
        moved = true;
      }
    }
    if (!moved) break;
  }

  const meanSpread = order.reduce((acc, item) => acc + item.val, 0) / order.length;
  const shift = meanOrig - meanSpread;
  const result = new Array<number>(angles.length);
  for (const item of order) {
    result[item.idx] = item.val + shift;
  }
  return result;
}

function ModalityGapLabComponent(props: ModalityGapProps) {
  const uid = useId();
  const [gapAngleDeg, setGapAngleDeg] = useState<number>(props.gapAngleDeg);
  const [temperature, setTemperature] = useState<number>(props.temperature);
  const [shiftAlign, setShiftAlign] = useState<boolean>(props.shiftAlign);

  useEffect(() => {
    setGapAngleDeg(props.gapAngleDeg);
    setTemperature(props.temperature);
    setShiftAlign(props.shiftAlign);
  }, [props.gapAngleDeg, props.temperature, props.shiftAlign]);

  const data = useMemo(
    () => computeModalityGapMetrics(gapAngleDeg, temperature, shiftAlign),
    [gapAngleDeg, temperature, shiftAlign],
  );

  const handleReset = () => {
    setGapAngleDeg(props.gapAngleDeg);
    setTemperature(props.temperature);
    setShiftAlign(props.shiftAlign);
  };

  // Geometria SVG Painel 1 (Círculo unitário S^1 com cones e centróides)
  const svgW = 360;
  const svgH = 336;
  const cx = 180;
  const cy = 176;
  const radius = 102;

  const active = data.active;
  const uBarX = cx + active.centroidImg.x * radius;
  const uBarY = cy - active.centroidImg.y * radius;
  const vBarX = cx + active.centroidTxt.x * radius;
  const vBarY = cy - active.centroidTxt.y * radius;
  const centroidDistPx = Math.hypot(uBarX - vBarX, uBarY - vBarY);

  // Geometria SVG Painel 2 (Distâncias + Comparação Antes/Depois)
  const barW = 360;
  const barH = 336;
  const maxDistBar = Math.max(
    1.8,
    data.raw.meanInterDist,
    data.raw.meanIntraDist,
    data.shifted.meanInterDist,
  );
  const maxLossBar = Math.max(2.2, data.raw.infoNceLoss, data.shifted.infoNceLoss);

  const isGapDominant = active.meanInterDist > active.meanIntraDist * 1.1;

  return (
    <div
      className="mgl-root"
      role="region"
      aria-label="Laboratório interativo da geometria do modality gap e centralização pós-hoc na circunferência unitária"
    >
      <style>{`
        .mgl-root {
          background: transparent;
          color: var(--ink);
          font-family: var(--font-sans, 'DM Sans', system-ui, -apple-system, sans-serif);
          font-variant-numeric: tabular-nums;
          box-sizing: border-box;
          width: 100%;
          max-width: 100%;
          overflow-x: clip;
        }
        .mgl-header {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 0.5rem;
          padding-bottom: 0.65rem;
          border-bottom: 1px solid var(--line);
        }
        .mgl-btn-group {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          gap: 0.35rem;
        }
        .mgl-group-label {
          font-size: 0.77rem;
          font-weight: 600;
          color: var(--muted);
          margin-right: 0.15rem;
        }
        .mgl-btn {
          min-height: 44px;
          padding: 0.35rem 0.66rem;
          border-radius: 7px;
          border: 1px solid var(--border-strong);
          background: transparent;
          color: var(--ink);
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.78rem;
          font-weight: 600;
          white-space: nowrap;
          cursor: pointer;
          transition: background-color 140ms ease, border-color 140ms ease, color 140ms ease;
        }
        .mgl-btn--sans {
          font-family: var(--font-sans, 'DM Sans', system-ui, -apple-system, sans-serif);
          font-weight: 500;
        }
        .mgl-btn:hover {
          background: var(--accent-soft);
          border-color: var(--accent);
        }
        .mgl-btn[data-active="true"] {
          background: var(--accent);
          color: var(--accent-ink, var(--paper));
          border-color: var(--accent);
        }
        .mgl-btn--reset {
          border-color: var(--line);
          color: var(--muted);
        }
        .mgl-btn:focus-visible,
        .mgl-range:focus-visible,
        .mgl-switch:focus-visible {
          outline: 2px solid var(--focus-ring);
          outline-offset: 2px;
        }
        .mgl-controls {
          display: grid;
          grid-template-columns: repeat(2, minmax(0, 1fr));
          gap: 0.75rem 1.1rem;
          padding: 0.75rem 0;
          border-bottom: 1px solid var(--line);
          align-items: center;
        }
        .mgl-switch-row {
          grid-column: 1 / -1;
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 0.5rem;
        }
        .mgl-switch {
          min-height: 44px;
          padding: 0.38rem 0.78rem;
          border-radius: 8px;
          border: 1.5px solid var(--border-strong);
          background: var(--surface);
          color: var(--ink);
          font-family: var(--font-sans, 'DM Sans', system-ui, -apple-system, sans-serif);
          font-size: 0.8rem;
          font-weight: 600;
          display: inline-flex;
          align-items: center;
          gap: 0.55rem;
          cursor: pointer;
          transition: background-color 140ms ease, border-color 140ms ease;
        }
        .mgl-switch[aria-checked="true"] {
          border-color: var(--accent);
          background: var(--accent-soft);
        }
        .mgl-switch-track {
          width: 34px;
          height: 19px;
          border-radius: 999px;
          background: var(--border-strong);
          position: relative;
          flex-shrink: 0;
          transition: background-color 140ms ease;
        }
        .mgl-switch[aria-checked="true"] .mgl-switch-track {
          background: var(--accent);
        }
        .mgl-switch-thumb {
          position: absolute;
          top: 2px;
          left: 2px;
          width: 15px;
          height: 15px;
          border-radius: 50%;
          background: var(--paper);
          transition: transform 140ms ease;
        }
        .mgl-switch[aria-checked="true"] .mgl-switch-thumb {
          transform: translateX(15px);
        }
        .mgl-slider-box { min-width: 0; }
        .mgl-slider-top {
          display: flex;
          flex-wrap: wrap;
          justify-content: space-between;
          align-items: baseline;
          gap: 0.3rem;
          margin-bottom: 0.25rem;
        }
        .mgl-slider-label {
          font-size: 0.79rem;
          font-weight: 600;
          color: var(--ink);
        }
        .mgl-pill {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.74rem;
          font-weight: 700;
          padding: 0.1rem 0.46rem;
          border-radius: 999px;
          background: var(--accent-soft);
          color: var(--accent);
          white-space: nowrap;
        }
        .mgl-range {
          width: 100%;
          accent-color: var(--accent);
          cursor: pointer;
          margin: 0;
          height: 28px;
          display: block;
        }
        .mgl-banner {
          margin-top: 0.7rem;
          padding: 0.52rem 0.78rem;
          border-radius: 8px;
          font-size: 0.8rem;
          line-height: 1.42;
          border-left: 3.5px solid var(--ok);
          background: var(--ok-soft, var(--accent-soft));
          color: var(--ink);
        }
        .mgl-banner--warn {
          border-left-color: var(--warn);
          background: var(--warn-soft, var(--surface));
        }
        .mgl-metrics {
          display: grid;
          grid-template-columns: repeat(4, minmax(0, 1fr));
          padding: 0.7rem 0;
          border-bottom: 1px solid var(--line);
          gap: 0.5rem 0;
        }
        .mgl-metric { padding: 0 0.7rem; min-width: 0; }
        .mgl-metric:first-child { padding-left: 0; }
        .mgl-metric:last-child { padding-right: 0; }
        .mgl-metric + .mgl-metric { border-left: 1px solid var(--line); }
        .mgl-metric-label {
          font-size: 0.72rem;
          color: var(--muted);
          margin-bottom: 0.14rem;
          line-height: 1.25;
        }
        .mgl-metric-value {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.96rem;
          font-weight: 700;
          color: var(--ink);
          line-height: 1.25;
        }
        .mgl-metric-value--ok { color: var(--ok); }
        .mgl-metric-value--warn { color: var(--warn); }
        .mgl-metric-value--accent { color: var(--accent); }
        .mgl-metric-sub {
          font-size: 0.7rem;
          color: var(--muted);
          margin-top: 0.12rem;
          line-height: 1.25;
        }
        .mgl-panels {
          display: grid;
          grid-template-columns: repeat(2, minmax(0, 1fr));
          gap: 0.9rem;
          padding-top: 0.8rem;
        }
        .mgl-panel {
          display: flex;
          flex-direction: column;
          gap: 0.45rem;
          padding: 0.72rem;
          border-radius: 10px;
          background: var(--surface);
          border: 1px solid var(--line);
          min-width: 0;
        }
        .mgl-panel-head {
          display: flex;
          flex-wrap: wrap;
          align-items: baseline;
          justify-content: space-between;
          gap: 0.35rem;
        }
        .mgl-panel-title {
          font-size: 0.82rem;
          font-weight: 700;
          color: var(--ink);
        }
        .mgl-panel-sub {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.72rem;
          color: var(--muted);
        }
        .mgl-svg {
          width: 100%;
          height: auto;
          display: block;
          background: var(--paper);
          border: 1px solid var(--line);
          border-radius: 8px;
        }
        .mgl-note {
          margin: 0.1rem 0 0;
          font-size: 0.76rem;
          line-height: 1.45;
          color: var(--muted);
        }
        @media (max-width: 720px) {
          .mgl-controls { grid-template-columns: 1fr; }
          .mgl-metrics {
            grid-template-columns: repeat(2, minmax(0, 1fr));
            row-gap: 0.65rem;
          }
          .mgl-metric:nth-child(3) {
            padding-left: 0;
            border-left: none;
          }
          .mgl-panels { grid-template-columns: 1fr; }
        }
      `}</style>

      <div className="mgl-header">
        <div className="mgl-btn-group" role="group" aria-label="Ângulos rápidos do modality gap">
          <span className="mgl-group-label">Ângulo do gap:</span>
          {GAP_PRESETS.map((preset) => (
            <button
              key={preset.deg}
              type="button"
              className="mgl-btn"
              data-active={Math.abs(gapAngleDeg - preset.deg) < 0.5}
              aria-label={`Definir ângulo do modality gap igual a ${preset.label}`}
              onClick={() => setGapAngleDeg(preset.deg)}
            >
              {preset.label}
            </button>
          ))}
        </div>

        <button
          type="button"
          className="mgl-btn mgl-btn--sans mgl-btn--reset"
          aria-label="Resetar parâmetros do laboratório de modality gap"
          onClick={handleReset}
        >
          Resetar
        </button>
      </div>

      <div className="mgl-controls">
        <div className="mgl-slider-box">
          <div className="mgl-slider-top">
            <label className="mgl-slider-label" htmlFor={`${uid}-gap`}>
              Separação angular Δ_gap (0°–150°)
            </label>
            <span className="mgl-pill">Δ = {formatPt(data.gapAngleDeg, 0)}°</span>
          </div>
          <input
            id={`${uid}-gap`}
            className="mgl-range"
            type="range"
            min={0}
            max={150}
            step={1}
            value={data.gapAngleDeg}
            aria-label="Ângulo de separação do modality gap entre cones de imagem e texto em graus"
            onChange={(e) => setGapAngleDeg(Number(e.target.value))}
          />
        </div>

        <div className="mgl-slider-box">
          <div className="mgl-slider-top">
            <label className="mgl-slider-label" htmlFor={`${uid}-tau`}>
              Temperatura τ (0,02–1,00)
            </label>
            <span className="mgl-pill">τ = {formatPt(data.temperature, 2)}</span>
          </div>
          <input
            id={`${uid}-tau`}
            className="mgl-range"
            type="range"
            min={0.02}
            max={1.0}
            step={0.01}
            value={data.temperature}
            aria-label="Temperatura contrastiva tau"
            onChange={(e) => setTemperature(Number(e.target.value))}
          />
        </div>

        <div className="mgl-switch-row">
          <button
            type="button"
            role="switch"
            aria-checked={shiftAlign}
            className="mgl-switch"
            aria-label="Ativar ou desativar centralização pós-hoc deslocando imagens por u_i menos u barra mais v barra"
            onClick={() => setShiftAlign((prev) => !prev)}
          >
            <span className="mgl-switch-track" aria-hidden="true">
              <span className="mgl-switch-thumb" />
            </span>
            <span>Centralização pós-hoc (uᵢ − ū + v̄)</span>
          </button>

          <span className="mgl-pill">
            ‖ū − v̄‖₂ = {formatPt(active.gapNorm, 3)}
          </span>
        </div>
      </div>

      <div
        className={`mgl-banner${isGapDominant ? ' mgl-banner--warn' : ''}`}
        aria-live="polite"
      >
        {shiftAlign ? (
          data.gapAngleDeg > 105 ? (
            <>
              <strong>Limite da translação pura em Δ = {formatPt(data.gapAngleDeg, 0)}°:</strong>{' '}
              <code>uᵢ − ū + v̄</code> fecha o hiato de centróides (de{' '}
              {formatPt(data.raw.gapNorm, 2)} para <strong>{formatPt(active.gapNorm, 3)}</strong>) e
              reduz a perda <em>InfoNCE</em>, mas sob cones quase opostos a curvatura da esfera
              distorce a ordem local — exigindo alinhamento rotacional (Procrustes) além da
              translação.
            </>
          ) : (
            <>
              <strong>Centralização pós-hoc ativa:</strong> deslocar as imagens por{' '}
              <code>uᵢ − ū + v̄</code> e renormalizar sobre S¹ reduz o hiato de centróides de{' '}
              {formatPt(data.raw.gapNorm, 2)} para <strong>{formatPt(active.gapNorm, 3)}</strong>,
              levando a recuperação <em>top-1</em> de {formatPt(data.raw.top1Mean * 100, 1)}% para{' '}
              <strong>{formatPt(active.top1Mean * 100, 1)}%</strong>.
            </>
          )
        ) : isGapDominant ? (
          <>
            <strong>Modality gap pronunciado (Δ = {formatPt(data.gapAngleDeg, 0)}°):</strong> a
            distância intermodal média ({formatPt(active.meanInterDist, 2)}) supera a intramodal (
            {formatPt(active.meanIntraDist, 2)}). Imagens estão mais próximas de outras imagens do
            que das próprias legendas — ative a centralização pós-hoc para observar o fechamento do
            hiato.
          </>
        ) : (
          <>
            <strong>Cones sobrepostos (Δ = {formatPt(data.gapAngleDeg, 0)}°):</strong> os dois
            hemisférios coincidem (‖ū − v̄‖₂ = {formatPt(active.gapNorm, 3)}), com distância média dos
            pares positivos em {formatPt(active.meanPosDist, 3)} e recuperação <em>top-1</em> de{' '}
            {formatPt(active.top1Mean * 100, 1)}%.
          </>
        )}
      </div>

      <div className="mgl-metrics">
        <div className="mgl-metric">
          <div className="mgl-metric-label">Norma do gap ‖ū − v̄‖₂</div>
          <div
            className={`mgl-metric-value ${active.gapNorm > 0.3 ? 'mgl-metric-value--warn' : 'mgl-metric-value--ok'}`}
          >
            {formatPt(active.gapNorm, 3)}
          </div>
          <div className="mgl-metric-sub">
            {shiftAlign ? `Antes: ${formatPt(data.raw.gapNorm, 3)}` : 'Sem centralização'}
          </div>
        </div>

        <div className="mgl-metric">
          <div className="mgl-metric-label">Dist. intra vs. intermodal</div>
          <div
            className={`mgl-metric-value ${isGapDominant ? 'mgl-metric-value--warn' : 'mgl-metric-value--accent'}`}
          >
            {formatPt(active.meanIntraDist, 2)} / {formatPt(active.meanInterDist, 2)}
          </div>
          <div className="mgl-metric-sub">
            {isGapDominant ? 'd_inter > d_intra (separados)' : 'Modalidades misturadas'}
          </div>
        </div>

        <div className="mgl-metric">
          <div className="mgl-metric-label">Perda InfoNCE (τ = {formatPt(data.temperature, 2)})</div>
          <div
            className={`mgl-metric-value ${active.infoNceLoss > 1.2 ? 'mgl-metric-value--warn' : 'mgl-metric-value--ok'}`}
          >
            {formatPt(active.infoNceLoss, 3)} nats
          </div>
          <div className="mgl-metric-sub">
            {shiftAlign
              ? `Antes: ${formatPt(data.raw.infoNceLoss, 3)} nats`
              : `Após shift: ${formatPt(data.shifted.infoNceLoss, 3)}`}
          </div>
        </div>

        <div className="mgl-metric">
          <div className="mgl-metric-label">Recuperação top-1</div>
          <div
            className={`mgl-metric-value ${active.top1Mean < 0.8 ? 'mgl-metric-value--warn' : 'mgl-metric-value--ok'}`}
          >
            {formatPt(active.top1Mean * 100, 1)}%
          </div>
          <div className="mgl-metric-sub">
            I→T: {formatPt(active.top1I2T * 100, 0)}% · T→I: {formatPt(active.top1T2I * 100, 0)}%
          </div>
        </div>
      </div>

      <div className="mgl-panels">
        {/* Painel 1: Círculo unitário S^1 com os 2 cones e vetores centróides */}
        <div className="mgl-panel">
          <div className="mgl-panel-head">
            <span className="mgl-panel-title">Cones em S¹ e segmento do gap</span>
            <span className="mgl-panel-sub">● imagens (azul) · ◆ textos (laranja)</span>
          </div>

          <svg
            className="mgl-svg"
            viewBox={`0 0 ${svgW} ${svgH}`}
            role="img"
            aria-label={`Círculo unitário S^1 com cones de imagem e texto separados por ${formatPt(data.gapAngleDeg, 0)} graus, centralização pós-hoc ${shiftAlign ? 'ativada' : 'desativada'}, norma do gap ${formatPt(active.gapNorm, 3)}`}
          >
            <defs>
              <marker
                id={`${uid}-arrow-img`}
                viewBox="0 0 10 10"
                refX="7"
                refY="5"
                markerWidth="5.5"
                markerHeight="5.5"
                orient="auto-start-reverse"
              >
                <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="var(--chart-1, #006ba4)" />
              </marker>
              <marker
                id={`${uid}-arrow-txt`}
                viewBox="0 0 10 10"
                refX="7"
                refY="5"
                markerWidth="5.5"
                markerHeight="5.5"
                orient="auto-start-reverse"
              >
                <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="var(--chart-2, #b85000)" />
              </marker>
            </defs>

            {/* Eixos discretos */}
            <line
              x1={cx - radius - 22}
              y1={cy}
              x2={cx + radius + 22}
              y2={cy}
              stroke="var(--line)"
              strokeWidth="1"
              strokeDasharray="3 3"
            />
            <line
              x1={cx}
              y1={cy - radius - 22}
              x2={cx}
              y2={cy + radius + 22}
              stroke="var(--line)"
              strokeWidth="1"
              strokeDasharray="3 3"
            />

            {/* Cone original de imagens (fantasma tracejado quando centralização está ligada) */}
            <path
              d={buildConePath(cx, cy, radius, data.coneImgMinRad, data.coneImgMaxRad)}
              fill="var(--chart-1, #006ba4)"
              fillOpacity={shiftAlign ? 0.06 : 0.14}
              stroke="var(--chart-1, #006ba4)"
              strokeOpacity={shiftAlign ? 0.35 : 0.5}
              strokeWidth="1"
              strokeDasharray={shiftAlign ? '4 3' : undefined}
            />

            {/* Cone de textos */}
            <path
              d={buildConePath(cx, cy, radius, data.coneTxtMinRad, data.coneTxtMaxRad)}
              fill="var(--chart-2, #b85000)"
              fillOpacity={0.14}
              stroke="var(--chart-2, #b85000)"
              strokeOpacity={0.5}
              strokeWidth="1"
            />

            {/* Circunferência unitária */}
            <circle
              cx={cx}
              cy={cy}
              r={radius}
              fill="none"
              stroke="var(--border-strong)"
              strokeWidth="1.5"
            />

            {/* Segmento do modality gap entre os centróides */}
            {centroidDistPx > 2 && (
              <line
                x1={uBarX}
                y1={uBarY}
                x2={vBarX}
                y2={vBarY}
                stroke={active.gapNorm > 0.2 ? 'var(--warn)' : 'var(--ok)'}
                strokeWidth="2.4"
                strokeDasharray="4 2.5"
              />
            )}

            {/* Vetor centróide das imagens (u_bar) */}
            <line
              x1={cx}
              y1={cy}
              x2={uBarX}
              y2={uBarY}
              stroke="var(--chart-1, #006ba4)"
              strokeWidth="2.1"
              markerEnd={`url(#${uid}-arrow-img)`}
            />

            {/* Vetor centróide dos textos (v_bar) */}
            <line
              x1={cx}
              y1={cy}
              x2={vBarX}
              y2={vBarY}
              stroke="var(--chart-2, #b85000)"
              strokeWidth="2.1"
              markerEnd={`url(#${uid}-arrow-txt)`}
            />

            {/* Rótulos sem sobreposição dos centróides ū e v̄ + pílula Δ */}
            {(() => {
              const uNorm = Math.hypot(active.centroidImg.x, active.centroidImg.y) || 1;
              const vNorm = Math.hypot(active.centroidTxt.x, active.centroidTxt.y) || 1;
              const uxDir = active.centroidImg.x / uNorm;
              const uyDir = -active.centroidImg.y / uNorm; // direção SVG do vetor ū
              const vxDir = active.centroidTxt.x / vNorm;
              const vyDir = -active.centroidTxt.y / vNorm; // direção SVG do vetor v̄

              if (centroidDistPx < 28) {
                const mx = 0.5 * (uxDir + vxDir);
                const my = 0.5 * (uyDir + vyDir);
                const mNorm = Math.hypot(mx, my) || 1;
                const dx = mx / mNorm;
                const dy = my / mNorm;
                // Perpendicular à seta compartilhada no raio interno 0,56 * radius
                const baseX = cx + dx * (radius * 0.56);
                const baseY = cy + dy * (radius * 0.56);
                const px = dy;
                const py = -dx;
                return (
                  <g>
                    <text
                      x={baseX + px * 15}
                      y={baseY + py * 15 + 3.5}
                      textAnchor="middle"
                      fontSize="10.5"
                      fontWeight="700"
                      fill="var(--chart-1, #006ba4)"
                      fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                    >
                      ū
                    </text>
                    <text
                      x={baseX - px * 15}
                      y={baseY - py * 15 + 3.5}
                      textAnchor="middle"
                      fontSize="10.5"
                      fontWeight="700"
                      fill="var(--chart-2, #b85000)"
                      fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                    >
                      v̄
                    </text>
                  </g>
                );
              }

              // Vetor ū fica no quadrante esquerdo: desloca rótulo para fora (esquerda/baixo) ao meio da haste
              const uLabelR = radius * 0.56;
              const uPerpX = uyDir; // rotaciona (uxDir, uyDir) para fora do eixo central
              const uPerpY = -uxDir;
              const uLblX = cx + uxDir * uLabelR + uPerpX * 15;
              const uLblY = cy + uyDir * uLabelR + uPerpY * 15;

              // Vetor v̄ fica no quadrante direito: desloca rótulo para fora (direita/baixo) ao meio da haste
              const vPerpX = -vyDir;
              const vPerpY = vxDir;
              const vLblX = cx + vxDir * uLabelR + vPerpX * 15;
              const vLblY = cy + vyDir * uLabelR + vPerpY * 15;

              const midX = (uBarX + vBarX) / 2;
              const midY = (uBarY + vBarY) / 2;
              const placePillAbove = midY >= cy - 30;
              const pillX = midX;
              const pillY = placePillAbove ? midY - 24 : Math.min(cy - 22, midY + 24);
              const leaderY1 = placePillAbove ? midY - 3 : midY + 3;
              const leaderY2 = placePillAbove ? pillY + 9 : pillY - 9;

              return (
                <g>
                  <text
                    x={uLblX}
                    y={uLblY + 3.5}
                    textAnchor="middle"
                    fontSize="10.5"
                    fontWeight="700"
                    fill="var(--chart-1, #006ba4)"
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    ū
                  </text>
                  <text
                    x={vLblX}
                    y={vLblY + 3.5}
                    textAnchor="middle"
                    fontSize="10.5"
                    fontWeight="700"
                    fill="var(--chart-2, #b85000)"
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    v̄
                  </text>
                  {/* Linha guia sutil entre o ponto médio da corda e a pílula Δ */}
                  <line
                    x1={midX}
                    y1={leaderY1}
                    x2={pillX}
                    y2={leaderY2}
                    stroke="var(--warn)"
                    strokeWidth="1"
                    strokeOpacity="0.65"
                    strokeDasharray="2 2"
                  />
                  {/* Pílula do valor do gap em zona limpa central */}
                  <g transform={`translate(${pillX}, ${pillY})`}>
                    <rect
                      x={-31}
                      y={-9}
                      width={62}
                      height={17}
                      rx="8.5"
                      fill="var(--paper)"
                      stroke="var(--warn)"
                      strokeWidth="1"
                    />
                    <text
                      x={0}
                      y={2.5}
                      textAnchor="middle"
                      fontSize="9.5"
                      fontWeight="700"
                      fill="var(--warn)"
                      fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                    >
                      Δ={formatPt(active.gapNorm, 2)}
                    </text>
                  </g>
                </g>
              );
            })()}

            {/* Origem */}
            <circle cx={cx} cy={cy} r="2.8" fill="var(--ink)" />

            {/* Pontos de imagem e texto (índices 1..6 posicionados fora da circunferência sem colisões) */}
            {(() => {
              const conesOverlap = shiftAlign || data.gapAngleDeg < 46;
              const imgLabelR = radius + 16;
              const txtLabelR = conesOverlap ? radius + 30 : radius + 16;
              const minGapRad = (7.2 * Math.PI) / 180;
              const imgLabelAngles = spreadLabelAngles(
                active.images.map((u) => Math.atan2(u.y, u.x)),
                minGapRad,
              );
              const txtLabelAngles = spreadLabelAngles(
                active.texts.map((v) => Math.atan2(v.y, v.x)),
                minGapRad,
              );

              return active.images.map((u, i) => {
                const v = active.texts[i];
                const ix = cx + u.x * radius;
                const iy = cy - u.y * radius;
                const tx = cx + v.x * radius;
                const ty = cy - v.y * radius;

                const angU = imgLabelAngles[i];
                const angV = txtLabelAngles[i];
                const lix = cx + Math.cos(angU) * imgLabelR;
                const liy = cy - Math.sin(angU) * imgLabelR;
                const ltx = cx + Math.cos(angV) * txtLabelR;
                const lty = cy - Math.sin(angV) * txtLabelR;

                const d = 5;
                const diamond = `M ${tx} ${ty - d} L ${tx + d} ${ty} L ${tx} ${ty + d} L ${tx - d} ${ty} Z`;

                return (
                  <g key={`pt-${i}`}>
                    <circle
                      cx={ix}
                      cy={iy}
                      r="5"
                      fill="var(--chart-1, #006ba4)"
                      stroke="var(--paper)"
                      strokeWidth="1.2"
                    />
                    <path
                      d={diamond}
                      fill="var(--chart-2, #b85000)"
                      stroke="var(--paper)"
                      strokeWidth="1.1"
                    />
                    <text
                      x={lix}
                      y={liy + 3.5}
                      textAnchor="middle"
                      fontSize="9.2"
                      fontWeight="700"
                      fill="var(--chart-1, #006ba4)"
                      fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                    >
                      {i + 1}
                    </text>
                    <text
                      x={ltx}
                      y={lty + 3.5}
                      textAnchor="middle"
                      fontSize="9.2"
                      fontWeight="700"
                      fill="var(--chart-2, #b85000)"
                      fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                    >
                      {i + 1}
                    </text>
                  </g>
                );
              });
            })()}

            {/* Marcador de ângulo na base limpa */}
            <text
              x={cx}
              y={svgH - 12}
              textAnchor="middle"
              fontSize="10"
              fontWeight="600"
              fill="var(--muted)"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              {shiftAlign
                ? `Cone de imagens deslocado → centróide em v̄ (gap = ${formatPt(active.gapNorm, 3)})`
                : `Separação dos cones: ${formatPt(data.gapAngleDeg, 0)}° · ‖ū − v̄‖₂ = ${formatPt(active.gapNorm, 3)}`}
            </text>
          </svg>

          <p className="mgl-note">
            Os setores sombreados ilustram o efeito de cone de codificadores profundos. Índices
            externos em azul identificam imagens u₁–u₆ e em laranja identificam textos v₁–v₆.
          </p>
        </div>

        {/* Painel 2: Distâncias intra vs. intermodal e efeito do fechamento pós-hoc */}
        <div className="mgl-panel">
          <div className="mgl-panel-head">
            <span className="mgl-panel-title">Assinatura geométrica e efeito pós-hoc</span>
            <span className="mgl-panel-sub">Antes vs. uᵢ − ū + v̄</span>
          </div>

          <svg
            className="mgl-svg"
            viewBox={`0 0 ${barW} ${barH}`}
            role="img"
            aria-label={`Comparação de distâncias euclidianas intra e intermodal, perda InfoNCE e recuperação top-1 antes e depois da centralização pós-hoc`}
          >
            {/* Seção 1: Distâncias euclidianas no estado ativo */}
            <text
              x={16}
              y={22}
              fontSize="10.5"
              fontWeight="700"
              fill="var(--ink)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              ① Distâncias euclidianas médias ({shiftAlign ? 'após centralização' : 'estado bruto'})
            </text>

            {[
              {
                label: 'Intra-modal',
                val: active.meanIntraDist,
                color: 'var(--chart-1, #006ba4)',
              },
              {
                label: 'Inter-modal',
                val: active.meanInterDist,
                color: isGapDominant ? 'var(--warn)' : 'var(--chart-3, #007556)',
              },
              {
                label: 'Pares positivos',
                val: active.meanPosDist,
                color: active.meanPosDist > active.meanIntraDist ? 'var(--warn)' : 'var(--ok)',
              },
            ].map((item, idx) => {
              const y = 38 + idx * 30;
              const barX = 112;
              const maxW = 186;
              const w = Math.max(2, Math.min(1, item.val / maxDistBar) * maxW);
              return (
                <g key={item.label}>
                  <text
                    x={104}
                    y={y + 13}
                    textAnchor="end"
                    fontSize="10"
                    fontWeight="600"
                    fill="var(--ink)"
                    fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
                  >
                    {item.label}
                  </text>
                  <rect
                    x={barX}
                    y={y + 2}
                    width={maxW}
                    height={14}
                    rx="3.5"
                    fill="var(--surface)"
                    stroke="var(--line)"
                    strokeWidth="0.8"
                  />
                  <rect
                    x={barX}
                    y={y + 2}
                    width={w}
                    height={14}
                    rx="3.5"
                    fill={item.color}
                  />
                  <text
                    x={barW - 14}
                    y={y + 13}
                    textAnchor="end"
                    fontSize="10"
                    fontWeight="700"
                    fill="var(--ink)"
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    {formatPt(item.val, 2)}
                  </text>
                </g>
              );
            })}

            <line
              x1={16}
              y1={140}
              x2={barW - 16}
              y2={140}
              stroke="var(--line)"
              strokeWidth="1"
            />

            {/* Seção 2: Perda InfoNCE Antes vs. Depois */}
            <text
              x={16}
              y={162}
              fontSize="10.5"
              fontWeight="700"
              fill="var(--ink)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              ② Perda InfoNCE (nats, menor é melhor)
            </text>

            {[
              {
                label: 'Sem shift',
                val: data.raw.infoNceLoss,
                activeRow: !shiftAlign,
                color: 'var(--warn)',
              },
              {
                label: 'Com shift',
                val: data.shifted.infoNceLoss,
                activeRow: shiftAlign,
                color: 'var(--ok)',
              },
            ].map((item, idx) => {
              const y = 176 + idx * 28;
              const barX = 96;
              const maxW = 196;
              const w = Math.max(3, Math.min(1, item.val / maxLossBar) * maxW);
              return (
                <g key={item.label}>
                  <text
                    x={88}
                    y={y + 13}
                    textAnchor="end"
                    fontSize="10"
                    fontWeight={item.activeRow ? '700' : '500'}
                    fill={item.activeRow ? 'var(--ink)' : 'var(--muted)'}
                    fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
                  >
                    {item.label}
                  </text>
                  <rect
                    x={barX}
                    y={y + 2}
                    width={maxW}
                    height={14}
                    rx="3.5"
                    fill="var(--surface)"
                    stroke={item.activeRow ? 'var(--border-strong)' : 'var(--line)'}
                    strokeWidth="0.9"
                  />
                  <rect
                    x={barX}
                    y={y + 2}
                    width={w}
                    height={14}
                    rx="3.5"
                    fill={item.color}
                    fillOpacity={item.activeRow ? 0.95 : 0.4}
                  />
                  <text
                    x={barW - 14}
                    y={y + 13}
                    textAnchor="end"
                    fontSize="10"
                    fontWeight={item.activeRow ? '700' : '600'}
                    fill={item.activeRow ? 'var(--ink)' : 'var(--muted)'}
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    {formatPt(item.val, 2)}
                  </text>
                </g>
              );
            })}

            <line
              x1={16}
              y1={240}
              x2={barW - 16}
              y2={240}
              stroke="var(--line)"
              strokeWidth="1"
            />

            {/* Seção 3: Recuperação Top-1 Antes vs. Depois */}
            <text
              x={16}
              y={260}
              fontSize="10.5"
              fontWeight="700"
              fill="var(--ink)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              ③ Recuperação top-1 simétrica (maior é melhor)
            </text>

            {[
              {
                label: 'Sem shift',
                val: data.raw.top1Mean,
                activeRow: !shiftAlign,
                color: 'var(--chart-2, #b85000)',
              },
              {
                label: 'Com shift',
                val: data.shifted.top1Mean,
                activeRow: shiftAlign,
                color: 'var(--accent)',
              },
            ].map((item, idx) => {
              const y = 274 + idx * 28;
              const barX = 96;
              const maxW = 196;
              const w = Math.max(3, item.val * maxW);
              return (
                <g key={item.label}>
                  <text
                    x={88}
                    y={y + 13}
                    textAnchor="end"
                    fontSize="10"
                    fontWeight={item.activeRow ? '700' : '500'}
                    fill={item.activeRow ? 'var(--ink)' : 'var(--muted)'}
                    fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
                  >
                    {item.label}
                  </text>
                  <rect
                    x={barX}
                    y={y + 2}
                    width={maxW}
                    height={14}
                    rx="3.5"
                    fill="var(--surface)"
                    stroke={item.activeRow ? 'var(--border-strong)' : 'var(--line)'}
                    strokeWidth="0.9"
                  />
                  <rect
                    x={barX}
                    y={y + 2}
                    width={w}
                    height={14}
                    rx="3.5"
                    fill={item.color}
                    fillOpacity={item.activeRow ? 0.95 : 0.4}
                  />
                  <text
                    x={barW - 14}
                    y={y + 13}
                    textAnchor="end"
                    fontSize="10"
                    fontWeight={item.activeRow ? '700' : '600'}
                    fill={item.activeRow ? 'var(--ink)' : 'var(--muted)'}
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    {formatPt(item.val * 100, 1)}%
                  </text>
                </g>
              );
            })}
          </svg>

          <p className="mgl-note">
            Na perda <em>InfoNCE</em> com τ pequeno, gradientes contrastivos conseguem manter os
            cones separados em equilíbrio local; a translação pós-hoc <code>uᵢ − ū + v̄</code>{' '}
            elimina o deslocamento médio entre modalidades sem retreinar os codificadores.
          </p>
        </div>
      </div>
    </div>
  );
}

export const modalityGapLabWidget: WidgetDefinition<ModalityGapProps> = {
  id: 'modality-gap-lab',
  bookSlug: 'vlms-multimodal',
  kind: 'interactive_lab',
  title: 'Geometria do modality gap e centralização pós-hoc',
  propsSchema: modalityGapPropsSchema,
  defaultProps: MODALITY_GAP_DEFAULT_PROPS,
  Component: ModalityGapLabComponent,
};

export default modalityGapLabWidget;

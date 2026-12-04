import { useEffect, useId, useMemo, useState } from 'react';
import { z } from 'zod';
import type { WidgetDefinition } from '../types';

export const contrastiveSpherePropsSchema = z
  .object({
    temperature: z.number().min(0.01).max(1.0).default(0.07),
    alignmentSpread: z.number().min(0.0).max(1.2).default(0.2),
    batchSize: z.number().int().min(4).max(32768).default(16),
  })
  .strict();

export type ContrastiveSphereProps = z.infer<typeof contrastiveSpherePropsSchema>;

export const CONTRASTIVE_SPHERE_DEFAULT_PROPS: ContrastiveSphereProps = {
  temperature: 0.07,
  alignmentSpread: 0.2,
  batchSize: 16,
};

const TEMP_PRESETS: ReadonlyArray<{ value: number; label: string }> = [
  { value: 0.01, label: '0,01' },
  { value: 0.07, label: '0,07 (CLIP)' },
  { value: 0.25, label: '0,25' },
  { value: 1.0, label: '1,00' },
];

const BATCH_PRESETS = [4, 16, 256, 4096, 32768] as const;

// 6 pares imagem-texto bem espalhados em S^1 (ângulos base em graus + desvios relativos)
const NUM_PAIRS = 6;
const BASE_IMAGE_DEG = [18, 76, 137, 196, 255, 316] as const;
const TEXT_OFFSET_SIGNS = [1.0, -0.88, 0.78, -1.06, 0.92, -0.84] as const;

export interface SpherePairPoint {
  index: number;
  imgAngleRad: number;
  txtAngleRad: number;
  ux: number;
  uy: number;
  vx: number;
  vy: number;
  posCosine: number;
  sqDist: number;
}

export interface ContrastiveSphereComputation {
  temperature: number;
  alignmentSpread: number;
  batchSize: number;
  pairs: SpherePairPoint[];
  similarityMatrix: number[][]; // 6x6 cossenos
  softmaxI2T: number[][]; // 6x6 softmax linha a linha
  lossVis6: number; // InfoNCE simétrica exata no lote 6x6
  lossBatchB: number; // InfoNCE simétrica estendida para lote B
  miCeiling: number; // log B
  miLowerBound: number; // log B - L_InfoNCE(B)
  alignment: number; // E[||u_i - v_i||^2]
  uniformity: number; // log E_{i!=j}[exp(-2 ||u_i - u_j||^2)]
  diagMeanProb: number; // média da diagonal na softmax 6x6
  top1AccVis6: number; // acurácia top-1 nos 6 pares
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

export function computeContrastiveSphereMetrics(
  temperature: number,
  alignmentSpread: number,
  batchSize: number,
): ContrastiveSphereComputation {
  const safeTau = Math.max(0.01, Math.min(1.0, temperature));
  const safeSpread = Math.max(0.0, Math.min(1.2, alignmentSpread));
  const safeB = Math.max(4, Math.min(32768, Math.round(batchSize)));

  const pairs: SpherePairPoint[] = [];
  for (let i = 0; i < NUM_PAIRS; i += 1) {
    const imgAngleRad = (BASE_IMAGE_DEG[i] * Math.PI) / 180;
    const txtAngleRad = imgAngleRad + TEXT_OFFSET_SIGNS[i] * safeSpread;
    const ux = Math.cos(imgAngleRad);
    const uy = Math.sin(imgAngleRad);
    const vx = Math.cos(txtAngleRad);
    const vy = Math.sin(txtAngleRad);
    const posCosine = ux * vx + uy * vy;
    const sqDist = Math.max(0, 2 * (1 - posCosine));
    pairs.push({
      index: i + 1,
      imgAngleRad,
      txtAngleRad,
      ux,
      uy,
      vx,
      vy,
      posCosine,
      sqDist,
    });
  }

  // Matriz 6x6 de similaridade por cosseno
  const similarityMatrix: number[][] = [];
  for (let i = 0; i < NUM_PAIRS; i += 1) {
    const row: number[] = [];
    for (let j = 0; j < NUM_PAIRS; j += 1) {
      row.push(pairs[i].ux * pairs[j].vx + pairs[i].uy * pairs[j].vy);
    }
    similarityMatrix.push(row);
  }

  // Softmax I->T 6x6 e perdas InfoNCE simétricas (para 6 pares e para lote B)
  const softmaxI2T: number[][] = [];
  let lossI2T6 = 0;
  let lossT2I6 = 0;
  let lossI2TB = 0;
  let lossT2IB = 0;
  let diagProbSum = 0;
  let top1Hits = 0;

  const logScaleNeg = Math.log(safeB - 1) - Math.log(NUM_PAIRS - 1);

  for (let i = 0; i < NUM_PAIRS; i += 1) {
    const rowLogits = similarityMatrix[i].map((s) => s / safeTau);
    const rowLse = logSumExp(rowLogits);
    const probs = rowLogits.map((zVal) => Math.exp(zVal - rowLse));
    softmaxI2T.push(probs);

    const diagProb = probs[i];
    diagProbSum += diagProb;
    lossI2T6 += rowLse - rowLogits[i];

    // Verifica top-1 imagem -> texto
    let bestJ = 0;
    for (let j = 1; j < NUM_PAIRS; j += 1) {
      if (similarityMatrix[i][j] > similarityMatrix[i][bestJ]) {
        bestJ = j;
      }
    }
    if (bestJ === i) top1Hits += 1;

    // Extensão exata para B negativos preservando a densidade empírica dos negativos:
    // log(exp(z_ii) + ((B-1)/(N-1)) * sum_{j != i} exp(z_ij)) - z_ii
    const negLogitsRow: number[] = [];
    for (let j = 0; j < NUM_PAIRS; j += 1) {
      if (j !== i) negLogitsRow.push(rowLogits[j] + logScaleNeg);
    }
    const denomRowB = logSumExp([rowLogits[i], ...negLogitsRow]);
    lossI2TB += denomRowB - rowLogits[i];

    // Coluna i (texto -> imagem)
    const colLogits = similarityMatrix.map((row) => row[i] / safeTau);
    const colLse = logSumExp(colLogits);
    lossT2I6 += colLse - colLogits[i];

    const negLogitsCol: number[] = [];
    for (let k = 0; k < NUM_PAIRS; k += 1) {
      if (k !== i) negLogitsCol.push(colLogits[k] + logScaleNeg);
    }
    const denomColB = logSumExp([colLogits[i], ...negLogitsCol]);
    lossT2IB += denomColB - colLogits[i];
  }

  const lossVis6 = 0.5 * (lossI2T6 / NUM_PAIRS + lossT2I6 / NUM_PAIRS);
  const lossBatchB = 0.5 * (lossI2TB / NUM_PAIRS + lossT2IB / NUM_PAIRS);
  const miCeiling = Math.log(safeB);
  const miLowerBound = miCeiling - lossBatchB;

  // Alinhamento médio (Wang & Isola, 2020): E[||u_i - v_i||^2]
  const alignment = pairs.reduce((acc, p) => acc + p.sqDist, 0) / NUM_PAIRS;

  // Uniformidade média conjunta sobre imagens e textos (t = 2)
  let unifSum = 0;
  let pairCount = 0;
  for (let i = 0; i < NUM_PAIRS; i += 1) {
    for (let j = i + 1; j < NUM_PAIRS; j += 1) {
      const distU = (pairs[i].ux - pairs[j].ux) ** 2 + (pairs[i].uy - pairs[j].uy) ** 2;
      const distV = (pairs[i].vx - pairs[j].vx) ** 2 + (pairs[i].vy - pairs[j].vy) ** 2;
      unifSum += Math.exp(-2 * distU) + Math.exp(-2 * distV);
      pairCount += 2;
    }
  }
  const uniformity = Math.log(unifSum / Math.max(1, pairCount));

  return {
    temperature: safeTau,
    alignmentSpread: safeSpread,
    batchSize: safeB,
    pairs,
    similarityMatrix,
    softmaxI2T,
    lossVis6,
    lossBatchB,
    miCeiling,
    miLowerBound,
    alignment,
    uniformity,
    diagMeanProb: diagProbSum / NUM_PAIRS,
    top1AccVis6: top1Hits / NUM_PAIRS,
  };
}

function ContrastiveSphereLabComponent(props: ContrastiveSphereProps) {
  const uid = useId();
  const [temperature, setTemperature] = useState<number>(props.temperature);
  const [alignmentSpread, setAlignmentSpread] = useState<number>(props.alignmentSpread);
  const [batchSize, setBatchSize] = useState<number>(props.batchSize);

  useEffect(() => {
    setTemperature(props.temperature);
    setAlignmentSpread(props.alignmentSpread);
    setBatchSize(props.batchSize);
  }, [props.temperature, props.alignmentSpread, props.batchSize]);

  const data = useMemo(
    () => computeContrastiveSphereMetrics(temperature, alignmentSpread, batchSize),
    [temperature, alignmentSpread, batchSize],
  );

  const handleReset = () => {
    setTemperature(props.temperature);
    setAlignmentSpread(props.alignmentSpread);
    setBatchSize(props.batchSize);
  };

  // Escala log2 para o slider do batch size [2..15] -> [4..32768]
  const log2Batch = Math.log2(data.batchSize);

  // Geometria SVG Painel 1: Círculo unitário S^1
  const circleW = 360;
  const circleH = 330;
  const cx = 180;
  const cy = 168;
  const radius = 104;

  // Geometria SVG Painel 2: Matriz softmax 6x6
  const hmW = 360;
  const hmH = 330;
  const hmLeft = 58;
  const hmTop = 52;
  const cellW = 44;
  const cellH = 38;
  const cellGap = 4;

  const miEfficiencyPct =
    data.miCeiling > 0 ? Math.max(0, Math.min(100, (data.miLowerBound / data.miCeiling) * 100)) : 0;
  const isWeakBound = data.miLowerBound < 0.35 * data.miCeiling;

  return (
    <div
      className="csl-root"
      role="region"
      aria-label="Laboratório interativo de perda InfoNCE, alinhamento e uniformidade na circunferência unitária S^1"
    >
      <style>{`
        .csl-root {
          background: transparent;
          color: var(--ink);
          font-family: var(--font-sans, 'DM Sans', system-ui, -apple-system, sans-serif);
          font-variant-numeric: tabular-nums;
          box-sizing: border-box;
          width: 100%;
          max-width: 100%;
          overflow-x: clip;
        }
        .csl-header {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 0.5rem;
          padding-bottom: 0.65rem;
          border-bottom: 1px solid var(--line);
        }
        .csl-btn-group {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          gap: 0.35rem;
        }
        .csl-group-label {
          font-size: 0.77rem;
          font-weight: 600;
          color: var(--muted);
          margin-right: 0.15rem;
        }
        .csl-btn {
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
        .csl-btn--sans {
          font-family: var(--font-sans, 'DM Sans', system-ui, -apple-system, sans-serif);
          font-weight: 500;
        }
        .csl-btn:hover {
          background: var(--accent-soft);
          border-color: var(--accent);
        }
        .csl-btn[data-active="true"] {
          background: var(--accent);
          color: var(--accent-ink, var(--paper));
          border-color: var(--accent);
        }
        .csl-btn--reset {
          border-color: var(--line);
          color: var(--muted);
        }
        .csl-btn:focus-visible,
        .csl-range:focus-visible {
          outline: 2px solid var(--focus-ring);
          outline-offset: 2px;
        }
        .csl-controls {
          display: grid;
          grid-template-columns: repeat(3, minmax(0, 1fr));
          gap: 0.75rem 1rem;
          padding: 0.75rem 0;
          border-bottom: 1px solid var(--line);
        }
        .csl-batch-row {
          grid-column: 1 / -1;
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 0.45rem;
        }
        .csl-slider-box {
          min-width: 0;
        }
        .csl-slider-top {
          display: flex;
          flex-wrap: wrap;
          justify-content: space-between;
          align-items: baseline;
          gap: 0.3rem;
          margin-bottom: 0.25rem;
        }
        .csl-slider-label {
          font-size: 0.79rem;
          font-weight: 600;
          color: var(--ink);
        }
        .csl-pill {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.74rem;
          font-weight: 700;
          padding: 0.1rem 0.44rem;
          border-radius: 999px;
          background: var(--accent-soft);
          color: var(--accent);
          white-space: nowrap;
        }
        .csl-range {
          width: 100%;
          accent-color: var(--accent);
          cursor: pointer;
          margin: 0;
          height: 28px;
          display: block;
        }
        .csl-banner {
          margin-top: 0.7rem;
          padding: 0.52rem 0.78rem;
          border-radius: 8px;
          font-size: 0.8rem;
          line-height: 1.42;
          border-left: 3.5px solid var(--ok);
          background: var(--ok-soft, var(--accent-soft));
          color: var(--ink);
        }
        .csl-banner--warn {
          border-left-color: var(--warn);
          background: var(--warn-soft, var(--surface));
        }
        .csl-metrics {
          display: grid;
          grid-template-columns: repeat(4, minmax(0, 1fr));
          padding: 0.7rem 0;
          border-bottom: 1px solid var(--line);
          gap: 0.5rem 0;
        }
        .csl-metric {
          padding: 0 0.7rem;
          min-width: 0;
        }
        .csl-metric:first-child { padding-left: 0; }
        .csl-metric:last-child { padding-right: 0; }
        .csl-metric + .csl-metric { border-left: 1px solid var(--line); }
        .csl-metric-label {
          font-size: 0.72rem;
          color: var(--muted);
          margin-bottom: 0.14rem;
          line-height: 1.25;
        }
        .csl-metric-value {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.96rem;
          font-weight: 700;
          color: var(--ink);
          line-height: 1.25;
        }
        .csl-metric-value--ok { color: var(--ok); }
        .csl-metric-value--warn { color: var(--warn); }
        .csl-metric-value--accent { color: var(--accent); }
        .csl-metric-sub {
          font-size: 0.7rem;
          color: var(--muted);
          margin-top: 0.12rem;
          line-height: 1.25;
        }
        .csl-panels {
          display: grid;
          grid-template-columns: repeat(2, minmax(0, 1fr));
          gap: 0.9rem;
          padding-top: 0.8rem;
        }
        .csl-panel {
          display: flex;
          flex-direction: column;
          gap: 0.45rem;
          padding: 0.72rem;
          border-radius: 10px;
          background: var(--surface);
          border: 1px solid var(--line);
          min-width: 0;
        }
        .csl-panel-head {
          display: flex;
          flex-wrap: wrap;
          align-items: baseline;
          justify-content: space-between;
          gap: 0.35rem;
        }
        .csl-panel-title {
          font-size: 0.82rem;
          font-weight: 700;
          color: var(--ink);
        }
        .csl-panel-sub {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.72rem;
          color: var(--muted);
        }
        .csl-svg {
          width: 100%;
          height: auto;
          display: block;
          background: var(--paper);
          border: 1px solid var(--line);
          border-radius: 8px;
        }
        .csl-note {
          margin: 0.1rem 0 0;
          font-size: 0.76rem;
          line-height: 1.45;
          color: var(--muted);
        }
        @media (max-width: 720px) {
          .csl-controls {
            grid-template-columns: 1fr;
          }
          .csl-metrics {
            grid-template-columns: repeat(2, minmax(0, 1fr));
            row-gap: 0.65rem;
          }
          .csl-metric:nth-child(3) {
            padding-left: 0;
            border-left: none;
          }
          .csl-panels {
            grid-template-columns: 1fr;
          }
        }
      `}</style>

      <div className="csl-header">
        <div className="csl-btn-group" role="group" aria-label="Presets de temperatura tau">
          <span className="csl-group-label">Temperatura τ:</span>
          {TEMP_PRESETS.map((preset) => (
            <button
              key={preset.value}
              type="button"
              className="csl-btn"
              data-active={Math.abs(temperature - preset.value) < 0.004}
              aria-label={`Definir temperatura tau igual a ${preset.label}`}
              onClick={() => setTemperature(preset.value)}
            >
              {preset.label}
            </button>
          ))}
        </div>

        <button
          type="button"
          className="csl-btn csl-btn--sans csl-btn--reset"
          aria-label="Resetar parâmetros do laboratório de alinhamento contrastivo"
          onClick={handleReset}
        >
          Resetar
        </button>
      </div>

      <div className="csl-controls">
        <div className="csl-batch-row">
          <div className="csl-btn-group" role="group" aria-label="Presets de tamanho do lote B">
            <span className="csl-group-label">Lote B:</span>
            {BATCH_PRESETS.map((b) => (
              <button
                key={b}
                type="button"
                className="csl-btn"
                data-active={batchSize === b}
                aria-label={`Definir tamanho do lote B igual a ${b}`}
                onClick={() => setBatchSize(b)}
              >
                {formatIntPt(b)}
              </button>
            ))}
          </div>
          <span className="csl-pill">Teto log B = {formatPt(data.miCeiling, 2)} nats</span>
        </div>

        <div className="csl-slider-box">
          <div className="csl-slider-top">
            <label className="csl-slider-label" htmlFor={`${uid}-tau`}>
              Temperatura τ (0,01–1,00)
            </label>
            <span className="csl-pill">
              τ = {formatPt(data.temperature, 2)} (1/τ = {formatPt(1 / data.temperature, 1)})
            </span>
          </div>
          <input
            id={`${uid}-tau`}
            className="csl-range"
            type="range"
            min={0.01}
            max={1.0}
            step={0.01}
            value={data.temperature}
            aria-label="Temperatura contrastiva tau"
            onChange={(e) => setTemperature(Number(e.target.value))}
          />
        </div>

        <div className="csl-slider-box">
          <div className="csl-slider-top">
            <label className="csl-slider-label" htmlFor={`${uid}-spread`}>
              Dispersão angular (rad)
            </label>
            <span className="csl-pill">
              {formatPt(data.alignmentSpread, 2)} rad ({formatPt((data.alignmentSpread * 180) / Math.PI, 0)}°)
            </span>
          </div>
          <input
            id={`${uid}-spread`}
            className="csl-range"
            type="range"
            min={0.0}
            max={1.2}
            step={0.02}
            value={data.alignmentSpread}
            aria-label="Dispersão angular entre pares positivos imagem e texto"
            onChange={(e) => setAlignmentSpread(Number(e.target.value))}
          />
        </div>

        <div className="csl-slider-box">
          <div className="csl-slider-top">
            <label className="csl-slider-label" htmlFor={`${uid}-batch`}>
              Lote B (escala log₂)
            </label>
            <span className="csl-pill">B = {formatIntPt(data.batchSize)}</span>
          </div>
          <input
            id={`${uid}-batch`}
            className="csl-range"
            type="range"
            min={2}
            max={15}
            step={0.25}
            value={log2Batch}
            aria-label="Tamanho do lote B em escala logarítmica de base 2"
            onChange={(e) => setBatchSize(Math.round(2 ** Number(e.target.value)))}
          />
        </div>
      </div>

      <div
        className={`csl-banner${isWeakBound ? ' csl-banner--warn' : ''}`}
        aria-live="polite"
      >
        {data.temperature >= 0.45 ? (
          <>
            <strong>Temperatura elevada (τ = {formatPt(data.temperature, 2)}):</strong> a escala{' '}
            <code>1/τ = {formatPt(1 / data.temperature, 2)}</code> achata os <em>logits</em>,
            diluindo a diagonal da <em>softmax</em> (média {formatPt(data.diagMeanProb * 100, 1)}%)
            e reduzindo a cota de informação mútua para {formatPt(data.miLowerBound, 2)} nats (
            {formatPt(miEfficiencyPct, 0)}% do teto log B).
          </>
        ) : data.alignmentSpread >= 0.7 ? (
          <>
            <strong>Pares positivos desalinhados ({formatPt((data.alignmentSpread * 180) / Math.PI, 0)}°):</strong>{' '}
            textos invadem o setor de negativos vizinhos, elevando a perda{' '}
            <em>InfoNCE</em> para {formatPt(data.lossBatchB, 2)} nats e derrubando a recuperação{' '}
            <em>top-1</em> nos 6 pares para {formatPt(data.top1AccVis6 * 100, 0)}%.
          </>
        ) : (
          <>
            <strong>Regime contrastivo informativo:</strong> com τ = {formatPt(data.temperature, 2)}{' '}
            e lote B = {formatIntPt(data.batchSize)}, a cota inferior{' '}
            <code>log B − L_InfoNCE</code> atinge{' '}
            <strong>{formatPt(data.miLowerBound, 2)} nats</strong> de um teto teórico de{' '}
            {formatPt(data.miCeiling, 2)} nats ({formatPt(miEfficiencyPct, 0)}% do limite).
          </>
        )}
      </div>

      <div className="csl-metrics">
        <div className="csl-metric">
          <div className="csl-metric-label">Perda InfoNCE (lote B)</div>
          <div
            className={`csl-metric-value ${data.lossBatchB > 0.65 * data.miCeiling ? 'csl-metric-value--warn' : 'csl-metric-value--accent'}`}
          >
            {formatPt(data.lossBatchB, 3)} nats
          </div>
          <div className="csl-metric-sub">
            Nos 6 pares: {formatPt(data.lossVis6, 3)} nats
          </div>
        </div>

        <div className="csl-metric">
          <div className="csl-metric-label">Cota MI (log B − L)</div>
          <div
            className={`csl-metric-value ${isWeakBound ? 'csl-metric-value--warn' : 'csl-metric-value--ok'}`}
          >
            {formatPt(data.miLowerBound, 2)} nats
          </div>
          <div className="csl-metric-sub">
            Teto log B = {formatPt(data.miCeiling, 2)} ({formatPt(miEfficiencyPct, 0)}%)
          </div>
        </div>

        <div className="csl-metric">
          <div className="csl-metric-label">Alinhamento E[‖u−v‖²]</div>
          <div
            className={`csl-metric-value ${data.alignment > 0.5 ? 'csl-metric-value--warn' : 'csl-metric-value--ok'}`}
          >
            {formatPt(data.alignment, 3)}
          </div>
          <div className="csl-metric-sub">
            0,000 = perfeito · cos médio {formatPt(1 - data.alignment / 2, 2)}
          </div>
        </div>

        <div className="csl-metric">
          <div className="csl-metric-label">Uniformidade em S¹</div>
          <div className="csl-metric-value">{formatPt(data.uniformity, 3)}</div>
          <div className="csl-metric-sub">
            Diagonal softmax: {formatPt(data.diagMeanProb * 100, 1)}%
          </div>
        </div>
      </div>

      <div className="csl-panels">
        {/* Painel 1: Círculo unitário S^1 */}
        <div className="csl-panel">
          <div className="csl-panel-head">
            <span className="csl-panel-title">Hiperesfera S¹: 6 pares imagem–texto</span>
            <span className="csl-panel-sub">● imagem (uᵢ) · ◆ texto (vᵢ)</span>
          </div>

          <svg
            className="csl-svg"
            viewBox={`0 0 ${circleW} ${circleH}`}
            role="img"
            aria-label={`Circunferência unitária S^1 com 6 pares imagem e texto; alinhamento médio ${formatPt(data.alignment, 3)} e uniformidade ${formatPt(data.uniformity, 3)}`}
          >
            {/* Eixos de referência */}
            <line
              x1={cx - radius - 20}
              y1={cy}
              x2={cx + radius + 20}
              y2={cy}
              stroke="var(--line)"
              strokeWidth="1"
              strokeDasharray="3 3"
            />
            <line
              x1={cx}
              y1={cy - radius - 20}
              x2={cx}
              y2={cy + radius + 20}
              stroke="var(--line)"
              strokeWidth="1"
              strokeDasharray="3 3"
            />

            {/* Círculo unitário */}
            <circle
              cx={cx}
              cy={cy}
              r={radius}
              fill="none"
              stroke="var(--border-strong)"
              strokeWidth="1.5"
            />

            {/* Origem */}
            <circle cx={cx} cy={cy} r="2.5" fill="var(--muted)" />
            <text
              x={cx}
              y={cy + 16}
              textAnchor="middle"
              fontSize="9.5"
              fill="var(--muted)"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              ‖x‖₂ = 1
            </text>

            {/* Pares (molas de alinhamento + vetores + marcadores) */}
            {data.pairs.map((p) => {
              const ix = cx + p.ux * radius;
              const iy = cy - p.uy * radius;
              const tx = cx + p.vx * radius;
              const ty = cy - p.vy * radius;

              // Rótulo radial de imagem fora do círculo e de texto ligeiramente deslocado
              const labelImgR = radius + 20;
              const lix = cx + Math.cos(p.imgAngleRad) * labelImgR;
              const liy = cy - Math.sin(p.imgAngleRad) * labelImgR;

              const labelTxtR = radius - 21;
              const ltx = cx + Math.cos(p.txtAngleRad) * labelTxtR;
              const lty = cy - Math.sin(p.txtAngleRad) * labelTxtR;

              const dSize = 5.5;
              const diamondPath = `M ${tx} ${ty - dSize} L ${tx + dSize} ${ty} L ${tx} ${ty + dSize} L ${tx - dSize} ${ty} Z`;

              return (
                <g key={`pair-${p.index}`}>
                  {/* Corda de atração positiva */}
                  {data.alignmentSpread > 0.01 && (
                    <line
                      x1={ix}
                      y1={iy}
                      x2={tx}
                      y2={ty}
                      stroke={data.alignmentSpread > 0.7 ? 'var(--warn)' : 'var(--accent)'}
                      strokeWidth="1.6"
                      strokeDasharray="3 2.5"
                    />
                  )}

                  {/* Raio suave da imagem */}
                  <line
                    x1={cx}
                    y1={cy}
                    x2={ix}
                    y2={iy}
                    stroke="var(--chart-1, #006ba4)"
                    strokeOpacity="0.24"
                    strokeWidth="1"
                  />

                  {/* Ponto de imagem (círculo azul) */}
                  <circle
                    cx={ix}
                    cy={iy}
                    r="5.5"
                    fill="var(--chart-1, #006ba4)"
                    stroke="var(--paper)"
                    strokeWidth="1.4"
                  />

                  {/* Ponto de texto (diamante laranja) */}
                  <path
                    d={diamondPath}
                    fill="var(--chart-2, #b85000)"
                    stroke="var(--paper)"
                    strokeWidth="1.3"
                  />

                  {/* Rótulo externo u_i */}
                  <text
                    x={lix}
                    y={liy + 3.5}
                    textAnchor="middle"
                    fontSize="10"
                    fontWeight="700"
                    fill="var(--chart-1, #006ba4)"
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    I{p.index}
                  </text>

                  {/* Rótulo interno v_i */}
                  <text
                    x={ltx}
                    y={lty + 3.5}
                    textAnchor="middle"
                    fontSize="9.5"
                    fontWeight="700"
                    fill="var(--chart-2, #b85000)"
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    T{p.index}
                  </text>
                </g>
              );
            })}
          </svg>

          <p className="csl-note">
            Círculos azuis (I₁–I₆) são <em>embeddings</em> de imagem e diamantes laranjas (T₁–T₆)
            são suas legendas pareadas sobre a circunferência unitária. As linhas tracejadas medem o
            erro angular de alinhamento.
          </p>
        </div>

        {/* Painel 2: Mapa de calor 6x6 da softmax InfoNCE */}
        <div className="csl-panel">
          <div className="csl-panel-head">
            <span className="csl-panel-title">Matriz softmax InfoNCE (6 × 6)</span>
            <span className="csl-panel-sub">Pᵢⱼ = softmax(uᵢᵀvⱼ / τ)</span>
          </div>

          <svg
            className="csl-svg"
            viewBox={`0 0 ${hmW} ${hmH}`}
            role="img"
            aria-label={`Mapa de calor 6 por 6 da matriz softmax de InfoNCE com temperatura ${formatPt(data.temperature, 2)}; probabilidade média na diagonal de ${formatPt(data.diagMeanProb * 100, 1)} por cento`}
          >
            <text
              x={hmLeft + (NUM_PAIRS * (cellW + cellGap)) / 2}
              y={18}
              textAnchor="middle"
              fontSize="10.5"
              fontWeight="700"
              fill="var(--muted)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              Legendas (Tⱼ)
            </text>

            {/* Cabeçalhos das colunas */}
            {Array.from({ length: NUM_PAIRS }, (_, j) => {
              const x = hmLeft + j * (cellW + cellGap) + cellW / 2;
              return (
                <text
                  key={`col-${j}`}
                  x={x}
                  y={hmTop - 10}
                  textAnchor="middle"
                  fontSize="10.5"
                  fontWeight="700"
                  fill="var(--chart-2, #b85000)"
                  fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                >
                  T{j + 1}
                </text>
              );
            })}

            {/* Linhas e células */}
            {data.softmaxI2T.map((row, i) => {
              const y = hmTop + i * (cellH + cellGap);
              return (
                <g key={`row-${i}`}>
                  <text
                    x={hmLeft - 10}
                    y={y + cellH / 2 + 4}
                    textAnchor="end"
                    fontSize="10.5"
                    fontWeight="700"
                    fill="var(--chart-1, #006ba4)"
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    I{i + 1}
                  </text>

                  {row.map((prob, j) => {
                    const x = hmLeft + j * (cellW + cellGap);
                    const isDiag = i === j;
                    const textFill =
                      prob >= 0.48 ? 'var(--accent-ink, var(--paper))' : 'var(--ink)';
                    return (
                      <g key={`c-${i}-${j}`}>
                        <rect
                          x={x}
                          y={y}
                          width={cellW}
                          height={cellH}
                          rx="4"
                          fill="var(--paper)"
                          stroke={isDiag ? 'var(--accent)' : 'var(--line)'}
                          strokeWidth={isDiag ? 1.5 : 0.9}
                        />
                        <rect
                          x={x}
                          y={y}
                          width={cellW}
                          height={cellH}
                          rx="4"
                          fill={isDiag ? 'var(--accent)' : 'var(--chart-2, #b85000)'}
                          fillOpacity={Math.min(0.95, 0.05 + prob * 0.9)}
                        />
                        <text
                          x={x + cellW / 2}
                          y={y + cellH / 2 + 4}
                          textAnchor="middle"
                          fontSize="10.5"
                          fontWeight={isDiag ? '700' : '600'}
                          fill={textFill}
                          fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                        >
                          {formatPt(prob, 2)}
                        </text>
                      </g>
                    );
                  })}
                </g>
              );
            })}
          </svg>

          <p className="csl-note">
            Cada linha soma 1,00; a diagonal destacada mede a probabilidade atribuída ao par
            positivo. Aumentar B eleva o teto log B da informação mútua, exigindo temperatura τ
            calibrada e bom alinhamento para aproveitar a cota.
          </p>
        </div>
      </div>
    </div>
  );
}

export const contrastiveSphereLabWidget: WidgetDefinition<ContrastiveSphereProps> = {
  id: 'contrastive-sphere-lab',
  bookSlug: 'vlms-multimodal',
  kind: 'interactive_lab',
  title: 'Perda InfoNCE, temperatura e cota de informação mútua em S¹',
  propsSchema: contrastiveSpherePropsSchema,
  defaultProps: CONTRASTIVE_SPHERE_DEFAULT_PROPS,
  Component: ContrastiveSphereLabComponent,
};

export default contrastiveSphereLabWidget;

import { useEffect, useId, useMemo, useState } from 'react';
import { z } from 'zod';
import type { WidgetDefinition } from '../types';

export const spatialGroundingPropsSchema = z
  .object({
    predX: z.number().min(0).max(0.85).default(0.42),
    predY: z.number().min(0).max(0.85).default(0.30),
    predW: z.number().min(0.08).max(0.6).default(0.30),
    predH: z.number().min(0.08).max(0.6).default(0.28),
    numBins: z.number().int().min(10).max(1000).default(1000),
  })
  .strict();

export type SpatialGroundingProps = z.infer<typeof spatialGroundingPropsSchema>;

export const SPATIAL_GROUNDING_DEFAULT_PROPS: SpatialGroundingProps = {
  predX: 0.42,
  predY: 0.30,
  predW: 0.30,
  predH: 0.28,
  numBins: 1000,
};

export interface NormalizedBox {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

// Caixa alvo fixa (ground truth A) na cena normalizada [0, 1]^2: w = 0,32, h = 0,34
export const GROUND_TRUTH_BOX: Readonly<NormalizedBox> = {
  x1: 0.20,
  y1: 0.22,
  x2: 0.52,
  y2: 0.56,
};

const BIN_OPTIONS = [10, 100, 1000] as const;

interface GroundingPreset {
  id: string;
  label: string;
  predX: number;
  predY: number;
  predW: number;
  predH: number;
}

const PRESETS: ReadonlyArray<GroundingPreset> = [
  { id: 'high', label: 'Sobreposição alta', predX: 0.22, predY: 0.24, predW: 0.30, predH: 0.32 },
  { id: 'shifted', label: 'Deslocada', predX: 0.42, predY: 0.30, predW: 0.30, predH: 0.28 },
  { id: 'disjoint', label: 'Disjunta (IoU = 0)', predX: 0.64, predY: 0.58, predW: 0.26, predH: 0.26 },
  { id: 'small', label: 'Objeto pequeno', predX: 0.28, predY: 0.32, predW: 0.09, predH: 0.09 },
];

export interface SpatialGroundingComputation {
  target: NormalizedBox;
  predCont: NormalizedBox;
  predQuant: NormalizedBox;
  intersection: NormalizedBox | null;
  enclosing: NormalizedBox;
  numBins: number;
  tokensYXYX: [number, number, number, number];
  maxQuantError: number;
  actualMaxCoordShift: number;
  areaA: number;
  areaBCont: number;
  areaBQuant: number;
  areaInter: number;
  areaUnion: number;
  areaEnclosing: number;
  areaVoid: number;
  iou: number;
  giou: number;
  iouCont: number;
  giouCont: number;
  iouQuantDelta: number;
  iouLoss: number;
  giouLoss: number;
  isDisjoint: boolean;
  isQuantCollapsed: boolean;
  iouGradientActive: boolean;
  giouGradientActive: boolean;
}

function clamp(v: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, v));
}

function quantizeCoord(c: number, numBins: number): number {
  return clamp(Math.round(c * numBins), 0, numBins);
}

function boxArea(b: NormalizedBox): number {
  return Math.max(0, b.x2 - b.x1) * Math.max(0, b.y2 - b.y1);
}

function computePairIouGiou(a: NormalizedBox, b: NormalizedBox): {
  areaA: number;
  areaB: number;
  areaInter: number;
  areaUnion: number;
  areaEnclosing: number;
  areaVoid: number;
  iou: number;
  giou: number;
  intersection: NormalizedBox | null;
  enclosing: NormalizedBox;
} {
  const areaA = boxArea(a);
  const areaB = boxArea(b);

  const ix1 = Math.max(a.x1, b.x1);
  const iy1 = Math.max(a.y1, b.y1);
  const ix2 = Math.min(a.x2, b.x2);
  const iy2 = Math.min(a.y2, b.y2);
  const iw = Math.max(0, ix2 - ix1);
  const ih = Math.max(0, iy2 - iy1);
  const areaInter = iw * ih;
  const intersection = areaInter > 0 ? { x1: ix1, y1: iy1, x2: ix2, y2: iy2 } : null;

  const areaUnion = Math.max(0, areaA + areaB - areaInter);
  const iou = areaUnion > 1e-12 ? areaInter / areaUnion : 0;

  const cx1 = Math.min(a.x1, b.x1);
  const cy1 = Math.min(a.y1, b.y1);
  const cx2 = Math.max(a.x2, b.x2);
  const cy2 = Math.max(a.y2, b.y2);
  const enclosing: NormalizedBox = { x1: cx1, y1: cy1, x2: cx2, y2: cy2 };
  const areaEnclosing = boxArea(enclosing);
  const areaVoid = Math.max(0, areaEnclosing - areaUnion);
  const giou = areaEnclosing > 1e-12 ? iou - areaVoid / areaEnclosing : -1;

  return {
    areaA,
    areaB,
    areaInter,
    areaUnion,
    areaEnclosing,
    areaVoid,
    iou,
    giou,
    intersection,
    enclosing,
  };
}

export function computeSpatialGroundingMetrics(
  predX: number,
  predY: number,
  predW: number,
  predH: number,
  numBins: number,
): SpatialGroundingComputation {
  const safeBins = Math.max(10, Math.min(1000, Math.round(numBins)));
  const x1 = clamp(predX, 0, 0.85);
  const y1 = clamp(predY, 0, 0.85);
  const w = clamp(predW, 0.08, 0.6);
  const h = clamp(predH, 0.08, 0.6);
  const x2 = Math.min(1, x1 + w);
  const y2 = Math.min(1, y1 + h);

  const predCont: NormalizedBox = { x1, y1, x2, y2 };

  const qx1 = quantizeCoord(x1, safeBins);
  const qy1 = quantizeCoord(y1, safeBins);
  const qx2 = quantizeCoord(x2, safeBins);
  const qy2 = quantizeCoord(y2, safeBins);

  const predQuant: NormalizedBox = {
    x1: qx1 / safeBins,
    y1: qy1 / safeBins,
    x2: qx2 / safeBins,
    y2: qy2 / safeBins,
  };

  const maxQuantError = 1 / (2 * safeBins);
  const actualMaxCoordShift = Math.max(
    Math.abs(predQuant.x1 - predCont.x1),
    Math.abs(predQuant.y1 - predCont.y1),
    Math.abs(predQuant.x2 - predCont.x2),
    Math.abs(predQuant.y2 - predCont.y2),
  );

  const quantStats = computePairIouGiou(GROUND_TRUTH_BOX, predQuant);
  const contStats = computePairIouGiou(GROUND_TRUTH_BOX, predCont);

  const isQuantCollapsed = qx2 <= qx1 || qy2 <= qy1;
  const isDisjoint = quantStats.areaInter <= 1e-12;
  const isExactMatch =
    Math.abs(predQuant.x1 - GROUND_TRUTH_BOX.x1) < 1e-9 &&
    Math.abs(predQuant.y1 - GROUND_TRUTH_BOX.y1) < 1e-9 &&
    Math.abs(predQuant.x2 - GROUND_TRUTH_BOX.x2) < 1e-9 &&
    Math.abs(predQuant.y2 - GROUND_TRUTH_BOX.y2) < 1e-9;

  return {
    target: GROUND_TRUTH_BOX,
    predCont,
    predQuant,
    intersection: quantStats.intersection,
    enclosing: quantStats.enclosing,
    numBins: safeBins,
    tokensYXYX: [qy1, qx1, qy2, qx2],
    maxQuantError,
    actualMaxCoordShift,
    areaA: quantStats.areaA,
    areaBCont: contStats.areaB,
    areaBQuant: quantStats.areaB,
    areaInter: quantStats.areaInter,
    areaUnion: quantStats.areaUnion,
    areaEnclosing: quantStats.areaEnclosing,
    areaVoid: quantStats.areaVoid,
    iou: quantStats.iou,
    giou: quantStats.giou,
    iouCont: contStats.iou,
    giouCont: contStats.giou,
    iouQuantDelta: quantStats.iou - contStats.iou,
    iouLoss: 1 - quantStats.iou,
    giouLoss: 1 - quantStats.giou,
    isDisjoint,
    isQuantCollapsed,
    iouGradientActive: !isDisjoint && !isExactMatch,
    giouGradientActive: !isExactMatch,
  };
}

function formatPt(value: number, digits = 2): string {
  const safe = Math.abs(value) < 1e-12 ? 0 : value;
  return safe.toFixed(digits).replace('.', ',');
}

function formatSignedPt(value: number, digits = 3): string {
  const safe = Math.abs(value) < 1e-12 ? 0 : value;
  const absStr = Math.abs(safe).toFixed(digits).replace('.', ',');
  if (safe > 0) return `+${absStr}`;
  if (safe < 0) return `−${absStr}`;
  return absStr;
}

function SpatialGroundingLabComponent(props: SpatialGroundingProps) {
  const uid = useId();
  const [predX, setPredX] = useState<number>(props.predX);
  const [predY, setPredY] = useState<number>(props.predY);
  const [predW, setPredW] = useState<number>(props.predW);
  const [predH, setPredH] = useState<number>(props.predH);
  const [numBins, setNumBins] = useState<number>(props.numBins);

  useEffect(() => {
    setPredX(props.predX);
    setPredY(props.predY);
    setPredW(props.predW);
    setPredH(props.predH);
    setNumBins(props.numBins);
  }, [props.predX, props.predY, props.predW, props.predH, props.numBins]);

  const data = useMemo(
    () => computeSpatialGroundingMetrics(predX, predY, predW, predH, numBins),
    [predX, predY, predW, predH, numBins],
  );

  const handleReset = () => {
    setPredX(props.predX);
    setPredY(props.predY);
    setPredW(props.predW);
    setPredH(props.predH);
    setNumBins(props.numBins);
  };

  const isPresetActive = (p: GroundingPreset) =>
    Math.abs(predX - p.predX) < 0.005 &&
    Math.abs(predY - p.predY) < 0.005 &&
    Math.abs(predW - p.predW) < 0.005 &&
    Math.abs(predH - p.predH) < 0.005;

  // Geometria do palco SVG normalizado [0, 1]^2
  const stageLeft = 44;
  const stageTop = 26;
  const stageSize = 300;
  const sx = (u: number) => stageLeft + u * stageSize;
  const sy = (v: number) => stageTop + v * stageSize;
  const sw = (du: number) => Math.max(0, du * stageSize);
  const sh = (dv: number) => Math.max(0, dv * stageSize);

  // Evita colisão entre tags A, Bq e C
  const aTagX = sx(data.target.x1) + 5;
  const aTagY = sy(data.target.y1) + 14;

  const bBoxW = sw(data.predQuant.x2 - data.predQuant.x1);
  const bBoxH = sh(data.predQuant.y2 - data.predQuant.y1);
  const bTagInside = bBoxW >= 34 && bBoxH >= 24;
  const bTagX = bTagInside
    ? sx(data.predQuant.x2) - 5
    : clamp(sx(data.predQuant.x2) + 4, stageLeft + 26, stageLeft + stageSize - 6);
  const bTagY = bTagInside
    ? sy(data.predQuant.y2) - 6
    : clamp(sy(data.predQuant.y2) + 12, stageTop + 14, stageTop + stageSize - 4);

  const cTagX = clamp(sx(data.enclosing.x2) - 4, stageLeft + 62, stageLeft + stageSize - 4);
  const cTagY = Math.max(stageTop + 12, sy(data.enclosing.y1) - 5);

  const showContGhost = data.actualMaxCoordShift > 0.003;
  const hatchId = `${uid}-void-hatch`;
  const maskId = `${uid}-void-mask`;

  // Escala dos medidores SVG no Painel 2
  const gBarLeft = 64;
  const gBarW = 222;
  const gBarRight = gBarLeft + gBarW;
  const giouZeroX = gBarLeft + gBarW / 2;
  const iouX = gBarLeft + clamp(data.iou, 0, 1) * gBarW;
  const giouX = gBarLeft + ((clamp(data.giou, -1, 1) + 1) / 2) * gBarW;

  const bannerStatus = data.isQuantCollapsed
    ? 'warn'
    : data.isDisjoint
      ? 'warn'
      : data.iou >= 0.7
        ? 'ok'
        : 'neutral';

  return (
    <div
      className="sgl-root"
      role="region"
      aria-label="Laboratório interativo de grounding espacial, discretização em bins, IoU e GIoU"
    >
      <style>{`
        .sgl-root {
          background: transparent;
          color: var(--ink);
          font-family: var(--font-sans, 'DM Sans', system-ui, -apple-system, sans-serif);
          font-variant-numeric: tabular-nums;
          box-sizing: border-box;
          width: 100%;
          max-width: 100%;
          overflow-x: clip;
        }
        .sgl-header {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 0.5rem;
          padding-bottom: 0.65rem;
          border-bottom: 1px solid var(--line);
        }
        .sgl-btn-group {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          gap: 0.38rem;
        }
        .sgl-group-label {
          font-size: 0.77rem;
          font-weight: 600;
          color: var(--muted);
          margin-right: 0.12rem;
        }
        .sgl-btn {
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
        .sgl-btn:hover {
          background: var(--accent-soft);
          border-color: var(--accent);
        }
        .sgl-btn[data-active="true"] {
          background: var(--accent);
          color: var(--accent-ink, var(--paper));
          border-color: var(--accent);
        }
        .sgl-btn--reset {
          border-color: var(--line);
          color: var(--muted);
          font-weight: 500;
        }
        .sgl-btn:focus-visible,
        .sgl-range:focus-visible {
          outline: 2px solid var(--focus-ring);
          outline-offset: 2px;
        }
        .sgl-bins-bar {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 0.5rem;
          padding: 0.6rem 0;
          border-bottom: 1px solid var(--line);
        }
        .sgl-quant-pill {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.75rem;
          font-weight: 600;
          padding: 0.28rem 0.6rem;
          border-radius: 999px;
          background: var(--surface);
          border: 1px solid var(--line);
          color: var(--ink);
        }
        .sgl-banner {
          margin-top: 0.7rem;
          padding: 0.56rem 0.78rem;
          border-radius: 8px;
          font-size: 0.8rem;
          line-height: 1.45;
          border-left: 3.5px solid var(--accent);
          background: var(--accent-soft);
          color: var(--ink);
        }
        .sgl-banner--ok {
          border-left-color: var(--ok);
          background: var(--ok-soft, var(--accent-soft));
        }
        .sgl-banner--warn {
          border-left-color: var(--warn);
          background: var(--warn-soft, var(--surface));
        }
        .sgl-metrics {
          display: grid;
          grid-template-columns: repeat(4, minmax(0, 1fr));
          padding: 0.7rem 0;
          border-bottom: 1px solid var(--line);
          gap: 0.5rem 0;
        }
        .sgl-metric {
          padding: 0 0.65rem;
          min-width: 0;
        }
        .sgl-metric:first-child { padding-left: 0; }
        .sgl-metric:last-child { padding-right: 0; }
        .sgl-metric + .sgl-metric { border-left: 1px solid var(--line); }
        .sgl-metric-label {
          font-size: 0.72rem;
          color: var(--muted);
          margin-bottom: 0.14rem;
          line-height: 1.25;
        }
        .sgl-metric-value {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.98rem;
          font-weight: 700;
          color: var(--ink);
          line-height: 1.25;
        }
        .sgl-metric-value--ok { color: var(--ok); }
        .sgl-metric-value--warn { color: var(--warn); }
        .sgl-metric-value--accent { color: var(--accent); }
        .sgl-metric-sub {
          font-size: 0.7rem;
          color: var(--muted);
          margin-top: 0.12rem;
          line-height: 1.25;
        }
        .sgl-panels {
          display: grid;
          grid-template-columns: minmax(0, 1.05fr) minmax(0, 0.95fr);
          gap: 0.9rem;
          padding-top: 0.8rem;
        }
        .sgl-panel {
          display: flex;
          flex-direction: column;
          gap: 0.55rem;
          padding: 0.74rem;
          border-radius: 10px;
          background: var(--surface);
          border: 1px solid var(--line);
          min-width: 0;
        }
        .sgl-panel-head {
          display: flex;
          flex-wrap: wrap;
          align-items: baseline;
          justify-content: space-between;
          gap: 0.35rem;
        }
        .sgl-panel-title {
          font-size: 0.82rem;
          font-weight: 700;
          color: var(--ink);
        }
        .sgl-panel-sub {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.72rem;
          color: var(--muted);
        }
        .sgl-svg {
          width: 100%;
          height: auto;
          display: block;
          background: var(--paper);
          border: 1px solid var(--line);
          border-radius: 8px;
        }
        .sgl-legend {
          display: flex;
          flex-wrap: wrap;
          gap: 0.4rem 0.85rem;
          font-size: 0.73rem;
          color: var(--muted);
          align-items: center;
        }
        .sgl-legend-item {
          display: inline-flex;
          align-items: center;
          gap: 0.3rem;
        }
        .sgl-swatch {
          width: 12px;
          height: 10px;
          border-radius: 2px;
          display: inline-block;
          box-sizing: border-box;
        }
        .sgl-sliders {
          display: grid;
          grid-template-columns: repeat(2, minmax(0, 1fr));
          gap: 0.45rem 0.8rem;
        }
        .sgl-slider-item {
          display: flex;
          flex-direction: column;
          gap: 0.12rem;
          min-width: 0;
        }
        .sgl-slider-head {
          display: flex;
          justify-content: space-between;
          align-items: baseline;
          gap: 0.35rem;
          font-size: 0.76rem;
        }
        .sgl-slider-label {
          font-weight: 600;
          color: var(--ink);
        }
        .sgl-slider-val {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-weight: 700;
          color: var(--accent);
        }
        .sgl-range {
          width: 100%;
          min-height: 44px;
          margin: 0;
          accent-color: var(--accent);
          cursor: pointer;
        }
        .sgl-token-strip {
          display: flex;
          flex-direction: column;
          gap: 0.32rem;
          padding: 0.55rem 0.65rem;
          border-radius: 8px;
          background: var(--paper);
          border: 1px solid var(--line);
        }
        .sgl-token-title {
          font-size: 0.72rem;
          font-weight: 600;
          color: var(--muted);
        }
        .sgl-tokens {
          display: grid;
          grid-template-columns: repeat(4, minmax(0, 1fr));
          gap: 0.35rem;
        }
        .sgl-token-chip {
          display: flex;
          flex-direction: column;
          align-items: center;
          padding: 0.3rem 0.25rem;
          border-radius: 6px;
          background: var(--surface);
          border: 1px solid var(--border-strong);
        }
        .sgl-token-key {
          font-size: 0.65rem;
          color: var(--muted);
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
        }
        .sgl-token-num {
          font-size: 0.84rem;
          font-weight: 700;
          color: var(--ink);
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
        }
        .sgl-grad-grid {
          display: grid;
          grid-template-columns: repeat(2, minmax(0, 1fr));
          gap: 0.45rem;
        }
        .sgl-grad-box {
          padding: 0.48rem 0.58rem;
          border-radius: 7px;
          border: 1px solid var(--line);
          background: var(--paper);
          font-size: 0.74rem;
          line-height: 1.35;
        }
        .sgl-grad-box--ok {
          border-color: var(--ok);
          background: var(--ok-soft, var(--paper));
        }
        .sgl-grad-box--warn {
          border-color: var(--warn);
          background: var(--warn-soft, var(--paper));
        }
        .sgl-grad-head {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-weight: 700;
          font-size: 0.78rem;
          color: var(--ink);
          margin-bottom: 0.15rem;
        }
        .sgl-note {
          margin: 0.08rem 0 0;
          font-size: 0.76rem;
          line-height: 1.46;
          color: var(--muted);
        }
        @media (max-width: 740px) {
          .sgl-metrics {
            grid-template-columns: repeat(2, minmax(0, 1fr));
            row-gap: 0.65rem;
          }
          .sgl-metric:nth-child(3) {
            padding-left: 0;
            border-left: none;
          }
          .sgl-panels {
            grid-template-columns: 1fr;
          }
        }
        @media (max-width: 440px) {
          .sgl-sliders {
            grid-template-columns: 1fr;
          }
        }
        @media (max-width: 420px) {
          .sgl-tokens {
            gap: 0.24rem;
          }
          .sgl-token-chip {
            padding: 0.24rem 0.14rem;
          }
          .sgl-token-key {
            font-size: 0.62rem;
          }
          .sgl-token-num {
            font-size: 0.72rem;
          }
        }
      `}</style>

      {/* Cabeçalho: Presets + Reset */}
      <div className="sgl-header">
        <div className="sgl-btn-group" role="group" aria-label="Cenários rápidos de caixa predita">
          <span className="sgl-group-label">Cenários rápidos:</span>
          {PRESETS.map((preset) => (
            <button
              key={preset.id}
              type="button"
              className="sgl-btn"
              data-active={isPresetActive(preset)}
              onClick={() => {
                setPredX(preset.predX);
                setPredY(preset.predY);
                setPredW(preset.predW);
                setPredH(preset.predH);
              }}
            >
              {preset.label}
            </button>
          ))}
        </div>

        <button
          type="button"
          className="sgl-btn sgl-btn--reset"
          aria-label="Resetar parâmetros do laboratório de grounding espacial"
          onClick={handleReset}
        >
          Resetar
        </button>
      </div>

      {/* Seletor de resolução de bins */}
      <div className="sgl-bins-bar">
        <div
          className="sgl-btn-group"
          role="group"
          aria-label="Resolução de quantização de coordenadas em bins"
        >
          <span className="sgl-group-label">Bins (Pix2Seq / Qwen2.5-VL):</span>
          {BIN_OPTIONS.map((bins) => (
            <button
              key={bins}
              type="button"
              className="sgl-btn"
              data-active={data.numBins === bins}
              aria-pressed={data.numBins === bins}
              onClick={() => setNumBins(bins)}
            >
              B = {bins}
            </button>
          ))}
        </div>
        <span className="sgl-quant-pill">
          Δ_max = 1 / (2B) = {formatPt(data.maxQuantError, data.numBins >= 1000 ? 4 : 3)}
        </span>
      </div>

      {/* Diagnóstico pedagógico dinâmico */}
      <div
        className={`sgl-banner${bannerStatus === 'warn' ? ' sgl-banner--warn' : bannerStatus === 'ok' ? ' sgl-banner--ok' : ''}`}
        aria-live="polite"
      >
        {data.isQuantCollapsed ? (
          <>
            <strong>Colapso de quantização em B = {data.numBins}:</strong> a caixa predita é tão
            estreita que dois extremos caíram no mesmo <em>bin</em> (área quantizada = 0,00). Eleve
            a resolução para <strong>B = 100</strong> ou <strong>B = 1000</strong> para recuperar a
            localização do objeto pequeno.
          </>
        ) : data.isDisjoint ? (
          <>
            <strong>Caixas disjuntas (IoU = 0,00):</strong> a interseção é nula e o gradiente{' '}
            <strong>∇IoU = 0</strong> (platô plano sem direção de correção). Já o{' '}
            <strong>GIoU = {formatSignedPt(data.giou, 3)}</strong> penaliza a área vazia{' '}
            <em>C \ (A ∪ B_q)</em> ({formatPt(data.areaVoid * 100, 1)}% da imagem) e mantém{' '}
            <strong>∇GIoU ≠ 0</strong> puxando <em>B_q</em> para perto de <em>A</em>.
          </>
        ) : data.iou >= 0.7 ? (
          <>
            <strong>Sobreposição alta (IoU = {formatPt(data.iou, 3)}):</strong> a caixa quantizada{' '}
            <em>B_q</em> captura a maior parte do alvo <em>A</em>, reduzindo o vazio envolvente para{' '}
            {formatPt(data.areaVoid * 100, 1)}% e aproximando GIoU ({formatPt(data.giou, 3)}) do
            IoU.
          </>
        ) : (
          <>
            <strong>Sobreposição parcial (IoU = {formatPt(data.iou, 3)}):</strong> interseção ativa
            ({formatPt(data.areaInter * 100, 1)}% da imagem) garante ambos os gradientes ativos, mas
            GIoU ({formatPt(data.giou, 3)}) ainda penaliza o espaço vazio dentro da menor caixa
            envolvente <em>C</em> ({formatPt(data.areaVoid * 100, 1)}%).
          </>
        )}
      </div>

      {/* Métricas ao vivo */}
      <div className="sgl-metrics">
        <div className="sgl-metric">
          <div className="sgl-metric-label">IoU (quantizada)</div>
          <div
            className={`sgl-metric-value ${data.iou >= 0.5 ? 'sgl-metric-value--ok' : data.isDisjoint ? 'sgl-metric-value--warn' : 'sgl-metric-value--accent'}`}
          >
            {formatPt(data.iou, 3)}
          </div>
          <div className="sgl-metric-sub">
            Contínua: {formatPt(data.iouCont, 3)} ({formatSignedPt(data.iouQuantDelta, 3)})
          </div>
        </div>

        <div className="sgl-metric">
          <div className="sgl-metric-label">GIoU (quantizada)</div>
          <div
            className={`sgl-metric-value ${data.giou >= 0.5 ? 'sgl-metric-value--ok' : data.giou < 0 ? 'sgl-metric-value--warn' : 'sgl-metric-value--accent'}`}
          >
            {formatSignedPt(data.giou, 3)}
          </div>
          <div className="sgl-metric-sub">
            Perda 1 − GIoU = {formatPt(data.giouLoss, 3)}
          </div>
        </div>

        <div className="sgl-metric">
          <div className="sgl-metric-label">Erro máx. Δ_max = 1/(2B)</div>
          <div
            className={`sgl-metric-value ${data.numBins <= 10 ? 'sgl-metric-value--warn' : 'sgl-metric-value--accent'}`}
          >
            {formatPt(data.maxQuantError * 100, 2)}%
          </div>
          <div className="sgl-metric-sub">
            Desvio atual: {formatPt(data.actualMaxCoordShift * 100, 2)}%
          </div>
        </div>

        <div className="sgl-metric">
          <div className="sgl-metric-label">Vazio C \ (A ∪ B_q)</div>
          <div
            className={`sgl-metric-value ${data.areaVoid > 0.15 ? 'sgl-metric-value--warn' : ''}`}
          >
            {formatPt(data.areaVoid, 3)}
          </div>
          <div className="sgl-metric-sub">
            Área(C) = {formatPt(data.areaEnclosing, 3)}
          </div>
        </div>
      </div>

      {/* Painéis principais */}
      <div className="sgl-panels">
        {/* Painel 1: Cena normalizada [0, 1]^2 */}
        <div className="sgl-panel">
          <div className="sgl-panel-head">
            <span className="sgl-panel-title">Cena normalizada [0, 1]²</span>
            <span className="sgl-panel-sub">A = [0,20; 0,22; 0,52; 0,56]</span>
          </div>

          <svg
            className="sgl-svg"
            viewBox="0 0 360 360"
            role="img"
            aria-label={`Cena 2D normalizada mostrando a caixa alvo A, a caixa predita quantizada Bq em ${data.numBins} bins com tokens [${data.tokensYXYX.join(', ')}], IoU ${formatPt(data.iou, 3)} e GIoU ${formatSignedPt(data.giou, 3)}`}
          >
            <defs>
              <pattern
                id={hatchId}
                width="8"
                height="8"
                patternUnits="userSpaceOnUse"
                patternTransform="rotate(45)"
              >
                <line
                  x1="0"
                  y1="0"
                  x2="0"
                  y2="8"
                  stroke="var(--chart-4, #9c3a70)"
                  strokeWidth="1.6"
                  strokeOpacity="0.35"
                />
              </pattern>
              <mask id={maskId}>
                <rect
                  x={sx(data.enclosing.x1)}
                  y={sy(data.enclosing.y1)}
                  width={sw(data.enclosing.x2 - data.enclosing.x1)}
                  height={sh(data.enclosing.y2 - data.enclosing.y1)}
                  fill="white"
                />
                <rect
                  x={sx(data.target.x1)}
                  y={sy(data.target.y1)}
                  width={sw(data.target.x2 - data.target.x1)}
                  height={sh(data.target.y2 - data.target.y1)}
                  fill="black"
                />
                <rect
                  x={sx(data.predQuant.x1)}
                  y={sy(data.predQuant.y1)}
                  width={sw(data.predQuant.x2 - data.predQuant.x1)}
                  height={sh(data.predQuant.y2 - data.predQuant.y1)}
                  fill="black"
                />
              </mask>
            </defs>

            {/* Fundo do plano [0, 1]^2 */}
            <rect
              x={stageLeft}
              y={stageTop}
              width={stageSize}
              height={stageSize}
              fill="var(--surface)"
              stroke="var(--border-strong)"
              strokeWidth="1.2"
            />

            {/* Grade de quantização (10 divisões; destacada quando B = 10) */}
            {Array.from({ length: 9 }).map((_, idx) => {
              const frac = (idx + 1) / 10;
              const isMajor = idx === 4;
              const strong = data.numBins === 10;
              return (
                <g key={`grid-${idx}`}>
                  <line
                    x1={sx(frac)}
                    y1={stageTop}
                    x2={sx(frac)}
                    y2={stageTop + stageSize}
                    stroke={strong ? 'var(--border-strong)' : 'var(--line)'}
                    strokeWidth={strong ? 0.9 : isMajor ? 0.9 : 0.6}
                    strokeOpacity={strong ? 0.52 : 0.75}
                    strokeDasharray={strong ? '2 2' : undefined}
                  />
                  <line
                    x1={stageLeft}
                    y1={sy(frac)}
                    x2={stageLeft + stageSize}
                    y2={sy(frac)}
                    stroke={strong ? 'var(--border-strong)' : 'var(--line)'}
                    strokeWidth={strong ? 0.9 : isMajor ? 0.9 : 0.6}
                    strokeOpacity={strong ? 0.52 : 0.75}
                    strokeDasharray={strong ? '2 2' : undefined}
                  />
                </g>
              );
            })}

            {/* Rótulos dos eixos x e y */}
            {[0, 0.2, 0.4, 0.6, 0.8, 1.0].map((t) => (
              <g key={`tick-${t}`}>
                <text
                  x={sx(t)}
                  y={stageTop + stageSize + 15}
                  textAnchor="middle"
                  fontSize="9.2"
                  fill="var(--muted)"
                  fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                >
                  {formatPt(t, 1)}
                </text>
                <text
                  x={stageLeft - 6}
                  y={sy(t) + 3}
                  textAnchor="end"
                  fontSize="9.2"
                  fill="var(--muted)"
                  fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                >
                  {formatPt(t, 1)}
                </text>
              </g>
            ))}
            <text
              x={stageLeft + stageSize / 2}
              y={355}
              textAnchor="middle"
              fontSize="9.5"
              fontWeight="600"
              fill="var(--muted)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              x normalizado
            </text>
            <text
              x={11}
              y={stageTop + stageSize / 2}
              textAnchor="middle"
              fontSize="9.5"
              fontWeight="600"
              fill="var(--muted)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
              transform={`rotate(-90 11 ${stageTop + stageSize / 2})`}
            >
              y normalizado
            </text>

            {/* Cena geométrica minimalista (caneca alvo dentro de A + silhueta de mesa) */}
            <g opacity="0.34" aria-hidden="true">
              {/* Linha da bancada */}
              <line
                x1={stageLeft + 8}
                y1={sy(0.56)}
                x2={stageLeft + stageSize - 8}
                y2={sy(0.56)}
                stroke="var(--border-strong)"
                strokeWidth="1.4"
              />
              {/* Corpo da caneca dentro de A = [0.20, 0.22, 0.52, 0.56] */}
              <rect
                x={sx(0.24)}
                y={sy(0.28)}
                width={sw(0.19)}
                height={sh(0.27)}
                rx="6"
                fill="var(--chart-1, #006ba4)"
                fillOpacity="0.28"
                stroke="var(--ink)"
                strokeWidth="1.2"
              />
              {/* Alça da caneca */}
              <path
                d={`M ${sx(0.43)} ${sy(0.33)} C ${sx(0.51)} ${sy(0.33)}, ${sx(0.51)} ${sy(0.49)}, ${sx(0.43)} ${sy(0.49)}`}
                fill="none"
                stroke="var(--ink)"
                strokeWidth="2.4"
              />
              {/* Objeto secundário ao fundo à direita (distrator suave) */}
              <circle
                cx={sx(0.77)}
                cy={sy(0.71)}
                r={sw(0.08)}
                fill="var(--muted)"
                fillOpacity="0.16"
                stroke="var(--muted)"
                strokeWidth="1"
              />
            </g>

            {/* Região vazia C \ (A U B_q) hachurada */}
            {data.areaVoid > 1e-6 && (
              <rect
                x={sx(data.enclosing.x1)}
                y={sy(data.enclosing.y1)}
                width={sw(data.enclosing.x2 - data.enclosing.x1)}
                height={sh(data.enclosing.y2 - data.enclosing.y1)}
                fill={`url(#${hatchId})`}
                mask={`url(#${maskId})`}
              />
            )}

            {/* Menor caixa envolvente C (tracejada) */}
            <rect
              x={sx(data.enclosing.x1)}
              y={sy(data.enclosing.y1)}
              width={sw(data.enclosing.x2 - data.enclosing.x1)}
              height={sh(data.enclosing.y2 - data.enclosing.y1)}
              fill="none"
              stroke="var(--chart-4, #9c3a70)"
              strokeWidth="1.8"
              strokeDasharray="6 4"
            />
            <text
              x={cTagX}
              y={cTagY}
              textAnchor="end"
              fontSize="10"
              fontWeight="700"
              fill="var(--chart-4, #9c3a70)"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              C envolvente
            </text>

            {/* Fantasma da caixa contínua B (quando quantização desloca visivelmente) */}
            {showContGhost && (
              <rect
                x={sx(data.predCont.x1)}
                y={sy(data.predCont.y1)}
                width={sw(data.predCont.x2 - data.predCont.x1)}
                height={sh(data.predCont.y2 - data.predCont.y1)}
                fill="none"
                stroke="var(--chart-2, #b85000)"
                strokeWidth="1.2"
                strokeOpacity="0.6"
                strokeDasharray="2 3"
              />
            )}

            {/* Caixa alvo A (Ground Truth) */}
            <rect
              x={sx(data.target.x1)}
              y={sy(data.target.y1)}
              width={sw(data.target.x2 - data.target.x1)}
              height={sh(data.target.y2 - data.target.y1)}
              fill="var(--chart-1, #006ba4)"
              fillOpacity="0.14"
              stroke="var(--chart-1, #006ba4)"
              strokeWidth="2.4"
            />

            {/* Caixa predita quantizada B_q */}
            <rect
              x={sx(data.predQuant.x1)}
              y={sy(data.predQuant.y1)}
              width={Math.max(2, bBoxW)}
              height={Math.max(2, bBoxH)}
              fill="var(--chart-2, #b85000)"
              fillOpacity="0.16"
              stroke="var(--chart-2, #b85000)"
              strokeWidth="2.4"
            />

            {/* Região de interseção A ∩ B_q */}
            {data.intersection && (
              <rect
                x={sx(data.intersection.x1)}
                y={sy(data.intersection.y1)}
                width={sw(data.intersection.x2 - data.intersection.x1)}
                height={sh(data.intersection.y2 - data.intersection.y1)}
                fill="var(--ok)"
                fillOpacity="0.34"
                stroke="var(--ok)"
                strokeWidth="1.6"
              />
            )}

            {/* Etiquetas de A e B_q */}
            <text
              x={aTagX}
              y={aTagY}
              fontSize="10.5"
              fontWeight="800"
              fill="var(--chart-1, #006ba4)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              A (alvo)
            </text>
            <text
              x={bTagX}
              y={bTagY}
              textAnchor={bTagInside ? 'end' : 'start'}
              fontSize="10.5"
              fontWeight="800"
              fill="var(--chart-2, #b85000)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              B_q
            </text>
          </svg>

          <div className="sgl-legend">
            <span className="sgl-legend-item">
              <span
                className="sgl-swatch"
                style={{
                  background: 'color-mix(in srgb, var(--chart-1, #006ba4) 24%, transparent)',
                  border: '2px solid var(--chart-1, #006ba4)',
                }}
              />
              Alvo A
            </span>
            <span className="sgl-legend-item">
              <span
                className="sgl-swatch"
                style={{
                  background: 'color-mix(in srgb, var(--chart-2, #b85000) 24%, transparent)',
                  border: '2px solid var(--chart-2, #b85000)',
                }}
              />
              Predita quantizada B_q
            </span>
            <span className="sgl-legend-item">
              <span
                className="sgl-swatch"
                style={{
                  background: 'color-mix(in srgb, var(--ok) 45%, transparent)',
                  border: '1.5px solid var(--ok)',
                }}
              />
              Interseção A ∩ B_q
            </span>
            <span className="sgl-legend-item">
              <span
                className="sgl-swatch"
                style={{
                  background: 'transparent',
                  border: '1.8px dashed var(--chart-4, #9c3a70)',
                }}
              />
              Envolvente C (hachura = vazio)
            </span>
          </div>

          <p className="sgl-note">
            Em <strong>B = 10</strong>, a grade pontilhada evidencia o salto de quantização: o
            contorno pontilhado fino mostra a caixa contínua antes do arredondamento para{' '}
            <em>B_q</em>.
          </p>
        </div>

        {/* Painel 2: Sliders, tokens discretos e barras IoU vs GIoU */}
        <div className="sgl-panel">
          <div className="sgl-panel-head">
            <span className="sgl-panel-title">Caixa predita e tokens [y₁, x₁, y₂, x₂]</span>
            <span className="sgl-panel-sub">B = {data.numBins} bins</span>
          </div>

          {/* 4 sliders */}
          <div className="sgl-sliders">
            <div className="sgl-slider-item">
              <div className="sgl-slider-head">
                <label htmlFor={`${uid}-x`} className="sgl-slider-label">
                  Origem x₁
                </label>
                <span className="sgl-slider-val">{formatPt(predX, 2)}</span>
              </div>
              <input
                id={`${uid}-x`}
                type="range"
                className="sgl-range"
                min={0}
                max={0.85}
                step={0.01}
                value={predX}
                aria-label="Coordenada horizontal x1 da caixa predita"
                onChange={(e) => setPredX(Number(e.target.value))}
              />
            </div>

            <div className="sgl-slider-item">
              <div className="sgl-slider-head">
                <label htmlFor={`${uid}-y`} className="sgl-slider-label">
                  Origem y₁
                </label>
                <span className="sgl-slider-val">{formatPt(predY, 2)}</span>
              </div>
              <input
                id={`${uid}-y`}
                type="range"
                className="sgl-range"
                min={0}
                max={0.85}
                step={0.01}
                value={predY}
                aria-label="Coordenada vertical y1 da caixa predita"
                onChange={(e) => setPredY(Number(e.target.value))}
              />
            </div>

            <div className="sgl-slider-item">
              <div className="sgl-slider-head">
                <label htmlFor={`${uid}-w`} className="sgl-slider-label">
                  Largura w
                </label>
                <span className="sgl-slider-val">{formatPt(predW, 2)}</span>
              </div>
              <input
                id={`${uid}-w`}
                type="range"
                className="sgl-range"
                min={0.08}
                max={0.60}
                step={0.01}
                value={predW}
                aria-label="Largura w da caixa predita"
                onChange={(e) => setPredW(Number(e.target.value))}
              />
            </div>

            <div className="sgl-slider-item">
              <div className="sgl-slider-head">
                <label htmlFor={`${uid}-h`} className="sgl-slider-label">
                  Altura h
                </label>
                <span className="sgl-slider-val">{formatPt(predH, 2)}</span>
              </div>
              <input
                id={`${uid}-h`}
                type="range"
                className="sgl-range"
                min={0.08}
                max={0.60}
                step={0.01}
                value={predH}
                aria-label="Altura h da caixa predita"
                onChange={(e) => setPredH(Number(e.target.value))}
              />
            </div>
          </div>

          {/* Tokens discretos [y1, x1, y2, x2] */}
          <div className="sgl-token-strip">
            <div className="sgl-token-title">
              Tokens discretos emitidos pelo VLM ([y₁, x₁, y₂, x₂] em 0…{data.numBins})
            </div>
            <div className="sgl-tokens">
              {[
                { key: 'y₁', val: data.tokensYXYX[0] },
                { key: 'x₁', val: data.tokensYXYX[1] },
                { key: 'y₂', val: data.tokensYXYX[2] },
                { key: 'x₂', val: data.tokensYXYX[3] },
              ].map((tok) => (
                <div key={tok.key} className="sgl-token-chip">
                  <span className="sgl-token-key">{tok.key}</span>
                  <span className="sgl-token-num">&lt;loc{tok.val}&gt;</span>
                </div>
              ))}
            </div>
          </div>

          {/* Gráfico comparativo IoU vs GIoU */}
          <svg
            className="sgl-svg"
            viewBox="0 0 360 124"
            role="img"
            aria-label={`Comparação entre IoU (${formatPt(data.iou, 3)} em [0, 1]) e GIoU (${formatSignedPt(data.giou, 3)} em [-1, 1])`}
          >
            {/* IoU em [0, 1] */}
            <text
              x={10}
              y={32}
              fontSize="10.5"
              fontWeight="700"
              fill="var(--ink)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              IoU
            </text>
            <text
              x={10}
              y={45}
              fontSize="8.8"
              fill="var(--muted)"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              [0, 1]
            </text>
            <rect
              x={gBarLeft}
              y={22}
              width={gBarW}
              height={16}
              rx="4"
              fill="var(--surface)"
              stroke="var(--line)"
              strokeWidth="1"
            />
            <rect
              x={gBarLeft}
              y={22}
              width={Math.max(data.iou > 0 ? 3 : 0, iouX - gBarLeft)}
              height={16}
              rx="4"
              fill={data.iou >= 0.5 ? 'var(--ok)' : 'var(--chart-1, #006ba4)'}
            />
            <text
              x={350}
              y={34}
              textAnchor="end"
              fontSize="10.5"
              fontWeight="700"
              fill={data.isDisjoint ? 'var(--warn)' : 'var(--ink)'}
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              {formatPt(data.iou, 3)}
            </text>
            <text
              x={gBarLeft}
              y={52}
              fontSize="8.6"
              fill="var(--muted)"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              0,0
            </text>
            <text
              x={gBarLeft + gBarW / 2}
              y={52}
              textAnchor="middle"
              fontSize="8.6"
              fill="var(--muted)"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              0,5
            </text>
            <text
              x={gBarRight}
              y={52}
              textAnchor="end"
              fontSize="8.6"
              fill="var(--muted)"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              1,0
            </text>

            {/* Divisor */}
            <line x1={10} y1={63} x2={350} y2={63} stroke="var(--line)" strokeWidth="0.9" />

            {/* GIoU em [-1, +1] */}
            <text
              x={10}
              y={86}
              fontSize="10.5"
              fontWeight="700"
              fill="var(--ink)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              GIoU
            </text>
            <text
              x={10}
              y={99}
              fontSize="8.8"
              fill="var(--muted)"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              [−1, +1]
            </text>
            <rect
              x={gBarLeft}
              y={76}
              width={gBarW}
              height={16}
              rx="4"
              fill="var(--surface)"
              stroke="var(--line)"
              strokeWidth="1"
            />
            <line
              x1={giouZeroX}
              y1={73}
              x2={giouZeroX}
              y2={96}
              stroke="var(--border-strong)"
              strokeWidth="1.2"
              strokeDasharray="2 2"
            />
            <rect
              x={Math.min(giouZeroX, giouX)}
              y={76}
              width={Math.max(2, Math.abs(giouX - giouZeroX))}
              height={16}
              rx="3"
              fill={data.giou < 0 ? 'var(--warn)' : data.giou >= 0.5 ? 'var(--ok)' : 'var(--accent)'}
            />
            <text
              x={350}
              y={88}
              textAnchor="end"
              fontSize="10.5"
              fontWeight="700"
              fill={data.giou < 0 ? 'var(--warn)' : 'var(--ink)'}
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              {formatSignedPt(data.giou, 3)}
            </text>
            <text
              x={gBarLeft}
              y={109}
              fontSize="8.6"
              fill="var(--muted)"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              −1,0
            </text>
            <text
              x={giouZeroX}
              y={109}
              textAnchor="middle"
              fontSize="8.6"
              fill="var(--muted)"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              0,0
            </text>
            <text
              x={gBarRight}
              y={109}
              textAnchor="end"
              fontSize="8.6"
              fill="var(--muted)"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              +1,0
            </text>
          </svg>

          {/* Status dos gradientes */}
          <div className="sgl-grad-grid">
            <div
              className={`sgl-grad-box ${data.iouGradientActive ? 'sgl-grad-box--ok' : 'sgl-grad-box--warn'}`}
            >
              <div className="sgl-grad-head">
                {data.iouGradientActive ? '∇IoU ≠ 0 (ativo)' : '∇IoU = 0 (nulo)'}
              </div>
              <div>
                {data.isDisjoint
                  ? 'Sem sobreposição: a perda 1 − IoU estaciona em 1,000.'
                  : 'Sobreposição ativa fornece gradiente direto para alinhamento.'}
              </div>
            </div>
            <div
              className={`sgl-grad-box ${data.giouGradientActive ? 'sgl-grad-box--ok' : ''}`}
            >
              <div className="sgl-grad-head">
                {data.giouGradientActive ? '∇GIoU ≠ 0 (ativo)' : '∇GIoU = 0 (ótimo)'}
              </div>
              <div>
                {data.isDisjoint
                  ? 'Mesmo com IoU = 0, encolher C aproxima B_q de A.'
                  : 'Otimiza sobreposição e compactação da caixa envolvente C.'}
              </div>
            </div>
          </div>

          <p className="sgl-note">
            Fórmula: <strong>GIoU = IoU − |C \ (A ∪ B_q)| / |C|</strong>. Enquanto o IoU satura em
            0,000 para qualquer par disjunto, o GIoU varia continuamente até −1,000 conforme a
            distância cresce.
          </p>
        </div>
      </div>
    </div>
  );
}

export const spatialGroundingLabWidget: WidgetDefinition<SpatialGroundingProps> = {
  id: 'spatial-grounding-lab',
  bookSlug: 'vlms-multimodal',
  kind: 'interactive_lab',
  title: 'Grounding espacial: quantização em bins, IoU e GIoU',
  propsSchema: spatialGroundingPropsSchema,
  defaultProps: SPATIAL_GROUNDING_DEFAULT_PROPS,
  Component: SpatialGroundingLabComponent,
};

export default spatialGroundingLabWidget;

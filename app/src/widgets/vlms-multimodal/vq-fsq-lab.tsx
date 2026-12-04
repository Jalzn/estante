import { useEffect, useId, useMemo, useState } from 'react';
import { z } from 'zod';
import type { WidgetDefinition } from '../types';

export const vqFsqPropsSchema = z
  .object({
    method: z.enum(['vq', 'fsq']).default('vq'),
    levels: z.number().int().min(3).max(7).default(5),
    codebookCollapse: z.boolean().default(false),
  })
  .strict();

export type VqFsqProps = z.infer<typeof vqFsqPropsSchema>;

export const VQ_FSQ_DEFAULT_PROPS: VqFsqProps = {
  method: 'vq',
  levels: 5,
  codebookCollapse: false,
};

export const NUM_LATENTS = 64;
export const COMMITMENT_BETA = 0.25;

export interface Point2D {
  x: number;
  y: number;
}

export interface CodeEntry {
  index: number;
  x: number;
  y: number;
  count: number;
  isDead: boolean;
  polygon: Point2D[];
}

export interface LatentAssignment {
  id: number;
  ze: Point2D;
  zq: Point2D;
  codeIndex: number;
  dist: number;
  sqDist: number;
}

export interface MethodSummary {
  method: 'vq' | 'fsq';
  levels: number;
  codebookSize: number;
  activeCodes: number;
  utilizationPct: number;
  entropyNats: number;
  perplexity: number;
  mse: number;
  commitmentLoss: number;
  codes: CodeEntry[];
  assignments: LatentAssignment[];
}

export interface VqFsqComputation {
  active: MethodSummary;
  vqRef: MethodSummary;
  fsqRef: MethodSummary;
  levels: number;
  codebookSize: number;
  codebookCollapse: boolean;
}

// PRNG determinístico Mulberry32 para reprodutibilidade absoluta da nuvem de 64 vetores
function createMulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Gera N = 64 vetores latentes determinísticos z_e = tanh(z_raw) em (-1, 1)^2
// Usa sequência quase-aleatória R2 (livre de aliasing com qualquer grade L = 3..7) + ruído leve
function generateDeterministicLatents(): Point2D[] {
  const rand = createMulberry32(20260413);
  const pts: Point2D[] = [];

  // Constantes da sequência de baixa discrepância 2D (plastic constant g ≈ 1.324717957)
  const a1 = 0.7548776662466927;
  const a2 = 0.5698402909980532;

  for (let i = 0; i < NUM_LATENTS; i += 1) {
    const u = ((0.5 + a1 * (i + 1)) % 1) * 2 - 1;
    const v = ((0.5 + a2 * (i + 1)) % 1) * 2 - 1;
    // Leve perturbação orgânica e limitação suave via tanh dentro de (-0.94, 0.94)
    const ux = Math.max(-0.93, Math.min(0.93, u * 0.91 + (rand() - 0.5) * 0.08));
    const vy = Math.max(-0.93, Math.min(0.93, v * 0.91 + (rand() - 0.5) * 0.08));
    const rawX = Math.atanh(ux);
    const rawY = Math.atanh(vy);
    pts.push({
      x: Math.tanh(rawX),
      y: Math.tanh(rawY),
    });
  }
  return pts;
}

const FIXED_LATENTS: ReadonlyArray<Point2D> = generateDeterministicLatents();

// Recorte de polígono de Sutherland–Hodgman contra semiplano (p - mid) · normal >= 0
function clipPolygonHalfPlane(
  poly: Point2D[],
  mid: Point2D,
  normal: Point2D,
): Point2D[] {
  if (poly.length === 0) return [];
  const out: Point2D[] = [];
  const evalDist = (p: Point2D) => (p.x - mid.x) * normal.x + (p.y - mid.y) * normal.y;

  for (let i = 0; i < poly.length; i += 1) {
    const cur = poly[i];
    const prev = poly[(i + poly.length - 1) % poly.length];
    const dCur = evalDist(cur);
    const dPrev = evalDist(prev);
    const curIn = dCur >= -1e-10;
    const prevIn = dPrev >= -1e-10;

    if (curIn !== prevIn) {
      const denom = dPrev - dCur;
      if (Math.abs(denom) > 1e-12) {
        const t = dPrev / denom;
        out.push({
          x: prev.x + t * (cur.x - prev.x),
          y: prev.y + t * (cur.y - prev.y),
        });
      }
    }
    if (curIn) {
      out.push(cur);
    }
  }
  return out;
}

function computeVoronoiCells(sites: Point2D[]): Point2D[][] {
  const baseSquare: Point2D[] = [
    { x: -1, y: -1 },
    { x: 1, y: -1 },
    { x: 1, y: 1 },
    { x: -1, y: 1 },
  ];

  return sites.map((si, i) => {
    let poly = baseSquare;
    for (let j = 0; j < sites.length; j += 1) {
      if (i === j) continue;
      const sj = sites[j];
      const nx = si.x - sj.x;
      const ny = si.y - sj.y;
      if (nx * nx + ny * ny < 1e-12) continue;
      const mid = { x: 0.5 * (si.x + sj.x), y: 0.5 * (si.y + sj.y) };
      poly = clipPolygonHalfPlane(poly, mid, { x: nx, y: ny });
      if (poly.length < 3) break;
    }
    return poly;
  });
}

function computeFsqCells(levels: number): { centers: Point2D[]; polygons: Point2D[][] } {
  const step = 2 / levels;
  const halfStep = step / 2;
  const centers: Point2D[] = [];
  const polygons: Point2D[][] = [];

  for (let iy = 0; iy < levels; iy += 1) {
    const cy = -1 + (iy + 0.5) * step;
    const y0 = cy - halfStep;
    const y1 = cy + halfStep;
    for (let ix = 0; ix < levels; ix += 1) {
      const cx = -1 + (ix + 0.5) * step;
      const x0 = cx - halfStep;
      const x1 = cx + halfStep;
      centers.push({ x: cx, y: cy });
      polygons.push([
        { x: x0, y: y0 },
        { x: x1, y: y0 },
        { x: x1, y: y1 },
        { x: x0, y: y1 },
      ]);
    }
  }
  return { centers, polygons };
}

function buildVqCodebook(levels: number, collapse: boolean): Point2D[] {
  const k = levels * levels;
  const rand = createMulberry32(99001 + levels * 37);

  // Inicialização orgânica de centróides VQ (sem reset EMA)
  const centroids: Point2D[] = [];
  for (let i = 0; i < k; i += 1) {
    const gx = i % levels;
    const gy = Math.floor(i / levels);
    const baseX = -0.82 + (gx / (levels - 1)) * 1.64;
    const baseY = -0.82 + (gy / (levels - 1)) * 1.64;
    centroids.push({
      x: Math.max(-0.94, Math.min(0.94, baseX + (rand() - 0.5) * 0.24)),
      y: Math.max(-0.94, Math.min(0.94, baseY + (rand() - 0.5) * 0.24)),
    });
  }

  // 5 iterações de atualização de Lloyd (centróides sem atribuições ficam órfãos como no VQ-VAE)
  for (let iter = 0; iter < 5; iter += 1) {
    const sumX = new Array<number>(k).fill(0);
    const sumY = new Array<number>(k).fill(0);
    const counts = new Array<number>(k).fill(0);

    for (let n = 0; n < FIXED_LATENTS.length; n += 1) {
      const p = FIXED_LATENTS[n];
      let best = 0;
      let bestD = Infinity;
      for (let c = 0; c < k; c += 1) {
        const dx = p.x - centroids[c].x;
        const dy = p.y - centroids[c].y;
        const d2 = dx * dx + dy * dy;
        if (d2 < bestD) {
          bestD = d2;
          best = c;
        }
      }
      sumX[best] += p.x;
      sumY[best] += p.y;
      counts[best] += 1;
    }

    for (let c = 0; c < k; c += 1) {
      if (counts[c] > 0) {
        centroids[c] = {
          x: sumX[c] / counts[c],
          y: sumY[c] / counts[c],
        };
      }
    }
  }

  if (!collapse) {
    return centroids;
  }

  // Simulação de colapso de codebook: desloca metade dos centróides para fora do suporte dos dados
  // (agrupados em um canto morto externo onde a densidade de z_e é nula, gerando células vazias)
  const deadTargetCount = Math.floor(k / 2) + 1;
  const collapsed = centroids.map((c) => ({ ...c }));

  // Seleciona exatamente deadTargetCount índices distintos (ímpares primeiro, depois pares)
  const candidateIndices: number[] = [];
  for (let i = 1; i < k; i += 2) candidateIndices.push(i);
  for (let i = 0; i < k; i += 2) candidateIndices.push(i);

  for (let moved = 0; moved < deadTargetCount && moved < candidateIndices.length; moved += 1) {
    const idx = candidateIndices[moved];
    const col = moved % 5;
    const row = Math.floor(moved / 5);
    // Canto superior direito extremo fora da nuvem ativa
    const cx = 0.952 + col * 0.008;
    const cy = 0.952 + row * 0.008;
    collapsed[idx] = {
      x: Math.min(0.992, cx),
      y: Math.min(0.992, cy),
    };
  }

  return collapsed;
}

function evaluateQuantizer(
  method: 'vq' | 'fsq',
  levels: number,
  collapse: boolean,
): MethodSummary {
  const k = levels * levels;
  let centers: Point2D[];
  let polygons: Point2D[][];

  if (method === 'fsq') {
    const fsq = computeFsqCells(levels);
    centers = fsq.centers;
    polygons = fsq.polygons;
  } else {
    centers = buildVqCodebook(levels, collapse);
    polygons = computeVoronoiCells(centers);
  }

  const counts = new Array<number>(k).fill(0);
  const assignments: LatentAssignment[] = [];
  let sumSqErr = 0;

  if (method === 'fsq') {
    const step = 2 / levels;
    for (let n = 0; n < FIXED_LATENTS.length; n += 1) {
      const ze = FIXED_LATENTS[n];
      // Arredondamento escalar FSQ em L níveis uniformes dentro de (-1, 1):
      // mapeia u = tanh(z_raw) para o centro da célula c_m = -1 + (m + 0.5) * (2/L)
      const qix = Math.max(0, Math.min(levels - 1, Math.round((ze.x + 1) / step - 0.5)));
      const qiy = Math.max(0, Math.min(levels - 1, Math.round((ze.y + 1) / step - 0.5)));
      const qx = -1 + (qix + 0.5) * step;
      const qy = -1 + (qiy + 0.5) * step;
      const codeIndex = qiy * levels + qix;
      counts[codeIndex] += 1;
      const dx = ze.x - qx;
      const dy = ze.y - qy;
      const sqDist = dx * dx + dy * dy;
      sumSqErr += sqDist;
      assignments.push({
        id: n,
        ze,
        zq: { x: qx, y: qy },
        codeIndex,
        dist: Math.sqrt(sqDist),
        sqDist,
      });
    }
  } else {
    for (let n = 0; n < FIXED_LATENTS.length; n += 1) {
      const ze = FIXED_LATENTS[n];
      let bestIdx = 0;
      let bestSq = Infinity;
      for (let c = 0; c < k; c += 1) {
        const dx = ze.x - centers[c].x;
        const dy = ze.y - centers[c].y;
        const d2 = dx * dx + dy * dy;
        if (d2 < bestSq) {
          bestSq = d2;
          bestIdx = c;
        }
      }
      counts[bestIdx] += 1;
      sumSqErr += bestSq;
      assignments.push({
        id: n,
        ze,
        zq: centers[bestIdx],
        codeIndex: bestIdx,
        dist: Math.sqrt(bestSq),
        sqDist: bestSq,
      });
    }
  }

  let activeCodes = 0;
  let entropyNats = 0;
  const total = FIXED_LATENTS.length;
  for (let c = 0; c < k; c += 1) {
    if (counts[c] > 0) {
      activeCodes += 1;
      const p = counts[c] / total;
      entropyNats -= p * Math.log(p);
    }
  }

  const utilizationPct = (activeCodes / k) * 100;
  const perplexity = Math.exp(entropyNats);
  const mse = sumSqErr / total;
  const commitmentLoss = method === 'vq' ? COMMITMENT_BETA * mse : 0;

  const codes: CodeEntry[] = centers.map((pt, idx) => ({
    index: idx,
    x: pt.x,
    y: pt.y,
    count: counts[idx],
    isDead: counts[idx] === 0,
    polygon: polygons[idx] ?? [],
  }));

  return {
    method,
    levels,
    codebookSize: k,
    activeCodes,
    utilizationPct,
    entropyNats,
    perplexity,
    mse,
    commitmentLoss,
    codes,
    assignments,
  };
}

export function computeVqFsqMetrics(
  method: 'vq' | 'fsq',
  levels: number,
  codebookCollapse: boolean,
): VqFsqComputation {
  const safeLevels = Math.max(3, Math.min(7, Math.round(levels)));
  const vqRef = evaluateQuantizer('vq', safeLevels, codebookCollapse);
  const fsqRef = evaluateQuantizer('fsq', safeLevels, codebookCollapse);
  const active = method === 'vq' ? vqRef : fsqRef;

  return {
    active,
    vqRef,
    fsqRef,
    levels: safeLevels,
    codebookSize: safeLevels * safeLevels,
    codebookCollapse,
  };
}

function formatPt(value: number, digits = 2): string {
  const safe = Math.abs(value) < 1e-12 ? 0 : value;
  return safe.toFixed(digits).replace('.', ',');
}

function VqFsqLabComponent(props: VqFsqProps) {
  const uid = useId();
  const [method, setMethod] = useState<'vq' | 'fsq'>(props.method);
  const [levels, setLevels] = useState<number>(props.levels);
  const [codebookCollapse, setCodebookCollapse] = useState<boolean>(props.codebookCollapse);

  useEffect(() => {
    setMethod(props.method);
    setLevels(props.levels);
    setCodebookCollapse(props.codebookCollapse);
  }, [props.method, props.levels, props.codebookCollapse]);

  const data = useMemo(
    () => computeVqFsqMetrics(method, levels, codebookCollapse),
    [method, levels, codebookCollapse],
  );

  const handleReset = () => {
    setMethod(props.method);
    setLevels(props.levels);
    setCodebookCollapse(props.codebookCollapse);
  };

  // Geometria SVG Painel 1: plano latente [-1, 1]^2
  const planeW = 360;
  const planeH = 352;
  const padL = 44;
  const padT = 26;
  const plotSize = 286;
  const mapX = (x: number) => padL + ((x + 1) / 2) * plotSize;
  const mapY = (y: number) => padT + ((1 - y) / 2) * plotSize;

  // Geometria SVG Painel 2: histograma ordenado de ocupação + barras comparativas VQ vs FSQ
  const histW = 360;
  const histH = 352;
  const sortedCounts = useMemo(
    () => [...data.active.codes].map((c) => c.count).sort((a, b) => b - a),
    [data.active.codes],
  );
  const maxCount = Math.max(4, ...sortedCounts);
  const maxCompareMse = Math.max(0.08, data.vqRef.mse, data.fsqRef.mse) * 1.15;

  const isCollapsedAlert = data.active.method === 'vq' && data.codebookCollapse;
  const deadCount = data.codebookSize - data.active.activeCodes;

  return (
    <div
      className="vqf-root"
      role="region"
      aria-label="Laboratório interativo de quantização visual discreta VQ-VAE versus Finite Scalar Quantization"
    >
      <style>{`
        .vqf-root {
          background: transparent;
          color: var(--ink);
          font-family: var(--font-sans, 'DM Sans', system-ui, -apple-system, sans-serif);
          font-variant-numeric: tabular-nums;
          box-sizing: border-box;
          width: 100%;
          max-width: 100%;
          overflow-x: clip;
        }
        .vqf-header {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 0.5rem;
          padding-bottom: 0.65rem;
          border-bottom: 1px solid var(--line);
        }
        .vqf-btn-group {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          gap: 0.38rem;
        }
        .vqf-group-label {
          font-size: 0.77rem;
          font-weight: 600;
          color: var(--muted);
          margin-right: 0.15rem;
        }
        .vqf-btn {
          min-height: 44px;
          padding: 0.35rem 0.74rem;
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
        .vqf-btn:hover {
          background: var(--accent-soft);
          border-color: var(--accent);
        }
        .vqf-btn[data-active="true"] {
          background: var(--accent);
          color: var(--accent-ink, var(--paper));
          border-color: var(--accent);
        }
        .vqf-btn--warn[data-active="true"] {
          background: var(--warn);
          color: var(--paper);
          border-color: var(--warn);
        }
        .vqf-btn--reset {
          border-color: var(--line);
          color: var(--muted);
          font-weight: 500;
        }
        .vqf-btn:focus-visible,
        .vqf-range:focus-visible {
          outline: 2px solid var(--focus-ring);
          outline-offset: 2px;
        }
        .vqf-controls {
          display: grid;
          grid-template-columns: minmax(0, 1.25fr) minmax(0, 1fr);
          gap: 0.75rem 1.15rem;
          align-items: center;
          padding: 0.72rem 0;
          border-bottom: 1px solid var(--line);
        }
        .vqf-slider-box {
          min-width: 0;
        }
        .vqf-slider-top {
          display: flex;
          flex-wrap: wrap;
          justify-content: space-between;
          align-items: baseline;
          gap: 0.35rem;
          margin-bottom: 0.25rem;
        }
        .vqf-slider-label {
          font-size: 0.8rem;
          font-weight: 600;
          color: var(--ink);
        }
        .vqf-pill {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.75rem;
          font-weight: 700;
          padding: 0.1rem 0.48rem;
          border-radius: 999px;
          background: var(--accent-soft);
          color: var(--accent);
          white-space: nowrap;
        }
        .vqf-range {
          width: 100%;
          accent-color: var(--accent);
          cursor: pointer;
          margin: 0;
          height: 28px;
          display: block;
        }
        .vqf-collapse-box {
          display: flex;
          flex-direction: column;
          align-items: flex-start;
          gap: 0.25rem;
        }
        .vqf-banner {
          margin-top: 0.7rem;
          padding: 0.54rem 0.78rem;
          border-radius: 8px;
          font-size: 0.8rem;
          line-height: 1.44;
          border-left: 3.5px solid var(--ok);
          background: var(--ok-soft, var(--accent-soft));
          color: var(--ink);
        }
        .vqf-banner--warn {
          border-left-color: var(--warn);
          background: var(--warn-soft, var(--surface));
        }
        .vqf-metrics {
          display: grid;
          grid-template-columns: repeat(4, minmax(0, 1fr));
          padding: 0.7rem 0;
          border-bottom: 1px solid var(--line);
          gap: 0.5rem 0;
        }
        .vqf-metric {
          padding: 0 0.65rem;
          min-width: 0;
        }
        .vqf-metric:first-child { padding-left: 0; }
        .vqf-metric:last-child { padding-right: 0; }
        .vqf-metric + .vqf-metric { border-left: 1px solid var(--line); }
        .vqf-metric-label {
          font-size: 0.72rem;
          color: var(--muted);
          margin-bottom: 0.14rem;
          line-height: 1.25;
        }
        .vqf-metric-value {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.96rem;
          font-weight: 700;
          color: var(--ink);
          line-height: 1.25;
        }
        .vqf-metric-value--ok { color: var(--ok); }
        .vqf-metric-value--warn { color: var(--warn); }
        .vqf-metric-value--accent { color: var(--accent); }
        .vqf-metric-sub {
          font-size: 0.7rem;
          color: var(--muted);
          margin-top: 0.12rem;
          line-height: 1.25;
        }
        .vqf-panels {
          display: grid;
          grid-template-columns: repeat(2, minmax(0, 1fr));
          gap: 0.9rem;
          padding-top: 0.8rem;
        }
        .vqf-panel {
          display: flex;
          flex-direction: column;
          gap: 0.48rem;
          padding: 0.72rem;
          border-radius: 10px;
          background: var(--surface);
          border: 1px solid var(--line);
          min-width: 0;
        }
        .vqf-panel-head {
          display: flex;
          flex-wrap: wrap;
          align-items: baseline;
          justify-content: space-between;
          gap: 0.35rem;
        }
        .vqf-panel-title {
          font-size: 0.82rem;
          font-weight: 700;
          color: var(--ink);
        }
        .vqf-panel-sub {
          font-family: var(--font-mono, 'IBM Plex Mono', monospace);
          font-size: 0.72rem;
          color: var(--muted);
        }
        .vqf-svg {
          width: 100%;
          height: auto;
          display: block;
          background: var(--paper);
          border: 1px solid var(--line);
          border-radius: 8px;
        }
        .vqf-legend {
          display: flex;
          flex-wrap: wrap;
          gap: 0.4rem 0.85rem;
          font-size: 0.74rem;
          color: var(--muted);
          align-items: center;
        }
        .vqf-legend-item {
          display: inline-flex;
          align-items: center;
          gap: 0.3rem;
        }
        .vqf-swatch {
          width: 10px;
          height: 10px;
          border-radius: 2px;
          display: inline-block;
        }
        .vqf-note {
          margin: 0.1rem 0 0;
          font-size: 0.76rem;
          line-height: 1.45;
          color: var(--muted);
        }
        @media (max-width: 720px) {
          .vqf-controls {
            grid-template-columns: 1fr;
          }
          .vqf-metrics {
            grid-template-columns: repeat(2, minmax(0, 1fr));
            row-gap: 0.65rem;
          }
          .vqf-metric:nth-child(3) {
            padding-left: 0;
            border-left: none;
          }
          .vqf-panels {
            grid-template-columns: 1fr;
          }
        }
      `}</style>

      {/* Cabeçalho: Alternador VQ-VAE vs FSQ + Reset */}
      <div className="vqf-header">
        <div className="vqf-btn-group" role="group" aria-label="Método de quantização visual discreta">
          <span className="vqf-group-label">Quantizador:</span>
          <button
            type="button"
            className="vqf-btn"
            data-active={method === 'vq'}
            aria-pressed={method === 'vq'}
            onClick={() => setMethod('vq')}
          >
            VQ-VAE (Voronoi + codebook)
          </button>
          <button
            type="button"
            className="vqf-btn"
            data-active={method === 'fsq'}
            aria-pressed={method === 'fsq'}
            onClick={() => setMethod('fsq')}
          >
            FSQ (grade cartesiana)
          </button>
        </div>

        <button
          type="button"
          className="vqf-btn vqf-btn--reset"
          aria-label="Resetar parâmetros do laboratório VQ-VAE versus FSQ"
          onClick={handleReset}
        >
          Resetar
        </button>
      </div>

      {/* Controles: níveis L e simulação de colapso */}
      <div className="vqf-controls">
        <div className="vqf-slider-box">
          <div className="vqf-slider-top">
            <label className="vqf-slider-label" htmlFor={`${uid}-levels`}>
              Níveis por eixo L ∈ {'{3, 4, 5, 6, 7}'}
            </label>
            <span className="vqf-pill">
              L = {data.levels} → K = {data.codebookSize} códigos
            </span>
          </div>
          <input
            id={`${uid}-levels`}
            className="vqf-range"
            type="range"
            min={3}
            max={7}
            step={1}
            value={data.levels}
            aria-label="Número de níveis por eixo L para definir K igual a L ao quadrado códigos"
            onChange={(e) => setLevels(Number(e.target.value))}
          />
        </div>

        <div className="vqf-collapse-box">
          <button
            type="button"
            className="vqf-btn vqf-btn--warn"
            data-active={codebookCollapse}
            aria-pressed={codebookCollapse}
            onClick={() => setCodebookCollapse((prev) => !prev)}
          >
            {codebookCollapse ? 'Colapso de codebook: ATIVO' : 'Simular colapso de codebook'}
          </button>
        </div>
      </div>

      {/* Banner pedagógico */}
      <div
        className={`vqf-banner${isCollapsedAlert ? ' vqf-banner--warn' : ''}`}
        aria-live="polite"
      >
        {method === 'vq' ? (
          codebookCollapse ? (
            <>
              <strong>Colapso de <em>codebook</em> no VQ-VAE:</strong> metade dos centróides
              derivou para a periferia fora do suporte dos dados, deixando{' '}
              <strong>
                {deadCount} de {data.codebookSize} códigos vazios
              </strong>{' '}
              (utilização de apenas {formatPt(data.active.utilizationPct, 1)}%). Sem receber
              atribuições, esses centróides têm gradiente nulo e permanecem mortos, elevando o MSE
              para <strong>{formatPt(data.active.mse, 3)}</strong>.
            </>
          ) : (
            <>
              <strong>VQ-VAE sem colapso forçado:</strong> os {data.codebookSize} centróides
              particionam o plano em células de Voronoi ({formatPt(data.active.utilizationPct, 1)}%
              ativos), mas ainda exigem <em>commitment loss</em> (
              {formatPt(data.active.commitmentLoss, 3)} com β = 0,25) para impedir que o codificador
              se afaste do <em>codebook</em>. Ative o colapso para testar sua fragilidade.
            </>
          )
        ) : codebookCollapse ? (
          <>
            <strong>FSQ imune ao colapso de <em>codebook</em>:</strong> mesmo com a simulação de
            colapso ativa, não existe tabela aprendível de centróides para derivar — o
            arredondamento <code>round(h·tanh(z))/h</code> projeta cada eixo em uma grade cartesiana
            fixa {data.levels}×{data.levels}, preservando{' '}
            <strong>{formatPt(data.active.utilizationPct, 1)}% de utilização</strong> e{' '}
            <strong>commitment loss = 0,000</strong>.
          </>
        ) : (
          <>
            <strong>Finite Scalar Quantization (FSQ):</strong> substitui o <em>codebook</em>{' '}
            explícito por um hipercubo implícito de {data.levels}×{data.levels} ={' '}
            {data.codebookSize} níveis via <code>round(h·tanh(z))/h</code>. A utilização atinge{' '}
            <strong>{formatPt(data.active.utilizationPct, 1)}%</strong> com perplexidade efetiva{' '}
            <strong>{formatPt(data.active.perplexity, 1)}</strong> e zero <em>commitment loss</em>.
          </>
        )}
      </div>

      {/* Métricas ao vivo */}
      <div className="vqf-metrics">
        <div className="vqf-metric">
          <div className="vqf-metric-label">Utilização do codebook</div>
          <div
            className={`vqf-metric-value ${data.active.utilizationPct >= 80 ? 'vqf-metric-value--ok' : data.active.utilizationPct < 60 ? 'vqf-metric-value--warn' : 'vqf-metric-value--accent'}`}
          >
            {formatPt(data.active.utilizationPct, 1)}%
          </div>
          <div className="vqf-metric-sub">
            {data.active.activeCodes} de {data.codebookSize} códigos ativos
          </div>
        </div>

        <div className="vqf-metric">
          <div className="vqf-metric-label">Perplexidade efetiva exp(H)</div>
          <div className="vqf-metric-value vqf-metric-value--accent">
            {formatPt(data.active.perplexity, 2)}
          </div>
          <div className="vqf-metric-sub">
            H = {formatPt(data.active.entropyNats, 2)} nats (máx. {data.codebookSize})
          </div>
        </div>

        <div className="vqf-metric">
          <div className="vqf-metric-label">MSE de quantização</div>
          <div
            className={`vqf-metric-value ${isCollapsedAlert ? 'vqf-metric-value--warn' : ''}`}
          >
            {formatPt(data.active.mse, 3)}
          </div>
          <div className="vqf-metric-sub">Média de ‖zₑ − z_q‖₂² (N = {NUM_LATENTS})</div>
        </div>

        <div className="vqf-metric">
          <div className="vqf-metric-label">Commitment loss (β = 0,25)</div>
          <div
            className={`vqf-metric-value ${data.active.commitmentLoss === 0 ? 'vqf-metric-value--ok' : 'vqf-metric-value--warn'}`}
          >
            {formatPt(data.active.commitmentLoss, 3)}
          </div>
          <div className="vqf-metric-sub">
            {method === 'vq' ? 'Obrigatória no VQ-VAE' : 'Eliminada no FSQ'}
          </div>
        </div>
      </div>

      {/* Painéis visuais */}
      <div className="vqf-panels">
        {/* Painel 1: Plano latente 2D [-1, 1]^2 */}
        <div className="vqf-panel">
          <div className="vqf-panel-head">
            <span className="vqf-panel-title">
              {method === 'vq'
                ? 'Plano latente [−1, 1]² e células de Voronoi'
                : 'Plano latente [−1, 1]² e grade cartesiana FSQ'}
            </span>
            <span className="vqf-panel-sub">
              N = {NUM_LATENTS}, K = {data.codebookSize}
            </span>
          </div>

          <svg
            className="vqf-svg"
            viewBox={`0 0 ${planeW} ${planeH}`}
            role="img"
            aria-label={`Plano latente bidimensional de -1 a +1 com 64 vetores latentes quantizados por ${method === 'vq' ? 'VQ-VAE com células de Voronoi' : 'FSQ em grade cartesiana'} de ${data.codebookSize} códigos, com ${data.active.activeCodes} códigos ativos`}
          >
            {/* Título superior curto */}
            <text
              x={padL + plotSize / 2}
              y={17}
              textAnchor="middle"
              fontSize="10.2"
              fontWeight="700"
              fill="var(--muted)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              {method === 'vq'
                ? `Partição Voronoi (${data.active.activeCodes}/${data.codebookSize} ativas)`
                : `Grade ${data.levels}×${data.levels} via round(h·tanh(z))/h`}
            </text>

            {/* Polígonos das regiões (Voronoi ou Cartesianas) */}
            {data.active.codes.map((code) => {
              if (code.polygon.length < 3) return null;
              const ptsStr = code.polygon
                .map((p) => `${mapX(p.x).toFixed(1)},${mapY(p.y).toFixed(1)}`)
                .join(' ');
              const fill = code.isDead
                ? isCollapsedAlert
                  ? 'var(--warn-soft, var(--surface))'
                  : 'var(--surface)'
                : method === 'fsq'
                  ? 'var(--chart-3, #007556)'
                  : 'var(--chart-1, #006ba4)';
              const fillOpacity = code.isDead
                ? isCollapsedAlert
                  ? 0.55
                  : 0.35
                : Math.min(0.28, 0.06 + (code.count / maxCount) * 0.22);

              return (
                <polygon
                  key={`cell-${code.index}`}
                  points={ptsStr}
                  fill={fill}
                  fillOpacity={fillOpacity}
                  stroke={code.isDead && isCollapsedAlert ? 'var(--warn)' : 'var(--border-strong)'}
                  strokeOpacity={code.isDead ? 0.55 : 0.45}
                  strokeWidth={code.isDead && isCollapsedAlert ? 1.05 : 0.85}
                  strokeDasharray={code.isDead ? '3 2' : undefined}
                />
              );
            })}

            {/* Moldura do plano [-1, 1]^2 */}
            <rect
              x={padL}
              y={padT}
              width={plotSize}
              height={plotSize}
              fill="none"
              stroke="var(--border-strong)"
              strokeWidth="1.2"
            />

            {/* Eixos z1 = 0 e z2 = 0 */}
            <line
              x1={mapX(0)}
              y1={padT}
              x2={mapX(0)}
              y2={padT + plotSize}
              stroke="var(--line)"
              strokeWidth="0.9"
              strokeDasharray="3 3"
            />
            <line
              x1={padL}
              y1={mapY(0)}
              x2={padL + plotSize}
              y2={mapY(0)}
              stroke="var(--line)"
              strokeWidth="0.9"
              strokeDasharray="3 3"
            />

            {/* Linhas de erro de quantização ||z_e - z_q||_2 */}
            {data.active.assignments.map((a) => (
              <line
                key={`err-${a.id}`}
                x1={mapX(a.ze.x)}
                y1={mapY(a.ze.y)}
                x2={mapX(a.zq.x)}
                y2={mapY(a.zq.y)}
                stroke="var(--muted)"
                strokeOpacity="0.58"
                strokeWidth="1"
              />
            ))}

            {/* Pontos latentes contínuos z_e */}
            {data.active.assignments.map((a) => (
              <circle
                key={`ze-${a.id}`}
                cx={mapX(a.ze.x)}
                cy={mapY(a.ze.y)}
                r="2.7"
                fill="var(--ink)"
                fillOpacity="0.82"
              />
            ))}

            {/* Centróides / nós da grade z_q */}
            {data.active.codes.map((code) => {
              const cx = mapX(code.x);
              const cy = mapY(code.y);
              if (code.isDead) {
                return (
                  <g key={`c-${code.index}`}>
                    <circle
                      cx={cx}
                      cy={cy}
                      r="4.2"
                      fill="var(--paper)"
                      stroke="var(--warn)"
                      strokeWidth="1.6"
                    />
                    <line
                      x1={cx - 2.3}
                      y1={cy - 2.3}
                      x2={cx + 2.3}
                      y2={cy + 2.3}
                      stroke="var(--warn)"
                      strokeWidth="1.3"
                    />
                    <line
                      x1={cx + 2.3}
                      y1={cy - 2.3}
                      x2={cx - 2.3}
                      y2={cy + 2.3}
                      stroke="var(--warn)"
                      strokeWidth="1.3"
                    />
                  </g>
                );
              }
              return (
                <rect
                  key={`c-${code.index}`}
                  x={cx - 3.6}
                  y={cy - 3.6}
                  width="7.2"
                  height="7.2"
                  rx="1.5"
                  transform={`rotate(45 ${cx.toFixed(1)} ${cy.toFixed(1)})`}
                  fill={method === 'fsq' ? 'var(--chart-3, #007556)' : 'var(--chart-1, #006ba4)'}
                  stroke="var(--paper)"
                  strokeWidth="1.1"
                />
              );
            })}

            {/* Ticks dos eixos */}
            {[-1, 0, 1].map((v) => (
              <g key={`tick-${v}`}>
                <text
                  x={mapX(v)}
                  y={padT + plotSize + 15}
                  textAnchor="middle"
                  fontSize="9.5"
                  fill="var(--muted)"
                  fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                >
                  {v === 0 ? '0' : v > 0 ? '+1' : '−1'}
                </text>
                <text
                  x={padL - 8}
                  y={mapY(v) + 3.5}
                  textAnchor="end"
                  fontSize="9.5"
                  fill="var(--muted)"
                  fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                >
                  {v === 0 ? '0' : v > 0 ? '+1' : '−1'}
                </text>
              </g>
            ))}

            <text
              x={padL + plotSize / 2}
              y={planeH - 6}
              textAnchor="middle"
              fontSize="9.8"
              fontWeight="600"
              fill="var(--muted)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              Dimensão latente z₁
            </text>
            <text
              x={13}
              y={padT + plotSize / 2}
              textAnchor="middle"
              fontSize="9.8"
              fontWeight="600"
              fill="var(--muted)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
              transform={`rotate(-90 13 ${(padT + plotSize / 2).toFixed(1)})`}
            >
              Dimensão latente z₂
            </text>
          </svg>

          <div className="vqf-legend">
            <span className="vqf-legend-item">
              <span className="vqf-swatch" style={{ background: 'var(--ink)', borderRadius: '999px' }} />
              Vetor latente zₑ
            </span>
            <span className="vqf-legend-item">
              <span
                className="vqf-swatch"
                style={{
                  background: method === 'fsq' ? 'var(--chart-3, #007556)' : 'var(--chart-1, #006ba4)',
                }}
              />
              Código ativo z_q
            </span>
            <span className="vqf-legend-item">
              <span
                className="vqf-swatch"
                style={{
                  background: 'transparent',
                  border: '1.5px solid var(--warn)',
                  borderRadius: '999px',
                }}
              />
              Código morto (0 amostras)
            </span>
          </div>

          <p className="vqf-note">
            Os segmentos finos ligam cada ponto contínuo <strong>zₑ</strong> ao seu código discreto{' '}
            <strong>z_q</strong>, visualizando diretamente o erro de quantização ‖zₑ − z_q‖₂.
          </p>
        </div>

        {/* Painel 2: Ocupação por código + comparação direta VQ-VAE vs FSQ */}
        <div className="vqf-panel">
          <div className="vqf-panel-head">
            <span className="vqf-panel-title">Uso dos códigos e comparação VQ vs. FSQ</span>
            <span className="vqf-panel-sub">Mesmo orçamento K = {data.codebookSize}</span>
          </div>

          <svg
            className="vqf-svg"
            viewBox={`0 0 ${histW} ${histH}`}
            role="img"
            aria-label={`Histograma de ocupação dos ${data.codebookSize} códigos e comparação direta entre VQ-VAE e FSQ em utilização, perplexidade e MSE`}
          >
            {/* Seção 1: Distribuição ordenada de uso dos K códigos */}
            <text
              x={16}
              y={22}
              fontSize="10.4"
              fontWeight="700"
              fill="var(--ink)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              ① Amostras por código (ordenado do mais ao menos usado)
            </text>

            {/* Eixo base do histograma */}
            <line x1={34} y1={134} x2={344} y2={134} stroke="var(--border-strong)" strokeWidth="1" />
            <line x1={34} y1={38} x2={34} y2={134} stroke="var(--border-strong)" strokeWidth="1" />

            {/* Linha tracejada da média uniforme N/K */}
            {(() => {
              const uniformVal = NUM_LATENTS / data.codebookSize;
              const yUni = 134 - (uniformVal / maxCount) * 86;
              return (
                <g>
                  <line
                    x1={34}
                    y1={yUni}
                    x2={344}
                    y2={yUni}
                    stroke="var(--muted)"
                    strokeWidth="1"
                    strokeDasharray="4 3"
                  />
                  <text
                    x={342}
                    y={Math.max(46, yUni - 4)}
                    textAnchor="end"
                    fontSize="8.8"
                    fontWeight="600"
                    fill="var(--muted)"
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    uniforme ({formatPt(uniformVal, 1)})
                  </text>
                </g>
              );
            })()}

            {/* Barras ordenadas */}
            {sortedCounts.map((cnt, idx) => {
              const totalW = 304;
              const slotW = totalW / data.codebookSize;
              const barW = Math.max(2, slotW - 1.5);
              const x = 36 + idx * slotW;
              const h = cnt > 0 ? Math.max(3, (cnt / maxCount) * 86) : 0;
              return (
                <g key={`bar-${idx}`}>
                  {cnt > 0 ? (
                    <rect
                      x={x}
                      y={134 - h}
                      width={barW}
                      height={h}
                      rx="1.5"
                      fill={method === 'fsq' ? 'var(--chart-3, #007556)' : 'var(--chart-1, #006ba4)'}
                      fillOpacity="0.86"
                    />
                  ) : (
                    <rect
                      x={x}
                      y={131}
                      width={barW}
                      height={3}
                      fill="var(--warn)"
                      fillOpacity="0.8"
                    />
                  )}
                </g>
              );
            })}

            <text
              x={29}
              y={44}
              textAnchor="end"
              fontSize="9"
              fill="var(--muted)"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              {maxCount}
            </text>
            <text
              x={29}
              y={136}
              textAnchor="end"
              fontSize="9"
              fill="var(--muted)"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              0
            </text>
            <text
              x={190}
              y={150}
              textAnchor="middle"
              fontSize="9.2"
              fill="var(--muted)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              Códigos k = 1 … {data.codebookSize} ({deadCount} mortos marcados em laranja)
            </text>

            {/* Divisor */}
            <line x1={16} y1={164} x2={344} y2={164} stroke="var(--line)" strokeWidth="1" />

            {/* Seção 2: Comparação pareada VQ-VAE vs FSQ */}
            <text
              x={16}
              y={184}
              fontSize="10.4"
              fontWeight="700"
              fill="var(--ink)"
              fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
            >
              ② VQ-VAE vs. FSQ no mesmo estado (K = {data.codebookSize})
            </text>

            {[
              {
                title: 'Utilização (%)',
                vqVal: data.vqRef.utilizationPct,
                fsqVal: data.fsqRef.utilizationPct,
                max: 100,
                fmt: (v: number) => `${formatPt(v, 0)}%`,
                y: 202,
              },
              {
                title: 'Perplexidade',
                vqVal: data.vqRef.perplexity,
                fsqVal: data.fsqRef.perplexity,
                max: data.codebookSize,
                fmt: (v: number) => formatPt(v, 1),
                y: 252,
              },
              {
                title: 'MSE (↓)',
                vqVal: data.vqRef.mse,
                fsqVal: data.fsqRef.mse,
                max: maxCompareMse,
                fmt: (v: number) => formatPt(v, 3),
                y: 302,
              },
            ].map((row) => {
              const barLeft = 136;
              const barMaxW = 162;
              const vqW = Math.max(3, Math.min(barMaxW, (row.vqVal / row.max) * barMaxW));
              const fsqW = Math.max(3, Math.min(barMaxW, (row.fsqVal / row.max) * barMaxW));
              return (
                <g key={row.title}>
                  <text
                    x={16}
                    y={row.y + 13}
                    fontSize="9.8"
                    fontWeight="700"
                    fill="var(--ink)"
                    fontFamily="var(--font-sans, 'DM Sans', sans-serif)"
                  >
                    {row.title}
                  </text>

                  {/* Barra VQ */}
                  <text
                    x={130}
                    y={row.y + 9}
                    textAnchor="end"
                    fontSize="8.8"
                    fontWeight={method === 'vq' ? '700' : '500'}
                    fill={method === 'vq' ? 'var(--accent)' : 'var(--muted)'}
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    VQ
                  </text>
                  <rect
                    x={barLeft}
                    y={row.y}
                    width={barMaxW}
                    height={11}
                    rx="3"
                    fill="var(--surface)"
                  />
                  <rect
                    x={barLeft}
                    y={row.y}
                    width={vqW}
                    height={11}
                    rx="3"
                    fill={codebookCollapse ? 'var(--warn)' : 'var(--chart-1, #006ba4)'}
                    fillOpacity={method === 'vq' ? 0.92 : 0.48}
                  />
                  <text
                    x={344}
                    y={row.y + 9}
                    textAnchor="end"
                    fontSize="9.2"
                    fontWeight="700"
                    fill="var(--ink)"
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    {row.fmt(row.vqVal)}
                  </text>

                  {/* Barra FSQ */}
                  <text
                    x={130}
                    y={row.y + 25}
                    textAnchor="end"
                    fontSize="8.8"
                    fontWeight={method === 'fsq' ? '700' : '500'}
                    fill={method === 'fsq' ? 'var(--accent)' : 'var(--muted)'}
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    FSQ
                  </text>
                  <rect
                    x={barLeft}
                    y={row.y + 16}
                    width={barMaxW}
                    height={11}
                    rx="3"
                    fill="var(--surface)"
                  />
                  <rect
                    x={barLeft}
                    y={row.y + 16}
                    width={fsqW}
                    height={11}
                    rx="3"
                    fill="var(--chart-3, #007556)"
                    fillOpacity={method === 'fsq' ? 0.92 : 0.48}
                  />
                  <text
                    x={344}
                    y={row.y + 25}
                    textAnchor="end"
                    fontSize="9.2"
                    fontWeight="700"
                    fill="var(--ink)"
                    fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                  >
                    {row.fmt(row.fsqVal)}
                  </text>
                </g>
              );
            })}
          </svg>

          <p className="vqf-note">
            A perplexidade efetiva <strong>exp(H)</strong> mede quantos códigos equiprováveis
            equivalem à distribuição observada. Quanto mais próximo de <strong>K = L²</strong>, mais
            uniforme e saudável é o aproveitamento do vocabulário visual discreto.
          </p>
        </div>
      </div>
    </div>
  );
}

export const vqFsqLabWidget: WidgetDefinition<VqFsqProps> = {
  id: 'vq-fsq-lab',
  bookSlug: 'vlms-multimodal',
  kind: 'interactive_lab',
  title: 'Quantização visual discreta: VQ-VAE vs. FSQ',
  propsSchema: vqFsqPropsSchema,
  defaultProps: VQ_FSQ_DEFAULT_PROPS,
  Component: VqFsqLabComponent,
};

export default vqFsqLabWidget;

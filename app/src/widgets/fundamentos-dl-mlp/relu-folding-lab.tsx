import { useEffect, useId, useMemo, useState } from 'react';
import { z } from 'zod';
import type { WidgetDefinition } from '../types';

export const reluFoldingPropsSchema = z
  .object({
    hiddenWidth: z.number().int().min(2).max(8).default(4),
    depth: z.union([z.literal(1), z.literal(2)]).default(2),
    seed: z.number().int().min(1).max(99).default(7),
  })
  .strict();

export type ReluFoldingProps = z.infer<typeof reluFoldingPropsSchema>;

export const RELU_FOLDING_DEFAULT_PROPS: ReluFoldingProps = {
  hiddenWidth: 4,
  depth: 2,
  seed: 7,
};

const GRID_N = 96;
const DOMAIN_MIN = -2;
const DOMAIN_MAX = 2;
const DOMAIN_SPAN = DOMAIN_MAX - DOMAIN_MIN;

// 12 preenchimentos editoriais derivados dos tokens Okabe-Ito adaptados a Claro, Sépia e Escuro
const REGION_PALETTE: readonly string[] = [
  'color-mix(in srgb, var(--chart-1, #006ba4) 17%, var(--paper))',
  'color-mix(in srgb, var(--chart-2, #b85000) 17%, var(--paper))',
  'color-mix(in srgb, var(--chart-3, #007556) 17%, var(--paper))',
  'color-mix(in srgb, var(--chart-4, #9c3a70) 17%, var(--paper))',
  'color-mix(in srgb, var(--chart-5, #7d6200) 19%, var(--paper))',
  'color-mix(in srgb, var(--chart-6, #475569) 17%, var(--paper))',
  'color-mix(in srgb, var(--chart-1, #006ba4) 31%, var(--paper))',
  'color-mix(in srgb, var(--chart-2, #b85000) 29%, var(--paper))',
  'color-mix(in srgb, var(--chart-3, #007556) 31%, var(--paper))',
  'color-mix(in srgb, var(--chart-4, #9c3a70) 29%, var(--paper))',
  'color-mix(in srgb, var(--chart-5, #7d6200) 32%, var(--paper))',
  'color-mix(in srgb, var(--chart-6, #475569) 30%, var(--paper))',
];

interface Layer1Neuron {
  wx: number;
  wy: number;
  b: number;
}

interface Layer2Neuron {
  w: number[];
  b: number;
}

interface Mlp2DWeights {
  l1: Layer1Neuron[];
  l2: Layer2Neuron[];
}

interface ClippedLine {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

interface FoldingAnalysis {
  weights: Mlp2DWeights;
  regionCount: number;
  layer1RegionCount: number;
  regionPaths: string[];
  l1Lines: ClippedLine[];
  l2FoldPath: string;
  zaslavskyWidth: number;
  zaslavskySameTotal: number;
}

function formatPt(value: number, digits = 2): string {
  const safe = Math.abs(value) < 1e-12 ? 0 : value;
  return safe.toFixed(digits).replace('.', ',');
}

/** PRNG determinístico Mulberry32 */
function mulberry32(seed: number): () => number {
  let a = (seed >>> 0) + 0x6d2b79f5;
  return () => {
    let t = (a += 0x6d2b79f5);
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Limitante teórico exato de Zaslavsky para 1 camada oculta de largura m em R^2 */
export function zaslavsky2D(m: number): number {
  return 1 + m + (m * (m - 1)) / 2;
}

/** Gera pesos determinísticos bem distribuídos para MLP ReLU 2 -> m (-> m) */
function generateMlpWeights(width: number, seed: number): Mlp2DWeights {
  const rng = mulberry32(seed * 9973 + width * 317 + 41);

  const baseAngle = rng() * Math.PI;
  const l1: Layer1Neuron[] = [];
  for (let j = 0; j < width; j += 1) {
    const theta = baseAngle + ((j + 0.18 + 0.64 * rng()) * Math.PI) / width;
    const sign = rng() < 0.5 ? -1 : 1;
    const wx = sign * Math.cos(theta);
    const wy = sign * Math.sin(theta);
    // Deslocamento dentro de [-0,55; 0,95] garante cruzamentos ricos e múltiplos neurônios ativos em [-2, 2]^2
    const b = -0.55 + rng() * 1.5;
    l1.push({ wx, wy, b });
  }

  // Grade auxiliar para calibrar o viés da 2.ª camada dentro da imagem ativa de h^(1)(x)
  const probeN = 11;
  const probeH1: number[][] = [];
  for (let r = 0; r < probeN; r += 1) {
    const y = -1.6 + (r / (probeN - 1)) * 3.2;
    for (let c = 0; c < probeN; c += 1) {
      const x = -1.6 + (c / (probeN - 1)) * 3.2;
      const h = new Array<number>(width);
      for (let j = 0; j < width; j += 1) {
        const zVal = l1[j].wx * x + l1[j].wy * y + l1[j].b;
        h[j] = zVal > 0 ? zVal : 0;
      }
      probeH1.push(h);
    }
  }

  const l2: Layer2Neuron[] = [];
  for (let k = 0; k < width; k += 1) {
    // Vetor de pesos com sinais alternados e norma unitária para maximizar dobramento
    const w = new Array<number>(width);
    let mean = 0;
    for (let j = 0; j < width; j += 1) {
      const u1 = Math.max(1e-6, rng());
      const u2 = rng();
      const gauss = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
      w[j] = gauss;
      mean += gauss;
    }
    mean /= width;
    let normSq = 0;
    for (let j = 0; j < width; j += 1) {
      w[j] -= mean * 0.7;
      normSq += w[j] * w[j];
    }
    const norm = Math.sqrt(normSq) || 1;
    for (let j = 0; j < width; j += 1) {
      w[j] /= norm;
    }

    let minDot = Infinity;
    let maxDot = -Infinity;
    for (let pIdx = 0; pIdx < probeH1.length; pIdx += 1) {
      const h = probeH1[pIdx];
      let dot = 0;
      for (let j = 0; j < width; j += 1) {
        dot += w[j] * h[j];
      }
      if (dot < minDot) minDot = dot;
      if (dot > maxDot) maxDot = dot;
    }

    // Posiciona o viés no miolo do intervalo observado para garantir dobras ativas em [-2, 2]^2
    const quantile = 0.24 + 0.52 * rng();
    const b = -(minDot + quantile * (maxDot - minDot));
    l2.push({ w, b });
  }

  return { l1, l2 };
}

/** Recorta a reta wx * x + wy * y + b = 0 ao quadrado [-2, 2]^2 */
function clipHyperplaneToBox(n: Layer1Neuron): ClippedLine | null {
  const pts: { x: number; y: number }[] = [];
  const eps = 1e-9;

  if (Math.abs(n.wy) > eps) {
    const yLeft = -(n.wx * DOMAIN_MIN + n.b) / n.wy;
    if (yLeft >= DOMAIN_MIN - eps && yLeft <= DOMAIN_MAX + eps) {
      pts.push({ x: DOMAIN_MIN, y: Math.max(DOMAIN_MIN, Math.min(DOMAIN_MAX, yLeft)) });
    }
    const yRight = -(n.wx * DOMAIN_MAX + n.b) / n.wy;
    if (yRight >= DOMAIN_MIN - eps && yRight <= DOMAIN_MAX + eps) {
      pts.push({ x: DOMAIN_MAX, y: Math.max(DOMAIN_MIN, Math.min(DOMAIN_MAX, yRight)) });
    }
  }
  if (Math.abs(n.wx) > eps) {
    const xBottom = -(n.wy * DOMAIN_MIN + n.b) / n.wx;
    if (xBottom >= DOMAIN_MIN - eps && xBottom <= DOMAIN_MAX + eps) {
      pts.push({ x: Math.max(DOMAIN_MIN, Math.min(DOMAIN_MAX, xBottom)), y: DOMAIN_MIN });
    }
    const xTop = -(n.wy * DOMAIN_MAX + n.b) / n.wx;
    if (xTop >= DOMAIN_MIN - eps && xTop <= DOMAIN_MAX + eps) {
      pts.push({ x: Math.max(DOMAIN_MIN, Math.min(DOMAIN_MAX, xTop)), y: DOMAIN_MAX });
    }
  }

  // Remove pontos duplicados nos vértices
  const unique: { x: number; y: number }[] = [];
  for (const pt of pts) {
    if (!unique.some((u) => Math.hypot(u.x - pt.x, u.y - pt.y) < 1e-5)) {
      unique.push(pt);
    }
  }
  if (unique.length < 2) {
    return null;
  }
  return { x1: unique[0].x, y1: unique[0].y, x2: unique[1].x, y2: unique[1].y };
}

/** Extrai o padrão binário de ativação em um ponto (x, y) */
function evaluatePointPatterns(
  weights: Mlp2DWeights,
  depth: 1 | 2,
  x: number,
  y: number,
): { l1Bits: number[]; l2Bits: number[] } {
  const m = weights.l1.length;
  const h1 = new Array<number>(m);
  const l1Bits = new Array<number>(m);
  for (let j = 0; j < m; j += 1) {
    const z1 = weights.l1[j].wx * x + weights.l1[j].wy * y + weights.l1[j].b;
    if (z1 > 0) {
      h1[j] = z1;
      l1Bits[j] = 1;
    } else {
      h1[j] = 0;
      l1Bits[j] = 0;
    }
  }

  if (depth === 1) {
    return { l1Bits, l2Bits: [] };
  }

  const l2Bits = new Array<number>(m);
  for (let k = 0; k < m; k += 1) {
    let z2 = weights.l2[k].b;
    const wk = weights.l2[k].w;
    for (let j = 0; j < m; j += 1) {
      z2 += wk[j] * h1[j];
    }
    l2Bits[k] = z2 > 0 ? 1 : 0;
  }
  return { l1Bits, l2Bits };
}

/** Avalia grade 96x96, colore regiões via grafo de adjacência e extrai dobras da 2.ª camada */
function analyzeReluFolding(
  width: number,
  depth: 1 | 2,
  seed: number,
  plotOriginX: number,
  plotOriginY: number,
  plotSize: number,
): FoldingAnalysis {
  const weights = generateMlpWeights(width, seed);
  const totalCells = GRID_N * GRID_N;
  const patternIds = new Int32Array(totalCells);
  const patternToRegion = new Map<number, number>();
  const l1Patterns = new Set<number>();
  const h1Buf = new Float64Array(width);

  let nextRegionId = 0;
  const cellStep = DOMAIN_SPAN / GRID_N;

  for (let r = 0; r < GRID_N; r += 1) {
    const y = DOMAIN_MAX - (r + 0.5) * cellStep;
    for (let c = 0; c < GRID_N; c += 1) {
      const x = DOMAIN_MIN + (c + 0.5) * cellStep;

      let mask1 = 0;
      for (let j = 0; j < width; j += 1) {
        const z1 = weights.l1[j].wx * x + weights.l1[j].wy * y + weights.l1[j].b;
        if (z1 > 0) {
          h1Buf[j] = z1;
          mask1 |= 1 << j;
        } else {
          h1Buf[j] = 0;
        }
      }
      l1Patterns.add(mask1);

      let key = mask1;
      if (depth === 2) {
        let mask2 = 0;
        for (let k = 0; k < width; k += 1) {
          let z2 = weights.l2[k].b;
          const wk = weights.l2[k].w;
          for (let j = 0; j < width; j += 1) {
            z2 += wk[j] * h1Buf[j];
          }
          if (z2 > 0) {
            mask2 |= 1 << k;
          }
        }
        key = (mask2 << 8) | mask1;
      }

      let regId = patternToRegion.get(key);
      if (regId === undefined) {
        regId = nextRegionId;
        patternToRegion.set(key, regId);
        nextRegionId += 1;
      }
      patternIds[r * GRID_N + c] = regId;
    }
  }

  const regionCount = nextRegionId;

  // Grafo de adjacência entre regiões vizinhas para coloração gulosa sem conflito
  const adj: Set<number>[] = Array.from({ length: regionCount }, () => new Set<number>());
  for (let r = 0; r < GRID_N; r += 1) {
    const rowOff = r * GRID_N;
    for (let c = 0; c < GRID_N; c += 1) {
      const cur = patternIds[rowOff + c];
      if (c + 1 < GRID_N) {
        const right = patternIds[rowOff + c + 1];
        if (cur !== right) {
          adj[cur].add(right);
          adj[right].add(cur);
        }
      }
      if (r + 1 < GRID_N) {
        const down = patternIds[rowOff + GRID_N + c];
        if (cur !== down) {
          adj[cur].add(down);
          adj[down].add(cur);
        }
      }
    }
  }

  const numColors = REGION_PALETTE.length;
  const regionColor = new Int32Array(regionCount).fill(-1);
  const used = new Uint8Array(numColors);
  for (let reg = 0; reg < regionCount; reg += 1) {
    used.fill(0);
    for (const nb of adj[reg]) {
      const nc = regionColor[nb];
      if (nc >= 0) used[nc] = 1;
    }
    const startIdx = (reg * 5 + seed) % numColors;
    let chosen = startIdx;
    for (let offset = 0; offset < numColors; offset += 1) {
      const cand = (startIdx + offset) % numColors;
      if (used[cand] === 0) {
        chosen = cand;
        break;
      }
    }
    regionColor[reg] = chosen;
  }

  // Agrupa faixas horizontais (RLE) em apenas 12 elementos <path> para alta performance
  const pathChunks: string[][] = Array.from({ length: numColors }, () => []);
  const cellPx = plotSize / GRID_N;
  const cellHStr = (cellPx + 0.35).toFixed(2);

  for (let r = 0; r < GRID_N; r += 1) {
    const yPx = (plotOriginY + r * cellPx).toFixed(2);
    const rowOff = r * GRID_N;
    let c = 0;
    while (c < GRID_N) {
      const colIdx = regionColor[patternIds[rowOff + c]];
      const startC = c;
      c += 1;
      while (c < GRID_N && regionColor[patternIds[rowOff + c]] === colIdx) {
        c += 1;
      }
      const xPx = (plotOriginX + startC * cellPx).toFixed(2);
      const wPx = ((c - startC) * cellPx + 0.35).toFixed(2);
      pathChunks[colIdx].push(`M${xPx},${yPx}h${wPx}v${cellHStr}h-${wPx}Z`);
    }
  }
  const regionPaths = pathChunks.map((chunks) => chunks.join(''));

  // Hiperplanos da 1.ª camada recortados exatamente em [-2, 2]^2
  const l1Lines: ClippedLine[] = [];
  for (const neuron of weights.l1) {
    const clipped = clipHyperplaneToBox(neuron);
    if (clipped) l1Lines.push(clipped);
  }

  // Fronteiras dobradas exatas da 2.ª camada (z_k^(2)(x) = 0) via marching squares
  let l2FoldPath = '';
  if (depth === 2) {
    const vN = GRID_N + 1;
    const z2Grid = new Float64Array(width * vN * vN);
    const vStep = DOMAIN_SPAN / GRID_N;

    for (let r = 0; r < vN; r += 1) {
      const y = DOMAIN_MAX - r * vStep;
      for (let c = 0; c < vN; c += 1) {
        const x = DOMAIN_MIN + c * vStep;
        for (let j = 0; j < width; j += 1) {
          const z1 = weights.l1[j].wx * x + weights.l1[j].wy * y + weights.l1[j].b;
          h1Buf[j] = z1 > 0 ? z1 : 0;
        }
        const vIdx = r * vN + c;
        for (let k = 0; k < width; k += 1) {
          let z2 = weights.l2[k].b;
          const wk = weights.l2[k].w;
          for (let j = 0; j < width; j += 1) {
            z2 += wk[j] * h1Buf[j];
          }
          z2Grid[k * vN * vN + vIdx] = z2;
        }
      }
    }

    const segs: string[] = [];
    for (let k = 0; k < width; k += 1) {
      const kOff = k * vN * vN;
      for (let r = 0; r < GRID_N; r += 1) {
        const y0 = plotOriginY + r * cellPx;
        const y1 = y0 + cellPx;
        for (let c = 0; c < GRID_N; c += 1) {
          const v00 = z2Grid[kOff + r * vN + c];
          const v10 = z2Grid[kOff + r * vN + c + 1];
          const v11 = z2Grid[kOff + (r + 1) * vN + c + 1];
          const v01 = z2Grid[kOff + (r + 1) * vN + c];

          const posCount =
            (v00 > 0 ? 1 : 0) + (v10 > 0 ? 1 : 0) + (v11 > 0 ? 1 : 0) + (v01 > 0 ? 1 : 0);
          if (posCount === 0 || posCount === 4) {
            continue;
          }

          const x0 = plotOriginX + c * cellPx;
          const x1 = x0 + cellPx;
          const crossings: [number, number][] = [];

          // Aresta superior (v00 -> v10)
          if ((v00 > 0) !== (v10 > 0)) {
            const t = v00 / (v00 - v10);
            crossings.push([x0 + t * cellPx, y0]);
          }
          // Aresta direita (v10 -> v11)
          if ((v10 > 0) !== (v11 > 0)) {
            const t = v10 / (v10 - v11);
            crossings.push([x1, y0 + t * cellPx]);
          }
          // Aresta inferior (v01 -> v11)
          if ((v01 > 0) !== (v11 > 0)) {
            const t = v01 / (v01 - v11);
            crossings.push([x0 + t * cellPx, y1]);
          }
          // Aresta esquerda (v00 -> v01)
          if ((v00 > 0) !== (v01 > 0)) {
            const t = v00 / (v00 - v01);
            crossings.push([x0, y0 + t * cellPx]);
          }

          if (crossings.length === 2) {
            segs.push(
              `M${crossings[0][0].toFixed(1)},${crossings[0][1].toFixed(1)}L${crossings[1][0].toFixed(1)},${crossings[1][1].toFixed(1)}`,
            );
          } else if (crossings.length === 4) {
            segs.push(
              `M${crossings[0][0].toFixed(1)},${crossings[0][1].toFixed(1)}L${crossings[1][0].toFixed(1)},${crossings[1][1].toFixed(1)}`,
            );
            segs.push(
              `M${crossings[2][0].toFixed(1)},${crossings[2][1].toFixed(1)}L${crossings[3][0].toFixed(1)},${crossings[3][1].toFixed(1)}`,
            );
          }
        }
      }
    }
    l2FoldPath = segs.join('');
  }

  const totalNeurons = width * depth;
  return {
    weights,
    regionCount,
    layer1RegionCount: l1Patterns.size,
    regionPaths,
    l1Lines,
    l2FoldPath,
    zaslavskyWidth: zaslavsky2D(width),
    zaslavskySameTotal: zaslavsky2D(totalNeurons),
  };
}

function ReluFoldingLabComponent(props: ReluFoldingProps) {
  const uid = useId();
  const [hiddenWidth, setHiddenWidth] = useState<number>(props.hiddenWidth);
  const [depth, setDepth] = useState<1 | 2>(props.depth);
  const [seed, setSeed] = useState<number>(props.seed);
  const [showL1Planes, setShowL1Planes] = useState<boolean>(true);
  const [probe, setProbe] = useState<{ x: number; y: number } | null>(null);

  useEffect(() => {
    setHiddenWidth(props.hiddenWidth);
  }, [props.hiddenWidth]);

  useEffect(() => {
    setDepth(props.depth);
  }, [props.depth]);

  useEffect(() => {
    setSeed(props.seed);
  }, [props.seed]);

  // Geometria do SVG (380 x 380 com área de plotagem 320 x 320)
  const svgW = 380;
  const svgH = 380;
  const plotOriginX = 38;
  const plotOriginY = 18;
  const plotSize = 320;

  const toSvgX = (x: number) => plotOriginX + ((x - DOMAIN_MIN) / DOMAIN_SPAN) * plotSize;
  const toSvgY = (y: number) => plotOriginY + ((DOMAIN_MAX - y) / DOMAIN_SPAN) * plotSize;

  const analysis = useMemo(
    () => analyzeReluFolding(hiddenWidth, depth, seed, plotOriginX, plotOriginY, plotSize),
    [hiddenWidth, depth, seed],
  );

  const probeInfo = useMemo(() => {
    if (!probe) return null;
    const patterns = evaluatePointPatterns(analysis.weights, depth, probe.x, probe.y);
    return { ...probe, ...patterns };
  }, [analysis.weights, depth, probe]);

  const totalNeurons = hiddenWidth * depth;
  const seedSliderMax = Math.max(20, props.seed, seed);

  const handleNextSeed = () => {
    setSeed((prev) => (prev >= 20 ? 1 : prev + 1));
  };

  const handleReset = () => {
    setHiddenWidth(props.hiddenWidth);
    setDepth(props.depth);
    setSeed(props.seed);
    setShowL1Planes(true);
    setProbe(null);
  };

  const handlePointerMove = (e: React.PointerEvent<SVGSVGElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const svgX = ((e.clientX - rect.left) / rect.width) * svgW;
    const svgY = ((e.clientY - rect.top) / rect.height) * svgH;
    const x = DOMAIN_MIN + ((svgX - plotOriginX) / plotSize) * DOMAIN_SPAN;
    const y = DOMAIN_MAX - ((svgY - plotOriginY) / plotSize) * DOMAIN_SPAN;
    if (x >= DOMAIN_MIN && x <= DOMAIN_MAX && y >= DOMAIN_MIN && y <= DOMAIN_MAX) {
      setProbe({ x, y });
    } else {
      setProbe(null);
    }
  };

  const beatsSameBudgetShallow =
    depth === 2 && analysis.regionCount > analysis.zaslavskySameTotal;

  return (
    <div
      className="rfl-root"
      role="region"
      aria-label="Laboratório interativo de dobramento do espaço e regiões lineares de MLPs ReLU"
    >
      <style>{`
        .rfl-root {
          background: transparent;
          color: var(--ink);
          font-family: var(--font-sans, 'DM Sans', system-ui, -apple-system, sans-serif);
          font-variant-numeric: tabular-nums;
          box-sizing: border-box;
          width: 100%;
          max-width: 100%;
          overflow-x: clip;
        }
        .rfl-header {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 0.45rem;
          padding-bottom: 0.65rem;
          border-bottom: 1px solid var(--line);
        }
        .rfl-seg-group,
        .rfl-actions {
          display: flex;
          flex-wrap: wrap;
          gap: 0.35rem;
        }
        .rfl-btn {
          min-height: 36px;
          padding: 0.3rem 0.65rem;
          border-radius: 6px;
          border: 1px solid var(--border-strong);
          background: transparent;
          color: var(--ink);
          font-family: var(--font-sans, 'DM Sans', system-ui, -apple-system, sans-serif);
          font-size: 0.79rem;
          font-weight: 500;
          white-space: nowrap;
          cursor: pointer;
          transition: background-color 140ms ease, border-color 140ms ease, color 140ms ease;
        }
        .rfl-btn--reset {
          border-color: var(--line);
          color: var(--muted);
        }
        .rfl-btn:hover {
          background: var(--accent-soft);
          border-color: var(--accent);
          color: var(--ink);
        }
        .rfl-btn[data-active="true"] {
          background: var(--accent);
          color: var(--accent-ink, var(--paper));
          border-color: var(--accent);
        }
        .rfl-btn:focus-visible,
        .rfl-range:focus-visible,
        .rfl-checkbox:focus-visible {
          outline: 2px solid var(--focus-ring);
          outline-offset: 2px;
        }
        .rfl-controls {
          display: grid;
          grid-template-columns: repeat(2, minmax(0, 1fr)) auto;
          align-items: center;
          gap: 0.65rem 1.25rem;
          padding: 0.7rem 0;
          border-bottom: 1px solid var(--line);
        }
        .rfl-control {
          min-width: 0;
        }
        .rfl-control-top {
          display: flex;
          justify-content: space-between;
          align-items: baseline;
          gap: 0.4rem;
          margin-bottom: 0.14rem;
        }
        .rfl-label {
          font-size: 0.8rem;
          font-weight: 600;
          color: var(--ink);
        }
        .rfl-pill {
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-size: 0.76rem;
          font-weight: 600;
          color: var(--accent);
          background: var(--accent-soft);
          padding: 0.06rem 0.42rem;
          border-radius: 999px;
          white-space: nowrap;
        }
        .rfl-range {
          width: 100%;
          accent-color: var(--accent);
          cursor: pointer;
          margin: 0;
          height: 22px;
          display: block;
        }
        .rfl-toggle-label {
          display: inline-flex;
          align-items: center;
          gap: 0.45rem;
          font-size: 0.8rem;
          font-weight: 500;
          color: var(--ink);
          cursor: pointer;
          min-height: 36px;
          padding: 0.2rem 0.5rem;
          border-radius: 6px;
          border: 1px solid var(--line);
          background: var(--surface);
          white-space: nowrap;
        }
        .rfl-checkbox {
          width: 16px;
          height: 16px;
          accent-color: var(--accent);
          cursor: pointer;
          margin: 0;
        }
        .rfl-body {
          display: grid;
          grid-template-columns: minmax(0, 1.15fr) minmax(0, 0.85fr);
          gap: 0.9rem 1.1rem;
          align-items: start;
          padding-top: 0.8rem;
        }
        .rfl-stage {
          display: flex;
          flex-direction: column;
          gap: 0.45rem;
          padding: 0.65rem;
          border-radius: 10px;
          background: var(--surface);
          border: 1px solid var(--line);
          min-width: 0;
        }
        .rfl-stage-head {
          display: flex;
          flex-wrap: wrap;
          justify-content: space-between;
          align-items: baseline;
          gap: 0.35rem;
        }
        .rfl-stage-title {
          font-size: 0.82rem;
          font-weight: 700;
          color: var(--ink);
        }
        .rfl-stage-sub {
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-size: 0.72rem;
          color: var(--muted);
        }
        .rfl-svg {
          width: 100%;
          max-width: 420px;
          margin: 0 auto;
          height: auto;
          display: block;
          background: var(--paper);
          border: 1px solid var(--line);
          border-radius: 8px;
          touch-action: none;
        }
        .rfl-legend {
          display: flex;
          flex-wrap: wrap;
          gap: 0.4rem 0.9rem;
          font-size: 0.74rem;
          color: var(--muted);
        }
        .rfl-legend-item {
          display: inline-flex;
          align-items: center;
          gap: 0.35rem;
        }
        .rfl-line-l1 {
          width: 18px;
          height: 0;
          border-top: 2px dashed var(--chart-1, #006ba4);
          display: inline-block;
        }
        .rfl-line-l2 {
          width: 18px;
          height: 0;
          border-top: 2.5px solid var(--chart-2, #b85000);
          display: inline-block;
        }
        .rfl-probe {
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-size: 0.72rem;
          color: var(--muted);
          background: var(--paper);
          border: 1px solid var(--line);
          border-radius: 6px;
          padding: 0.35rem 0.55rem;
          min-height: 1.85rem;
          display: flex;
          align-items: center;
          flex-wrap: wrap;
          gap: 0.25rem 0.6rem;
        }
        .rfl-sidebar {
          display: flex;
          flex-direction: column;
          gap: 0.65rem;
          min-width: 0;
        }
        .rfl-metric-card {
          padding: 0.65rem 0.75rem;
          border-radius: 10px;
          background: var(--surface);
          border: 1px solid var(--line);
        }
        .rfl-metric-card--highlight {
          border-color: var(--accent);
          background: var(--accent-soft);
        }
        .rfl-metric-label {
          font-size: 0.73rem;
          font-weight: 500;
          color: var(--muted);
          margin-bottom: 0.14rem;
          line-height: 1.25;
        }
        .rfl-metric-value {
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          font-size: 1.15rem;
          font-weight: 700;
          color: var(--ink);
          line-height: 1.2;
        }
        .rfl-metric-value--accent {
          color: var(--accent);
        }
        .rfl-metric-value--ok {
          color: var(--ok);
        }
        .rfl-metric-sub {
          font-size: 0.72rem;
          color: var(--muted);
          margin-top: 0.2rem;
          line-height: 1.35;
        }
        .rfl-compare-box {
          padding: 0.65rem 0.75rem;
          border-radius: 10px;
          background: var(--surface);
          border: 1px solid var(--line);
        }
        .rfl-compare-title {
          font-size: 0.78rem;
          font-weight: 700;
          color: var(--ink);
          margin-bottom: 0.45rem;
        }
        .rfl-compare-row {
          display: flex;
          flex-direction: column;
          gap: 0.2rem;
          margin-bottom: 0.5rem;
        }
        .rfl-compare-row:last-child {
          margin-bottom: 0;
        }
        .rfl-compare-meta {
          display: flex;
          justify-content: space-between;
          align-items: baseline;
          gap: 0.4rem;
          font-size: 0.73rem;
          color: var(--muted);
        }
        .rfl-compare-meta strong {
          font-family: var(--font-mono, 'IBM Plex Mono', ui-monospace, monospace);
          color: var(--ink);
        }
        .rfl-bar-track {
          height: 8px;
          width: 100%;
          border-radius: 999px;
          background: var(--paper);
          border: 1px solid var(--line);
          overflow: hidden;
        }
        .rfl-bar-fill {
          height: 100%;
          border-radius: 999px;
          transition: width 180ms ease;
        }
        .rfl-bar-fill--obs {
          background: var(--accent);
        }
        .rfl-bar-fill--shallow {
          background: var(--chart-1, #006ba4);
          opacity: 0.72;
        }
        .rfl-bar-fill--budget {
          background: var(--chart-2, #b85000);
          opacity: 0.8;
        }
        @media (max-width: 720px) {
          .rfl-controls {
            grid-template-columns: 1fr;
            gap: 0.55rem;
          }
          .rfl-body {
            grid-template-columns: 1fr;
          }
        }
        @media (max-width: 480px) {
          .rfl-btn {
            min-height: 44px;
            padding: 0.38rem 0.65rem;
          }
          .rfl-toggle-label {
            min-height: 44px;
          }
        }
      `}</style>

      <div className="rfl-header">
        <div className="rfl-seg-group" role="group" aria-label="Profundidade da rede ReLU">
          <button
            type="button"
            className="rfl-btn"
            data-active={depth === 1}
            aria-pressed={depth === 1}
            onClick={() => setDepth(1)}
          >
            1 camada oculta
          </button>
          <button
            type="button"
            className="rfl-btn"
            data-active={depth === 2}
            aria-pressed={depth === 2}
            onClick={() => setDepth(2)}
          >
            2 camadas ocultas
          </button>
        </div>

        <div className="rfl-actions">
          <button
            type="button"
            className="rfl-btn"
            aria-label="Sortear nova configuração determinística de hiperplanos"
            onClick={handleNextSeed}
          >
            Nova configuração (#{seed})
          </button>
          <button type="button" className="rfl-btn rfl-btn--reset" onClick={handleReset}>
            Resetar
          </button>
        </div>
      </div>

      <div className="rfl-controls">
        <div className="rfl-control">
          <div className="rfl-control-top">
            <label className="rfl-label" htmlFor={`${uid}-width`}>
              Largura por camada (m)
            </label>
            <span className="rfl-pill">m = {hiddenWidth}</span>
          </div>
          <input
            id={`${uid}-width`}
            className="rfl-range"
            type="range"
            min={2}
            max={8}
            step={1}
            value={hiddenWidth}
            onChange={(e) => setHiddenWidth(Number(e.target.value))}
          />
        </div>

        <div className="rfl-control">
          <div className="rfl-control-top">
            <label className="rfl-label" htmlFor={`${uid}-seed`}>
              Semente / configuração
            </label>
            <span className="rfl-pill">#{seed}</span>
          </div>
          <input
            id={`${uid}-seed`}
            className="rfl-range"
            type="range"
            min={1}
            max={seedSliderMax}
            step={1}
            value={seed}
            onChange={(e) => setSeed(Number(e.target.value))}
          />
        </div>

        <label className="rfl-toggle-label" htmlFor={`${uid}-show-l1`}>
          <input
            id={`${uid}-show-l1`}
            className="rfl-checkbox"
            type="checkbox"
            checked={showL1Planes}
            onChange={(e) => setShowL1Planes(e.target.checked)}
          />
          <span>Hiperplanos da 1.ª camada</span>
        </label>
      </div>

      <div className="rfl-body">
        <div className="rfl-stage">
          <div className="rfl-stage-head">
            <span className="rfl-stage-title">Partição do domínio [−2, 2]² em regiões lineares</span>
            <span className="rfl-stage-sub">
              ℝ² → ℝ^{hiddenWidth}
              {depth === 2 ? ` → ℝ^${hiddenWidth}` : ''} → ℝ
            </span>
          </div>

          <svg
            className="rfl-svg"
            viewBox={`0 0 ${svgW} ${svgH}`}
            role="img"
            aria-label={`Mapa de regiões lineares de um MLP ReLU com ${depth} ${depth === 1 ? 'camada oculta' : 'camadas ocultas'} de largura ${hiddenWidth}, exibindo ${analysis.regionCount} regiões lineares distintas no domínio menos 2 a 2`}
            onPointerMove={handlePointerMove}
            onPointerLeave={() => setProbe(null)}
          >
            <defs>
              <clipPath id={`${uid}-plot-clip`}>
                <rect x={plotOriginX} y={plotOriginY} width={plotSize} height={plotSize} />
              </clipPath>
            </defs>

            {/* Regiões lineares coloridas (12 caminhos RLE otimizados) */}
            <g clipPath={`url(#${uid}-plot-clip)`}>
              {analysis.regionPaths.map((d, idx) =>
                d ? (
                  <path
                    key={`reg-${idx}`}
                    d={d}
                    fill={REGION_PALETTE[idx]}
                    shapeRendering="crispEdges"
                  />
                ) : null,
              )}

              {/* Eixos coordenados sutis x1 = 0 e x2 = 0 */}
              <line
                x1={toSvgX(0)}
                y1={plotOriginY}
                x2={toSvgX(0)}
                y2={plotOriginY + plotSize}
                stroke="var(--border-strong)"
                strokeWidth="1"
                strokeOpacity="0.45"
              />
              <line
                x1={plotOriginX}
                y1={toSvgY(0)}
                x2={plotOriginX + plotSize}
                y2={toSvgY(0)}
                stroke="var(--border-strong)"
                strokeWidth="1"
                strokeOpacity="0.45"
              />

              {/* Hiperplanos retos da 1.ª camada: w_j^T x + b_j = 0 */}
              {showL1Planes &&
                analysis.l1Lines.map((line, idx) => (
                  <line
                    key={`l1-${idx}`}
                    x1={toSvgX(line.x1)}
                    y1={toSvgY(line.y1)}
                    x2={toSvgX(line.x2)}
                    y2={toSvgY(line.y2)}
                    stroke="var(--chart-1, #006ba4)"
                    strokeWidth="1.75"
                    strokeDasharray={depth === 2 ? '5 4' : undefined}
                    strokeOpacity={depth === 2 ? 0.9 : 0.95}
                  />
                ))}

              {/* Fronteiras dobradas da 2.ª camada: z_k^(2)(x) = 0 */}
              {depth === 2 && analysis.l2FoldPath && (
                <path
                  d={analysis.l2FoldPath}
                  fill="none"
                  stroke="var(--chart-2, #b85000)"
                  strokeWidth="2.15"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
              )}

              {/* Cursor interativo de inspeção */}
              {probeInfo && (
                <circle
                  cx={toSvgX(probeInfo.x)}
                  cy={toSvgY(probeInfo.y)}
                  r="4.2"
                  fill="var(--paper)"
                  stroke="var(--ink)"
                  strokeWidth="2"
                />
              )}
            </g>

            {/* Moldura da área de plotagem */}
            <rect
              x={plotOriginX}
              y={plotOriginY}
              width={plotSize}
              height={plotSize}
              fill="none"
              stroke="var(--border-strong)"
              strokeWidth="1.2"
            />

            {/* Marcações dos eixos */}
            {[-2, -1, 0, 1, 2].map((tick) => (
              <g key={`tick-${tick}`}>
                <text
                  x={toSvgX(tick)}
                  y={plotOriginY + plotSize + 16}
                  textAnchor="middle"
                  fontSize="10.5"
                  fill="var(--muted)"
                  fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                >
                  {tick}
                </text>
                <text
                  x={plotOriginX - 8}
                  y={toSvgY(tick) + 4}
                  textAnchor="end"
                  fontSize="10.5"
                  fill="var(--muted)"
                  fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
                >
                  {tick}
                </text>
              </g>
            ))}

            <text
              x={plotOriginX + plotSize / 2}
              y={svgH - 4}
              textAnchor="middle"
              fontSize="11"
              fill="var(--muted)"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              x₁
            </text>
            <text
              x={11}
              y={plotOriginY + plotSize / 2}
              textAnchor="middle"
              fontSize="11"
              fill="var(--muted)"
              fontFamily="var(--font-mono, 'IBM Plex Mono', monospace)"
            >
              x₂
            </text>
          </svg>

          <div className="rfl-legend">
            <span className="rfl-legend-item">
              <span className="rfl-line-l1" aria-hidden="true" />
              <span>1.ª camada: hiperplanos retos (wᵀx + b = 0)</span>
            </span>
            {depth === 2 && (
              <span className="rfl-legend-item">
                <span className="rfl-line-l2" aria-hidden="true" />
                <span>2.ª camada: fronteiras dobradas (z⁽²⁾ = 0)</span>
              </span>
            )}
          </div>

          <div className="rfl-probe" aria-live="polite">
            {probeInfo ? (
              <>
                <span>
                  x = ({formatPt(probeInfo.x, 2)}; {formatPt(probeInfo.y, 2)})
                </span>
                <span>a⁽¹⁾ = [{probeInfo.l1Bits.join('')}]</span>
                {depth === 2 && <span>a⁽²⁾ = [{probeInfo.l2Bits.join('')}]</span>}
              </>
            ) : (
              <span>Passe o ponteiro sobre o plano para inspecionar o padrão binário a(x).</span>
            )}
          </div>
        </div>

        {/* Painel lateral de métricas e comparação 1 vs 2 camadas */}
        <div className="rfl-sidebar" aria-live="polite">
          <div className="rfl-metric-card rfl-metric-card--highlight">
            <div className="rfl-metric-label">Regiões lineares observadas em [−2, 2]²</div>
            <div className="rfl-metric-value rfl-metric-value--accent">
              {analysis.regionCount} regiões
            </div>
            <div className="rfl-metric-sub">
              Padrões de ativação distintos a(x) ∈ {'{0, 1}'}
              ^{totalNeurons} na grade {GRID_N}×{GRID_N}.
            </div>
          </div>

          <div className="rfl-metric-card">
            <div className="rfl-metric-label">Total de neurônios ocultos</div>
            <div className="rfl-metric-value">
              {totalNeurons} ({depth} × {hiddenWidth})
            </div>
            <div className="rfl-metric-sub">
              {depth === 1
                ? 'Apenas cortes retos — sem composição de dobras.'
                : `A 1.ª camada cria ${analysis.layer1RegionCount} polígonos; a 2.ª dobra e subdivide cada célula.`}
            </div>
          </div>

          <div className="rfl-metric-card">
            <div className="rfl-metric-label">
              Limitante de Zaslavsky (1 camada, m = {hiddenWidth})
            </div>
            <div className="rfl-metric-value">{analysis.zaslavskyWidth} máx.</div>
            <div className="rfl-metric-sub">
              1 + m + C(m, 2) = 1 + {hiddenWidth} + {(hiddenWidth * (hiddenWidth - 1)) / 2} em
              todo ℝ².
            </div>
          </div>

          <div className="rfl-compare-box">
            <div className="rfl-compare-title">Comparação: profundidade vs. largura</div>

            {(() => {
              const scaleMax = Math.max(
                analysis.regionCount,
                analysis.zaslavskySameTotal,
                analysis.zaslavskyWidth,
                1,
              );
              const obsPct = Math.min(100, (analysis.regionCount / scaleMax) * 100);
              const l1Pct = Math.min(100, (analysis.layer1RegionCount / scaleMax) * 100);
              const budgetPct = Math.min(100, (analysis.zaslavskySameTotal / scaleMax) * 100);

              return (
                <>
                  <div className="rfl-compare-row">
                    <div className="rfl-compare-meta">
                      <span>
                        Rede atual ({depth} {depth === 1 ? 'camada' : 'camadas'}, m = {hiddenWidth})
                      </span>
                      <strong>{analysis.regionCount}</strong>
                    </div>
                    <div className="rfl-bar-track" aria-hidden="true">
                      <div
                        className="rfl-bar-fill rfl-bar-fill--obs"
                        style={{ width: `${obsPct.toFixed(1)}%` }}
                      />
                    </div>
                  </div>

                  {depth === 2 && (
                    <div className="rfl-compare-row">
                      <div className="rfl-compare-meta">
                        <span>Apenas 1.ª camada (m = {hiddenWidth}, observ.)</span>
                        <strong>{analysis.layer1RegionCount}</strong>
                      </div>
                      <div className="rfl-bar-track" aria-hidden="true">
                        <div
                          className="rfl-bar-fill rfl-bar-fill--shallow"
                          style={{ width: `${l1Pct.toFixed(1)}%` }}
                        />
                      </div>
                    </div>
                  )}

                  <div className="rfl-compare-row">
                    <div className="rfl-compare-meta">
                      <span>Teto 1 camada com {totalNeurons} neurônios</span>
                      <strong>≤ {analysis.zaslavskySameTotal}</strong>
                    </div>
                    <div className="rfl-bar-track" aria-hidden="true">
                      <div
                        className="rfl-bar-fill rfl-bar-fill--budget"
                        style={{ width: `${budgetPct.toFixed(1)}%` }}
                      />
                    </div>
                  </div>
                </>
              );
            })()}

            <div className="rfl-metric-sub" style={{ marginTop: '0.45rem' }}>
              {depth === 1 ? (
                <>
                  Com 1 camada oculta, a partição nunca ultrapassa o teto quadrático de Zaslavsky (
                  {analysis.zaslavskyWidth}). Alterne para <strong>2 camadas ocultas</strong> para
                  ver as fronteiras dobrarem.
                </>
              ) : beatsSameBudgetShallow ? (
                <span className="rfl-metric-value--ok" style={{ fontWeight: 600 }}>
                  Supera o teto teórico de qualquer rede rasa com os mesmos {totalNeurons}{' '}
                  neurônios ({analysis.regionCount} &gt; {analysis.zaslavskySameTotal})!
                </span>
              ) : (
                <>
                  Multiplicação por dobramento: {analysis.regionCount} regiões frente a{' '}
                  {analysis.layer1RegionCount} da 1.ª camada isolada (fator{' '}
                  {formatPt(analysis.regionCount / Math.max(1, analysis.layer1RegionCount), 1)}×).
                </>
              )}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

export const reluFoldingLabWidget: WidgetDefinition<ReluFoldingProps> = {
  id: 'relu-folding-lab',
  bookSlug: 'fundamentos-dl-mlp',
  kind: 'interactive_lab',
  title: 'Dobramento do espaço por MLPs ReLU e contagem de regiões lineares',
  propsSchema: reluFoldingPropsSchema,
  defaultProps: RELU_FOLDING_DEFAULT_PROPS,
  Component: ReluFoldingLabComponent,
};

export default reluFoldingLabWidget;

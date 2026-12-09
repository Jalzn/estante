import { type JSX, useId, useMemo } from 'react';
import { z } from 'zod';
import {
  CHART_COLORS,
  KpiCard,
  KpiStrip,
  type KpiTone,
  type LabPresetItem,
  LabShell,
  ParamSlider,
  RegimeBanner,
  type RegimeTone,
  SVG_TOKENS,
  VizPanel,
  formatIntPt,
  useSyncedProps,
} from '../_shared';
import type { WidgetDefinition } from '../types';

export const GRAPH_TRAVERSAL_PRESET_IDS = [
  'euleriano-konigsberg',
  'bipartido-cubo',
  'ciclo-impar',
  'ponte-critica',
] as const;

export type GraphTraversalPresetId = (typeof GRAPH_TRAVERSAL_PRESET_IDS)[number];

export const GRAPH_TRAVERSAL_MODE_IDS = ['bfs', 'dfs', 'paths-k'] as const;

export type GraphTraversalMode = (typeof GRAPH_TRAVERSAL_MODE_IDS)[number];

export const graphTraversalPresetSchema = z.enum(GRAPH_TRAVERSAL_PRESET_IDS);
export const graphTraversalModeSchema = z.enum(GRAPH_TRAVERSAL_MODE_IDS);

export const graphTraversalLabPropsSchema = z
  .object({
    preset: graphTraversalPresetSchema.optional(),
    mode: graphTraversalModeSchema.optional(),
    powerK: z.number().int().min(1).max(5).optional(),
  })
  .strict();

export type GraphTraversalLabProps = z.infer<typeof graphTraversalLabPropsSchema>;

export interface GraphNodeSpec {
  id: number;
  label: string;
  x: number;
  y: number;
  badgeDx: number;
  badgeDy: number;
}

export interface GraphPresetDefinition extends LabPresetItem {
  id: GraphTraversalPresetId;
  description: string;
  nodes: readonly GraphNodeSpec[];
  edges: readonly (readonly [number, number])[];
  defaultSource: number;
  defaultTarget: number;
}

export interface GraphModeOption {
  id: GraphTraversalMode;
  label: string;
  shortLabel: string;
  title: string;
}

export interface GraphTraversalLabState {
  preset: GraphTraversalPresetId;
  mode: GraphTraversalMode;
  powerK: number;
  source: number;
  target: number;
  pickSlot: 'source' | 'target';
}

export const DEFAULT_GRAPH_TRAVERSAL_LAB_PROPS: GraphTraversalLabProps = {
  preset: 'euleriano-konigsberg',
  mode: 'bfs',
  powerK: 2,
};

export const GRAPH_TRAVERSAL_MODE_OPTIONS: readonly GraphModeOption[] = [
  {
    id: 'bfs',
    label: 'Busca em Largura (BFS)',
    shortLabel: 'BFS',
    title: 'Explora o grafo em camadas crescentes de distância mínima d(s, v)',
  },
  {
    id: 'dfs',
    label: 'Busca em Profundidade (DFS)',
    shortLabel: 'DFS',
    title: 'Avança em profundidade marcando arestas de árvore e arestas de retorno',
  },
  {
    id: 'paths-k',
    label: 'Potência Aᵏ (Passeios)',
    shortLabel: 'Potência Aᵏ',
    title: 'Calcula a matriz Aᵏ para contar passeios exatos de comprimento k e triângulos via tr(A³)/6',
  },
] as const;

export const GRAPH_TRAVERSAL_PRESETS: readonly GraphPresetDefinition[] = [
  {
    id: 'euleriano-konigsberg',
    label: 'Pontes de Königsberg (Euleriano)',
    title:
      'Grafo conexo de 6 vértices com todos os graus pares (circuito euleriano válido), contrastado com o critério de Euler para Königsberg',
    description:
      'Grafo conexo com 6 vértices, 9 arestas e todos os graus pares — circuito euleriano válido',
    nodes: [
      { id: 0, label: 'A', x: 190, y: 52, badgeDx: 0, badgeDy: -28 },
      { id: 1, label: 'B', x: 122, y: 138, badgeDx: -34, badgeDy: -8 },
      { id: 2, label: 'C', x: 258, y: 138, badgeDx: 34, badgeDy: -8 },
      { id: 3, label: 'D', x: 66, y: 224, badgeDx: -28, badgeDy: 24 },
      { id: 4, label: 'E', x: 190, y: 224, badgeDx: 0, badgeDy: 30 },
      { id: 5, label: 'F', x: 314, y: 224, badgeDx: 28, badgeDy: 24 },
    ],
    edges: [
      [0, 1],
      [0, 2],
      [1, 2],
      [1, 3],
      [1, 4],
      [3, 4],
      [2, 4],
      [2, 5],
      [4, 5],
    ],
    defaultSource: 0,
    defaultTarget: 5,
  },
  {
    id: 'bipartido-cubo',
    label: 'Cubo Bipartido (Q₃)',
    title: 'Hipercubo Q₃ com 8 vértices, 12 arestas, 3-regular, 0 triângulos e 2-colorível',
    description:
      'Hipercubo Q₃ com 8 vértices e 12 arestas (3-regular, 2-colorível e 0 triângulos)',
    nodes: [
      { id: 0, label: '000', x: 60, y: 46, badgeDx: 0, badgeDy: -25 },
      { id: 1, label: '001', x: 136, y: 98, badgeDx: 28, badgeDy: -23 },
      { id: 2, label: '010', x: 60, y: 234, badgeDx: 0, badgeDy: 27 },
      { id: 3, label: '011', x: 136, y: 182, badgeDx: 28, badgeDy: 24 },
      { id: 4, label: '100', x: 320, y: 46, badgeDx: 0, badgeDy: -25 },
      { id: 5, label: '101', x: 244, y: 98, badgeDx: -28, badgeDy: -23 },
      { id: 6, label: '110', x: 320, y: 234, badgeDx: 0, badgeDy: 27 },
      { id: 7, label: '111', x: 244, y: 182, badgeDx: -28, badgeDy: 24 },
    ],
    edges: [
      [0, 1],
      [0, 2],
      [0, 4],
      [1, 3],
      [1, 5],
      [2, 3],
      [2, 6],
      [3, 7],
      [4, 5],
      [4, 6],
      [5, 7],
      [6, 7],
    ],
    defaultSource: 0,
    defaultTarget: 7,
  },
  {
    id: 'ciclo-impar',
    label: 'Ciclo Ímpar (C₅ + Corda)',
    title:
      'Ciclo C₅ com 1 corda criando triângulo: exatamente 2 vértices de grau ímpar (trilha euleriana aberta), não bipartido',
    description:
      '5 vértices em C₅ + corda B–E: 1 triângulo, trilha euleriana aberta e obstrução à 2-coloração',
    nodes: [
      { id: 0, label: 'A', x: 190, y: 48, badgeDx: 0, badgeDy: -27 },
      { id: 1, label: 'B', x: 304, y: 114, badgeDx: 34, badgeDy: -8 },
      { id: 2, label: 'C', x: 262, y: 228, badgeDx: 32, badgeDy: 16 },
      { id: 3, label: 'D', x: 118, y: 228, badgeDx: -32, badgeDy: 16 },
      { id: 4, label: 'E', x: 76, y: 114, badgeDx: -34, badgeDy: -8 },
    ],
    edges: [
      [0, 1],
      [1, 2],
      [2, 3],
      [3, 4],
      [4, 0],
      [1, 4],
    ],
    defaultSource: 0,
    defaultTarget: 2,
  },
  {
    id: 'ponte-critica',
    label: 'Ponte Crítica (Rede)',
    title:
      'Dois triângulos ligados por uma única aresta ponte C–D: 2 triângulos, 2 graus ímpares e ponto único de falha',
    description:
      '6 vértices em 2 triângulos conectados pela aresta ponte C–D (alta vulnerabilidade de conectividade)',
    nodes: [
      { id: 0, label: 'A', x: 68, y: 72, badgeDx: -24, badgeDy: -24 },
      { id: 1, label: 'B', x: 68, y: 208, badgeDx: -24, badgeDy: 24 },
      { id: 2, label: 'C', x: 150, y: 140, badgeDx: 0, badgeDy: -30 },
      { id: 3, label: 'D', x: 230, y: 140, badgeDx: 0, badgeDy: -30 },
      { id: 4, label: 'E', x: 312, y: 72, badgeDx: 24, badgeDy: -24 },
      { id: 5, label: 'F', x: 312, y: 208, badgeDx: 24, badgeDy: 24 },
    ],
    edges: [
      [0, 1],
      [0, 2],
      [1, 2],
      [2, 3],
      [3, 4],
      [3, 5],
      [4, 5],
    ],
    defaultSource: 0,
    defaultTarget: 5,
  },
] as const;

export function edgeKey(u: number, v: number): string {
  return u < v ? `${u}-${v}` : `${v}-${u}`;
}

export function getGraphPresetConfig(
  id: GraphTraversalPresetId,
): GraphPresetDefinition {
  return (
    GRAPH_TRAVERSAL_PRESETS.find((item) => item.id === id) ??
    GRAPH_TRAVERSAL_PRESETS[0]
  );
}

export function getGraphModeOption(mode: GraphTraversalMode): GraphModeOption {
  return (
    GRAPH_TRAVERSAL_MODE_OPTIONS.find((item) => item.id === mode) ??
    GRAPH_TRAVERSAL_MODE_OPTIONS[0]
  );
}

export function resolveInitialState(
  props: GraphTraversalLabProps,
): GraphTraversalLabState {
  const preset: GraphTraversalPresetId =
    props.preset ?? DEFAULT_GRAPH_TRAVERSAL_LAB_PROPS.preset ?? 'euleriano-konigsberg';
  const mode: GraphTraversalMode =
    props.mode ?? DEFAULT_GRAPH_TRAVERSAL_LAB_PROPS.mode ?? 'bfs';
  const rawK = props.powerK ?? DEFAULT_GRAPH_TRAVERSAL_LAB_PROPS.powerK ?? 2;
  const powerK = Math.min(5, Math.max(1, Math.trunc(rawK)));
  const presetDef = getGraphPresetConfig(preset);

  return {
    preset,
    mode,
    powerK,
    source: presetDef.defaultSource,
    target: presetDef.defaultTarget,
    pickSlot: 'source',
  };
}

export function statesEqual(
  a: GraphTraversalLabState,
  b: GraphTraversalLabState,
): boolean {
  return (
    a.preset === b.preset &&
    a.mode === b.mode &&
    a.powerK === b.powerK &&
    a.source === b.source &&
    a.target === b.target
  );
}

/**
 * Constrói a matriz de adjacência simétrica n×n (0/1) de um grafo simples não direcionado.
 */
export function adjacencyMatrix(
  nodeCount: number,
  edges: readonly (readonly [number, number])[],
): number[][] {
  const matrix: number[][] = Array.from({ length: nodeCount }, () =>
    Array.from({ length: nodeCount }, () => 0),
  );
  for (const [u, v] of edges) {
    if (u >= 0 && u < nodeCount && v >= 0 && v < nodeCount && u !== v) {
      matrix[u][v] = 1;
      matrix[v][u] = 1;
    }
  }
  return matrix;
}

/**
 * Constrói listas de adjacência ordenadas para ordem determinística em BFS e DFS.
 */
export function buildAdjacencyList(
  nodeCount: number,
  edges: readonly (readonly [number, number])[],
): number[][] {
  const sets = Array.from({ length: nodeCount }, () => new Set<number>());
  for (const [u, v] of edges) {
    if (u >= 0 && u < nodeCount && v >= 0 && v < nodeCount && u !== v) {
      sets[u].add(v);
      sets[v].add(u);
    }
  }
  return sets.map((s) => Array.from(s).sort((a, b) => a - b));
}

export function computeDegrees(matrix: readonly (readonly number[])[]): number[] {
  return matrix.map((row) => row.reduce((acc, value) => acc + value, 0));
}

export function matrixMultiply(
  a: readonly (readonly number[])[],
  b: readonly (readonly number[])[],
): number[][] {
  const n = a.length;
  const result: number[][] = Array.from({ length: n }, () =>
    Array.from({ length: n }, () => 0),
  );
  for (let i = 0; i < n; i += 1) {
    for (let k = 0; k < n; k += 1) {
      const aik = a[i][k];
      if (aik === 0) continue;
      for (let j = 0; j < n; j += 1) {
        result[i][j] += aik * b[k][j];
      }
    }
  }
  return result;
}

/**
 * Calcula A^k por multiplicação inteira exata (k = 0 retorna a matriz identidade).
 */
export function matrixPower(
  matrix: readonly (readonly number[])[],
  k: number,
): number[][] {
  const n = matrix.length;
  const exp = Math.max(0, Math.trunc(k));
  let result: number[][] = Array.from({ length: n }, (_, i) =>
    Array.from({ length: n }, (_, j) => (i === j ? 1 : 0)),
  );
  if (exp === 0) {
    return result;
  }
  let base: number[][] = matrix.map((row) => [...row]);
  let power = exp;
  while (power > 0) {
    if ((power & 1) === 1) {
      result = matrixMultiply(result, base);
    }
    power >>= 1;
    if (power > 0) {
      base = matrixMultiply(base, base);
    }
  }
  return result;
}

export function matrixTrace(matrix: readonly (readonly number[])[]): number {
  let trace = 0;
  for (let i = 0; i < matrix.length; i += 1) {
    trace += matrix[i][i] ?? 0;
  }
  return trace;
}

/**
 * Conta exatamente o número de triângulos em um grafo simples via tr(A³) / 6.
 */
export function countTrianglesFromA3(
  matrix: readonly (readonly number[])[],
): number {
  const a3 = matrixPower(matrix, 3);
  return Math.round(matrixTrace(a3) / 6);
}

export interface BfsResult {
  start: number;
  order: number[];
  distances: number[];
  parents: Array<number | null>;
  treeEdges: Array<[number, number]>;
  nonTreeEdges: Array<[number, number]>;
  layers: number[][];
  maxDistance: number;
  isConnected: boolean;
}

/**
 * Executa Busca em Largura (BFS) a partir de `start`, calculando distâncias mínimas d(s, v)
 * e classificando arestas de árvore vs. arestas transversais.
 */
export function runBfs(
  nodeCount: number,
  edges: readonly (readonly [number, number])[],
  start: number,
): BfsResult {
  const adj = buildAdjacencyList(nodeCount, edges);
  const safeStart = Math.min(Math.max(0, Math.trunc(start)), Math.max(0, nodeCount - 1));
  const distances = Array.from({ length: nodeCount }, () => -1);
  const parents: Array<number | null> = Array.from({ length: nodeCount }, () => null);
  const order: number[] = [];
  const treeEdges: Array<[number, number]> = [];
  const treeEdgeSet = new Set<string>();

  if (nodeCount > 0) {
    distances[safeStart] = 0;
    const queue: number[] = [safeStart];
    let head = 0;

    while (head < queue.length) {
      const u = queue[head];
      head += 1;
      order.push(u);

      for (const v of adj[u]) {
        if (distances[v] === -1) {
          distances[v] = distances[u] + 1;
          parents[v] = u;
          treeEdges.push([u, v]);
          treeEdgeSet.add(edgeKey(u, v));
          queue.push(v);
        }
      }
    }
  }

  const nonTreeEdges: Array<[number, number]> = [];
  const seenEdges = new Set<string>();
  for (const [u, v] of edges) {
    if (u === v || u < 0 || v < 0 || u >= nodeCount || v >= nodeCount) continue;
    const key = edgeKey(u, v);
    if (seenEdges.has(key)) continue;
    seenEdges.add(key);
    if (!treeEdgeSet.has(key)) {
      nonTreeEdges.push([u, v]);
    }
  }

  const maxDistance = distances.reduce((acc, d) => (d > acc ? d : acc), 0);
  const layers: number[][] = Array.from({ length: maxDistance + 1 }, () => []);
  for (const v of order) {
    if (distances[v] >= 0) {
      layers[distances[v]].push(v);
    }
  }

  return {
    start: safeStart,
    order,
    distances,
    parents,
    treeEdges,
    nonTreeEdges,
    layers,
    maxDistance,
    isConnected: order.length === nodeCount,
  };
}

export interface DfsResult {
  start: number;
  order: number[];
  discoveryOrder: number[];
  finishOrder: number[];
  depths: number[];
  parents: Array<number | null>;
  treeEdges: Array<[number, number]>;
  backEdges: Array<[number, number]>;
  maxDepth: number;
  isConnected: boolean;
}

/**
 * Executa Busca em Profundidade (DFS) determinística a partir de `start`,
 * registrando ordem de descoberta ord(v), arestas de árvore e arestas de retorno.
 */
export function runDfs(
  nodeCount: number,
  edges: readonly (readonly [number, number])[],
  start: number,
): DfsResult {
  const adj = buildAdjacencyList(nodeCount, edges);
  const safeStart = Math.min(Math.max(0, Math.trunc(start)), Math.max(0, nodeCount - 1));
  const visited = Array.from({ length: nodeCount }, () => false);
  const discoveryOrder = Array.from({ length: nodeCount }, () => 0);
  const finishOrder = Array.from({ length: nodeCount }, () => 0);
  const depths = Array.from({ length: nodeCount }, () => -1);
  const parents: Array<number | null> = Array.from({ length: nodeCount }, () => null);
  const order: number[] = [];
  const treeEdges: Array<[number, number]> = [];
  const treeEdgeSet = new Set<string>();
  const backEdges: Array<[number, number]> = [];
  const backEdgeSet = new Set<string>();

  let discCounter = 0;
  let finishCounter = 0;

  const visit = (u: number, depth: number) => {
    visited[u] = true;
    discCounter += 1;
    discoveryOrder[u] = discCounter;
    depths[u] = depth;
    order.push(u);

    for (const v of adj[u]) {
      if (!visited[v]) {
        parents[v] = u;
        treeEdges.push([u, v]);
        treeEdgeSet.add(edgeKey(u, v));
        visit(v, depth + 1);
      } else if (parents[u] !== v) {
        const key = edgeKey(u, v);
        if (!treeEdgeSet.has(key) && !backEdgeSet.has(key)) {
          backEdgeSet.add(key);
          backEdges.push([u, v]);
        }
      }
    }

    finishCounter += 1;
    finishOrder[u] = finishCounter;
  };

  if (nodeCount > 0) {
    visit(safeStart, 0);
  }

  const maxDepth = depths.reduce((acc, d) => (d > acc ? d : acc), 0);

  return {
    start: safeStart,
    order,
    discoveryOrder,
    finishOrder,
    depths,
    parents,
    treeEdges,
    backEdges,
    maxDepth,
    isConnected: order.length === nodeCount,
  };
}

export interface BipartiteResult {
  isBipartite: boolean;
  colors: number[];
  partitionA: number[];
  partitionB: number[];
  conflictEdge: [number, number] | null;
}

/**
 * Testa se o grafo é bipartido (2-colorível) via BFS de 2 cores.
 */
export function checkBipartite(
  nodeCount: number,
  edges: readonly (readonly [number, number])[],
): BipartiteResult {
  const adj = buildAdjacencyList(nodeCount, edges);
  const colors = Array.from({ length: nodeCount }, () => -1);
  let isBipartite = true;
  let conflictEdge: [number, number] | null = null;

  for (let root = 0; root < nodeCount; root += 1) {
    if (colors[root] !== -1) continue;
    colors[root] = 0;
    const queue = [root];
    let head = 0;

    while (head < queue.length) {
      const u = queue[head];
      head += 1;
      for (const v of adj[u]) {
        if (colors[v] === -1) {
          colors[v] = 1 - colors[u];
          queue.push(v);
        } else if (colors[v] === colors[u]) {
          isBipartite = false;
          if (!conflictEdge) {
            conflictEdge = [u, v];
          }
        }
      }
    }
  }

  const partitionA: number[] = [];
  const partitionB: number[] = [];
  if (isBipartite) {
    for (let i = 0; i < nodeCount; i += 1) {
      if (colors[i] === 0) partitionA.push(i);
      else partitionB.push(i);
    }
  }

  return { isBipartite, colors, partitionA, partitionB, conflictEdge };
}

/**
 * Detecta todas as arestas-ponte (arestas cuja remoção desconecta o grafo) via Tarjan.
 */
export function findBridges(
  nodeCount: number,
  edges: readonly (readonly [number, number])[],
): Array<[number, number]> {
  const adj = buildAdjacencyList(nodeCount, edges);
  const disc = Array.from({ length: nodeCount }, () => 0);
  const low = Array.from({ length: nodeCount }, () => 0);
  const bridges: Array<[number, number]> = [];
  let timer = 0;

  const dfs = (u: number, parent: number) => {
    timer += 1;
    disc[u] = timer;
    low[u] = timer;

    for (const v of adj[u]) {
      if (v === parent) continue;
      if (disc[v] === 0) {
        dfs(v, u);
        low[u] = Math.min(low[u], low[v]);
        if (low[v] > disc[u]) {
          bridges.push(u < v ? [u, v] : [v, u]);
        }
      } else {
        low[u] = Math.min(low[u], disc[v]);
      }
    }
  };

  for (let i = 0; i < nodeCount; i += 1) {
    if (disc[i] === 0) {
      dfs(i, -1);
    }
  }

  return bridges;
}

export type EulerianKind = 'circuito' | 'trilha' | 'nenhum';

export interface EulerianClassification {
  kind: EulerianKind;
  oddVertices: number[];
  oddCount: number;
  degrees: number[];
  degreeSum: number;
  edgeCount: number;
  isConnected: boolean;
}

/**
 * Classifica um grafo não direcionado segundo o critério de Euler:
 * - 'circuito': conexo (nos vértices com grau > 0) e 0 vértices de grau ímpar;
 * - 'trilha': conexo (nos vértices com grau > 0) e exatamente 2 vértices de grau ímpar;
 * - 'nenhum': desconexo ou mais de 2 vértices de grau ímpar.
 */
export function classifyEulerian(
  nodeCount: number,
  edges: readonly (readonly [number, number])[],
): EulerianClassification {
  const matrix = adjacencyMatrix(nodeCount, edges);
  const degrees = computeDegrees(matrix);
  const degreeSum = degrees.reduce((acc, d) => acc + d, 0);
  const edgeCount = Math.round(degreeSum / 2);
  const oddVertices = degrees
    .map((deg, idx) => (deg % 2 === 1 ? idx : -1))
    .filter((idx) => idx >= 0);

  const firstNonIsolated = degrees.findIndex((d) => d > 0);
  let isConnected = true;
  if (firstNonIsolated >= 0) {
    const bfs = runBfs(nodeCount, edges, firstNonIsolated);
    for (let i = 0; i < nodeCount; i += 1) {
      if (degrees[i] > 0 && bfs.distances[i] === -1) {
        isConnected = false;
        break;
      }
    }
  }

  let kind: EulerianKind = 'nenhum';
  if (isConnected && edgeCount > 0) {
    if (oddVertices.length === 0) {
      kind = 'circuito';
    } else if (oddVertices.length === 2) {
      kind = 'trilha';
    }
  } else if (edgeCount === 0 && nodeCount <= 1) {
    kind = 'circuito';
  }

  return {
    kind,
    oddVertices,
    oddCount: oddVertices.length,
    degrees,
    degreeSum,
    edgeCount,
    isConnected,
  };
}

export interface GraphTraversalAnalysis {
  presetDef: GraphPresetDefinition;
  modeOption: GraphModeOption;
  adjMatrix: number[][];
  powerMatrix: number[][];
  a3Trace: number;
  powerTrace: number;
  triangles: number;
  walksST: number;
  bfs: BfsResult;
  dfs: DfsResult;
  euler: EulerianClassification;
  bipartite: BipartiteResult;
  bridges: Array<[number, number]>;
  regime: {
    tone: RegimeTone;
    tag: string;
    text: string;
    meta: string;
  };
}

export function analyzeGraphTraversalState(
  state: GraphTraversalLabState,
): GraphTraversalAnalysis {
  const presetDef = getGraphPresetConfig(state.preset);
  const modeOption = getGraphModeOption(state.mode);
  const nodeCount = presetDef.nodes.length;
  const adjMatrix = adjacencyMatrix(nodeCount, presetDef.edges);
  const powerMatrix = matrixPower(adjMatrix, state.powerK);
  const a3 = state.powerK === 3 ? powerMatrix : matrixPower(adjMatrix, 3);
  const a3Trace = matrixTrace(a3);
  const powerTrace = matrixTrace(powerMatrix);
  const triangles = Math.round(a3Trace / 6);
  const safeSource = Math.min(Math.max(0, state.source), nodeCount - 1);
  const safeTarget = Math.min(Math.max(0, state.target), nodeCount - 1);
  const walksST = powerMatrix[safeSource]?.[safeTarget] ?? 0;

  const bfs = runBfs(nodeCount, presetDef.edges, safeSource);
  const dfs = runDfs(nodeCount, presetDef.edges, safeSource);
  const euler = classifyEulerian(nodeCount, presetDef.edges);
  const bipartite = checkBipartite(nodeCount, presetDef.edges);
  const bridges = findBridges(nodeCount, presetDef.edges);

  const sourceLabel = presetDef.nodes[safeSource].label;
  const targetLabel = presetDef.nodes[safeTarget].label;
  const oddLabels = euler.oddVertices.map((i) => presetDef.nodes[i].label).join(', ');
  const bridgeLabels = bridges
    .map(([u, v]) => `${presetDef.nodes[u].label}–${presetDef.nodes[v].label}`)
    .join(', ');

  const eulerSummary =
    euler.kind === 'circuito'
      ? state.preset === 'euleriano-konigsberg'
        ? 'Circuito euleriano válido (0 graus ímpares — ao contrário das 7 pontes originais de Königsberg, que tinham 4 vértices ímpares)'
        : 'Circuito euleriano válido (todos os graus pares)'
      : euler.kind === 'trilha'
        ? `Trilha euleriana aberta entre ${oddLabels} (exatamente 2 vértices de grau ímpar)`
        : `Sem circuito nem trilha euleriana (${euler.oddCount} vértices de grau ímpar)`;

  const bipartiteSummary = bipartite.isBipartite
    ? 'grafo bipartido (2-colorível, sem ciclos ímpares)'
    : `não bipartido (${triangles} ${triangles === 1 ? 'triângulo' : 'triângulos'} / ciclo ímpar)`;

  let regime: GraphTraversalAnalysis['regime'];

  if (state.mode === 'bfs') {
    const tone: RegimeTone =
      bridges.length > 0 ? 'warn' : euler.kind === 'circuito' || bipartite.isBipartite ? 'ok' : 'info';
    regime = {
      tone,
      tag: `BFS a partir de ${sourceLabel} · ${
        euler.kind === 'circuito'
          ? 'Circuito Euleriano'
          : euler.kind === 'trilha'
            ? 'Trilha Euleriana'
            : bipartite.isBipartite
              ? 'Bipartido (2-colorível)'
              : 'Não Euleriano'
      }`,
      text: `${eulerSummary}; ${bipartiteSummary}. A árvore BFS de ${sourceLabel} garante distâncias mínimas até ${bfs.maxDistance} ${
        bfs.maxDistance === 1 ? 'salto' : 'saltos'
      } (${bfs.treeEdges.length} arestas de árvore)${
        bridges.length > 0 ? `. Alerta: aresta ponte ${bridgeLabels} desconecta a rede se removida.` : '.'
      }`,
      meta: `máx d(${sourceLabel}, v) = ${bfs.maxDistance} · ${bfs.layers.length} camadas`,
    };
  } else if (state.mode === 'dfs') {
    const tone: RegimeTone =
      bridges.length > 0 ? 'warn' : dfs.backEdges.length > 0 ? 'accent' : 'ok';
    regime = {
      tone,
      tag: `DFS a partir de ${sourceLabel} · ${dfs.backEdges.length} ${
        dfs.backEdges.length === 1 ? 'aresta de retorno' : 'arestas de retorno'
      }`,
      text: `${eulerSummary}; ${bipartiteSummary}. A DFS mergulha até profundidade ${dfs.maxDepth} (vs. ${bfs.maxDistance} na BFS) e expõe ${dfs.backEdges.length} ${
        dfs.backEdges.length === 1 ? 'aresta de retorno tracejada' : 'arestas de retorno tracejadas'
      } que fecham ciclos${
        bridges.length > 0 ? `; a ponte ${bridgeLabels} nunca pertence a um ciclo.` : '.'
      }`,
      meta: `prof. máx = ${dfs.maxDepth} · ${dfs.treeEdges.length} árvore / ${dfs.backEdges.length} retorno`,
    };
  } else {
    const isParityBlocked = bipartite.isBipartite && walksST === 0;
    const tone: RegimeTone =
      state.powerK === 3 ? 'ok' : isParityBlocked ? 'info' : 'accent';
    const kSup = superscriptDigit(state.powerK);
    const triNote =
      state.powerK === 3
        ? ` Como k = 3, o traço tr(A³) = ${a3Trace} conta exatamente tr(A³)/6 = ${triangles} ${
            triangles === 1 ? 'triângulo' : 'triângulos'
          }.`
        : isParityBlocked
          ? ` Como o grafo é bipartido, passeios entre partições incompatíveis na paridade de k = ${state.powerK} são impossíveis (0).`
          : ` O traço tr(A${kSup}) = ${formatIntPt(powerTrace)} soma todos os passeios fechados de comprimento ${state.powerK}.`;

    regime = {
      tone,
      tag: `Matriz A${kSup} · (A${kSup})[${sourceLabel}, ${targetLabel}] = ${formatIntPt(walksST)}`,
      text: `Existem exatamente ${formatIntPt(walksST)} ${
        walksST === 1 ? 'passeio' : 'passeios'
      } de comprimento k = ${state.powerK} entre ${sourceLabel} e ${targetLabel}.${triNote} ${eulerSummary}.`,
      meta: `tr(A${kSup}) = ${formatIntPt(powerTrace)} · tr(A³)/6 = ${triangles}`,
    };
  }

  return {
    presetDef,
    modeOption,
    adjMatrix,
    powerMatrix,
    a3Trace,
    powerTrace,
    triangles,
    walksST,
    bfs,
    dfs,
    euler,
    bipartite,
    bridges,
    regime,
  };
}

function superscriptDigit(k: number): string {
  const map: Record<number, string> = {
    1: '¹',
    2: '²',
    3: '³',
    4: '⁴',
    5: '⁵',
  };
  return map[k] ?? String(k);
}

const NODE_RADIUS = 18;

function shortenSegment(
  x1: number,
  y1: number,
  x2: number,
  y2: number,
  startPad: number,
  endPad: number,
): { x1: number; y1: number; x2: number; y2: number } {
  const dx = x2 - x1;
  const dy = y2 - y1;
  const dist = Math.hypot(dx, dy) || 1;
  const ux = dx / dist;
  const uy = dy / dist;
  return {
    x1: x1 + ux * startPad,
    y1: y1 + uy * startPad,
    x2: x2 - ux * endPad,
    y2: y2 - uy * endPad,
  };
}

function GraphInteractiveSvg({
  analysis,
  mode,
  powerK,
  source,
  target,
  onSelectNode,
}: {
  analysis: GraphTraversalAnalysis;
  mode: GraphTraversalMode;
  powerK: number;
  source: number;
  target: number;
  onSelectNode: (nodeId: number) => void;
}): JSX.Element {
  const uid = useId().replace(/:/g, '');
  const bfsArrowId = `${uid}-bfs-arrow`;
  const dfsArrowId = `${uid}-dfs-arrow`;

  const { presetDef, bfs, dfs, bipartite, bridges, walksST } = analysis;

  const bfsTreeMap = useMemo(() => {
    const map = new Map<string, [number, number]>();
    for (const [parent, child] of bfs.treeEdges) {
      map.set(edgeKey(parent, child), [parent, child]);
    }
    return map;
  }, [bfs.treeEdges]);

  const dfsTreeMap = useMemo(() => {
    const map = new Map<string, [number, number]>();
    for (const [parent, child] of dfs.treeEdges) {
      map.set(edgeKey(parent, child), [parent, child]);
    }
    return map;
  }, [dfs.treeEdges]);

  const dfsBackSet = useMemo(() => {
    const set = new Set<string>();
    for (const [u, v] of dfs.backEdges) {
      set.add(edgeKey(u, v));
    }
    return set;
  }, [dfs.backEdges]);

  const bridgeSet = useMemo(() => {
    const set = new Set<string>();
    for (const [u, v] of bridges) {
      set.add(edgeKey(u, v));
    }
    return set;
  }, [bridges]);

  const kSup = superscriptDigit(powerK);
  const sourceNode = presetDef.nodes[source];
  const targetNode = presetDef.nodes[target];

  const layerRingColors = [
    CHART_COLORS[0],
    CHART_COLORS[2],
    CHART_COLORS[1],
    CHART_COLORS[3],
  ];

  return (
    <svg
      viewBox="0 0 380 280"
      className="wlab-viz-svg"
      role="group"
      aria-label={`Grafo interativo ${presetDef.label} no modo ${analysis.modeOption.label}. Clique ou pressione Enter em um vértice para selecioná-lo.`}
    >
      <defs>
        <marker
          id={bfsArrowId}
          viewBox="0 0 10 10"
          refX="8"
          refY="5"
          markerWidth="6.2"
          markerHeight="6.2"
          orient="auto"
        >
          <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill={CHART_COLORS[0]} />
        </marker>
        <marker
          id={dfsArrowId}
          viewBox="0 0 10 10"
          refX="8"
          refY="5"
          markerWidth="6.2"
          markerHeight="6.2"
          orient="auto"
        >
          <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill={CHART_COLORS[2]} />
        </marker>
      </defs>

      {/* Pílula de leitura direta no modo A^k (zero split-attention) */}
      {mode === 'paths-k' && (
        <g aria-hidden="true">
          <rect
            x={8}
            y={6}
            width={142}
            height={22}
            rx={6}
            fill={SVG_TOKENS.surface}
            stroke={SVG_TOKENS.line}
            strokeWidth={1}
          />
          <text
            x={16}
            y={20.5}
            fill={SVG_TOKENS.ink}
            fontSize={10.5}
            fontWeight={700}
            fontFamily={SVG_TOKENS.fontMono}
          >
            (A{kSup})[{sourceNode.label},{targetNode.label}] = {formatIntPt(walksST)}
          </text>
        </g>
      )}

      {/* Arestas do grafo */}
      <g>
        {presetDef.edges.map(([u, v]) => {
          const nu = presetDef.nodes[u];
          const nv = presetDef.nodes[v];
          const key = edgeKey(u, v);
          const isBridge = bridgeSet.has(key);

          if (mode === 'bfs') {
            const treeDir = bfsTreeMap.get(key);
            if (treeDir) {
              const from = presetDef.nodes[treeDir[0]];
              const to = presetDef.nodes[treeDir[1]];
              const seg = shortenSegment(
                from.x,
                from.y,
                to.x,
                to.y,
                NODE_RADIUS + 2,
                NODE_RADIUS + 7,
              );
              return (
                <line
                  key={key}
                  x1={seg.x1}
                  y1={seg.y1}
                  x2={seg.x2}
                  y2={seg.y2}
                  stroke={CHART_COLORS[0]}
                  strokeWidth={2.9}
                  strokeLinecap="round"
                  markerEnd={`url(#${bfsArrowId})`}
                />
              );
            }
            const seg = shortenSegment(
              nu.x,
              nu.y,
              nv.x,
              nv.y,
              NODE_RADIUS + 1,
              NODE_RADIUS + 1,
            );
            return (
              <line
                key={key}
                x1={seg.x1}
                y1={seg.y1}
                x2={seg.x2}
                y2={seg.y2}
                stroke={SVG_TOKENS.borderStrong}
                strokeWidth={1.4}
                strokeDasharray="4 3.5"
                opacity={0.62}
              />
            );
          }

          if (mode === 'dfs') {
            const treeDir = dfsTreeMap.get(key);
            if (treeDir) {
              const from = presetDef.nodes[treeDir[0]];
              const to = presetDef.nodes[treeDir[1]];
              const seg = shortenSegment(
                from.x,
                from.y,
                to.x,
                to.y,
                NODE_RADIUS + 2,
                NODE_RADIUS + 7,
              );
              return (
                <line
                  key={key}
                  x1={seg.x1}
                  y1={seg.y1}
                  x2={seg.x2}
                  y2={seg.y2}
                  stroke={CHART_COLORS[2]}
                  strokeWidth={2.9}
                  strokeLinecap="round"
                  markerEnd={`url(#${dfsArrowId})`}
                />
              );
            }
            const isBack = dfsBackSet.has(key);
            const seg = shortenSegment(
              nu.x,
              nu.y,
              nv.x,
              nv.y,
              NODE_RADIUS + 1,
              NODE_RADIUS + 1,
            );
            return (
              <line
                key={key}
                x1={seg.x1}
                y1={seg.y1}
                x2={seg.x2}
                y2={seg.y2}
                stroke={isBack ? CHART_COLORS[1] : SVG_TOKENS.borderStrong}
                strokeWidth={isBack ? 2.15 : 1.4}
                strokeDasharray="6 3.5"
                strokeLinecap="round"
                opacity={isBack ? 0.92 : 0.6}
              />
            );
          }

          // Modo paths-k
          const touchesEndpoints =
            u === source || v === source || u === target || v === target;
          const seg = shortenSegment(
            nu.x,
            nu.y,
            nv.x,
            nv.y,
            NODE_RADIUS + 1,
            NODE_RADIUS + 1,
          );
          return (
            <line
              key={key}
              x1={seg.x1}
              y1={seg.y1}
              x2={seg.x2}
              y2={seg.y2}
              stroke={
                isBridge
                  ? CHART_COLORS[1]
                  : touchesEndpoints
                    ? CHART_COLORS[0]
                    : SVG_TOKENS.borderStrong
              }
              strokeWidth={isBridge ? 2.6 : touchesEndpoints ? 2.1 : 1.65}
              strokeDasharray={isBridge ? '6 3' : undefined}
              opacity={touchesEndpoints || isBridge ? 0.92 : 0.68}
            />
          );
        })}
      </g>

      {/* Rótulo direto de aresta ponte (quando existir) */}
      {bridges.map(([u, v]) => {
        const nu = presetDef.nodes[u];
        const nv = presetDef.nodes[v];
        const mx = (nu.x + nv.x) / 2;
        const my = (nu.y + nv.y) / 2 + 18;
        return (
          <text
            key={`bridge-lbl-${u}-${v}`}
            x={mx}
            y={my}
            textAnchor="middle"
            fill={CHART_COLORS[1]}
            fontSize={10.5}
            fontWeight={700}
            fontFamily={SVG_TOKENS.fontSans}
          >
            ponte
          </text>
        );
      })}

      {/* Vértices interativos */}
      <g>
        {presetDef.nodes.map((node) => {
          const isSource = node.id === source;
          const isTarget = mode === 'paths-k' && node.id === target;
          const dist = bfs.distances[node.id];
          const ord = dfs.discoveryOrder[node.id];
          const isBipartiteB = bipartite.isBipartite && bipartite.colors[node.id] === 1;

          let ringStroke: string = SVG_TOKENS.borderStrong;
          let ringDash: string | undefined;
          let showOuterRing = false;
          let nodeFill: string = SVG_TOKENS.surfaceElevated;
          let labelColor: string = SVG_TOKENS.ink;

          if (mode === 'bfs') {
            const layerColor =
              dist >= 0
                ? layerRingColors[dist % layerRingColors.length]
                : SVG_TOKENS.muted;
            ringStroke = layerColor;
            showOuterRing = dist >= 0;
            ringDash = dist % 2 === 1 ? '3.5 2.5' : undefined;
            if (isSource) {
              nodeFill = SVG_TOKENS.accentSoft;
              labelColor = SVG_TOKENS.accent;
            }
          } else if (mode === 'dfs') {
            ringStroke = isSource ? CHART_COLORS[2] : SVG_TOKENS.borderStrong;
            showOuterRing = isSource;
            if (isSource) {
              nodeFill = SVG_TOKENS.okSoft;
              labelColor = SVG_TOKENS.ok;
            }
          } else {
            if (isSource && isTarget) {
              ringStroke = CHART_COLORS[3];
              showOuterRing = true;
              nodeFill = SVG_TOKENS.accentSoft;
              labelColor = SVG_TOKENS.accent;
            } else if (isSource) {
              ringStroke = CHART_COLORS[0];
              showOuterRing = true;
              nodeFill = SVG_TOKENS.accentSoft;
              labelColor = CHART_COLORS[0];
            } else if (isTarget) {
              ringStroke = CHART_COLORS[1];
              ringDash = '4 2.5';
              showOuterRing = true;
              nodeFill = SVG_TOKENS.warnSoft;
              labelColor = CHART_COLORS[1];
            } else if (bipartite.isBipartite) {
              ringStroke = isBipartiteB ? CHART_COLORS[2] : CHART_COLORS[0];
              ringDash = isBipartiteB ? '3 2.5' : undefined;
            }
          }

          let badgeText = '';
          let badgeColor: string = SVG_TOKENS.muted;
          if (mode === 'bfs') {
            badgeText = dist >= 0 ? `d=${dist}` : '∞';
            badgeColor =
              dist >= 0
                ? layerRingColors[dist % layerRingColors.length]
                : SVG_TOKENS.muted;
          } else if (mode === 'dfs') {
            badgeText = ord > 0 ? `#${ord}` : '—';
            badgeColor = isSource ? CHART_COLORS[2] : SVG_TOKENS.ink;
          } else if (isSource && isTarget) {
            badgeText = 's=t';
            badgeColor = CHART_COLORS[3];
          } else if (isSource) {
            badgeText = 'origem s';
            badgeColor = CHART_COLORS[0];
          } else if (isTarget) {
            badgeText = 'destino t';
            badgeColor = CHART_COLORS[1];
          } else if (bipartite.isBipartite) {
            badgeText = isBipartiteB ? 'Y' : 'X';
            badgeColor = isBipartiteB ? CHART_COLORS[2] : CHART_COLORS[0];
          }

          const ariaStatus =
            mode === 'bfs'
              ? `Vértice ${node.label}, distância d = ${dist}, grau ${analysis.euler.degrees[node.id]}${isSource ? ' (origem atual)' : ''}. Clique para definir como origem s.`
              : mode === 'dfs'
                ? `Vértice ${node.label}, ordem de descoberta #${ord}, grau ${analysis.euler.degrees[node.id]}${isSource ? ' (origem atual)' : ''}. Clique para definir como origem s.`
                : `Vértice ${node.label}, grau ${analysis.euler.degrees[node.id]}${
                    isSource ? ' (origem s)' : ''
                  }${isTarget ? ' (destino t)' : ''}. Clique para selecionar.`;

          const isLongLabel = node.label.length >= 3;

          return (
            <g
              key={node.id}
              role="button"
              tabIndex={0}
              aria-label={ariaStatus}
              onClick={() => onSelectNode(node.id)}
              onKeyDown={(e) => {
                if (e.key === 'Enter' || e.key === ' ') {
                  e.preventDefault();
                  onSelectNode(node.id);
                }
              }}
              style={{ cursor: 'pointer' }}
            >
              {/* Alvo de toque ampliado (>= 44px em viewport padrão) */}
              <circle cx={node.x} cy={node.y} r={24} fill="transparent" />

              {showOuterRing && (
                <circle
                  cx={node.x}
                  cy={node.y}
                  r={NODE_RADIUS + 4.5}
                  fill="none"
                  stroke={ringStroke}
                  strokeWidth={isSource || isTarget ? 2.1 : 1.5}
                  strokeDasharray={ringDash}
                  opacity={isSource || isTarget ? 0.95 : 0.72}
                />
              )}

              <circle
                cx={node.x}
                cy={node.y}
                r={NODE_RADIUS}
                fill={nodeFill}
                stroke={ringStroke}
                strokeWidth={isSource || isTarget ? 2.4 : 1.8}
                strokeDasharray={
                  !showOuterRing && bipartite.isBipartite && isBipartiteB
                    ? '3 2'
                    : undefined
                }
              />

              <text
                x={node.x}
                y={node.y + (isLongLabel ? 3.5 : 4.5)}
                textAnchor="middle"
                fill={labelColor}
                fontSize={isLongLabel ? 10.5 : 13}
                fontWeight={700}
                fontFamily={SVG_TOKENS.fontMono}
              >
                {node.label}
              </text>

              {badgeText && (
                <text
                  x={node.x + node.badgeDx}
                  y={node.y + node.badgeDy}
                  textAnchor="middle"
                  fill={badgeColor}
                  fontSize={10.5}
                  fontWeight={700}
                  fontFamily={SVG_TOKENS.fontMono}
                >
                  {badgeText}
                </text>
              )}
            </g>
          );
        })}
      </g>
    </svg>
  );
}

function GraphTraversalLab(props: GraphTraversalLabProps): JSX.Element {
  const initialState = useMemo(() => resolveInitialState(props), [props]);
  const [state, setState, resetState] =
    useSyncedProps<GraphTraversalLabState>(initialState);

  const analysis = useMemo(() => analyzeGraphTraversalState(state), [state]);
  const isDefaultState = useMemo(
    () => statesEqual(state, initialState),
    [state, initialState],
  );

  const handleSelectPreset = (presetId: string) => {
    const parsed = graphTraversalPresetSchema.safeParse(presetId);
    if (!parsed.success) return;
    const def = getGraphPresetConfig(parsed.data);
    setState((prev) => ({
      ...prev,
      preset: parsed.data,
      source: def.defaultSource,
      target: def.defaultTarget,
      pickSlot: 'source',
    }));
  };

  const handleSelectMode = (mode: GraphTraversalMode) => {
    setState((prev) => ({
      ...prev,
      mode,
    }));
  };

  const handleChangePowerK = (k: number) => {
    const clamped = Math.min(5, Math.max(1, Math.trunc(k)));
    setState((prev) => ({
      ...prev,
      powerK: clamped,
    }));
  };

  const handleSelectNode = (nodeId: number) => {
    setState((prev) => {
      if (prev.mode !== 'paths-k') {
        return {
          ...prev,
          source: nodeId,
        };
      }
      if (prev.pickSlot === 'source') {
        return {
          ...prev,
          source: nodeId,
          pickSlot: 'target',
        };
      }
      return {
        ...prev,
        target: nodeId,
        pickSlot: 'source',
      };
    });
  };

  const handleSelectMatrixCell = (row: number, col: number) => {
    setState((prev) => ({
      ...prev,
      source: row,
      target: col,
    }));
  };

  const kSup = superscriptDigit(state.powerK);
  const nodes = analysis.presetDef.nodes;
  const sourceLabel = nodes[state.source]?.label ?? nodes[0].label;
  const targetLabel = nodes[state.target]?.label ?? nodes[0].label;

  const eulerTone: KpiTone =
    analysis.euler.kind === 'circuito'
      ? 'ok'
      : analysis.euler.kind === 'trilha'
        ? 'info'
        : 'warn';

  const eulerSublabel =
    analysis.euler.kind === 'circuito'
      ? '0 ímpares · circuito euleriano'
      : analysis.euler.kind === 'trilha'
        ? `trilha entre ${analysis.euler.oddVertices.map((i) => nodes[i].label).join(' e ')}`
        : 'nenhum circuito ou trilha';

  const visitRows = useMemo(() => {
    const order = state.mode === 'dfs' ? analysis.dfs.order : analysis.bfs.order;
    return order.map((nodeId, idx) => {
      const parentId =
        state.mode === 'dfs'
          ? analysis.dfs.parents[nodeId]
          : analysis.bfs.parents[nodeId];
      return {
        rank: idx + 1,
        nodeId,
        label: nodes[nodeId].label,
        degree: analysis.euler.degrees[nodeId],
        metric:
          state.mode === 'dfs'
            ? analysis.dfs.depths[nodeId]
            : analysis.bfs.distances[nodeId],
        parentLabel: parentId !== null ? nodes[parentId].label : 'raiz (s)',
      };
    });
  }, [analysis, nodes, state.mode]);

  const svgLegend = useMemo(() => {
    if (state.mode === 'bfs') {
      return (
        <>
          <span style={{ display: 'inline-flex', alignItems: 'center', gap: '5px' }}>
            <svg width={20} height={10} viewBox="0 0 20 10" aria-hidden="true">
              <line
                x1={1}
                y1={5}
                x2={19}
                y2={5}
                stroke={CHART_COLORS[0]}
                strokeWidth={2.6}
              />
            </svg>
            <span>Árvore BFS</span>
          </span>
          <span style={{ display: 'inline-flex', alignItems: 'center', gap: '5px' }}>
            <svg width={20} height={10} viewBox="0 0 20 10" aria-hidden="true">
              <line
                x1={1}
                y1={5}
                x2={19}
                y2={5}
                stroke={SVG_TOKENS.borderStrong}
                strokeWidth={1.6}
                strokeDasharray="4 3"
              />
            </svg>
            <span>Não-árvore</span>
          </span>
        </>
      );
    }

    if (state.mode === 'dfs') {
      return (
        <>
          <span style={{ display: 'inline-flex', alignItems: 'center', gap: '5px' }}>
            <svg width={20} height={10} viewBox="0 0 20 10" aria-hidden="true">
              <line
                x1={1}
                y1={5}
                x2={19}
                y2={5}
                stroke={CHART_COLORS[2]}
                strokeWidth={2.6}
              />
            </svg>
            <span>Árvore DFS</span>
          </span>
          <span style={{ display: 'inline-flex', alignItems: 'center', gap: '5px' }}>
            <svg width={20} height={10} viewBox="0 0 20 10" aria-hidden="true">
              <line
                x1={1}
                y1={5}
                x2={19}
                y2={5}
                stroke={CHART_COLORS[1]}
                strokeWidth={2.2}
                strokeDasharray="5 3"
              />
            </svg>
            <span>Retorno (ciclo)</span>
          </span>
        </>
      );
    }

    return (
      <>
        <span style={{ display: 'inline-flex', alignItems: 'center', gap: '5px' }}>
          <svg width={12} height={12} viewBox="0 0 12 12" aria-hidden="true">
            <circle
              cx={6}
              cy={6}
              r={4.5}
              fill={SVG_TOKENS.accentSoft}
              stroke={CHART_COLORS[0]}
              strokeWidth={2}
            />
          </svg>
          <span>Origem s ({sourceLabel})</span>
        </span>
        <span style={{ display: 'inline-flex', alignItems: 'center', gap: '5px' }}>
          <svg width={12} height={12} viewBox="0 0 12 12" aria-hidden="true">
            <circle
              cx={6}
              cy={6}
              r={4.5}
              fill={SVG_TOKENS.warnSoft}
              stroke={CHART_COLORS[1]}
              strokeWidth={2}
              strokeDasharray="2.5 1.5"
            />
          </svg>
          <span>Destino t ({targetLabel})</span>
        </span>
      </>
    );
  }, [sourceLabel, state.mode, targetLabel]);

  return (
    <LabShell
      ariaLabel="Laboratório interativo de travessias em grafos (BFS e DFS), critério de Euler e potências da matriz de adjacência Aᵏ"
      title="Travessias em Grafos (BFS, DFS), Euler e Potências Aᵏ"
      subtitle={analysis.presetDef.description}
      presets={GRAPH_TRAVERSAL_PRESETS}
      activePresetId={state.preset}
      onSelectPreset={handleSelectPreset}
      onReset={resetState}
      resetLabel="Restaurar padrão"
      resetDisabled={isDefaultState}
      footer={
        <>
          Dica experimental: compare <strong>Busca em Largura (BFS)</strong> e{' '}
          <strong>Busca em Profundidade (DFS)</strong> clicando em qualquer vértice para mudar a
          origem <code>s</code>; depois ative <strong>Potência Aᵏ (Passeios)</strong> com{' '}
          <code>k = 3</code> em <strong>Cubo Bipartido (Q₃)</strong> e{' '}
          <strong>Ponte Crítica (Rede)</strong> para conferir <code>tr(A³) / 6</code> contando
          triângulos.
        </>
      }
    >
      {/* Seletor de modo (3 botões em 1 clique, minHeight >= 44px) */}
      <div
        role="group"
        aria-label="Modo de exploração do grafo"
        style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fit, minmax(min(100%, 175px), 1fr))',
          gap: '8px',
          paddingBottom: '12px',
          borderBottom: '1px solid var(--line)',
        }}
      >
        {GRAPH_TRAVERSAL_MODE_OPTIONS.map((option) => {
          const isActive = state.mode === option.id;
          return (
            <button
              key={option.id}
              type="button"
              className="wlab-preset-btn"
              aria-pressed={isActive}
              title={option.title}
              onClick={() => handleSelectMode(option.id)}
              style={{
                minHeight: '44px',
                width: '100%',
                padding: '8px 10px',
                justifyContent: 'center',
                textAlign: 'center',
              }}
            >
              {option.label}
            </button>
          );
        })}
      </div>

      {/* Controle de comprimento k dos passeios (ativo no modo Potência Aᵏ) */}
      {state.mode === 'paths-k' && (
        <div
          style={{
            display: 'grid',
            gridTemplateColumns: 'repeat(auto-fit, minmax(min(100%, 240px), 1fr))',
            gap: '12px 18px',
            alignItems: 'end',
            paddingBottom: '12px',
            borderBottom: '1px solid var(--line)',
          }}
        >
          <ParamSlider
            label="Comprimento k dos passeios"
            value={state.powerK}
            min={1}
            max={5}
            step={1}
            showBounds
            onChange={handleChangePowerK}
            formatValue={(v) => `k = ${v}`}
            hint="Cada entrada (Aᵏ)ₛₜ conta exatamente os passeios de k arestas entre s e t."
          />

          <div
            role="group"
            aria-label="Vértice alvo do próximo clique no grafo"
            style={{
              display: 'flex',
              flexDirection: 'column',
              gap: '6px',
            }}
          >
            <span
              style={{
                fontSize: '0.8rem',
                fontWeight: 600,
                color: 'var(--muted)',
              }}
            >
              Próximo clique no grafo define:
            </span>
            <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap' }}>
              <button
                type="button"
                className="wlab-preset-btn"
                aria-pressed={state.pickSlot === 'source'}
                onClick={() =>
                  setState((prev) => ({ ...prev, pickSlot: 'source' }))
                }
                style={{ minHeight: '44px', flex: '1 1 110px' }}
              >
                Origem s ({sourceLabel})
              </button>
              <button
                type="button"
                className="wlab-preset-btn"
                aria-pressed={state.pickSlot === 'target'}
                onClick={() =>
                  setState((prev) => ({ ...prev, pickSlot: 'target' }))
                }
                style={{ minHeight: '44px', flex: '1 1 110px' }}
              >
                Destino t ({targetLabel})
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Banner semântico de diagnóstico */}
      <RegimeBanner
        tone={analysis.regime.tone}
        tag={analysis.regime.tag}
        meta={analysis.regime.meta}
      >
        {analysis.regime.text}
      </RegimeBanner>

      {/* KpiStrip SEM prop columns fixa: colapsa 2×2 naturalmente em 390px */}
      <KpiStrip ariaLabel="Indicadores estruturais do grafo e da travessia ativa">
        <KpiCard
          label="Vértices / Arestas"
          value={`${nodes.length} / ${analysis.euler.edgeCount}`}
          sublabel={
            analysis.bipartite.isBipartite
              ? 'bipartido · 2-colorível'
              : analysis.bridges.length > 0
                ? `${analysis.bridges.length} aresta ponte crítica`
                : 'não bipartido (ciclo ímpar)'
          }
          tone="accent"
        />
        <KpiCard
          label="Soma ∑ deg = 2|E|"
          value={formatIntPt(analysis.euler.degreeSum)}
          sublabel={`2 × ${analysis.euler.edgeCount} = ${analysis.euler.degreeSum} (Aperto de Mãos)`}
          tone="neutral"
        />
        <KpiCard
          label="Graus ímpares"
          value={formatIntPt(analysis.euler.oddCount)}
          sublabel={eulerSublabel}
          tone={eulerTone}
        />
        {state.mode === 'paths-k' ? (
          <KpiCard
            label={`Passeios (A${kSup})ₛₜ`}
            value={formatIntPt(analysis.walksST)}
            sublabel={
              state.powerK === 3
                ? `tr(A³)/6 = ${analysis.triangles} ${
                    analysis.triangles === 1 ? 'triângulo' : 'triângulos'
                  }`
                : `${sourceLabel} → ${targetLabel} · tr(A³)/6 = ${analysis.triangles}`
            }
            tone={analysis.walksST > 0 ? 'ok' : 'info'}
          />
        ) : (
          <KpiCard
            label="Triângulos (tr A³/6)"
            value={formatIntPt(analysis.triangles)}
            sublabel={`tr(A³) = ${formatIntPt(analysis.a3Trace)} · ${
              state.mode === 'bfs'
                ? `máx d = ${analysis.bfs.maxDistance}`
                : `prof. DFS = ${analysis.dfs.maxDepth}`
            }`}
            tone={analysis.triangles === 0 ? 'ok' : 'info'}
          />
        )}
      </KpiStrip>

      {/* Visualização dupla sincronizada: Grafo SVG + Painel de Travessia / Matriz Aᵏ */}
      <div
        style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fit, minmax(min(100%, 300px), 1fr))',
          gap: '14px',
        }}
      >
        {/* Painel 1 — Grafo SVG interativo */}
        <VizPanel
          title={`Grafo Interativo — ${analysis.modeOption.shortLabel}`}
          subtitle={
            state.mode === 'paths-k'
              ? `Clique nos vértices para alternar s (${sourceLabel}) e t (${targetLabel})`
              : `Clique em qualquer vértice para alterar a origem s (atual: ${sourceLabel})`
          }
          legend={svgLegend}
          caption={
            state.mode === 'bfs'
              ? 'Anéis e rótulos d=k codificam a distância exata da árvore BFS a partir da origem s.'
              : state.mode === 'dfs'
                ? 'Rótulos #k mostram a ordem de descoberta; arestas tracejadas em laranja são arestas de retorno (ciclos).'
                : `Em A${kSup}, cada célula (i, j) conta passeios de exatamente ${state.powerK} ${
                    state.powerK === 1 ? 'aresta' : 'arestas'
                  } entre os vértices.`
          }
        >
          <GraphInteractiveSvg
            analysis={analysis}
            mode={state.mode}
            powerK={state.powerK}
            source={state.source}
            target={state.target}
            onSelectNode={handleSelectNode}
          />
        </VizPanel>

        {/* Painel 2 — Tabela de Travessia (BFS/DFS) OU Matriz Aᵏ */}
        {state.mode !== 'paths-k' ? (
          <VizPanel
            title={
              state.mode === 'bfs'
                ? `Ordem de Visita e Distâncias (BFS de ${sourceLabel})`
                : `Ordem de Descoberta e Árvore (DFS de ${sourceLabel})`
            }
            subtitle="Clique em uma linha para reposicionar a origem s"
            caption={
              state.mode === 'bfs'
                ? 'A BFS visita primeiro todos os vizinhos à distância 1, depois distância 2, garantindo caminhos mínimos sem pesos.'
                : 'A DFS aprofunda um ramo até o limite antes de retroceder; toda aresta fora da árvore é aresta de retorno em grafos não direcionados.'
            }
          >
            <div style={{ display: 'flex', flexDirection: 'column', gap: '12px' }}>
              <table
                style={{
                  width: '100%',
                  borderCollapse: 'collapse',
                  fontSize: '0.8rem',
                  fontVariantNumeric: 'tabular-nums',
                }}
              >
                <thead>
                  <tr
                    style={{
                      borderBottom: '1.5px solid var(--border-strong)',
                      color: 'var(--muted)',
                      textAlign: 'left',
                    }}
                  >
                    <th style={{ padding: '6px 6px', fontWeight: 700 }}>Ord.</th>
                    <th style={{ padding: '6px 6px', fontWeight: 700 }}>Vértice</th>
                    <th style={{ padding: '6px 6px', fontWeight: 700 }}>deg(v)</th>
                    <th style={{ padding: '6px 6px', fontWeight: 700 }}>
                      {state.mode === 'bfs' ? `d(${sourceLabel}, v)` : 'Prof.'}
                    </th>
                    <th style={{ padding: '6px 6px', fontWeight: 700 }}>Pai</th>
                  </tr>
                </thead>
                <tbody>
                  {visitRows.map((row) => {
                    const isRoot = row.nodeId === state.source;
                    const isOddDeg = row.degree % 2 === 1;
                    return (
                      <tr
                        key={row.nodeId}
                        onClick={() => handleSelectNode(row.nodeId)}
                        style={{
                          cursor: 'pointer',
                          borderBottom: '1px solid var(--line)',
                          backgroundColor: isRoot
                            ? 'var(--accent-soft)'
                            : 'transparent',
                        }}
                      >
                        <td
                          style={{
                            padding: '6px 6px',
                            fontFamily: 'var(--font-mono)',
                            fontWeight: 700,
                            color: isRoot ? 'var(--accent)' : 'var(--muted)',
                          }}
                        >
                          #{row.rank}
                        </td>
                        <td
                          style={{
                            padding: '6px 6px',
                            fontFamily: 'var(--font-mono)',
                            fontWeight: 700,
                            color: isRoot ? 'var(--accent)' : 'var(--ink)',
                          }}
                        >
                          {row.label}
                        </td>
                        <td
                          style={{
                            padding: '6px 6px',
                            fontFamily: 'var(--font-mono)',
                            color: isOddDeg ? 'var(--warn)' : 'var(--ink)',
                            fontWeight: isOddDeg ? 700 : 500,
                          }}
                        >
                          {row.degree} {isOddDeg ? '(ímpar)' : '(par)'}
                        </td>
                        <td
                          style={{
                            padding: '6px 6px',
                            fontFamily: 'var(--font-mono)',
                            fontWeight: 700,
                            color:
                              state.mode === 'bfs'
                                ? CHART_COLORS[0]
                                : CHART_COLORS[2],
                          }}
                        >
                          {row.metric}
                        </td>
                        <td
                          style={{
                            padding: '6px 6px',
                            fontFamily: 'var(--font-mono)',
                            color: 'var(--muted)',
                          }}
                        >
                          {row.parentLabel}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>

              {/* Diagnóstico estrutural Euler & Bipartição (separador fino, zero caixa aninhada) */}
              <div
                style={{
                  borderTop: '1px solid var(--line)',
                  paddingTop: '10px',
                  display: 'flex',
                  flexDirection: 'column',
                  gap: '6px',
                  fontSize: '0.79rem',
                }}
              >
                <div
                  style={{
                    display: 'flex',
                    flexWrap: 'wrap',
                    justifyContent: 'space-between',
                    gap: '4px 10px',
                    paddingLeft: '8px',
                    borderLeft: `2.5px solid ${
                      analysis.euler.kind === 'circuito'
                        ? 'var(--ok)'
                        : analysis.euler.kind === 'trilha'
                          ? 'var(--info)'
                          : 'var(--warn)'
                    }`,
                  }}
                >
                  <strong style={{ color: 'var(--ink)' }}>
                    Critério de Euler ({analysis.euler.oddCount} ímpares)
                  </strong>
                  <span
                    style={{
                      fontFamily: 'var(--font-mono)',
                      fontSize: '0.75rem',
                      color: 'var(--muted)',
                    }}
                  >
                    {analysis.euler.kind === 'circuito'
                      ? 'Circuito fechado ✓'
                      : analysis.euler.kind === 'trilha'
                        ? `Trilha aberta (${analysis.euler.oddVertices.map((i) => nodes[i].label).join(' ↔ ')})`
                        : 'Sem circuito nem trilha ✗'}
                  </span>
                </div>

                <div
                  style={{
                    display: 'flex',
                    flexWrap: 'wrap',
                    justifyContent: 'space-between',
                    gap: '4px 10px',
                    paddingLeft: '8px',
                    borderLeft: `2.5px solid ${
                      analysis.bipartite.isBipartite ? 'var(--ok)' : 'var(--warn)'
                    }`,
                  }}
                >
                  <strong style={{ color: 'var(--ink)' }}>Bipartição (2-coloração)</strong>
                  <span
                    style={{
                      fontFamily: 'var(--font-mono)',
                      fontSize: '0.75rem',
                      color: 'var(--muted)',
                    }}
                  >
                    {analysis.bipartite.isBipartite
                      ? `Sim ✓ (|X|=${analysis.bipartite.partitionA.length}, |Y|=${analysis.bipartite.partitionB.length})`
                      : `Não ✗ (${analysis.triangles} ${
                          analysis.triangles === 1 ? 'triângulo' : 'triângulos'
                        })`}
                  </span>
                </div>
              </div>
            </div>
          </VizPanel>
        ) : (
          <VizPanel
            title={`Matriz de Passeios A${kSup}`}
            subtitle="Clique em qualquer célula (s, t) para selecionar origem e destino"
            caption={
              state.powerK === 3
                ? `Diagonal destacada em k = 3: tr(A³) = ${formatIntPt(analysis.a3Trace)} e tr(A³) / 6 = ${analysis.triangles} ${
                    analysis.triangles === 1 ? 'triângulo' : 'triângulos'
                  }.`
                : `Ajuste o controle para k = 3 para ler o número exato de triângulos diretamente na diagonal (tr(A³) / 6).`
            }
          >
            <div style={{ display: 'flex', flexDirection: 'column', gap: '12px' }}>
              <table
                aria-label={`Matriz A elevado a ${state.powerK} de passeios`}
                style={{
                  width: '100%',
                  borderCollapse: 'separate',
                  borderSpacing: '3px',
                  fontFamily: 'var(--font-mono)',
                  fontVariantNumeric: 'tabular-nums',
                  fontSize: nodes.length >= 8 ? '0.74rem' : '0.82rem',
                }}
              >
                <thead>
                  <tr>
                    <th
                      style={{
                        color: 'var(--muted)',
                        fontWeight: 700,
                        padding: '3px',
                        textAlign: 'center',
                      }}
                    >
                      s\t
                    </th>
                    {nodes.map((colNode) => (
                      <th
                        key={`head-${colNode.id}`}
                        style={{
                          color:
                            colNode.id === state.target
                              ? CHART_COLORS[1]
                              : 'var(--muted)',
                          fontWeight: 700,
                          padding: '3px 2px',
                          textAlign: 'center',
                        }}
                      >
                        {colNode.label}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {nodes.map((rowNode, i) => (
                    <tr key={`row-${rowNode.id}`}>
                      <th
                        scope="row"
                        style={{
                          color:
                            rowNode.id === state.source
                              ? CHART_COLORS[0]
                              : 'var(--muted)',
                          fontWeight: 700,
                          padding: '3px 4px',
                          textAlign: 'center',
                        }}
                      >
                        {rowNode.label}
                      </th>
                      {nodes.map((colNode, j) => {
                        const val = analysis.powerMatrix[i][j];
                        const isSelected = i === state.source && j === state.target;
                        const isDiagonal = i === j;
                        const isTraceHighlight = isDiagonal && state.powerK === 3;
                        const isRowOrCol = i === state.source || j === state.target;

                        return (
                          <td key={`cell-${i}-${j}`} style={{ padding: 0 }}>
                            <button
                              type="button"
                              className="wlab-preset-btn"
                              aria-pressed={isSelected}
                              aria-label={`Passeios de comprimento ${state.powerK} de ${rowNode.label} até ${colNode.label}: ${val}`}
                              onClick={() => handleSelectMatrixCell(i, j)}
                              style={{
                                width: '100%',
                                minWidth: nodes.length >= 8 ? '34px' : '40px',
                                minHeight: nodes.length >= 8 ? '34px' : '38px',
                                padding: '2px',
                                borderRadius: 'var(--radius-xs)',
                                borderColor: isSelected
                                  ? CHART_COLORS[0]
                                  : isTraceHighlight
                                    ? CHART_COLORS[2]
                                    : 'var(--line)',
                                borderStyle: isTraceHighlight && !isSelected ? 'dashed' : 'solid',
                                borderWidth: isSelected ? '2px' : isTraceHighlight ? '1.5px' : '1px',
                                backgroundColor: isSelected
                                  ? 'var(--accent-soft)'
                                  : isTraceHighlight
                                    ? 'var(--ok-soft)'
                                    : isRowOrCol
                                      ? 'var(--surface)'
                                      : 'var(--paper)',
                                color: isSelected
                                  ? CHART_COLORS[0]
                                  : isTraceHighlight
                                    ? 'var(--ok)'
                                    : val > 0
                                      ? 'var(--ink)'
                                      : 'var(--muted)',
                                fontFamily: 'var(--font-mono)',
                                fontSize: 'inherit',
                                fontWeight: isSelected || isTraceHighlight || val > 0 ? 700 : 400,
                              }}
                            >
                              {val}
                            </button>
                          </td>
                        );
                      })}
                    </tr>
                  ))}
                </tbody>
              </table>

              {/* Leitura exata de (A^k)_{s,t} e tr(A^3)/6 */}
              <div
                style={{
                  borderTop: '1px solid var(--line)',
                  paddingTop: '10px',
                  display: 'flex',
                  flexDirection: 'column',
                  gap: '6px',
                  fontSize: '0.79rem',
                }}
              >
                <div
                  style={{
                    display: 'flex',
                    flexWrap: 'wrap',
                    justifyContent: 'space-between',
                    gap: '4px 10px',
                    paddingLeft: '8px',
                    borderLeft: `2.5px solid ${CHART_COLORS[0]}`,
                  }}
                >
                  <strong style={{ color: 'var(--ink)' }}>
                    Passeios ({sourceLabel} → {targetLabel}, k = {state.powerK})
                  </strong>
                  <span
                    style={{
                      fontFamily: 'var(--font-mono)',
                      fontWeight: 700,
                      color: CHART_COLORS[0],
                    }}
                  >
                    (A{kSup})[{sourceLabel}, {targetLabel}] = {formatIntPt(analysis.walksST)}
                  </span>
                </div>

                <div
                  style={{
                    display: 'flex',
                    flexWrap: 'wrap',
                    justifyContent: 'space-between',
                    gap: '4px 10px',
                    paddingLeft: '8px',
                    borderLeft: `2.5px solid ${
                      state.powerK === 3 ? 'var(--ok)' : 'var(--border-strong)'
                    }`,
                  }}
                >
                  <strong style={{ color: 'var(--ink)' }}>
                    {state.powerK === 3
                      ? 'Contagem exata de triângulos'
                      : `Traço tr(A${kSup}) (passeios fechados)`}
                  </strong>
                  <span
                    style={{
                      fontFamily: 'var(--font-mono)',
                      fontWeight: 700,
                      color: state.powerK === 3 ? 'var(--ok)' : 'var(--muted)',
                    }}
                  >
                    {state.powerK === 3
                      ? `tr(A³) / 6 = ${formatIntPt(analysis.a3Trace)} / 6 = ${analysis.triangles}`
                      : `tr(A${kSup}) = ${formatIntPt(analysis.powerTrace)} · triângulos = ${analysis.triangles}`}
                  </span>
                </div>
              </div>
            </div>
          </VizPanel>
        )}
      </div>
    </LabShell>
  );
}

export const graphTraversalLabWidget: WidgetDefinition<GraphTraversalLabProps> = {
  id: 'graph-traversal-lab',
  bookSlug: 'matematica-discreta',
  kind: 'interactive_lab',
  title: 'Travessias em Grafos (BFS, DFS), Euler e Potências Aᵏ',
  propsSchema: graphTraversalLabPropsSchema,
  defaultProps: DEFAULT_GRAPH_TRAVERSAL_LAB_PROPS,
  Component: GraphTraversalLab,
};

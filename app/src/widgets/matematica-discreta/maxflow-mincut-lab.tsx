import { type JSX, type ReactNode, useId, useMemo } from 'react';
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
  clamp,
  useSyncedProps,
} from '../_shared';
import type { WidgetDefinition } from '../types';

export const MAXFLOW_MINCUT_PRESET_IDS = [
  'rede-base',
  'gargalo-reverso',
  'bipartido-hall',
  'multiplos-cortes',
] as const;

export type MaxflowMincutPresetId = (typeof MAXFLOW_MINCUT_PRESET_IDS)[number];

export const maxflowMincutPresetSchema = z.enum(MAXFLOW_MINCUT_PRESET_IDS);

export const maxflowMincutLabPropsSchema = z
  .object({
    preset: maxflowMincutPresetSchema.optional(),
    step: z.number().int().min(0).max(20).optional(),
  })
  .strict();

export type MaxflowMincutLabProps = z.infer<typeof maxflowMincutLabPropsSchema>;

export const DEFAULT_MAXFLOW_MINCUT_LAB_PROPS: MaxflowMincutLabProps = {
  preset: 'gargalo-reverso',
  step: 0,
};

export interface FlowNode {
  id: string;
  label: string;
  x: number;
  y: number;
  role: 'source' | 'sink' | 'internal' | 'left' | 'right';
}

export interface FlowEdge {
  id: string;
  from: string;
  to: string;
  capacity: number;
  labelOffset?: number;
  labelT?: number;
}

export interface FlowNetwork {
  source: string;
  sink: string;
  nodes: readonly FlowNode[];
  edges: readonly FlowEdge[];
}

export interface MaxflowMincutPresetDefinition extends LabPresetItem {
  id: MaxflowMincutPresetId;
  description: string;
  pedagogicalNote: string;
  network: FlowNetwork;
}

export interface PathStepArc {
  from: string;
  to: string;
  edgeId: string;
  isReverse: boolean;
  residualBefore: number;
}

export interface ReverseEdgeUsed {
  from: string;
  to: string;
  originalEdgeId: string;
}

export interface CutInfo {
  sourceSide: string[];
  sinkSide: string[];
  capacity: number;
  forwardEdgeIds: string[];
  backwardEdgeIds: string[];
  isValidSTCut: boolean;
}

export interface FlowValidationResult {
  valid: boolean;
  capacityValid: boolean;
  conservationValid: boolean;
  flowValue: number;
  sourceNetOut: number;
  sinkNetIn: number;
  violations: string[];
}

export interface FlowStepSnapshot {
  step: number;
  flows: Record<string, number>;
  flowValue: number;
  augmentingPath: PathStepArc[] | null;
  pathNodes: string[] | null;
  bottleneck: number;
  usesReverseEdge: boolean;
  reverseEdgesUsed: ReverseEdgeUsed[];
  reachableS: string[];
  cutS: string[];
  cutT: string[];
  cutCapacity: number;
  cutForwardEdgeIds: string[];
  isOptimal: boolean;
}

export interface FlowTrace {
  network: FlowNetwork;
  steps: FlowStepSnapshot[];
  maxStep: number;
  maxFlow: number;
  minCutS: string[];
  minCutT: string[];
  minCutCapacity: number;
  minCutEdgeIds: string[];
  allMinCuts: string[][];
}

export interface MaxflowMincutLabState {
  preset: MaxflowMincutPresetId;
  step: number;
  showResidual: boolean;
}

export const MAXFLOW_MINCUT_PRESETS: readonly MaxflowMincutPresetDefinition[] = [
  {
    id: 'rede-base',
    label: 'Rede Base (6 Nós)',
    title: 'Rede capacitada clássica de 6 nós (s, a, b, c, d, t) com fluxo máximo 23 e corte mínimo saturado',
    description:
      'Rede capacitada clássica de 6 nós (s, a, b, c, d, t): 3 aumentos levam ao fluxo máximo |f*| = 23.',
    pedagogicalNote:
      'Observe as arestas saturadas que separam os nós alcançáveis S = {s, a, b, d} de T = {c, t} com soma 12 + 7 + 4 = 23.',
    network: {
      source: 's',
      sink: 't',
      nodes: [
        { id: 's', label: 's', x: 56, y: 142, role: 'source' },
        { id: 'a', label: 'a', x: 196, y: 64, role: 'internal' },
        { id: 'b', label: 'b', x: 196, y: 220, role: 'internal' },
        { id: 'c', label: 'c', x: 344, y: 64, role: 'internal' },
        { id: 'd', label: 'd', x: 344, y: 220, role: 'internal' },
        { id: 't', label: 't', x: 484, y: 142, role: 'sink' },
      ],
      edges: [
        { id: 's->a', from: 's', to: 'a', capacity: 16, labelOffset: -16 },
        { id: 's->b', from: 's', to: 'b', capacity: 13, labelOffset: 16 },
        { id: 'a->c', from: 'a', to: 'c', capacity: 12, labelOffset: -16 },
        { id: 'b->a', from: 'b', to: 'a', capacity: 4, labelOffset: -24 },
        { id: 'b->d', from: 'b', to: 'd', capacity: 14, labelOffset: 16 },
        { id: 'c->b', from: 'c', to: 'b', capacity: 9, labelOffset: 0 },
        { id: 'c->t', from: 'c', to: 't', capacity: 20, labelOffset: -16 },
        { id: 'd->c', from: 'd', to: 'c', capacity: 7, labelOffset: 24 },
        { id: 'd->t', from: 'd', to: 't', capacity: 4, labelOffset: 16 },
      ],
    },
  },
  {
    id: 'gargalo-reverso',
    label: 'Gargalo Reverso (Aresta de Volta)',
    title: 'Rede onde o 1.º caminho satura a ponte central u → v e o 2.º caminho cancela esse fluxo via aresta reversa v → u',
    description:
      'O 1.º caminho usa a ponte central u → v (|f| = 10); sem a aresta reversa v → u no grafo residual, o algoritmo travaria antes de atingir |f*| = 20.',
    pedagogicalNote:
      'Avance para a etapa 1 (ponte u → v saturada) e depois para a etapa 2 para ver a aresta reversa v → u cancelar o fluxo em u → v e dobrar a vazão.',
    network: {
      source: 's',
      sink: 't',
      nodes: [
        { id: 's', label: 's', x: 56, y: 142, role: 'source' },
        { id: 'u', label: 'u', x: 196, y: 64, role: 'internal' },
        { id: 'a', label: 'a', x: 196, y: 220, role: 'internal' },
        { id: 'b', label: 'b', x: 344, y: 64, role: 'internal' },
        { id: 'v', label: 'v', x: 344, y: 220, role: 'internal' },
        { id: 't', label: 't', x: 484, y: 142, role: 'sink' },
      ],
      edges: [
        { id: 's->u', from: 's', to: 'u', capacity: 10, labelOffset: -16 },
        { id: 'u->v', from: 'u', to: 'v', capacity: 10, labelOffset: -15, labelT: 0.44 },
        { id: 'v->t', from: 'v', to: 't', capacity: 10, labelOffset: 16 },
        { id: 's->a', from: 's', to: 'a', capacity: 10, labelOffset: 16 },
        { id: 'a->v', from: 'a', to: 'v', capacity: 10, labelOffset: 16 },
        { id: 'u->b', from: 'u', to: 'b', capacity: 10, labelOffset: -16 },
        { id: 'b->t', from: 'b', to: 't', capacity: 10, labelOffset: -16 },
      ],
    },
  },
  {
    id: 'bipartido-hall',
    label: 'Emparelhamento Bipartido (Hall)',
    title: 'Redução de emparelhamento bipartido s → L → R → t com capacidades 1, integralidade e caminho alternante residual',
    description:
      'Rede s → L → R → t com capacidades unitárias 1: o fluxo máximo inteiro |f*| = 3 corresponde a um emparelhamento perfeito (condição de Hall).',
    pedagogicalNote:
      'Na etapa 3, o caminho aumentante usa arestas reversas (y₃ → x₂ e y₂ → x₁) — exatamente um caminho alternante que reemparelha L com R.',
    network: {
      source: 's',
      sink: 't',
      nodes: [
        { id: 's', label: 's', x: 48, y: 142, role: 'source' },
        { id: 'x1', label: 'x₁', x: 186, y: 52, role: 'left' },
        { id: 'x2', label: 'x₂', x: 186, y: 142, role: 'left' },
        { id: 'x3', label: 'x₃', x: 186, y: 232, role: 'left' },
        { id: 'y1', label: 'y₁', x: 354, y: 52, role: 'right' },
        { id: 'y2', label: 'y₂', x: 354, y: 142, role: 'right' },
        { id: 'y3', label: 'y₃', x: 354, y: 232, role: 'right' },
        { id: 't', label: 't', x: 492, y: 142, role: 'sink' },
      ],
      edges: [
        { id: 's->x1', from: 's', to: 'x1', capacity: 1, labelOffset: -14, labelT: 0.48 },
        { id: 's->x2', from: 's', to: 'x2', capacity: 1, labelOffset: -14, labelT: 0.45 },
        { id: 's->x3', from: 's', to: 'x3', capacity: 1, labelOffset: 15, labelT: 0.48 },
        { id: 'x1->y2', from: 'x1', to: 'y2', capacity: 1, labelOffset: -13, labelT: 0.56 },
        { id: 'x1->y1', from: 'x1', to: 'y1', capacity: 1, labelOffset: -14, labelT: 0.5 },
        { id: 'x2->y3', from: 'x2', to: 'y3', capacity: 1, labelOffset: -13, labelT: 0.56 },
        { id: 'x2->y2', from: 'x2', to: 'y2', capacity: 1, labelOffset: 15, labelT: 0.42 },
        { id: 'x3->y3', from: 'x3', to: 'y3', capacity: 1, labelOffset: 15, labelT: 0.5 },
        { id: 'y1->t', from: 'y1', to: 't', capacity: 1, labelOffset: -14, labelT: 0.52 },
        { id: 'y2->t', from: 'y2', to: 't', capacity: 1, labelOffset: -14, labelT: 0.55 },
        { id: 'y3->t', from: 'y3', to: 't', capacity: 1, labelOffset: 15, labelT: 0.52 },
      ],
    },
  },
  {
    id: 'multiplos-cortes',
    label: 'Múltiplos Cortes Mínimos',
    title: 'Rede em série e paralelo com dois cortes mínimos distintos de capacidade 9 igual ao fluxo máximo',
    description:
      'Rede em série–paralelo com exatamente dois cortes mínimos distintos: S₁ = {s, a} e S₂ = {s, a, b, c, d}, ambos com capacidade c(S, T) = 9.',
    pedagogicalNote:
      'O valor do corte mínimo é único (igual a |f*| = 9), mas a partição (S, T) que atinge esse mínimo não precisa ser única.',
    network: {
      source: 's',
      sink: 't',
      nodes: [
        { id: 's', label: 's', x: 50, y: 142, role: 'source' },
        { id: 'a', label: 'a', x: 162, y: 142, role: 'internal' },
        { id: 'b', label: 'b', x: 276, y: 66, role: 'internal' },
        { id: 'c', label: 'c', x: 276, y: 218, role: 'internal' },
        { id: 'd', label: 'd', x: 390, y: 142, role: 'internal' },
        { id: 't', label: 't', x: 490, y: 142, role: 'sink' },
      ],
      edges: [
        { id: 's->a', from: 's', to: 'a', capacity: 12, labelOffset: -16 },
        { id: 'a->b', from: 'a', to: 'b', capacity: 5, labelOffset: -15 },
        { id: 'a->c', from: 'a', to: 'c', capacity: 4, labelOffset: 15 },
        { id: 'b->d', from: 'b', to: 'd', capacity: 8, labelOffset: -15 },
        { id: 'c->d', from: 'c', to: 'd', capacity: 7, labelOffset: 15 },
        { id: 'd->t', from: 'd', to: 't', capacity: 9, labelOffset: -16 },
      ],
    },
  },
] as const;

export function getPresetConfig(
  id: MaxflowMincutPresetId,
): MaxflowMincutPresetDefinition {
  return (
    MAXFLOW_MINCUT_PRESETS.find((item) => item.id === id) ??
    MAXFLOW_MINCUT_PRESETS[1]
  );
}

/**
 * Calcula o conjunto S de vértices alcançáveis a partir da fonte `s`
 * no grafo residual G_f (seguindo arestas diretas com c - f > 0 e reversas com f > 0).
 */
export function computeReachableInResidual(
  network: FlowNetwork,
  flows: Readonly<Record<string, number>>,
): string[] {
  const visited = new Set<string>([network.source]);
  const queue: string[] = [network.source];

  while (queue.length > 0) {
    const u = queue.shift() as string;

    for (const edge of network.edges) {
      const f = flows[edge.id] ?? 0;
      if (edge.from === u) {
        const resForward = edge.capacity - f;
        if (resForward > 0 && !visited.has(edge.to)) {
          visited.add(edge.to);
          queue.push(edge.to);
        }
      }
      if (edge.to === u) {
        const resBackward = f;
        if (resBackward > 0 && !visited.has(edge.from)) {
          visited.add(edge.from);
          queue.push(edge.from);
        }
      }
    }
  }

  return network.nodes.filter((n) => visited.has(n.id)).map((n) => n.id);
}

/**
 * Calcula a capacidade c(S, T) de um corte (S, T) com T = V \ S:
 * soma das capacidades apenas das arestas que saem de S para T.
 */
export function computeCutCapacity(
  network: FlowNetwork,
  sourceSide: ReadonlySet<string> | readonly string[],
): CutInfo {
  const sSet = sourceSide instanceof Set ? sourceSide : new Set(sourceSide);
  const orderedS: string[] = [];
  const orderedT: string[] = [];

  for (const node of network.nodes) {
    if (sSet.has(node.id)) {
      orderedS.push(node.id);
    } else {
      orderedT.push(node.id);
    }
  }

  let capacity = 0;
  const forwardEdgeIds: string[] = [];
  const backwardEdgeIds: string[] = [];

  for (const edge of network.edges) {
    const fromInS = sSet.has(edge.from);
    const toInS = sSet.has(edge.to);
    if (fromInS && !toInS) {
      capacity += edge.capacity;
      forwardEdgeIds.push(edge.id);
    } else if (!fromInS && toInS) {
      backwardEdgeIds.push(edge.id);
    }
  }

  const isValidSTCut = sSet.has(network.source) && !sSet.has(network.sink);

  return {
    sourceSide: orderedS,
    sinkSide: orderedT,
    capacity,
    forwardEdgeIds,
    backwardEdgeIds,
    isValidSTCut,
  };
}

/**
 * Verifica restrição de capacidade 0 <= f(u,v) <= c(u,v) e conservação de fluxo
 * em todos os nós internos, além da igualdade entre saída líquida de s e entrada líquida de t.
 */
export function verifyFlowConservation(
  network: FlowNetwork,
  flows: Readonly<Record<string, number>>,
): FlowValidationResult {
  const violations: string[] = [];
  let capacityValid = true;
  let conservationValid = true;

  const incoming: Record<string, number> = {};
  const outgoing: Record<string, number> = {};
  for (const node of network.nodes) {
    incoming[node.id] = 0;
    outgoing[node.id] = 0;
  }

  for (const edge of network.edges) {
    const f = flows[edge.id] ?? 0;
    if (!Number.isFinite(f) || f < 0 || f > edge.capacity) {
      capacityValid = false;
      violations.push(
        `Capacidade violada em ${edge.from} → ${edge.to}: f = ${f}, c = ${edge.capacity}`,
      );
    }
    outgoing[edge.from] = (outgoing[edge.from] ?? 0) + f;
    incoming[edge.to] = (incoming[edge.to] ?? 0) + f;
  }

  for (const node of network.nodes) {
    if (node.id === network.source || node.id === network.sink) continue;
    const inFlow = incoming[node.id] ?? 0;
    const outFlow = outgoing[node.id] ?? 0;
    if (inFlow !== outFlow) {
      conservationValid = false;
      violations.push(
        `Conservação violada em ${node.id}: entrada = ${inFlow}, saída = ${outFlow}`,
      );
    }
  }

  const sourceNetOut =
    (outgoing[network.source] ?? 0) - (incoming[network.source] ?? 0);
  const sinkNetIn =
    (incoming[network.sink] ?? 0) - (outgoing[network.sink] ?? 0);

  if (sourceNetOut !== sinkNetIn) {
    conservationValid = false;
    violations.push(
      `Desbalanço fonte/sumidouro: saída(s) = ${sourceNetOut}, entrada(t) = ${sinkNetIn}`,
    );
  }

  return {
    valid: capacityValid && conservationValid,
    capacityValid,
    conservationValid,
    flowValue: sourceNetOut,
    sourceNetOut,
    sinkNetIn,
    violations,
  };
}

/**
 * Enumera todos os s-t cortes mínimos de uma rede pequena (|V| <= 12).
 */
export function enumerateMinCuts(
  network: FlowNetwork,
  minCapacity: number,
): string[][] {
  const internalNodes = network.nodes
    .map((n) => n.id)
    .filter((id) => id !== network.source && id !== network.sink);

  if (internalNodes.length > 10) {
    return [];
  }

  const minCuts: string[][] = [];
  const totalMasks = 1 << internalNodes.length;

  for (let mask = 0; mask < totalMasks; mask += 1) {
    const sSet = new Set<string>([network.source]);
    for (let bit = 0; bit < internalNodes.length; bit += 1) {
      if ((mask & (1 << bit)) !== 0) {
        sSet.add(internalNodes[bit]);
      }
    }
    const cut = computeCutCapacity(network, sSet);
    if (cut.isValidSTCut && cut.capacity === minCapacity) {
      minCuts.push(cut.sourceSide);
    }
  }

  return minCuts;
}

function findShortestAugmentingPath(
  network: FlowNetwork,
  flows: Readonly<Record<string, number>>,
): PathStepArc[] | null {
  const visited = new Set<string>([network.source]);
  const parentArc = new Map<string, PathStepArc>();
  const queue: string[] = [network.source];

  while (queue.length > 0) {
    const u = queue.shift() as string;
    if (u === network.sink) break;

    // 1. Arestas diretas disponíveis em G_f (res = c - f > 0)
    for (const edge of network.edges) {
      if (edge.from !== u) continue;
      const f = flows[edge.id] ?? 0;
      const res = edge.capacity - f;
      if (res > 0 && !visited.has(edge.to)) {
        visited.add(edge.to);
        parentArc.set(edge.to, {
          from: u,
          to: edge.to,
          edgeId: edge.id,
          isReverse: false,
          residualBefore: res,
        });
        queue.push(edge.to);
      }
    }

    // 2. Arestas reversas disponíveis em G_f (res = f > 0, cancelamento de fluxo)
    for (const edge of network.edges) {
      if (edge.to !== u) continue;
      const f = flows[edge.id] ?? 0;
      if (f > 0 && !visited.has(edge.from)) {
        visited.add(edge.from);
        parentArc.set(edge.from, {
          from: u,
          to: edge.from,
          edgeId: edge.id,
          isReverse: true,
          residualBefore: f,
        });
        queue.push(edge.from);
      }
    }
  }

  if (!visited.has(network.sink)) {
    return null;
  }

  const reversedPath: PathStepArc[] = [];
  let cursor = network.sink;
  while (cursor !== network.source) {
    const arc = parentArc.get(cursor);
    if (!arc) return null;
    reversedPath.push(arc);
    cursor = arc.from;
  }

  return reversedPath.reverse();
}

function buildSnapshot(
  network: FlowNetwork,
  step: number,
  flows: Record<string, number>,
  augmentingPath: PathStepArc[] | null,
  bottleneck: number,
): FlowStepSnapshot {
  const validation = verifyFlowConservation(network, flows);
  const reachableS = computeReachableInResidual(network, flows);
  const isOptimal = !reachableS.includes(network.sink);

  // Enquanto t é alcançável em G_f, o corte trivial ({s}, V \ {s}) fornece cota superior válida.
  // No ótimo (t ∉ reachableS), (reachableS, V \ reachableS) é o corte mínimo exato!
  const cutRefNodes = isOptimal ? reachableS : [network.source];
  const cut = computeCutCapacity(network, cutRefNodes);

  const reverseEdgesUsed: ReverseEdgeUsed[] = augmentingPath
    ? augmentingPath
        .filter((arc) => arc.isReverse)
        .map((arc) => ({
          from: arc.from,
          to: arc.to,
          originalEdgeId: arc.edgeId,
        }))
    : [];

  const pathNodes = augmentingPath
    ? [network.source, ...augmentingPath.map((arc) => arc.to)]
    : null;

  return {
    step,
    flows: { ...flows },
    flowValue: validation.flowValue,
    augmentingPath,
    pathNodes,
    bottleneck,
    usesReverseEdge: reverseEdgesUsed.length > 0,
    reverseEdgesUsed,
    reachableS,
    cutS: cut.sourceSide,
    cutT: cut.sinkSide,
    cutCapacity: cut.capacity,
    cutForwardEdgeIds: cut.forwardEdgeIds,
    isOptimal,
  };
}

/**
 * Executa Edmonds–Karp (Ford–Fulkerson com BFS de menor número de arestas)
 * registrando o histórico completo de fluxos, caminhos aumentantes, arestas reversas
 * e corte mínimo final.
 */
export function computeEdmondsKarpTrace(network: FlowNetwork): FlowTrace {
  const initialFlows: Record<string, number> = {};
  for (const edge of network.edges) {
    initialFlows[edge.id] = 0;
  }

  const steps: FlowStepSnapshot[] = [
    buildSnapshot(network, 0, initialFlows, null, 0),
  ];

  let currentFlows = { ...initialFlows };
  let stepIndex = 0;
  const maxSafeIterations = 20;

  while (stepIndex < maxSafeIterations) {
    const path = findShortestAugmentingPath(network, currentFlows);
    if (!path || path.length === 0) break;

    const bottleneck = path.reduce(
      (minVal, arc) => Math.min(minVal, arc.residualBefore),
      Number.POSITIVE_INFINITY,
    );
    if (!Number.isFinite(bottleneck) || bottleneck <= 0) break;

    const nextFlows = { ...currentFlows };
    for (const arc of path) {
      if (arc.isReverse) {
        nextFlows[arc.edgeId] = (nextFlows[arc.edgeId] ?? 0) - bottleneck;
      } else {
        nextFlows[arc.edgeId] = (nextFlows[arc.edgeId] ?? 0) + bottleneck;
      }
    }

    stepIndex += 1;
    currentFlows = nextFlows;
    steps.push(buildSnapshot(network, stepIndex, currentFlows, path, bottleneck));
  }

  const finalSnapshot = steps[steps.length - 1];
  const allMinCuts = enumerateMinCuts(network, finalSnapshot.cutCapacity);

  return {
    network,
    steps,
    maxStep: steps.length - 1,
    maxFlow: finalSnapshot.flowValue,
    minCutS: finalSnapshot.cutS,
    minCutT: finalSnapshot.cutT,
    minCutCapacity: finalSnapshot.cutCapacity,
    minCutEdgeIds: finalSnapshot.cutForwardEdgeIds,
    allMinCuts,
  };
}

export function buildPresetTrace(presetId: MaxflowMincutPresetId): FlowTrace {
  const preset = getPresetConfig(presetId);
  return computeEdmondsKarpTrace(preset.network);
}

export function resolveInitialState(
  props: MaxflowMincutLabProps,
): MaxflowMincutLabState {
  const preset: MaxflowMincutPresetId =
    props.preset ?? DEFAULT_MAXFLOW_MINCUT_LAB_PROPS.preset ?? 'gargalo-reverso';
  const trace = buildPresetTrace(preset);
  const rawStep = props.step ?? DEFAULT_MAXFLOW_MINCUT_LAB_PROPS.step ?? 0;
  const clampedStep = clamp(Math.trunc(rawStep), 0, trace.maxStep);

  return {
    preset,
    step: clampedStep,
    showResidual: false,
  };
}

function getNodeLabelMap(network: FlowNetwork): Map<string, string> {
  const map = new Map<string, string>();
  for (const node of network.nodes) {
    map.set(node.id, node.label);
  }
  return map;
}

function formatNodeSet(
  ids: readonly string[],
  labelMap: ReadonlyMap<string, string>,
): string {
  return `{${ids.map((id) => labelMap.get(id) ?? id).join(', ')}}`;
}

function formatPath(
  nodeIds: readonly string[],
  labelMap: ReadonlyMap<string, string>,
): string {
  return nodeIds.map((id) => labelMap.get(id) ?? id).join(' → ');
}

interface Point2D {
  x: number;
  y: number;
}

const NODE_RADIUS = 19;

function computeStraightEdgeGeometry(
  from: Point2D,
  to: Point2D,
  labelOffset = 0,
  labelT = 0.5,
): {
  path: string;
  labelX: number;
  labelY: number;
} {
  const dx = to.x - from.x;
  const dy = to.y - from.y;
  const dist = Math.hypot(dx, dy) || 1;
  const ux = dx / dist;
  const uy = dy / dist;

  const startOffset = NODE_RADIUS + 2;
  const endOffset = NODE_RADIUS + 7.5;
  const x1 = from.x + ux * startOffset;
  const y1 = from.y + uy * startOffset;
  const x2 = to.x - ux * endOffset;
  const y2 = to.y - uy * endOffset;

  // Normal unitária perpendicular à direção u -> v
  const nx = -uy;
  const ny = ux;
  const bx = from.x + dx * labelT;
  const by = from.y + dy * labelT;

  return {
    path: `M ${x1.toFixed(1)} ${y1.toFixed(1)} L ${x2.toFixed(1)} ${y2.toFixed(1)}`,
    labelX: bx + nx * labelOffset,
    labelY: by + ny * labelOffset,
  };
}

function computeCurvedReverseGeometry(
  from: Point2D,
  to: Point2D,
  curveMagnitude = 28,
): {
  path: string;
  labelX: number;
  labelY: number;
} {
  // Curva quadrática de `from` (v) para `to` (u), deslocada à esquerda do vetor v -> u
  const dx = to.x - from.x;
  const dy = to.y - from.y;
  const dist = Math.hypot(dx, dy) || 1;
  const nx = -dy / dist;
  const ny = dx / dist;

  const cx = (from.x + to.x) / 2 + nx * curveMagnitude;
  const cy = (from.y + to.y) / 2 + ny * curveMagnitude;

  const sdx = cx - from.x;
  const sdy = cy - from.y;
  const sDist = Math.hypot(sdx, sdy) || 1;
  const x1 = from.x + (sdx / sDist) * (NODE_RADIUS + 2.5);
  const y1 = from.y + (sdy / sDist) * (NODE_RADIUS + 2.5);

  const edx = to.x - cx;
  const edy = to.y - cy;
  const eDist = Math.hypot(edx, edy) || 1;
  const x2 = to.x - (edx / eDist) * (NODE_RADIUS + 8);
  const y2 = to.y - (edy / eDist) * (NODE_RADIUS + 8);

  // Ponto médio da curva quadrática em t = 0.5: 0.25*P0 + 0.5*C + 0.25*P2
  const midX = 0.25 * x1 + 0.5 * cx + 0.25 * x2;
  const midY = 0.25 * y1 + 0.5 * cy + 0.25 * y2;

  const sign = curveMagnitude >= 0 ? 1 : -1;

  return {
    path: `M ${x1.toFixed(1)} ${y1.toFixed(1)} Q ${cx.toFixed(1)} ${cy.toFixed(1)} ${x2.toFixed(1)} ${y2.toFixed(1)}`,
    labelX: midX + nx * sign * 11,
    labelY: midY + ny * sign * 11,
  };
}

function FlowNetworkSvg({
  trace,
  snapshot,
  showResidual,
}: {
  trace: FlowTrace;
  snapshot: FlowStepSnapshot;
  showResidual: boolean;
}): JSX.Element {
  const uid = useId().replace(/:/g, '');
  const arrowIdleId = `${uid}-arrow-idle`;
  const arrowFlowId = `${uid}-arrow-flow`;
  const arrowAugId = `${uid}-arrow-aug`;
  const arrowRevActiveId = `${uid}-arrow-rev-active`;
  const arrowRevResidualId = `${uid}-arrow-rev-res`;
  const arrowCutId = `${uid}-arrow-cut`;

  const { network } = trace;
  const nodeMap = useMemo(() => {
    const map = new Map<string, FlowNode>();
    for (const node of network.nodes) {
      map.set(node.id, node);
    }
    return map;
  }, [network.nodes]);

  const activeForwardEdgeIds = useMemo(() => {
    const set = new Set<string>();
    if (snapshot.augmentingPath) {
      for (const arc of snapshot.augmentingPath) {
        if (!arc.isReverse) set.add(arc.edgeId);
      }
    }
    return set;
  }, [snapshot.augmentingPath]);

  const activeReverseByEdgeId = useMemo(() => {
    const map = new Map<string, PathStepArc>();
    if (snapshot.augmentingPath) {
      for (const arc of snapshot.augmentingPath) {
        if (arc.isReverse) map.set(arc.edgeId, arc);
      }
    }
    return map;
  }, [snapshot.augmentingPath]);

  const minCutEdgeSet = useMemo(
    () => new Set<string>(snapshot.isOptimal ? snapshot.cutForwardEdgeIds : []),
    [snapshot.isOptimal, snapshot.cutForwardEdgeIds],
  );

  const cutSSet = useMemo(
    () => new Set<string>(snapshot.isOptimal ? snapshot.cutS : []),
    [snapshot.isOptimal, snapshot.cutS],
  );

  const labelMap = useMemo(() => getNodeLabelMap(network), [network]);

  return (
    <svg
      viewBox="0 0 540 285"
      className="wlab-viz-svg"
      role="img"
      aria-label={`Rede de fluxo na etapa ${snapshot.step} de ${trace.maxStep}: fluxo atual ${snapshot.flowValue}, ${
        snapshot.isOptimal
          ? `fluxo máximo atingido igual à capacidade do corte mínimo ${snapshot.cutCapacity}`
          : 'ainda existem caminhos aumentantes'
      }`}
    >
      <defs>
        <marker
          id={arrowIdleId}
          viewBox="0 0 10 10"
          refX="8"
          refY="5"
          markerWidth="6.2"
          markerHeight="6.2"
          orient="auto-start-reverse"
        >
          <path d="M 0 1.4 L 9 5 L 0 8.6 z" fill={SVG_TOKENS.borderStrong} />
        </marker>
        <marker
          id={arrowFlowId}
          viewBox="0 0 10 10"
          refX="8"
          refY="5"
          markerWidth="6.5"
          markerHeight="6.5"
          orient="auto-start-reverse"
        >
          <path d="M 0 1.4 L 9 5 L 0 8.6 z" fill={CHART_COLORS[0]} />
        </marker>
        <marker
          id={arrowAugId}
          viewBox="0 0 10 10"
          refX="8"
          refY="5"
          markerWidth="6.8"
          markerHeight="6.8"
          orient="auto-start-reverse"
        >
          <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill={SVG_TOKENS.ok} />
        </marker>
        <marker
          id={arrowRevActiveId}
          viewBox="0 0 10 10"
          refX="8"
          refY="5"
          markerWidth="6.8"
          markerHeight="6.8"
          orient="auto-start-reverse"
        >
          <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill={CHART_COLORS[1]} />
        </marker>
        <marker
          id={arrowRevResidualId}
          viewBox="0 0 10 10"
          refX="8"
          refY="5"
          markerWidth="6.2"
          markerHeight="6.2"
          orient="auto-start-reverse"
        >
          <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill={CHART_COLORS[2]} />
        </marker>
        <marker
          id={arrowCutId}
          viewBox="0 0 10 10"
          refX="8"
          refY="5"
          markerWidth="6.8"
          markerHeight="6.8"
          orient="auto-start-reverse"
        >
          <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill={CHART_COLORS[1]} />
        </marker>
      </defs>

      {/* Cabeçalho contextual dentro do palco (zero split-attention) */}
      <g aria-hidden="true">
        <text
          x={14}
          y={19}
          fill={SVG_TOKENS.muted}
          fontSize={10.5}
          fontWeight={600}
          fontFamily={SVG_TOKENS.fontSans}
        >
          {snapshot.isOptimal
            ? `Corte mínimo (S, T): |f| = c(S, T) = ${snapshot.cutCapacity} ✓`
            : snapshot.step === 0
              ? 'Fluxo inicial nulo: selecione “Próximo caminho” para aumentar'
              : `Caminho #${snapshot.step}: Δ = +${snapshot.bottleneck}${
                  snapshot.usesReverseEdge ? ' (usa aresta reversa ↩)' : ''
                }`}
        </text>
        {showResidual && (
          <text
            x={526}
            y={19}
            textAnchor="end"
            fill={CHART_COLORS[2]}
            fontSize={10.5}
            fontWeight={700}
            fontFamily={SVG_TOKENS.fontMono}
          >
            G<tspan baselineShift="sub" fontSize="75%">f</tspan> residual ativo
          </text>
        )}
      </g>

      {/* Camada 1: Arestas reversas residuais (G_f) quando ativadas ou usadas no passo atual */}
      <g>
        {network.edges.map((edge) => {
          const fromNode = nodeMap.get(edge.from);
          const toNode = nodeMap.get(edge.to);
          if (!fromNode || !toNode) return null;

          const f = snapshot.flows[edge.id] ?? 0;
          const activeRevArc = activeReverseByEdgeId.get(edge.id);
          const shouldRender = Boolean(activeRevArc) || (showResidual && f > 0);
          if (!shouldRender) return null;

          // Curva reversa vai de `to` (v) para `from` (u), sempre no lado oposto ao rótulo direto f/c
          const curveSign = (edge.labelOffset ?? 0) < 0 ? -1 : 1;
          const curveDist = edge.id === 'u->v' ? 36 : 26;
          const geom = computeCurvedReverseGeometry(
            toNode,
            fromNode,
            curveSign * curveDist,
          );
          const isStepReverse = Boolean(activeRevArc);
          const strokeColor = isStepReverse ? CHART_COLORS[1] : CHART_COLORS[2];
          const markerId = isStepReverse ? arrowRevActiveId : arrowRevResidualId;
          const pillText = isStepReverse
            ? `↩ -${snapshot.bottleneck}`
            : `↩ ${f}`;
          const pillWidth = Math.max(36, pillText.length * 6.8 + 10);

          return (
            <g key={`rev-${edge.id}`}>
              <path
                d={geom.path}
                fill="none"
                stroke={strokeColor}
                strokeWidth={isStepReverse ? 2.6 : 1.75}
                strokeDasharray={isStepReverse ? '6 3' : '4.5 3.5'}
                strokeLinecap="round"
                markerEnd={`url(#${markerId})`}
                opacity={isStepReverse ? 1 : 0.88}
              />
              <rect
                x={geom.labelX - pillWidth / 2}
                y={geom.labelY - 9}
                width={pillWidth}
                height={17}
                rx={4}
                fill={SVG_TOKENS.paper}
                stroke={strokeColor}
                strokeWidth={isStepReverse ? 1.2 : 0.9}
              />
              <text
                x={geom.labelX}
                y={geom.labelY + 3.5}
                textAnchor="middle"
                fill={strokeColor}
                fontSize={10}
                fontWeight={700}
                fontFamily={SVG_TOKENS.fontMono}
              >
                {pillText}
              </text>
            </g>
          );
        })}
      </g>

      {/* Camada 2: Arestas originais da rede com espessura proporcional ao fluxo e rótulo f / c */}
      <g>
        {network.edges.map((edge) => {
          const fromNode = nodeMap.get(edge.from);
          const toNode = nodeMap.get(edge.to);
          if (!fromNode || !toNode) return null;

          const f = snapshot.flows[edge.id] ?? 0;
          const ratio = edge.capacity > 0 ? clamp(f / edge.capacity, 0, 1) : 0;
          const isSaturated = f === edge.capacity;
          const isActiveForward = activeForwardEdgeIds.has(edge.id);
          const isActiveReverse = activeReverseByEdgeId.has(edge.id);
          const isCutEdge = minCutEdgeSet.has(edge.id);
          const dimDirectBecauseResidualSaturated =
            showResidual && isSaturated && !isCutEdge && !isActiveForward;

          const geom = computeStraightEdgeGeometry(
            fromNode,
            toNode,
            edge.labelOffset ?? 0,
            edge.labelT ?? 0.5,
          );

          // Determina cor, espessura e marcador com codificação redundante
          let strokeColor: string = SVG_TOKENS.borderStrong;
          let markerId = arrowIdleId;
          let strokeWidth = 1.65;

          if (isCutEdge) {
            strokeColor = CHART_COLORS[1];
            markerId = arrowCutId;
            strokeWidth = 3.2;
          } else if (isActiveForward) {
            strokeColor = SVG_TOKENS.ok;
            markerId = arrowAugId;
            strokeWidth = 2.6 + ratio * 1.4;
          } else if (f > 0) {
            strokeColor = CHART_COLORS[0];
            markerId = arrowFlowId;
            strokeWidth = 2.0 + ratio * 1.8;
          }

          const flowText = `${f}/${edge.capacity}`;
          const pillWidth = Math.max(34, flowText.length * 6.8 + 10);
          const pillStroke = isCutEdge
            ? CHART_COLORS[1]
            : isActiveForward
              ? SVG_TOKENS.ok
              : isActiveReverse
                ? CHART_COLORS[1]
                : f > 0
                  ? CHART_COLORS[0]
                  : SVG_TOKENS.line;

          const pillTextColor = isCutEdge
            ? CHART_COLORS[1]
            : isActiveForward
              ? SVG_TOKENS.ok
              : f > 0
                ? SVG_TOKENS.ink
                : SVG_TOKENS.muted;

          return (
            <g
              key={edge.id}
              opacity={dimDirectBecauseResidualSaturated ? 0.45 : 1}
            >
              {/* Halo sutil atrás de arestas do corte mínimo ou do caminho aumentante */}
              {(isCutEdge || isActiveForward) && (
                <path
                  d={geom.path}
                  fill="none"
                  stroke={isCutEdge ? CHART_COLORS[1] : SVG_TOKENS.ok}
                  strokeWidth={strokeWidth + 4.5}
                  strokeLinecap="round"
                  opacity={0.18}
                />
              )}
              <path
                d={geom.path}
                fill="none"
                stroke={strokeColor}
                strokeWidth={strokeWidth}
                strokeDasharray={isCutEdge ? '8 3' : undefined}
                strokeLinecap="round"
                markerEnd={`url(#${markerId})`}
              />

              {/* Pill f / c sem sobreposição */}
              <rect
                x={geom.labelX - pillWidth / 2}
                y={geom.labelY - 9.5}
                width={pillWidth}
                height={18}
                rx={4}
                fill={SVG_TOKENS.paper}
                stroke={pillStroke}
                strokeWidth={isCutEdge || isActiveForward || isSaturated ? 1.25 : 0.9}
              />
              <text
                x={geom.labelX}
                y={geom.labelY + 3.5}
                textAnchor="middle"
                fill={pillTextColor}
                fontSize={10.5}
                fontWeight={f > 0 || isCutEdge ? 700 : 500}
                fontFamily={SVG_TOKENS.fontMono}
              >
                {flowText}
              </text>
            </g>
          );
        })}
      </g>

      {/* Camada 3: Vértices da rede (com halos S/T no corte mínimo ótimo) */}
      <g>
        {network.nodes.map((node) => {
          const isSource = node.id === network.source;
          const isSink = node.id === network.sink;
          const inCutS = snapshot.isOptimal && cutSSet.has(node.id);
          const inCutT = snapshot.isOptimal && !cutSSet.has(node.id);

          const nodeStroke = inCutS
            ? CHART_COLORS[0]
            : inCutT
              ? CHART_COLORS[1]
              : isSource
                ? CHART_COLORS[0]
                : isSink
                  ? CHART_COLORS[1]
                  : SVG_TOKENS.borderStrong;

          const nodeFill = isSource
            ? SVG_TOKENS.accentSoft
            : isSink
              ? SVG_TOKENS.warnSoft
              : SVG_TOKENS.surfaceElevated;

          const roleCaption = isSource
            ? 'fonte'
            : isSink
              ? 'sumidouro'
              : inCutS
                ? 'S'
                : inCutT
                  ? 'T'
                  : null;

          const captionY =
            node.y < 100
              ? node.y - NODE_RADIUS - 7
              : node.y + NODE_RADIUS + 14;

          return (
            <g key={node.id}>
              {/* Halo do corte mínimo (S em azul sólido, T em laranja tracejado) */}
              {snapshot.isOptimal && (
                <circle
                  cx={node.x}
                  cy={node.y}
                  r={NODE_RADIUS + 5}
                  fill="none"
                  stroke={inCutS ? CHART_COLORS[0] : CHART_COLORS[1]}
                  strokeWidth={2}
                  strokeDasharray={inCutT ? '4 2.5' : undefined}
                  opacity={0.85}
                />
              )}

              <circle
                cx={node.x}
                cy={node.y}
                r={NODE_RADIUS}
                fill={nodeFill}
                stroke={nodeStroke}
                strokeWidth={isSource || isSink ? 2.5 : 1.9}
              />

              <text
                x={node.x}
                y={node.y + 4.5}
                textAnchor="middle"
                fill={SVG_TOKENS.ink}
                fontSize={13.5}
                fontWeight={700}
                fontFamily={SVG_TOKENS.fontMono}
              >
                {node.label}
              </text>

              {roleCaption && (
                <text
                  x={node.x}
                  y={captionY}
                  textAnchor="middle"
                  fill={
                    inCutS
                      ? CHART_COLORS[0]
                      : inCutT
                        ? CHART_COLORS[1]
                        : SVG_TOKENS.muted
                  }
                  fontSize={10}
                  fontWeight={700}
                  fontFamily={SVG_TOKENS.fontSans}
                >
                  {isSource && snapshot.isOptimal
                    ? 'fonte · S'
                    : isSink && snapshot.isOptimal
                      ? 'sumidouro · T'
                      : roleCaption}
                </text>
              )}
            </g>
          );
        })}
      </g>

      {/* Rodapé compacto de partição do corte mínimo quando ótimo */}
      {snapshot.isOptimal && (
        <text
          x={270}
          y={275}
          textAnchor="middle"
          fill={SVG_TOKENS.muted}
          fontSize={10.5}
          fontWeight={600}
          fontFamily={SVG_TOKENS.fontMono}
        >
          {`S = ${formatNodeSet(snapshot.cutS, labelMap)}  |  T = ${formatNodeSet(snapshot.cutT, labelMap)}`}
        </text>
      )}
    </svg>
  );
}

function buildRegimeInfo(
  presetDef: MaxflowMincutPresetDefinition,
  trace: FlowTrace,
  snapshot: FlowStepSnapshot,
  labelMap: ReadonlyMap<string, string>,
): {
  tone: RegimeTone;
  tag: string;
  text: ReactNode;
  meta: string;
} {
  const sText = formatNodeSet(snapshot.cutS, labelMap);
  const tText = formatNodeSet(snapshot.cutT, labelMap);

  if (snapshot.isOptimal) {
    const revEdgesDesc = snapshot.reverseEdgesUsed
      .map(
        (r) =>
          `${labelMap.get(r.from) ?? r.from} → ${labelMap.get(r.to) ?? r.to}`,
      )
      .join(', ');
    const multiCutNote =
      trace.allMinCuts.length > 1
        ? ` Esta rede possui ${trace.allMinCuts.length} cortes mínimos distintos com capacidade ${trace.minCutCapacity}.`
        : '';

    return {
      tone: 'ok',
      tag: 'Ótimo · |f*| = c(S, T)',
      text: (
        <>
          Certificado dual atingido pelo Teorema Fluxo Máximo–Corte Mínimo: nenhum
          caminho alcança t em G<sub>f</sub>, logo o corte S = {sText}, T = {tText}{' '}
          tem todas as arestas diretas saturadas com c(S, T) = {snapshot.cutCapacity} ={' '}
          |f*| ✓.
          {snapshot.usesReverseEdge && (
            <>
              {' '}
              Este último aumento usou aresta reversa em G<sub>f</sub> ({revEdgesDesc})
              para cancelar fluxo bloqueador e desbloquear o ótimo.
            </>
          )}
          {multiCutNote}
        </>
      ),
      meta: `|f*| = ${trace.maxFlow} · c(S, T) = ${trace.minCutCapacity}`,
    };
  }

  if (snapshot.usesReverseEdge) {
    const revDesc = snapshot.reverseEdgesUsed
      .map(
        (r) =>
          `${labelMap.get(r.from) ?? r.from} → ${labelMap.get(r.to) ?? r.to}`,
      )
      .join(', ');
    return {
      tone: 'warn',
      tag: 'Aresta reversa usada ↩',
      text: (
        <>
          O caminho #{snapshot.step} utilizou a aresta reversa {revDesc} no grafo
          residual G<sub>f</sub> (gargalo Δ = +{snapshot.bottleneck}), cancelando fluxo
          anteriormente alocado para redirecionar a vazão até |f| = {snapshot.flowValue}.
        </>
      ),
      meta: `Etapa ${snapshot.step}/${trace.maxStep} · Δ = +${snapshot.bottleneck}`,
    };
  }

  if (snapshot.step === 0) {
    return {
      tone: 'info',
      tag: 'Fluxo inicial · |f| = 0',
      text: `${presetDef.pedagogicalNote}`,
      meta: `0/${trace.maxStep} aumentos · cota de {s}: ${snapshot.cutCapacity}`,
    };
  }

  const pathStr = snapshot.pathNodes
    ? formatPath(snapshot.pathNodes, labelMap)
    : '';
  const isReverseBridgeStep =
    presetDef.id === 'gargalo-reverso' && snapshot.step === 1;

  return {
    tone: isReverseBridgeStep ? 'warn' : 'accent',
    tag: isReverseBridgeStep
      ? 'Ponte u → v saturada'
      : `Aumento #${snapshot.step} · Δ = +${snapshot.bottleneck}`,
    text: (
      <>
        Caminho aumentante {pathStr} adicionou Δ = +{snapshot.bottleneck} unidades,
        elevando |f| para {snapshot.flowValue}.
        {isReverseBridgeStep ? (
          ' Atenção: a ponte u → v está saturada (10/10) e não existe mais caminho direto de s até t — ative “Mostrar grafo residual” e avance para ver a aresta reversa v → u!'
        ) : (
          <>
            {' '}
            Ainda há caminho aumentante em G<sub>f</sub>.
          </>
        )}
      </>
    ),
    meta: `Etapa ${snapshot.step}/${trace.maxStep} · |f| = ${snapshot.flowValue}`,
  };
}

function MaxflowMincutLab(props: MaxflowMincutLabProps): JSX.Element {
  const initialState = useMemo(() => resolveInitialState(props), [props]);
  const [state, setState, resetState] =
    useSyncedProps<MaxflowMincutLabState>(initialState);

  const presetDef = useMemo(() => getPresetConfig(state.preset), [state.preset]);
  const trace = useMemo(
    () => computeEdmondsKarpTrace(presetDef.network),
    [presetDef],
  );
  const safeStep = clamp(state.step, 0, trace.maxStep);
  const snapshot = trace.steps[safeStep] ?? trace.steps[0];
  const labelMap = useMemo(
    () => getNodeLabelMap(presetDef.network),
    [presetDef.network],
  );

  const isDefaultState =
    state.preset === initialState.preset &&
    safeStep === initialState.step &&
    state.showResidual === initialState.showResidual;

  const regime = useMemo(
    () => buildRegimeInfo(presetDef, trace, snapshot, labelMap),
    [presetDef, trace, snapshot, labelMap],
  );

  const handleSelectPreset = (presetId: string) => {
    const parsed = maxflowMincutPresetSchema.safeParse(presetId);
    if (!parsed.success) return;
    setState((prev) => ({
      preset: parsed.data,
      step: 0,
      showResidual: prev.showResidual,
    }));
  };

  const handleStepChange = (nextStep: number) => {
    const clamped = clamp(Math.trunc(nextStep), 0, trace.maxStep);
    setState((prev) => ({ ...prev, step: clamped }));
  };

  const handleToggleResidual = () => {
    setState((prev) => ({ ...prev, showResidual: !prev.showResidual }));
  };

  const statusTone: KpiTone = snapshot.isOptimal
    ? 'ok'
    : snapshot.usesReverseEdge
      ? 'warn'
      : 'info';

  const bottleneckDisplay =
    snapshot.step === 0 ? '—' : `+${snapshot.bottleneck}`;
  const bottleneckSublabel: ReactNode =
    snapshot.step === 0 ? (
      'nenhum aumento aplicado'
    ) : snapshot.usesReverseEdge ? (
      '↩ com aresta reversa'
    ) : (
      <>
        caminho direto em G<sub>f</sub>
      </>
    );

  const cutSublabel = snapshot.isOptimal
    ? `S = ${formatNodeSet(snapshot.cutS, labelMap)} · ótimo ✓`
    : `corte {s} (cota |f| ≤ ${snapshot.cutCapacity})`;

  const appliedSteps = useMemo(
    () => trace.steps.slice(1),
    [trace.steps],
  );

  const cutEdgesSummary = useMemo(() => {
    if (!snapshot.isOptimal) return '';
    return snapshot.cutForwardEdgeIds
      .map((edgeId) => {
        const edge = presetDef.network.edges.find((e) => e.id === edgeId);
        if (!edge) return edgeId;
        const uLbl = labelMap.get(edge.from) ?? edge.from;
        const vLbl = labelMap.get(edge.to) ?? edge.to;
        return `${uLbl} → ${vLbl} (${edge.capacity})`;
      })
      .join(' + ');
  }, [snapshot.isOptimal, snapshot.cutForwardEdgeIds, presetDef.network.edges, labelMap]);

  return (
    <LabShell
      ariaLabel="Laboratório interativo de fluxo máximo, grafo residual, caminhos aumentantes e corte mínimo"
      title="Redes de Fluxo, Grafo Residual e Teorema Fluxo Máximo–Corte Mínimo"
      subtitle={presetDef.description}
      presets={MAXFLOW_MINCUT_PRESETS}
      activePresetId={state.preset}
      onSelectPreset={handleSelectPreset}
      onReset={resetState}
      resetLabel="Restaurar padrão"
      resetDisabled={isDefaultState}
      footer={
        <>
          Dica experimental: no cenário padrão{' '}
          <strong>Gargalo Reverso (Aresta de Volta)</strong>, clique em{' '}
          <strong>Próximo caminho</strong> (etapa 1), ative{' '}
          <strong>Mostrar grafo residual</strong> para enxergar a aresta reversa{' '}
          <code>v → u</code> tracejada com capacidade residual <code>10</code> e avance
          para a etapa 2 para observar o cancelamento que dobra o fluxo para{' '}
          <code>|f*| = 20 = c(S, T)</code>.
        </>
      }
    >
      {/* Controles de etapa de aumento + interruptor de grafo residual (alvos táteis >= 44px) */}
      <div
        style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fit, minmax(min(100%, 260px), 1fr))',
          gap: '12px 18px',
          alignItems: 'end',
          paddingBottom: '12px',
          borderBottom: '1px solid var(--line)',
        }}
      >
        <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
          <ParamSlider
            label="Etapa de aumento"
            value={safeStep}
            min={0}
            max={trace.maxStep}
            step={1}
            showBounds
            formatValue={(v) => `${v} / ${trace.maxStep}`}
            onChange={handleStepChange}
          />
          <div
            role="group"
            aria-label="Navegação entre etapas de aumento"
            style={{
              display: 'flex',
              flexWrap: 'wrap',
              gap: '8px',
            }}
          >
            <button
              type="button"
              className="wlab-preset-btn"
              disabled={safeStep <= 0}
              onClick={() => handleStepChange(safeStep - 1)}
              style={{ minHeight: '44px', flex: '1 1 88px' }}
            >
              Anterior
            </button>
            <button
              type="button"
              className="wlab-preset-btn"
              disabled={safeStep >= trace.maxStep}
              onClick={() => handleStepChange(safeStep + 1)}
              style={{ minHeight: '44px', flex: '1 1 132px' }}
            >
              Próximo caminho
            </button>
            <button
              type="button"
              className="wlab-preset-btn"
              aria-pressed={safeStep === trace.maxStep}
              disabled={safeStep >= trace.maxStep}
              onClick={() => handleStepChange(trace.maxStep)}
              style={{ minHeight: '44px', flex: '1 1 116px' }}
            >
              Fluxo máximo
            </button>
          </div>
        </div>

        {/* Interruptor acessível role="switch" >= 44px */}
        <div
          style={{
            display: 'flex',
            flexDirection: 'column',
            gap: '6px',
            justifyContent: 'flex-end',
          }}
        >
          <button
            type="button"
            role="switch"
            aria-checked={state.showResidual}
            className="wlab-preset-btn"
            onClick={handleToggleResidual}
            style={{
              minHeight: '44px',
              width: '100%',
              justifyContent: 'space-between',
              padding: '8px 12px',
              backgroundColor: state.showResidual
                ? 'var(--accent-soft)'
                : 'var(--paper)',
              borderColor: state.showResidual
                ? 'var(--accent)'
                : 'var(--border-strong)',
              color: 'var(--ink)',
            }}
          >
            <span style={{ fontWeight: 600 }}>Mostrar grafo residual</span>
            <span
              style={{
                display: 'inline-flex',
                alignItems: 'center',
                gap: '8px',
                flexShrink: 0,
              }}
            >
              <span
                style={{
                  fontFamily: 'var(--font-mono)',
                  fontSize: '0.75rem',
                  color: state.showResidual ? 'var(--accent)' : 'var(--muted)',
                }}
              >
                {state.showResidual ? 'Ativado' : 'Desativado'}
              </span>
              <span
                aria-hidden="true"
                style={{
                  display: 'inline-flex',
                  alignItems: 'center',
                  width: '36px',
                  height: '20px',
                  padding: '2px',
                  borderRadius: 'var(--radius-pill)',
                  backgroundColor: state.showResidual
                    ? 'var(--accent)'
                    : 'var(--border-strong)',
                  justifyContent: state.showResidual ? 'flex-end' : 'flex-start',
                }}
              >
                <span
                  style={{
                    width: '16px',
                    height: '16px',
                    borderRadius: 'var(--radius-pill)',
                    backgroundColor: 'var(--paper)',
                  }}
                />
              </span>
            </span>
          </button>
          <p className="wlab-slider-hint">
            Exibe arcos reversos tracejados em G<sub>f</sub> com capacidade residual{' '}
            <code>f(u, v) &gt; 0</code> (cancelamento de fluxo).
          </p>
        </div>
      </div>

      {/* Banner semântico de regime (aresta reversa / certificado dual; preserva caixa matemática na pill) */}
      <style>{'.md-maxflow-regime .wlab-regime-tag { text-transform: none; }'}</style>
      <RegimeBanner
        className="md-maxflow-regime"
        tone={regime.tone}
        tag={regime.tag}
        meta={regime.meta}
      >
        {regime.text}
      </RegimeBanner>

      {/* KpiStrip SEM prop columns={4}: colapsa naturalmente em 2×2 em 390px */}
      <KpiStrip ariaLabel="Métricas em tempo real da rede de fluxo e do corte mínimo">
        <KpiCard
          label="Fluxo atual |f|"
          value={`${snapshot.flowValue}`}
          sublabel={`etapa ${safeStep} de ${trace.maxStep} · máx: ${trace.maxFlow}`}
          tone={snapshot.isOptimal ? 'ok' : 'accent'}
        />
        <KpiCard
          label="Gargalo Δ"
          value={bottleneckDisplay}
          sublabel={bottleneckSublabel}
          tone={
            snapshot.step === 0
              ? 'neutral'
              : snapshot.usesReverseEdge
                ? 'warn'
                : 'ok'
          }
        />
        <KpiCard
          label="Corte c(S, T)"
          value={`${snapshot.cutCapacity}`}
          sublabel={cutSublabel}
          tone={snapshot.isOptimal ? 'ok' : 'neutral'}
        />
        <KpiCard
          label="Status"
          value={snapshot.isOptimal ? 'Ótimo: |f| = c(S,T)' : 'Aumentável'}
          sublabel={
            snapshot.isOptimal ? (
              <>
                t inalcançável em G<sub>f</sub> ✓
              </>
            ) : (
              `${trace.maxStep - safeStep} ${
                trace.maxStep - safeStep === 1 ? 'etapa restante' : 'etapas restantes'
              }`
            )
          }
          tone={statusTone}
        />
      </KpiStrip>

      {/* Palco SVG da Rede de Fluxo */}
      <VizPanel
        title="Rede Capacitada, Fluxo (f / c) e Grafo Residual"
        subtitle={
          snapshot.isOptimal
            ? `Corte mínimo saturado: ${cutEdgesSummary} = ${snapshot.cutCapacity}`
            : 'Rótulos exibem fluxo / capacidade; espessura da aresta acompanha f / c'
        }
        legend={
          <>
            <span style={{ display: 'inline-flex', alignItems: 'center', gap: '5px' }}>
              <svg width={18} height={10} viewBox="0 0 18 10" aria-hidden="true">
                <line
                  x1={1}
                  y1={5}
                  x2={17}
                  y2={5}
                  stroke={CHART_COLORS[0]}
                  strokeWidth={2.6}
                />
              </svg>
              <span>Fluxo ativo</span>
            </span>
            <span style={{ display: 'inline-flex', alignItems: 'center', gap: '5px' }}>
              <svg width={18} height={10} viewBox="0 0 18 10" aria-hidden="true">
                <line
                  x1={1}
                  y1={5}
                  x2={17}
                  y2={5}
                  stroke={SVG_TOKENS.ok}
                  strokeWidth={2.6}
                />
              </svg>
              <span>Caminho atual</span>
            </span>
            <span style={{ display: 'inline-flex', alignItems: 'center', gap: '5px' }}>
              <svg width={18} height={10} viewBox="0 0 18 10" aria-hidden="true">
                <line
                  x1={1}
                  y1={5}
                  x2={17}
                  y2={5}
                  stroke={CHART_COLORS[1]}
                  strokeWidth={2.4}
                  strokeDasharray="4.5 2.5"
                />
              </svg>
              <span>Reversa / Corte (S → T)</span>
            </span>
            <span style={{ display: 'inline-flex', alignItems: 'center', gap: '5px' }}>
              <svg width={18} height={10} viewBox="0 0 18 10" aria-hidden="true">
                <line
                  x1={1}
                  y1={5}
                  x2={17}
                  y2={5}
                  stroke={CHART_COLORS[2]}
                  strokeWidth={2}
                  strokeDasharray="4 3"
                />
              </svg>
              <span>
                Arco residual (G<sub>f</sub>)
              </span>
            </span>
          </>
        }
        caption={
          snapshot.isOptimal
            ? `Partição ótima: nós em S (${formatNodeSet(snapshot.cutS, labelMap)}) com halo azul contínuo e nós em T (${formatNodeSet(snapshot.cutT, labelMap)}) com halo laranja tracejado. Toda aresta de S para T está saturada.`
            : 'Use “Anterior”, “Próximo caminho” ou clique em uma etapa do histórico abaixo para inspecionar cada aumento.'
        }
      >
        <FlowNetworkSvg
          trace={trace}
          snapshot={snapshot}
          showResidual={state.showResidual}
        />
      </VizPanel>

      {/* Histórico de Caminhos Aumentantes + Certificado de Cortes Mínimos */}
      <VizPanel
        title="Histórico de Caminhos Aumentantes (Edmonds–Karp)"
        subtitle={`Exibindo ${safeStep} de ${trace.maxStep} aumentos aplicados — clique em qualquer etapa para navegar`}
      >
        <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
          {appliedSteps.map((item) => {
            const isApplied = item.step <= safeStep;
            const isCurrent = item.step === safeStep;
            const pathText = item.pathNodes
              ? formatPath(item.pathNodes, labelMap)
              : '—';

            return (
              <button
                key={`step-${item.step}`}
                type="button"
                className="wlab-preset-btn"
                aria-current={isCurrent ? 'step' : undefined}
                onClick={() => handleStepChange(item.step)}
                style={{
                  minHeight: '44px',
                  width: '100%',
                  justifyContent: 'space-between',
                  flexWrap: 'wrap',
                  gap: '6px 12px',
                  padding: '8px 12px',
                  textAlign: 'left',
                  opacity: isApplied ? 1 : 0.65,
                  backgroundColor: isCurrent
                    ? 'var(--accent-soft)'
                    : 'var(--paper)',
                  borderColor: isCurrent
                    ? 'var(--accent)'
                    : item.usesReverseEdge && isApplied
                      ? CHART_COLORS[1]
                      : 'var(--line)',
                  borderLeftWidth: '3px',
                  borderLeftColor: isCurrent
                    ? 'var(--accent)'
                    : item.usesReverseEdge
                      ? CHART_COLORS[1]
                      : isApplied
                        ? 'var(--ok)'
                        : 'var(--border-strong)',
                  color: 'var(--ink)',
                }}
              >
                <span
                  style={{
                    display: 'inline-flex',
                    flexWrap: 'wrap',
                    alignItems: 'center',
                    gap: '6px 8px',
                    fontFamily: 'var(--font-mono)',
                    fontSize: '0.8rem',
                  }}
                >
                  <strong style={{ color: 'var(--accent)' }}>#{item.step}</strong>
                  <span>{pathText}</span>
                  {item.usesReverseEdge && (
                    <span
                      style={{
                        padding: '1px 7px',
                        borderRadius: 'var(--radius-pill)',
                        fontSize: '0.72rem',
                        fontWeight: 700,
                        backgroundColor: 'var(--warn-soft)',
                        color: CHART_COLORS[1],
                        border: `1px solid ${CHART_COLORS[1]}`,
                      }}
                    >
                      ↩ reversa
                    </span>
                  )}
                </span>
                <span
                  style={{
                    fontFamily: 'var(--font-mono)',
                    fontSize: '0.78rem',
                    fontVariantNumeric: 'tabular-nums',
                    color: 'var(--muted)',
                  }}
                >
                  {`Δ = +${item.bottleneck} · |f| = ${item.flowValue}`}
                </span>
              </button>
            );
          })}

          {snapshot.isOptimal && trace.allMinCuts.length > 1 && (
            <div
              style={{
                marginTop: '4px',
                paddingTop: '10px',
                borderTop: '1px solid var(--line)',
                display: 'flex',
                flexDirection: 'column',
                gap: '6px',
                fontSize: '0.8rem',
              }}
            >
              <strong style={{ color: 'var(--ink)' }}>
                Cortes mínimos distintos com c(S, T) = {trace.minCutCapacity} ({trace.allMinCuts.length} encontrados):
              </strong>
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: '8px' }}>
                {trace.allMinCuts.map((cutNodes, idx) => {
                  const cutInfo = computeCutCapacity(presetDef.network, cutNodes);
                  const edgesText = cutInfo.forwardEdgeIds
                    .map((edgeId) => {
                      const e = presetDef.network.edges.find((x) => x.id === edgeId);
                      if (!e) return edgeId;
                      return `${labelMap.get(e.from) ?? e.from}→${labelMap.get(e.to) ?? e.to}`;
                    })
                    .join(', ');
                  return (
                    <span
                      key={cutNodes.join('-')}
                      style={{
                        fontFamily: 'var(--font-mono)',
                        fontSize: '0.75rem',
                        padding: '4px 9px',
                        borderRadius: 'var(--radius-sm)',
                        backgroundColor: 'var(--surface)',
                        border: `1px solid ${CHART_COLORS[idx % CHART_COLORS.length]}`,
                        color: 'var(--ink)',
                      }}
                    >
                      {`S${idx + 1} = ${formatNodeSet(cutNodes, labelMap)} (arestas: ${edgesText}; c = ${cutInfo.capacity})`}
                    </span>
                  );
                })}
              </div>
            </div>
          )}
        </div>
      </VizPanel>
    </LabShell>
  );
}

export const maxflowMincutLabWidget: WidgetDefinition<MaxflowMincutLabProps> = {
  id: 'maxflow-mincut-lab',
  bookSlug: 'matematica-discreta',
  kind: 'interactive_lab',
  title: 'Redes de Fluxo, Grafo Residual e Corte Mínimo',
  propsSchema: maxflowMincutLabPropsSchema,
  defaultProps: DEFAULT_MAXFLOW_MINCUT_LAB_PROPS,
  Component: MaxflowMincutLab,
};

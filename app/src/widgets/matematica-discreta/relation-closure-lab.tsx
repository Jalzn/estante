import { type JSX, useId, useMemo } from 'react';
import { z } from 'zod';
import {
  CHART_COLORS,
  KpiCard,
  KpiStrip,
  type KpiTone,
  type LabPresetItem,
  LabShell,
  RegimeBanner,
  type RegimeTone,
  SVG_TOKENS,
  VizPanel,
  useSyncedProps,
} from '../_shared';
import type { WidgetDefinition } from '../types';

export const RELATION_CLOSURE_PRESET_IDS = [
  'equivalencia',
  'ordem-parcial',
  'quase-transitiva',
  'ciclo-dirigido',
] as const;

export type RelationClosurePresetId = (typeof RELATION_CLOSURE_PRESET_IDS)[number];

export const CLOSURE_MODE_IDS = [
  'none',
  'reflexive',
  'symmetric',
  'transitive',
] as const;

export type ClosureMode = (typeof CLOSURE_MODE_IDS)[number];

export const relationClosurePresetSchema = z.enum(RELATION_CLOSURE_PRESET_IDS);
export const closureModeSchema = z.enum(CLOSURE_MODE_IDS);

export const relationClosureLabPropsSchema = z
  .object({
    preset: relationClosurePresetSchema.optional(),
    showClosure: closureModeSchema.optional(),
  })
  .strict();

export type RelationClosureLabProps = z.infer<typeof relationClosureLabPropsSchema>;

export type RelationMatrix = boolean[][];

export type RelationClassification =
  | 'Equivalência'
  | 'Ordem Parcial'
  | 'Equivalência e Ordem'
  | 'Nenhuma';

export interface ReflexiveCounterexample {
  a: number;
  aLabel: string;
}

export interface BinaryCounterexample {
  a: number;
  b: number;
  aLabel: string;
  bLabel: string;
}

export interface TransitiveCounterexample {
  a: number;
  b: number;
  c: number;
  aLabel: string;
  bLabel: string;
  cLabel: string;
}

export interface RelationPropertiesAnalysis {
  reflexive: boolean;
  symmetric: boolean;
  antisymmetric: boolean;
  transitive: boolean;
  reflexiveCounterexample: ReflexiveCounterexample | null;
  symmetricCounterexample: BinaryCounterexample | null;
  antisymmetricCounterexample: BinaryCounterexample | null;
  transitiveCounterexample: TransitiveCounterexample | null;
  satisfiedCount: number;
  isEquivalence: boolean;
  isPartialOrder: boolean;
  classification: RelationClassification;
}

export interface RelationClosurePresetDefinition extends LabPresetItem {
  id: RelationClosurePresetId;
  domainLabels: readonly [string, string, string, string];
  layout: 'square' | 'diamond';
  description: string;
  pairs: readonly (readonly [number, number])[];
}

export interface ClosureModeOption {
  id: ClosureMode;
  label: string;
  shortLabel: string;
  symbol: string;
  title: string;
}

export interface RelationClosureLabState {
  preset: RelationClosurePresetId;
  showClosure: ClosureMode;
  baseMatrix: RelationMatrix;
  isEdited: boolean;
}

export const DEFAULT_RELATION_CLOSURE_LAB_PROPS: RelationClosureLabProps = {
  preset: 'quase-transitiva',
  showClosure: 'none',
};

export const CLOSURE_MODE_OPTIONS: readonly ClosureModeOption[] = [
  {
    id: 'none',
    label: 'Relação original',
    shortLabel: 'original',
    symbol: 'R',
    title: 'Exibe apenas os pares da relação original R sem adicionar arestas',
  },
  {
    id: 'reflexive',
    label: 'Fecho reflexivo',
    shortLabel: 'fecho reflexivo',
    symbol: 'Rʳ',
    title: 'Adiciona a diagonal Δ = {(a, a) : a ∈ A} para tornar a relação reflexiva',
  },
  {
    id: 'symmetric',
    label: 'Fecho simétrico',
    shortLabel: 'fecho simétrico',
    symbol: 'Rˢ',
    title: 'Adiciona a relação inversa R⁻¹ para tornar a relação simétrica',
  },
  {
    id: 'transitive',
    label: 'Fecho transitivo (Warshall)',
    shortLabel: 'fecho transitivo',
    symbol: 'R⁺',
    title: 'Executa o algoritmo de Warshall para incluir todos os caminhos dirigidos',
  },
] as const;

export const RELATION_CLOSURE_PRESETS: readonly RelationClosurePresetDefinition[] = [
  {
    id: 'equivalencia',
    label: 'Equivalência (Partição)',
    title: 'Congruência módulo 2 em {1, 2, 3, 4}: partição em {1, 3} e {2, 4}',
    domainLabels: ['1', '2', '3', '4'],
    layout: 'square',
    description: 'Congruência módulo 2 em A = {1, 2, 3, 4} (blocos {1, 3} e {2, 4})',
    pairs: [
      [0, 0],
      [1, 1],
      [2, 2],
      [3, 3],
      [0, 2],
      [2, 0],
      [1, 3],
      [3, 1],
    ],
  },
  {
    id: 'ordem-parcial',
    label: 'Ordem Parcial (Divisibilidade)',
    title: 'Divisibilidade a | b em {1, 2, 3, 6}: poset com 2 e 3 incomparáveis',
    domainLabels: ['1', '2', '3', '6'],
    layout: 'diamond',
    description: 'Divisibilidade (a | b) em A = {1, 2, 3, 6} com pares incomparáveis 2 e 3',
    pairs: [
      [0, 0],
      [0, 1],
      [0, 2],
      [0, 3],
      [1, 1],
      [1, 3],
      [2, 2],
      [2, 3],
      [3, 3],
    ],
  },
  {
    id: 'quase-transitiva',
    label: 'Quase Transitiva',
    title: 'Caminho 1 → 2 → 3 → 4 com laço (1,1): Warshall completa (1,3), (2,4) e (1,4)',
    domainLabels: ['1', '2', '3', '4'],
    layout: 'square',
    description: 'Arestas (1, 1), (1, 2), (2, 3), (3, 4) em A = {1, 2, 3, 4}',
    pairs: [
      [0, 0],
      [0, 1],
      [1, 2],
      [2, 3],
    ],
  },
  {
    id: 'ciclo-dirigido',
    label: 'Ciclo Dirigido',
    title: 'Ciclo 1 → 2 → 3 → 4 → 1: Warshall gera A × A e destrói a antissimetria',
    domainLabels: ['1', '2', '3', '4'],
    layout: 'square',
    description: 'Ciclo 1 → 2 → 3 → 4 → 1 em A = {1, 2, 3, 4}',
    pairs: [
      [0, 1],
      [1, 2],
      [2, 3],
      [3, 0],
    ],
  },
] as const;

export function cloneMatrix(matrix: RelationMatrix): RelationMatrix {
  return matrix.map((row) => [...row]);
}

export function matricesEqual(a: RelationMatrix, b: RelationMatrix): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i += 1) {
    if (a[i].length !== b[i].length) return false;
    for (let j = 0; j < a[i].length; j += 1) {
      if (a[i][j] !== b[i][j]) return false;
    }
  }
  return true;
}

export function buildMatrixFromPairs(
  size: number,
  pairs: readonly (readonly [number, number])[],
): RelationMatrix {
  const matrix: RelationMatrix = Array.from({ length: size }, () =>
    Array.from({ length: size }, () => false),
  );
  for (const [i, j] of pairs) {
    if (i >= 0 && i < size && j >= 0 && j < size) {
      matrix[i][j] = true;
    }
  }
  return matrix;
}

export function getPresetConfig(
  id: RelationClosurePresetId,
): RelationClosurePresetDefinition {
  return (
    RELATION_CLOSURE_PRESETS.find((item) => item.id === id) ??
    RELATION_CLOSURE_PRESETS[2]
  );
}

export function getPresetMatrix(id: RelationClosurePresetId): RelationMatrix {
  const preset = getPresetConfig(id);
  return buildMatrixFromPairs(preset.domainLabels.length, preset.pairs);
}

export function getClosureModeOption(mode: ClosureMode): ClosureModeOption {
  return (
    CLOSURE_MODE_OPTIONS.find((item) => item.id === mode) ?? CLOSURE_MODE_OPTIONS[0]
  );
}

export function resolveInitialState(
  props: RelationClosureLabProps,
): RelationClosureLabState {
  const preset: RelationClosurePresetId =
    props.preset ?? DEFAULT_RELATION_CLOSURE_LAB_PROPS.preset ?? 'quase-transitiva';
  const showClosure: ClosureMode =
    props.showClosure ?? DEFAULT_RELATION_CLOSURE_LAB_PROPS.showClosure ?? 'none';

  return {
    preset,
    showClosure,
    baseMatrix: getPresetMatrix(preset),
    isEdited: false,
  };
}

export function statesEqual(
  a: RelationClosureLabState,
  b: RelationClosureLabState,
): boolean {
  return (
    a.preset === b.preset &&
    a.showClosure === b.showClosure &&
    a.isEdited === b.isEdited &&
    matricesEqual(a.baseMatrix, b.baseMatrix)
  );
}

/**
 * Fecho reflexivo: R ∪ Δ_A (adiciona todos os laços (i, i)).
 */
export function computeReflexiveClosure(matrix: RelationMatrix): RelationMatrix {
  const result = cloneMatrix(matrix);
  const n = result.length;
  for (let i = 0; i < n; i += 1) {
    result[i][i] = true;
  }
  return result;
}

/**
 * Fecho simétrico: R ∪ R⁻¹ (se (i, j) ∈ R, garante (j, i) ∈ Rˢ).
 */
export function computeSymmetricClosure(matrix: RelationMatrix): RelationMatrix {
  const result = cloneMatrix(matrix);
  const n = result.length;
  for (let i = 0; i < n; i += 1) {
    for (let j = 0; j < n; j += 1) {
      if (result[i][j]) {
        result[j][i] = true;
      }
    }
  }
  return result;
}

/**
 * Fecho transitivo via algoritmo de Warshall em O(n³):
 * W[i][j] = W[i][j] ∨ (W[i][k] ∧ W[k][j]).
 */
export function computeTransitiveClosure(matrix: RelationMatrix): RelationMatrix {
  const result = cloneMatrix(matrix);
  const n = result.length;
  for (let k = 0; k < n; k += 1) {
    for (let i = 0; i < n; i += 1) {
      if (!result[i][k]) continue;
      for (let j = 0; j < n; j += 1) {
        if (result[k][j]) {
          result[i][j] = true;
        }
      }
    }
  }
  return result;
}

export function computeClosure(
  matrix: RelationMatrix,
  mode: ClosureMode,
): RelationMatrix {
  switch (mode) {
    case 'none':
      return cloneMatrix(matrix);
    case 'reflexive':
      return computeReflexiveClosure(matrix);
    case 'symmetric':
      return computeSymmetricClosure(matrix);
    case 'transitive':
      return computeTransitiveClosure(matrix);
  }
}

export function countPairs(matrix: RelationMatrix): number {
  let count = 0;
  for (let i = 0; i < matrix.length; i += 1) {
    for (let j = 0; j < matrix[i].length; j += 1) {
      if (matrix[i][j]) count += 1;
    }
  }
  return count;
}

export function getAddedClosurePairs(
  base: RelationMatrix,
  closed: RelationMatrix,
): Array<[number, number]> {
  const added: Array<[number, number]> = [];
  for (let i = 0; i < closed.length; i += 1) {
    for (let j = 0; j < closed[i].length; j += 1) {
      if (closed[i][j] && !base[i][j]) {
        added.push([i, j]);
      }
    }
  }
  return added;
}

function defaultLabels(size: number): string[] {
  return Array.from({ length: size }, (_, idx) => String(idx + 1));
}

/**
 * Analisa reflexividade, simetria, antissimetria e transitividade de uma relação,
 * retornando o primeiro contraexemplo em ordem lexicográfica para cada propriedade violada.
 */
export function analyzeRelationProperties(
  matrix: RelationMatrix,
  labels?: readonly string[],
): RelationPropertiesAnalysis {
  const n = matrix.length;
  const names = labels && labels.length === n ? labels : defaultLabels(n);

  let reflexiveCounterexample: ReflexiveCounterexample | null = null;
  for (let i = 0; i < n; i += 1) {
    if (!matrix[i][i]) {
      reflexiveCounterexample = { a: i, aLabel: names[i] };
      break;
    }
  }

  let symmetricCounterexample: BinaryCounterexample | null = null;
  for (let i = 0; i < n && !symmetricCounterexample; i += 1) {
    for (let j = 0; j < n; j += 1) {
      if (matrix[i][j] && !matrix[j][i]) {
        symmetricCounterexample = {
          a: i,
          b: j,
          aLabel: names[i],
          bLabel: names[j],
        };
        break;
      }
    }
  }

  let antisymmetricCounterexample: BinaryCounterexample | null = null;
  for (let i = 0; i < n && !antisymmetricCounterexample; i += 1) {
    for (let j = i + 1; j < n; j += 1) {
      if (matrix[i][j] && matrix[j][i]) {
        antisymmetricCounterexample = {
          a: i,
          b: j,
          aLabel: names[i],
          bLabel: names[j],
        };
        break;
      }
    }
  }

  let transitiveCounterexample: TransitiveCounterexample | null = null;
  for (let i = 0; i < n && !transitiveCounterexample; i += 1) {
    for (let j = 0; j < n && !transitiveCounterexample; j += 1) {
      if (!matrix[i][j]) continue;
      for (let k = 0; k < n; k += 1) {
        if (matrix[j][k] && !matrix[i][k]) {
          transitiveCounterexample = {
            a: i,
            b: j,
            c: k,
            aLabel: names[i],
            bLabel: names[j],
            cLabel: names[k],
          };
          break;
        }
      }
    }
  }

  const reflexive = reflexiveCounterexample === null;
  const symmetric = symmetricCounterexample === null;
  const antisymmetric = antisymmetricCounterexample === null;
  const transitive = transitiveCounterexample === null;

  const satisfiedCount =
    Number(reflexive) +
    Number(symmetric) +
    Number(antisymmetric) +
    Number(transitive);

  const isEquivalence = reflexive && symmetric && transitive;
  const isPartialOrder = reflexive && antisymmetric && transitive;

  let classification: RelationClassification = 'Nenhuma';
  if (isEquivalence && isPartialOrder) {
    classification = 'Equivalência e Ordem';
  } else if (isEquivalence) {
    classification = 'Equivalência';
  } else if (isPartialOrder) {
    classification = 'Ordem Parcial';
  }

  return {
    reflexive,
    symmetric,
    antisymmetric,
    transitive,
    reflexiveCounterexample,
    symmetricCounterexample,
    antisymmetricCounterexample,
    transitiveCounterexample,
    satisfiedCount,
    isEquivalence,
    isPartialOrder,
    classification,
  };
}

/**
 * Calcula a partição em classes de equivalência quando a relação é de equivalência.
 * Retorna lista vazia se a relação não for de equivalência.
 */
export function computeEquivalenceClasses(
  matrix: RelationMatrix,
  labels?: readonly string[],
): string[][] {
  const analysis = analyzeRelationProperties(matrix, labels);
  if (!analysis.isEquivalence) {
    return [];
  }

  const n = matrix.length;
  const names = labels && labels.length === n ? labels : defaultLabels(n);
  const visited = Array.from({ length: n }, () => false);
  const classes: string[][] = [];

  for (let i = 0; i < n; i += 1) {
    if (visited[i]) continue;
    const eqClass: string[] = [];
    for (let j = 0; j < n; j += 1) {
      if (matrix[i][j]) {
        visited[j] = true;
        eqClass.push(names[j]);
      }
    }
    classes.push(eqClass);
  }

  return classes;
}

/**
 * Retorna os pares não ordenados {a, b} incomparáveis em uma relação (nem aRb nem bRa).
 */
export function computeIncomparablePairs(
  matrix: RelationMatrix,
  labels?: readonly string[],
): Array<[string, string]> {
  const n = matrix.length;
  const names = labels && labels.length === n ? labels : defaultLabels(n);
  const pairs: Array<[string, string]> = [];

  for (let i = 0; i < n; i += 1) {
    for (let j = i + 1; j < n; j += 1) {
      if (!matrix[i][j] && !matrix[j][i]) {
        pairs.push([names[i], names[j]]);
      }
    }
  }

  return pairs;
}

/**
 * Retorna as arestas de cobertura (Diagrama de Hasse) de uma ordem parcial:
 * pares (i, j) com i ≠ j, M[i][j] = true e nenhum k intermediário distinto com M[i][k] ∧ M[k][j].
 */
export function computeHasseCoverEdges(
  matrix: RelationMatrix,
): Array<[number, number]> {
  const analysis = analyzeRelationProperties(matrix);
  if (!analysis.isPartialOrder) {
    return [];
  }

  const n = matrix.length;
  const covers: Array<[number, number]> = [];

  for (let i = 0; i < n; i += 1) {
    for (let j = 0; j < n; j += 1) {
      if (i === j || !matrix[i][j]) continue;
      let hasIntermediate = false;
      for (let k = 0; k < n; k += 1) {
        if (k !== i && k !== j && matrix[i][k] && matrix[k][j]) {
          hasIntermediate = true;
          break;
        }
      }
      if (!hasIntermediate) {
        covers.push([i, j]);
      }
    }
  }

  return covers;
}

export interface RelationClosureAnalysis {
  presetDef: RelationClosurePresetDefinition;
  closureOption: ClosureModeOption;
  domainLabels: readonly [string, string, string, string];
  baseMatrix: RelationMatrix;
  activeMatrix: RelationMatrix;
  basePairCount: number;
  activePairCount: number;
  totalPossiblePairs: number;
  addedPairs: Array<[number, number]>;
  baseProperties: RelationPropertiesAnalysis;
  activeProperties: RelationPropertiesAnalysis;
  equivalenceClasses: string[][];
  incomparablePairs: Array<[string, string]>;
  hasseCoverEdges: Array<[number, number]>;
  regime: {
    tone: RegimeTone;
    tag: string;
    text: string;
    meta: string;
  };
}

function formatPairList(
  pairs: readonly (readonly [number, number])[],
  labels: readonly string[],
  maxVisible = 6,
): string {
  const shown = pairs
    .slice(0, maxVisible)
    .map(([i, j]) => `(${labels[i]}, ${labels[j]})`)
    .join(', ');
  if (pairs.length > maxVisible) {
    return `${shown} e mais ${pairs.length - maxVisible}`;
  }
  return shown;
}

export function analyzeRelationClosureState(
  state: RelationClosureLabState,
): RelationClosureAnalysis {
  const presetDef = getPresetConfig(state.preset);
  const closureOption = getClosureModeOption(state.showClosure);
  const domainLabels = presetDef.domainLabels;
  const activeMatrix = computeClosure(state.baseMatrix, state.showClosure);

  const basePairCount = countPairs(state.baseMatrix);
  const activePairCount = countPairs(activeMatrix);
  const totalPossiblePairs = domainLabels.length * domainLabels.length;
  const addedPairs = getAddedClosurePairs(state.baseMatrix, activeMatrix);

  const baseProperties = analyzeRelationProperties(state.baseMatrix, domainLabels);
  const activeProperties = analyzeRelationProperties(activeMatrix, domainLabels);

  const equivalenceClasses = computeEquivalenceClasses(activeMatrix, domainLabels);
  const incomparablePairs = activeProperties.isPartialOrder
    ? computeIncomparablePairs(activeMatrix, domainLabels)
    : [];
  const hasseCoverEdges = activeProperties.isPartialOrder
    ? computeHasseCoverEdges(activeMatrix)
    : [];

  const relSym = closureOption.symbol;
  const domainText = `{${domainLabels.join(', ')}}`;
  const antisymmetryBroken =
    state.showClosure !== 'none' &&
    baseProperties.antisymmetric &&
    !activeProperties.antisymmetric;

  let regime: RelationClosureAnalysis['regime'];

  if (antisymmetryBroken && activePairCount === totalPossiblePairs) {
    regime = {
      tone: 'warn',
      tag: 'Antissimetria destruída · A × A',
      text: `O ${closureOption.shortLabel} adicionou ${addedPairs.length} pares e gerou o grafo completo A × A (${totalPossiblePairs} pares), destruindo a antissimetria e colapsando A em 1 única classe de equivalência.`,
      meta: `${relSym}: ${activePairCount}/16 pares · +${addedPairs.length} no fecho`,
    };
  } else if (antisymmetryBroken) {
    const ce = activeProperties.antisymmetricCounterexample;
    regime = {
      tone: 'warn',
      tag: 'Antissimetria quebrada pelo fecho',
      text: `O ${closureOption.shortLabel} adicionou ${addedPairs.length} ${
        addedPairs.length === 1 ? 'par' : 'pares'
      } e introduziu ciclo simétrico${
        ce ? ` entre ${ce.aLabel} e ${ce.bLabel}` : ''
      }, violando a antissimetria.`,
      meta: `${relSym}: ${activePairCount}/16 pares · +${addedPairs.length} no fecho`,
    };
  } else if (state.showClosure !== 'none' && addedPairs.length > 0) {
    const pairsPreview = formatPairList(addedPairs, domainLabels, 5);
    const preservedNote =
      state.showClosure === 'transitive' && activeProperties.antisymmetric
        ? ' e preservou a antissimetria'
        : activeProperties.isEquivalence
          ? `, formando relação de equivalência com ${equivalenceClasses.length} ${
              equivalenceClasses.length === 1 ? 'classe' : 'classes'
            }`
          : activeProperties.isPartialOrder
            ? ', formando uma ordem parcial'
            : '';
    const goalProperty =
      state.showClosure === 'reflexive'
        ? 'a reflexividade'
        : state.showClosure === 'symmetric'
          ? 'a simetria'
          : 'a transitividade';
    regime = {
      tone: activeProperties.isEquivalence || activeProperties.isPartialOrder ? 'ok' : 'accent',
      tag: `${closureOption.label} · +${addedPairs.length} ${
        addedPairs.length === 1 ? 'par' : 'pares'
      }`,
      text: `${
        state.showClosure === 'transitive'
          ? 'O fecho transitivo de Warshall'
          : `O ${closureOption.shortLabel}`
      } adicionou ${addedPairs.length} ${
        addedPairs.length === 1 ? 'par' : 'pares'
      } (${pairsPreview}), restaurando ${goalProperty}${preservedNote}.`,
      meta: `${relSym}: ${activePairCount}/16 pares · +${addedPairs.length} adicionados`,
    };
  } else if (state.showClosure !== 'none' && addedPairs.length === 0) {
    const alreadyProp =
      state.showClosure === 'reflexive'
        ? 'reflexiva'
        : state.showClosure === 'symmetric'
          ? 'simétrica'
          : 'transitiva';
    regime = {
      tone: 'ok',
      tag: `Já ${alreadyProp} · +0 pares`,
      text: `A relação já é ${alreadyProp}: o ${closureOption.shortLabel} coincide integralmente com R (${relSym} = R) sem adicionar nenhuma aresta.`,
      meta: `${relSym} = R · ${activePairCount}/16 pares`,
    };
  } else if (activeProperties.isEquivalence && activeProperties.isPartialOrder) {
    regime = {
      tone: 'ok',
      tag: 'Identidade · Equivalência e Ordem',
      text: `Relação identidade sobre A = ${domainText}: é simultaneamente relação de equivalência (${equivalenceClasses.length} classes unitárias) e ordem parcial.`,
      meta: `4/4 propriedades · ${activePairCount}/16 pares`,
    };
  } else if (activeProperties.isEquivalence) {
    const blocksText = equivalenceClasses.map((cls) => `{${cls.join(', ')}}`).join(' e ');
    regime = {
      tone: 'ok',
      tag: 'Relação de equivalência',
      text: `Relação de equivalência — particiona A = ${domainText} em ${equivalenceClasses.length} ${
        equivalenceClasses.length === 1 ? 'classe disjunta' : 'classes disjuntas'
      }: ${blocksText}.`,
      meta: `${equivalenceClasses.length} ${
        equivalenceClasses.length === 1 ? 'bloco' : 'blocos'
      } · ${activePairCount}/16 pares`,
    };
  } else if (activeProperties.isPartialOrder) {
    const incompText =
      incomparablePairs.length > 0
        ? `com ${
            incomparablePairs.length === 1 ? 'par incomparável' : 'pares incomparáveis'
          } ${incomparablePairs.map(([a, b]) => `{${a}, ${b}}`).join(', ')}`
        : 'sem pares incomparáveis (ordem total)';
    regime = {
      tone: 'ok',
      tag: 'Ordem parcial (poset)',
      text: `Ordem parcial sobre A = ${domainText} — reflexiva, antissimétrica e transitiva, ${incompText}.`,
      meta: `${hasseCoverEdges.length} arestas de Hasse · ${activePairCount}/16 pares`,
    };
  } else if (activeProperties.transitiveCounterexample) {
    const ce = activeProperties.transitiveCounterexample;
    regime = {
      tone: 'warn',
      tag: 'Não transitiva · Contraexemplo ativo',
      text: `Falha na transitividade: (${ce.aLabel}, ${ce.bLabel}) ∈ R e (${ce.bLabel}, ${ce.cLabel}) ∈ R, mas (${ce.aLabel}, ${ce.cLabel}) ∉ R. Ative “Fecho transitivo (Warshall)” para observar o fechamento.`,
      meta: `|R| = ${activePairCount}/16 · ${activeProperties.satisfiedCount}/4 propriedades`,
    };
  } else if (activeProperties.reflexiveCounterexample) {
    const ce = activeProperties.reflexiveCounterexample;
    regime = {
      tone: 'info',
      tag: 'Não reflexiva · Falta laço',
      text: `A relação é transitiva, mas falha na reflexividade: (${ce.aLabel}, ${ce.aLabel}) ∉ R. Teste “Fecho reflexivo” ou clique na diagonal principal da matriz.`,
      meta: `|R| = ${activePairCount}/16 · ${activeProperties.satisfiedCount}/4 propriedades`,
    };
  } else {
    regime = {
      tone: 'info',
      tag: 'Relação geral · Nem equivalência nem ordem',
      text: `A relação é reflexiva e transitiva (pré-ordem), mas não é simétrica nem antissimétrica. Inspecione os contraexemplos ao lado ou edite pares na matriz.`,
      meta: `|R| = ${activePairCount}/16 · ${activeProperties.satisfiedCount}/4 propriedades`,
    };
  }

  return {
    presetDef,
    closureOption,
    domainLabels,
    baseMatrix: state.baseMatrix,
    activeMatrix,
    basePairCount,
    activePairCount,
    totalPossiblePairs,
    addedPairs,
    baseProperties,
    activeProperties,
    equivalenceClasses,
    incomparablePairs,
    hasseCoverEdges,
    regime,
  };
}

interface NodePosition {
  x: number;
  y: number;
  loopAngleRad: number;
}

const NODE_RADIUS = 20;

const SQUARE_POSITIONS: readonly NodePosition[] = [
  { x: 105, y: 88, loopAngleRad: (-3 * Math.PI) / 4 },
  { x: 255, y: 88, loopAngleRad: -Math.PI / 4 },
  { x: 255, y: 212, loopAngleRad: Math.PI / 4 },
  { x: 105, y: 212, loopAngleRad: (3 * Math.PI) / 4 },
];

const DIAMOND_POSITIONS: readonly NodePosition[] = [
  { x: 180, y: 240, loopAngleRad: Math.PI / 2 }, // 1 (mínimo embaixo)
  { x: 88, y: 150, loopAngleRad: Math.PI }, // 2 (esquerda)
  { x: 272, y: 150, loopAngleRad: 0 }, // 3 (direita)
  { x: 180, y: 60, loopAngleRad: -Math.PI / 2 }, // 6 (máximo no topo)
];

function buildSelfLoopPath(pos: NodePosition): string {
  const theta = pos.loopAngleRad;
  const spread = 0.56;
  const ctrlSpread = 0.85;
  const startR = NODE_RADIUS + 1.5;
  const endR = NODE_RADIUS + 6.5;
  const ctrlR = 57;

  const x1 = pos.x + startR * Math.cos(theta - spread);
  const y1 = pos.y + startR * Math.sin(theta - spread);
  const x2 = pos.x + endR * Math.cos(theta + spread);
  const y2 = pos.y + endR * Math.sin(theta + spread);

  const c1x = pos.x + ctrlR * Math.cos(theta - ctrlSpread);
  const c1y = pos.y + ctrlR * Math.sin(theta - ctrlSpread);
  const c2x = pos.x + ctrlR * Math.cos(theta + ctrlSpread);
  const c2y = pos.y + ctrlR * Math.sin(theta + ctrlSpread);

  return `M ${x1.toFixed(1)} ${y1.toFixed(1)} C ${c1x.toFixed(1)} ${c1y.toFixed(1)}, ${c2x.toFixed(1)} ${c2y.toFixed(1)}, ${x2.toFixed(1)} ${y2.toFixed(1)}`;
}

function buildDirectedEdgePath(
  from: NodePosition,
  to: NodePosition,
  curved: boolean,
): string {
  const dx = to.x - from.x;
  const dy = to.y - from.y;
  const dist = Math.hypot(dx, dy) || 1;
  const ux = dx / dist;
  const uy = dy / dist;

  if (!curved) {
    const startOffset = NODE_RADIUS + 2;
    const endOffset = NODE_RADIUS + 7;
    const x1 = from.x + ux * startOffset;
    const y1 = from.y + uy * startOffset;
    const x2 = to.x - ux * endOffset;
    const y2 = to.y - uy * endOffset;
    return `M ${x1.toFixed(1)} ${y1.toFixed(1)} L ${x2.toFixed(1)} ${y2.toFixed(1)}`;
  }

  // Curva quadrática deslocada à direita da direção i -> j para separar (i, j) e (j, i)
  const px = -uy;
  const py = ux;
  const offset = 24;
  const cx = (from.x + to.x) / 2 + px * offset;
  const cy = (from.y + to.y) / 2 + py * offset;

  const sdx = cx - from.x;
  const sdy = cy - from.y;
  const sDist = Math.hypot(sdx, sdy) || 1;
  const x1 = from.x + (sdx / sDist) * (NODE_RADIUS + 2);
  const y1 = from.y + (sdy / sDist) * (NODE_RADIUS + 2);

  const edx = to.x - cx;
  const edy = to.y - cy;
  const eDist = Math.hypot(edx, edy) || 1;
  const x2 = to.x - (edx / eDist) * (NODE_RADIUS + 7);
  const y2 = to.y - (edy / eDist) * (NODE_RADIUS + 7);

  return `M ${x1.toFixed(1)} ${y1.toFixed(1)} Q ${cx.toFixed(1)} ${cy.toFixed(1)} ${x2.toFixed(1)} ${y2.toFixed(1)}`;
}

function RelationDigraphSvg({
  domainLabels,
  layout,
  baseMatrix,
  activeMatrix,
  equivalenceClasses,
  closureLabel,
}: {
  domainLabels: readonly [string, string, string, string];
  layout: 'square' | 'diamond';
  baseMatrix: RelationMatrix;
  activeMatrix: RelationMatrix;
  equivalenceClasses: readonly string[][];
  closureLabel: string;
}): JSX.Element {
  const uid = useId().replace(/:/g, '');
  const arrowOrigId = `${uid}-arrow-orig`;
  const arrowAddedId = `${uid}-arrow-added`;

  const positions = layout === 'diamond' ? DIAMOND_POSITIONS : SQUARE_POSITIONS;

  // Mapeia índice do nó para índice da classe de equivalência (quando houver)
  const classIndexByNode = useMemo(() => {
    const map = new Map<number, number>();
    equivalenceClasses.forEach((cls, clsIdx) => {
      cls.forEach((label) => {
        const nodeIdx = domainLabels.indexOf(label);
        if (nodeIdx >= 0) {
          map.set(nodeIdx, clsIdx);
        }
      });
    });
    return map;
  }, [domainLabels, equivalenceClasses]);

  const edges = useMemo(() => {
    const list: Array<{
      i: number;
      j: number;
      isAdded: boolean;
      isSelfLoop: boolean;
      path: string;
    }> = [];

    const n = activeMatrix.length;
    for (let i = 0; i < n; i += 1) {
      for (let j = 0; j < n; j += 1) {
        if (!activeMatrix[i][j]) continue;
        const isAdded = !baseMatrix[i][j];
        if (i === j) {
          list.push({
            i,
            j,
            isAdded,
            isSelfLoop: true,
            path: buildSelfLoopPath(positions[i]),
          });
        } else {
          const hasReverse = Boolean(activeMatrix[j][i]);
          list.push({
            i,
            j,
            isAdded,
            isSelfLoop: false,
            path: buildDirectedEdgePath(positions[i], positions[j], hasReverse),
          });
        }
      }
    }

    // Desenha arestas originais primeiro e as adicionadas pelo fecho por cima para nitidez
    return list.sort((a, b) => Number(a.isAdded) - Number(b.isAdded));
  }, [activeMatrix, baseMatrix, positions]);

  const origCount = edges.filter((e) => !e.isAdded).length;
  const addedCount = edges.filter((e) => e.isAdded).length;

  return (
    <svg
      viewBox="0 0 360 300"
      className="wlab-viz-svg"
      role="img"
      aria-label={`Dígrafo da relação sobre {${domainLabels.join(', ')}} (${closureLabel}): ${origCount} arestas originais e ${addedCount} adicionadas pelo fecho`}
    >
      <defs>
        <marker
          id={arrowOrigId}
          viewBox="0 0 10 10"
          refX="8"
          refY="5"
          markerWidth="6.5"
          markerHeight="6.5"
          orient="auto-start-reverse"
        >
          <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill={CHART_COLORS[0]} />
        </marker>
        <marker
          id={arrowAddedId}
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

      {/* Guia sutil de fundo indicando orientação em ordem parcial */}
      {layout === 'diamond' && (
        <text
          x={14}
          y={20}
          fill={SVG_TOKENS.muted}
          fontSize={10}
          fontFamily={SVG_TOKENS.fontSans}
        >
          ↑ direção de a | b
        </text>
      )}

      {/* Arestas dirigidas e laços reflexivos */}
      <g>
        {edges.map((edge) => (
          <path
            key={`${edge.i}-${edge.j}`}
            d={edge.path}
            fill="none"
            stroke={edge.isAdded ? CHART_COLORS[1] : CHART_COLORS[0]}
            strokeWidth={edge.isAdded ? 2.25 : 2.05}
            strokeDasharray={edge.isAdded ? '6 3.5' : undefined}
            strokeLinecap="round"
            markerEnd={`url(#${edge.isAdded ? arrowAddedId : arrowOrigId})`}
          />
        ))}
      </g>

      {/* Vértices do domínio A */}
      <g>
        {domainLabels.map((label, idx) => {
          const pos = positions[idx];
          const clsIdx = classIndexByNode.get(idx);
          const hasEqClass = clsIdx !== undefined && equivalenceClasses.length > 0;
          const ringColor = hasEqClass
            ? CHART_COLORS[clsIdx % CHART_COLORS.length]
            : SVG_TOKENS.accent;

          return (
            <g key={label}>
              {hasEqClass && (
                <circle
                  cx={pos.x}
                  cy={pos.y}
                  r={NODE_RADIUS + 4.5}
                  fill="none"
                  stroke={ringColor}
                  strokeWidth={1.6}
                  strokeDasharray={clsIdx % 2 === 1 ? '3 2.5' : undefined}
                  opacity={0.7}
                />
              )}
              <circle
                cx={pos.x}
                cy={pos.y}
                r={NODE_RADIUS}
                fill={SVG_TOKENS.surfaceElevated}
                stroke={hasEqClass ? ringColor : SVG_TOKENS.borderStrong}
                strokeWidth={2}
              />
              <text
                x={pos.x}
                y={pos.y + 5}
                textAnchor="middle"
                fill={SVG_TOKENS.ink}
                fontSize={14}
                fontWeight={700}
                fontFamily={SVG_TOKENS.fontMono}
              >
                {label}
              </text>
            </g>
          );
        })}
      </g>
    </svg>
  );
}

interface PropertyRowItem {
  name: string;
  holds: boolean;
  detail: string;
}

function RelationClosureLab(props: RelationClosureLabProps): JSX.Element {
  const initialState = useMemo(() => resolveInitialState(props), [props]);
  const [state, setState, resetState] =
    useSyncedProps<RelationClosureLabState>(initialState);

  const analysis = useMemo(() => analyzeRelationClosureState(state), [state]);
  const isDefaultState = useMemo(
    () => statesEqual(state, initialState),
    [state, initialState],
  );

  const handleSelectPreset = (presetId: string) => {
    const parsed = relationClosurePresetSchema.safeParse(presetId);
    if (!parsed.success) return;
    setState((prev) => ({
      preset: parsed.data,
      showClosure: prev.showClosure,
      baseMatrix: getPresetMatrix(parsed.data),
      isEdited: false,
    }));
  };

  const handleSelectClosure = (mode: ClosureMode) => {
    setState((prev) => ({
      ...prev,
      showClosure: mode,
    }));
  };

  const handleToggleCell = (row: number, col: number) => {
    setState((prev) => {
      const nextBase = cloneMatrix(prev.baseMatrix);
      nextBase[row][col] = !nextBase[row][col];
      const presetMat = getPresetMatrix(prev.preset);
      return {
        ...prev,
        baseMatrix: nextBase,
        isEdited: !matricesEqual(nextBase, presetMat),
      };
    });
  };

  const relSym = analysis.closureOption.symbol;
  const propsSummaryCompact = `R${analysis.activeProperties.reflexive ? '✓' : '✗'} S${
    analysis.activeProperties.symmetric ? '✓' : '✗'
  } A${analysis.activeProperties.antisymmetric ? '✓' : '✗'} T${
    analysis.activeProperties.transitive ? '✓' : '✗'
  }`;

  const classificationTone: KpiTone =
    analysis.activeProperties.classification === 'Nenhuma' ? 'warn' : 'ok';

  const classificationSublabel = useMemo(() => {
    if (analysis.activeProperties.isEquivalence && analysis.activeProperties.isPartialOrder) {
      return 'identidade (4 blocos)';
    }
    if (analysis.activeProperties.isEquivalence) {
      const count = analysis.equivalenceClasses.length;
      return `${count} ${count === 1 ? 'classe' : 'classes'} na partição`;
    }
    if (analysis.activeProperties.isPartialOrder) {
      const inc = analysis.incomparablePairs.length;
      return inc === 0
        ? 'ordem total (0 incomp.)'
        : `${inc} ${inc === 1 ? 'par incomparável' : 'pares incomparáveis'}`;
    }
    const missing: string[] = [];
    if (!analysis.activeProperties.reflexive) missing.push('R');
    if (!analysis.activeProperties.transitive) missing.push('T');
    if (!analysis.activeProperties.symmetric && !analysis.activeProperties.antisymmetric) {
      missing.push('S/A');
    }
    return missing.length > 0 ? `falha em ${missing.join(', ')}` : 'sem classificação';
  }, [analysis]);

  const propertyRows: PropertyRowItem[] = useMemo(() => {
    const p = analysis.activeProperties;
    return [
      {
        name: 'Reflexiva',
        holds: p.reflexive,
        detail: p.reflexive
          ? `∀a ∈ A, (a, a) ∈ ${relSym}`
          : `(${p.reflexiveCounterexample?.aLabel}, ${p.reflexiveCounterexample?.aLabel}) ∉ ${relSym}`,
      },
      {
        name: 'Simétrica',
        holds: p.symmetric,
        detail: p.symmetric
          ? `∀a, b: (a, b) ∈ ${relSym} ⇒ (b, a) ∈ ${relSym}`
          : `(${p.symmetricCounterexample?.aLabel}, ${p.symmetricCounterexample?.bLabel}) ∈ ${relSym}, mas (${p.symmetricCounterexample?.bLabel}, ${p.symmetricCounterexample?.aLabel}) ∉ ${relSym}`,
      },
      {
        name: 'Antissimétrica',
        holds: p.antisymmetric,
        detail: p.antisymmetric
          ? `sem par distinto recíproco em ${relSym}`
          : `(${p.antisymmetricCounterexample?.aLabel}, ${p.antisymmetricCounterexample?.bLabel}) e (${p.antisymmetricCounterexample?.bLabel}, ${p.antisymmetricCounterexample?.aLabel}) ∈ ${relSym}`,
      },
      {
        name: 'Transitiva',
        holds: p.transitive,
        detail: p.transitive
          ? `∀a, b, c: (a, b), (b, c) ∈ ${relSym} ⇒ (a, c) ∈ ${relSym}`
          : `(${p.transitiveCounterexample?.aLabel}, ${p.transitiveCounterexample?.bLabel}), (${p.transitiveCounterexample?.bLabel}, ${p.transitiveCounterexample?.cLabel}) ∈ ${relSym}, mas (${p.transitiveCounterexample?.aLabel}, ${p.transitiveCounterexample?.cLabel}) ∉ ${relSym}`,
      },
    ];
  }, [analysis.activeProperties, relSym]);

  return (
    <LabShell
      ariaLabel="Laboratório interativo de relações binárias, matriz booleana, propriedades e fechos de Warshall"
      title="Relações Binárias, Propriedades e Fechos (Warshall)"
      subtitle={`${analysis.presetDef.description}${
        state.isEdited ? ' · relação editada manualmente' : ''
      }`}
      presets={RELATION_CLOSURE_PRESETS}
      activePresetId={state.isEdited ? null : state.preset}
      onSelectPreset={handleSelectPreset}
      onReset={resetState}
      resetLabel="Restaurar padrão"
      resetDisabled={isDefaultState}
      footer={
        <>
          Dica experimental: em <strong>Quase Transitiva</strong>, ative{' '}
          <strong>Fecho transitivo (Warshall)</strong> para ver o algoritmo preencher exatamente{' '}
          <code>(1, 3)</code>, <code>(2, 4)</code> e <code>(1, 4)</code>; em seguida teste{' '}
          <strong>Ciclo Dirigido</strong> para observar o colapso em <code>A × A</code> que
          destrói a antissimetria, ou clique em qualquer célula de <strong>M<sub>R</sub></strong>{' '}
          para editar pares livremente.
        </>
      }
    >
      {/* Controles de modo de fecho (4 botões acessíveis com minHeight >= 44px) */}
      <div
        role="group"
        aria-label="Modo de visualização do fecho da relação"
        style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fit, minmax(min(100%, 155px), 1fr))',
          gap: '8px',
          paddingBottom: '12px',
          borderBottom: '1px solid var(--line)',
        }}
      >
        {CLOSURE_MODE_OPTIONS.map((option) => {
          const isActive = state.showClosure === option.id;
          return (
            <button
              key={option.id}
              type="button"
              className="wlab-preset-btn"
              aria-pressed={isActive}
              title={option.title}
              onClick={() => handleSelectClosure(option.id)}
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

      {/* Banner semântico de diagnóstico */}
      <RegimeBanner
        tone={analysis.regime.tone}
        tag={analysis.regime.tag}
        meta={analysis.regime.meta}
      >
        {analysis.regime.text}
      </RegimeBanner>

      {/* KpiStrip SEM prop columns fixa: colapsa naturalmente em 2×2 no mobile 390px */}
      <KpiStrip ariaLabel="Indicadores estruturais da relação e do fecho ativo">
        <KpiCard
          label="Pares |R|"
          value={`${analysis.activePairCount} / ${analysis.totalPossiblePairs}`}
          sublabel={
            analysis.addedPairs.length > 0
              ? `base: ${analysis.basePairCount} · ${relSym}: ${analysis.activePairCount}`
              : `${analysis.activePairCount === 16 ? 'relação universal A × A' : 'relação original R'}`
          }
          tone="accent"
        />
        <KpiCard
          label="Arestas +Fecho"
          value={`+${analysis.addedPairs.length}`}
          sublabel={
            state.showClosure === 'none'
              ? 'modo original'
              : analysis.addedPairs.length === 0
                ? `${analysis.closureOption.shortLabel} (já fechado)`
                : analysis.closureOption.shortLabel
          }
          tone={analysis.addedPairs.length > 0 ? 'warn' : 'neutral'}
        />
        <KpiCard
          label="Propriedades"
          value={`${analysis.activeProperties.satisfiedCount} / 4`}
          sublabel={propsSummaryCompact}
          tone={
            analysis.activeProperties.satisfiedCount >= 3
              ? 'ok'
              : analysis.activeProperties.satisfiedCount <= 1
                ? 'warn'
                : 'info'
          }
        />
        <KpiCard
          label="Classificação"
          value={analysis.activeProperties.classification}
          sublabel={classificationSublabel}
          tone={classificationTone}
        />
      </KpiStrip>

      {/* Grade dupla sincronizada: Dígrafo SVG + Matriz Booleana Interativa & Diagnóstico */}
      <div
        style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fit, minmax(min(100%, 300px), 1fr))',
          gap: '14px',
        }}
      >
        {/* Painel 1 — Dígrafo SVG da Relação */}
        <VizPanel
          title={`Dígrafo da Relação (${relSym})`}
          subtitle={`Domínio A = {${analysis.domainLabels.join(', ')}}`}
          legend={
            <>
              <span style={{ display: 'inline-flex', alignItems: 'center', gap: '5px' }}>
                <svg width={20} height={10} viewBox="0 0 20 10" aria-hidden="true">
                  <line
                    x1={1}
                    y1={5}
                    x2={19}
                    y2={5}
                    stroke={CHART_COLORS[0]}
                    strokeWidth={2.2}
                  />
                </svg>
                <span>Original (R)</span>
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
                    strokeDasharray="4 2.5"
                  />
                </svg>
                <span>Adicionada (+Fecho)</span>
              </span>
            </>
          }
          caption={
            analysis.addedPairs.length > 0
              ? `Arestas tracejadas em laranja (${analysis.addedPairs.length}) foram adicionadas pelo ${analysis.closureOption.shortLabel}: ${formatPairList(analysis.addedPairs, analysis.domainLabels)}.`
              : analysis.activeProperties.isEquivalence
                ? 'Anéis externos codificam os blocos disjuntos da partição de A.'
                : 'Arestas sólidas em azul representam os pares ordenados de R; arcos duplos separam pares recíprocos.'
          }
        >
          <RelationDigraphSvg
            domainLabels={analysis.domainLabels}
            layout={analysis.presetDef.layout}
            baseMatrix={analysis.baseMatrix}
            activeMatrix={analysis.activeMatrix}
            equivalenceClasses={analysis.equivalenceClasses}
            closureLabel={analysis.closureOption.label}
          />
        </VizPanel>

        {/* Painel 2 — Matriz Booleana M_R Interativa + Propriedades e Contraexemplos */}
        <VizPanel
          title={`Matriz Booleana Interativa — M(${relSym})`}
          subtitle="Clique em qualquer célula (i, j) para alternar o par na relação original R"
          caption="1 (sólido) pertence à relação original R; 1⁺ (tracejado) foi adicionado pelo fecho ativo; 0 está ausente."
        >
          <div style={{ display: 'flex', flexDirection: 'column', gap: '12px' }}>
            {/* Grade 4×4 acessível com alvos táteis >= 44×44px */}
            <div
              role="grid"
              aria-label={`Matriz booleana 4 por 4 da relação sobre {${analysis.domainLabels.join(', ')}}`}
              style={{
                display: 'grid',
                gridTemplateColumns: '32px repeat(4, minmax(44px, 1fr))',
                gap: '6px',
                alignItems: 'center',
                maxWidth: '290px',
                margin: '0 auto',
                width: '100%',
              }}
            >
              {/* Canto superior esquerdo */}
              <div
                aria-hidden="true"
                style={{
                  textAlign: 'center',
                  fontFamily: 'var(--font-mono)',
                  fontSize: '0.74rem',
                  fontWeight: 700,
                  color: 'var(--muted)',
                }}
              >
                i\j
              </div>

              {/* Cabeçalhos de coluna */}
              {analysis.domainLabels.map((colLabel) => (
                <div
                  key={`col-${colLabel}`}
                  role="columnheader"
                  style={{
                    textAlign: 'center',
                    fontFamily: 'var(--font-mono)',
                    fontSize: '0.8rem',
                    fontWeight: 700,
                    color: 'var(--muted)',
                    paddingBottom: '2px',
                  }}
                >
                  {colLabel}
                </div>
              ))}

              {/* Linhas da matriz */}
              {analysis.domainLabels.map((rowLabel, i) => (
                <div key={`row-${rowLabel}`} style={{ display: 'contents' }} role="row">
                  <div
                    role="rowheader"
                    style={{
                      textAlign: 'center',
                      fontFamily: 'var(--font-mono)',
                      fontSize: '0.8rem',
                      fontWeight: 700,
                      color: 'var(--muted)',
                    }}
                  >
                    {rowLabel}
                  </div>
                  {analysis.domainLabels.map((colLabel, j) => {
                    const inBase = analysis.baseMatrix[i][j];
                    const inActive = analysis.activeMatrix[i][j];
                    const isAdded = inActive && !inBase;
                    const isDiagonal = i === j;

                    const cellText = inBase ? '1' : isAdded ? '1⁺' : '0';
                    const cellStatusDesc = inBase
                      ? 'presente em R (clique para remover)'
                      : isAdded
                        ? `adicionado pelo ${analysis.closureOption.shortLabel} (clique para fixar em R)`
                        : 'ausente (clique para adicionar a R)';

                    return (
                      <button
                        key={`cell-${i}-${j}`}
                        type="button"
                        className="wlab-preset-btn"
                        aria-pressed={inBase}
                        aria-label={`Par (${rowLabel}, ${colLabel})${
                          isDiagonal ? ' (diagonal)' : ''
                        }: ${cellStatusDesc}`}
                        onClick={() => handleToggleCell(i, j)}
                        style={{
                          minHeight: '44px',
                          minWidth: '44px',
                          width: '100%',
                          padding: '4px',
                          fontFamily: 'var(--font-mono)',
                          fontSize: '0.92rem',
                          fontWeight: inActive ? 700 : 500,
                          fontVariantNumeric: 'tabular-nums',
                          backgroundColor: inBase
                            ? 'var(--accent-soft)'
                            : isAdded
                              ? 'var(--warn-soft)'
                              : isDiagonal
                                ? 'color-mix(in srgb, var(--surface) 75%, var(--paper))'
                                : 'var(--paper)',
                          color: inBase
                            ? CHART_COLORS[0]
                            : isAdded
                              ? CHART_COLORS[1]
                              : 'var(--muted)',
                          borderColor: inBase
                            ? CHART_COLORS[0]
                            : isAdded
                              ? CHART_COLORS[1]
                              : isDiagonal
                                ? 'var(--border-strong)'
                                : 'var(--line)',
                          borderStyle: isAdded ? 'dashed' : 'solid',
                          borderWidth: inActive ? '1.5px' : '1px',
                        }}
                      >
                        {cellText}
                      </button>
                    );
                  })}
                </div>
              ))}
            </div>

            {/* Diagnóstico das 4 propriedades com primeiro contraexemplo */}
            <div
              style={{
                borderTop: '1px solid var(--line)',
                paddingTop: '10px',
                display: 'flex',
                flexDirection: 'column',
                gap: '6px',
              }}
            >
              {propertyRows.map((prop) => (
                <div
                  key={prop.name}
                  style={{
                    display: 'flex',
                    flexWrap: 'wrap',
                    alignItems: 'baseline',
                    justifyContent: 'space-between',
                    gap: '4px 10px',
                    paddingLeft: '8px',
                    borderLeft: `2.5px solid ${prop.holds ? 'var(--ok)' : 'var(--warn)'}`,
                    fontSize: '0.8rem',
                  }}
                >
                  <span
                    style={{
                      fontWeight: 700,
                      color: prop.holds ? 'var(--ok)' : 'var(--warn)',
                      fontFamily: 'var(--font-sans)',
                    }}
                  >
                    {prop.name} {prop.holds ? '✓' : '✗'}
                  </span>
                  <span
                    style={{
                      fontFamily: 'var(--font-mono)',
                      fontSize: '0.75rem',
                      color: prop.holds ? 'var(--muted)' : 'var(--ink)',
                    }}
                  >
                    {prop.detail}
                  </span>
                </div>
              ))}
            </div>

            {/* Resumo estrutural: Partição (Equivalência) ou Hasse & Incomparáveis (Ordem Parcial) */}
            {(analysis.activeProperties.isEquivalence ||
              analysis.activeProperties.isPartialOrder) && (
              <div
                style={{
                  borderTop: '1px solid var(--line)',
                  paddingTop: '10px',
                  display: 'flex',
                  flexDirection: 'column',
                  gap: '6px',
                  fontSize: '0.8rem',
                }}
              >
                {analysis.activeProperties.isEquivalence && (
                  <div
                    style={{
                      display: 'flex',
                      flexWrap: 'wrap',
                      alignItems: 'center',
                      gap: '6px 8px',
                    }}
                  >
                    <strong style={{ color: 'var(--ink)' }}>
                      Classes de equivalência:
                    </strong>
                    {analysis.equivalenceClasses.map((cls, idx) => (
                      <span
                        key={cls.join('-')}
                        style={{
                          fontFamily: 'var(--font-mono)',
                          fontSize: '0.76rem',
                          fontWeight: 700,
                          padding: '2px 8px',
                          borderRadius: 'var(--radius-pill)',
                          backgroundColor: 'var(--surface)',
                          color: CHART_COLORS[idx % CHART_COLORS.length],
                          border: `1px solid ${CHART_COLORS[idx % CHART_COLORS.length]}`,
                        }}
                      >
                        [{cls[0]}] = &#123;{cls.join(', ')}&#125;
                      </span>
                    ))}
                  </div>
                )}

                {analysis.activeProperties.isPartialOrder && (
                  <>
                    <div
                      style={{
                        display: 'flex',
                        flexWrap: 'wrap',
                        alignItems: 'baseline',
                        gap: '4px 8px',
                      }}
                    >
                      <strong style={{ color: 'var(--ink)' }}>
                        Coberturas (Hasse):
                      </strong>
                      <span
                        style={{
                          fontFamily: 'var(--font-mono)',
                          fontSize: '0.76rem',
                          color: 'var(--muted)',
                        }}
                      >
                        {analysis.hasseCoverEdges.length > 0
                          ? analysis.hasseCoverEdges
                              .map(
                                ([i, j]) =>
                                  `${analysis.domainLabels[i]} → ${analysis.domainLabels[j]}`,
                              )
                              .join(', ')
                          : 'nenhuma (anticadeia pura)'}
                      </span>
                    </div>
                    <div
                      style={{
                        display: 'flex',
                        flexWrap: 'wrap',
                        alignItems: 'baseline',
                        gap: '4px 8px',
                      }}
                    >
                      <strong style={{ color: 'var(--ink)' }}>
                        Pares incomparáveis:
                      </strong>
                      <span
                        style={{
                          fontFamily: 'var(--font-mono)',
                          fontSize: '0.76rem',
                          color:
                            analysis.incomparablePairs.length > 0
                              ? 'var(--info)'
                              : 'var(--ok)',
                          fontWeight: 600,
                        }}
                      >
                        {analysis.incomparablePairs.length > 0
                          ? analysis.incomparablePairs
                              .map(([a, b]) => `{${a}, ${b}}`)
                              .join(', ')
                          : 'nenhum (ordem total)'}
                      </span>
                    </div>
                  </>
                )}
              </div>
            )}
          </div>
        </VizPanel>
      </div>
    </LabShell>
  );
}

export const relationClosureLabWidget: WidgetDefinition<RelationClosureLabProps> = {
  id: 'relation-closure-lab',
  bookSlug: 'matematica-discreta',
  kind: 'interactive_lab',
  title: 'Relações Binárias, Propriedades e Fechos (Warshall)',
  propsSchema: relationClosureLabPropsSchema,
  defaultProps: DEFAULT_RELATION_CLOSURE_LAB_PROPS,
  Component: RelationClosureLab,
};

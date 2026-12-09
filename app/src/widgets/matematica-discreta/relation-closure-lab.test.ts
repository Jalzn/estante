// @vitest-environment node
import { describe, expect, it } from 'vitest';
import { isWidgetDefinition } from '../types';
import {
  CLOSURE_MODE_OPTIONS,
  DEFAULT_RELATION_CLOSURE_LAB_PROPS,
  RELATION_CLOSURE_PRESETS,
  analyzeRelationClosureState,
  analyzeRelationProperties,
  buildMatrixFromPairs,
  computeEquivalenceClasses,
  computeHasseCoverEdges,
  computeIncomparablePairs,
  computeReflexiveClosure,
  computeSymmetricClosure,
  computeTransitiveClosure,
  countPairs,
  getAddedClosurePairs,
  getPresetConfig,
  getPresetMatrix,
  matricesEqual,
  relationClosureLabPropsSchema,
  relationClosureLabWidget,
  resolveInitialState,
} from './relation-closure-lab';

describe('relation-closure-lab widget — contrato e propsSchema', () => {
  it('satisfaz WidgetDefinition com metadados, presets e modos de fecho exatos em PT-BR', () => {
    expect(isWidgetDefinition(relationClosureLabWidget)).toBe(true);
    expect(relationClosureLabWidget.id).toBe('relation-closure-lab');
    expect(relationClosureLabWidget.bookSlug).toBe('matematica-discreta');
    expect(relationClosureLabWidget.kind).toBe('interactive_lab');
    expect(relationClosureLabWidget.defaultProps).toEqual({
      preset: 'quase-transitiva',
      showClosure: 'none',
    });

    expect(RELATION_CLOSURE_PRESETS.map((p) => p.label)).toEqual([
      'Equivalência (Partição)',
      'Ordem Parcial (Divisibilidade)',
      'Quase Transitiva',
      'Ciclo Dirigido',
    ]);

    expect(CLOSURE_MODE_OPTIONS.map((m) => m.label)).toEqual([
      'Relação original',
      'Fecho reflexivo',
      'Fecho simétrico',
      'Fecho transitivo (Warshall)',
    ]);
  });

  it('valida defaultProps, objeto vazio e combinações válidas em propsSchema', () => {
    expect(
      relationClosureLabPropsSchema.safeParse(DEFAULT_RELATION_CLOSURE_LAB_PROPS)
        .success,
    ).toBe(true);
    expect(relationClosureLabPropsSchema.safeParse({}).success).toBe(true);

    for (const preset of RELATION_CLOSURE_PRESETS) {
      for (const mode of CLOSURE_MODE_OPTIONS) {
        expect(
          relationClosureLabPropsSchema.safeParse({
            preset: preset.id,
            showClosure: mode.id,
          }).success,
        ).toBe(true);
      }
    }
  });

  it('rejeita valores inválidos e propriedades extras (.strict())', () => {
    expect(
      relationClosureLabPropsSchema.safeParse({ preset: 'invalido' }).success,
    ).toBe(false);
    expect(
      relationClosureLabPropsSchema.safeParse({ showClosure: 'antisymmetric' })
        .success,
    ).toBe(false);
    expect(relationClosureLabPropsSchema.safeParse({ preset: 123 }).success).toBe(
      false,
    );
    expect(
      relationClosureLabPropsSchema.safeParse({ extraProp: true }).success,
    ).toBe(false);
  });

  it('resolveInitialState aplica defaults e carrega a matriz correta do preset', () => {
    const def = resolveInitialState({});
    expect(def.preset).toBe('quase-transitiva');
    expect(def.showClosure).toBe('none');
    expect(def.isEdited).toBe(false);
    expect(countPairs(def.baseMatrix)).toBe(4);

    const custom = resolveInitialState({
      preset: 'ciclo-dirigido',
      showClosure: 'transitive',
    });
    expect(custom.preset).toBe('ciclo-dirigido');
    expect(custom.showClosure).toBe('transitive');
    expect(countPairs(custom.baseMatrix)).toBe(4);
  });
});

describe('propriedades exatas dos 4 presets canônicos', () => {
  it('equivalencia: reflexiva, simétrica, transitiva, não antissimétrica e particiona em {1,3} e {2,4}', () => {
    const preset = getPresetConfig('equivalencia');
    const matrix = getPresetMatrix('equivalencia');
    const props = analyzeRelationProperties(matrix, preset.domainLabels);

    expect(countPairs(matrix)).toBe(8);
    expect(props.reflexive).toBe(true);
    expect(props.symmetric).toBe(true);
    expect(props.antisymmetric).toBe(false);
    expect(props.transitive).toBe(true);
    expect(props.isEquivalence).toBe(true);
    expect(props.isPartialOrder).toBe(false);
    expect(props.classification).toBe('Equivalência');
    expect(props.antisymmetricCounterexample).toEqual({
      a: 0,
      b: 2,
      aLabel: '1',
      bLabel: '3',
    });

    expect(computeEquivalenceClasses(matrix, preset.domainLabels)).toEqual([
      ['1', '3'],
      ['2', '4'],
    ]);
  });

  it('ordem-parcial: divisibilidade em {1,2,3,6} é poset com par incomparável {2,3} e 4 arestas de Hasse', () => {
    const preset = getPresetConfig('ordem-parcial');
    const matrix = getPresetMatrix('ordem-parcial');
    const props = analyzeRelationProperties(matrix, preset.domainLabels);

    expect(countPairs(matrix)).toBe(9);
    expect(props.reflexive).toBe(true);
    expect(props.symmetric).toBe(false);
    expect(props.antisymmetric).toBe(true);
    expect(props.transitive).toBe(true);
    expect(props.isEquivalence).toBe(false);
    expect(props.isPartialOrder).toBe(true);
    expect(props.classification).toBe('Ordem Parcial');
    expect(props.symmetricCounterexample).toEqual({
      a: 0,
      b: 1,
      aLabel: '1',
      bLabel: '2',
    });

    expect(computeEquivalenceClasses(matrix, preset.domainLabels)).toEqual([]);
    expect(computeIncomparablePairs(matrix, preset.domainLabels)).toEqual([
      ['2', '3'],
    ]);
    expect(computeHasseCoverEdges(matrix)).toEqual([
      [0, 1],
      [0, 2],
      [1, 3],
      [2, 3],
    ]);
  });

  it('quase-transitiva: falha em reflexividade, simetria e transitividade, mas é antissimétrica', () => {
    const preset = getPresetConfig('quase-transitiva');
    const matrix = getPresetMatrix('quase-transitiva');
    const props = analyzeRelationProperties(matrix, preset.domainLabels);

    expect(countPairs(matrix)).toBe(4);
    expect(props.reflexive).toBe(false);
    expect(props.symmetric).toBe(false);
    expect(props.antisymmetric).toBe(true);
    expect(props.transitive).toBe(false);
    expect(props.classification).toBe('Nenhuma');

    expect(props.reflexiveCounterexample).toEqual({ a: 1, aLabel: '2' });
    expect(props.symmetricCounterexample).toEqual({
      a: 0,
      b: 1,
      aLabel: '1',
      bLabel: '2',
    });
    expect(props.transitiveCounterexample).toEqual({
      a: 0,
      b: 1,
      c: 2,
      aLabel: '1',
      bLabel: '2',
      cLabel: '3',
    });
  });

  it('ciclo-dirigido: 1→2→3→4→1 é antissimétrico na origem, mas falha em R, S e T', () => {
    const preset = getPresetConfig('ciclo-dirigido');
    const matrix = getPresetMatrix('ciclo-dirigido');
    const props = analyzeRelationProperties(matrix, preset.domainLabels);

    expect(countPairs(matrix)).toBe(4);
    expect(props.reflexive).toBe(false);
    expect(props.symmetric).toBe(false);
    expect(props.antisymmetric).toBe(true);
    expect(props.transitive).toBe(false);
    expect(props.classification).toBe('Nenhuma');
    expect(props.reflexiveCounterexample).toEqual({ a: 0, aLabel: '1' });
    expect(props.transitiveCounterexample).toEqual({
      a: 0,
      b: 1,
      c: 2,
      aLabel: '1',
      bLabel: '2',
      cLabel: '3',
    });
  });
});

describe('fechos (reflexivo, simétrico e Warshall) e invariantes algébricos', () => {
  it('Warshall em quase-transitiva adiciona exatamente (1,3), (2,4) e (1,4) e preserva antissimetria', () => {
    const preset = getPresetConfig('quase-transitiva');
    const base = getPresetMatrix('quase-transitiva');
    const closed = computeTransitiveClosure(base);
    const added = getAddedClosurePairs(base, closed);

    // Não muta matriz original
    expect(countPairs(base)).toBe(4);
    expect(countPairs(closed)).toBe(7);

    // Pares adicionados em rótulos: (1,3), (2,4), (1,4)
    const addedLabeled = added.map(
      ([i, j]) => `(${preset.domainLabels[i]},${preset.domainLabels[j]})`,
    );
    expect(addedLabeled).toEqual(['(1,3)', '(1,4)', '(2,4)']);

    const props = analyzeRelationProperties(closed, preset.domainLabels);
    expect(props.transitive).toBe(true);
    expect(props.antisymmetric).toBe(true);
    expect(props.reflexive).toBe(false);
    expect(props.symmetric).toBe(false);

    // Idempotência do fecho transitivo
    expect(matricesEqual(computeTransitiveClosure(closed), closed)).toBe(true);
  });

  it('Warshall em ciclo-dirigido gera o grafo completo A × A (16 pares) e destrói a antissimetria', () => {
    const state = resolveInitialState({
      preset: 'ciclo-dirigido',
      showClosure: 'transitive',
    });
    const analysis = analyzeRelationClosureState(state);

    expect(analysis.basePairCount).toBe(4);
    expect(analysis.activePairCount).toBe(16);
    expect(analysis.addedPairs).toHaveLength(12);

    expect(analysis.baseProperties.antisymmetric).toBe(true);
    expect(analysis.activeProperties.antisymmetric).toBe(false);
    expect(analysis.activeProperties.reflexive).toBe(true);
    expect(analysis.activeProperties.symmetric).toBe(true);
    expect(analysis.activeProperties.transitive).toBe(true);
    expect(analysis.activeProperties.classification).toBe('Equivalência');
    expect(analysis.equivalenceClasses).toEqual([['1', '2', '3', '4']]);
    expect(analysis.regime.tone).toBe('warn');
  });

  it('fecho reflexivo e fecho simétrico são imutáveis, extensivos e idempotentes', () => {
    const base = getPresetMatrix('quase-transitiva');

    const refl = computeReflexiveClosure(base);
    expect(countPairs(base)).toBe(4);
    expect(countPairs(refl)).toBe(7);
    expect(getAddedClosurePairs(base, refl)).toEqual([
      [1, 1],
      [2, 2],
      [3, 3],
    ]);
    expect(analyzeRelationProperties(refl).reflexive).toBe(true);
    expect(matricesEqual(computeReflexiveClosure(refl), refl)).toBe(true);

    const sym = computeSymmetricClosure(base);
    expect(countPairs(base)).toBe(4);
    expect(countPairs(sym)).toBe(7);
    expect(getAddedClosurePairs(base, sym)).toEqual([
      [1, 0],
      [2, 1],
      [3, 2],
    ]);
    expect(analyzeRelationProperties(sym).symmetric).toBe(true);
    expect(analyzeRelationProperties(sym).antisymmetric).toBe(false);
    expect(matricesEqual(computeSymmetricClosure(sym), sym)).toBe(true);
  });

  it('trata corretamente casos limite: relação vazia e relação identidade', () => {
    const empty = buildMatrixFromPairs(4, []);
    const emptyProps = analyzeRelationProperties(empty);
    expect(emptyProps.reflexive).toBe(false);
    expect(emptyProps.symmetric).toBe(true);
    expect(emptyProps.antisymmetric).toBe(true);
    expect(emptyProps.transitive).toBe(true);
    expect(emptyProps.classification).toBe('Nenhuma');
    expect(emptyProps.reflexiveCounterexample).toEqual({ a: 0, aLabel: '1' });

    const identity = computeReflexiveClosure(empty);
    const idProps = analyzeRelationProperties(identity);
    expect(idProps.reflexive).toBe(true);
    expect(idProps.symmetric).toBe(true);
    expect(idProps.antisymmetric).toBe(true);
    expect(idProps.transitive).toBe(true);
    expect(idProps.isEquivalence).toBe(true);
    expect(idProps.isPartialOrder).toBe(true);
    expect(idProps.classification).toBe('Equivalência e Ordem');
    expect(computeEquivalenceClasses(identity)).toEqual([
      ['1'],
      ['2'],
      ['3'],
      ['4'],
    ]);
  });

  it('detecta contraexemplo exato para cada uma das 4 propriedades isoladamente', () => {
    // Falha apenas em reflexividade: (3,3) ausente na diagonal de uma relação identidade parcial
    const noRefl = buildMatrixFromPairs(4, [
      [0, 0],
      [1, 1],
      [3, 3],
    ]);
    expect(analyzeRelationProperties(noRefl).reflexiveCounterexample).toEqual({
      a: 2,
      aLabel: '3',
    });

    // Falha apenas em simetria: (2,3) presente sem (3,2)
    const noSym = buildMatrixFromPairs(4, [
      [0, 0],
      [1, 1],
      [2, 2],
      [3, 3],
      [1, 2],
    ]);
    expect(analyzeRelationProperties(noSym).symmetricCounterexample).toEqual({
      a: 1,
      b: 2,
      aLabel: '2',
      bLabel: '3',
    });

    // Falha em antissimetria: (2,4) e (4,2) presentes
    const noAntisym = buildMatrixFromPairs(4, [
      [1, 3],
      [3, 1],
    ]);
    expect(
      analyzeRelationProperties(noAntisym).antisymmetricCounterexample,
    ).toEqual({
      a: 1,
      b: 3,
      aLabel: '2',
      bLabel: '4',
    });

    // Falha em transitividade: (3,1) e (1,4) sem (3,4)
    const noTrans = buildMatrixFromPairs(4, [
      [2, 0],
      [0, 3],
    ]);
    expect(
      analyzeRelationProperties(noTrans).transitiveCounterexample,
    ).toEqual({
      a: 2,
      b: 0,
      c: 3,
      aLabel: '3',
      bLabel: '1',
      cLabel: '4',
    });
  });
});

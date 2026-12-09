// @vitest-environment node
import { describe, expect, it } from 'vitest';
import { isWidgetDefinition } from '../types';
import {
  DEFAULT_TRUTH_TABLE_SAT_PROPS,
  type EquivalenceRow,
  SAT_3CNF_CLAUSES,
  type SatRow,
  TRUTH_TABLE_SAT_PRESETS,
  analyzeTruthTableSat,
  buildTruthTable,
  classifyFormula,
  evaluateSatClause,
  evaluateSatFormula,
  implies,
  resolveInitialState,
  truthTableSatPropsSchema,
  truthTableSatWidget,
} from './truth-table-sat';

describe('truth-table-sat widget — contrato e propsSchema', () => {
  it('satisfaz WidgetDefinition com metadados exatos e 4 presets nomeados em PT-BR', () => {
    expect(isWidgetDefinition(truthTableSatWidget)).toBe(true);
    expect(truthTableSatWidget.id).toBe('truth-table-sat');
    expect(truthTableSatWidget.bookSlug).toBe('matematica-discreta');
    expect(truthTableSatWidget.kind).toBe('interactive_lab');

    expect(TRUTH_TABLE_SAT_PRESETS.map((p) => p.label)).toEqual([
      'Implicação vs. Contrapositiva',
      'Leis de De Morgan',
      'Instância 3-CNF (SAT)',
      'Falácia da Recíproca',
    ]);
  });

  it('valida defaultProps, objeto vazio e combinações válidas em todos os presets', () => {
    expect(truthTableSatPropsSchema.safeParse(DEFAULT_TRUTH_TABLE_SAT_PROPS).success).toBe(true);
    expect(truthTableSatPropsSchema.safeParse({}).success).toBe(true);
    expect(
      truthTableSatPropsSchema.safeParse({
        preset: 'implicacao-contrapositiva',
        p: false,
        q: true,
        r: false,
      }).success,
    ).toBe(true);
    expect(
      truthTableSatPropsSchema.safeParse({
        preset: 'de-morgan',
        p: false,
        q: false,
      }).success,
    ).toBe(true);
    expect(
      truthTableSatPropsSchema.safeParse({
        preset: 'sat-3cnf',
        p: true,
        q: true,
        r: true,
      }).success,
    ).toBe(true);
    expect(
      truthTableSatPropsSchema.safeParse({
        preset: 'falacia-reciproca',
        p: true,
        q: false,
      }).success,
    ).toBe(true);
  });

  it('rejeita presets inválidos, tipos incorretos e propriedades extras (.strict())', () => {
    expect(truthTableSatPropsSchema.safeParse({ preset: 'invalido' }).success).toBe(false);
    expect(truthTableSatPropsSchema.safeParse({ p: 'true' }).success).toBe(false);
    expect(truthTableSatPropsSchema.safeParse({ q: 1 }).success).toBe(false);
    expect(truthTableSatPropsSchema.safeParse({ r: null }).success).toBe(false);
    expect(truthTableSatPropsSchema.safeParse({ extraKey: true }).success).toBe(false);
  });

  it('resolveInitialState aplica defaults do preset e respeita sobrescritas explícitas', () => {
    expect(resolveInitialState({})).toEqual({
      preset: 'implicacao-contrapositiva',
      p: true,
      q: false,
      r: true,
    });

    expect(resolveInitialState({ preset: 'de-morgan' })).toEqual({
      preset: 'de-morgan',
      p: false,
      q: false,
      r: true,
    });

    expect(
      resolveInitialState({ preset: 'sat-3cnf', p: false, q: true, r: true }),
    ).toEqual({
      preset: 'sat-3cnf',
      p: false,
      q: true,
      r: true,
    });
  });
});

describe('invariantes lógicos — equivalências, contraexemplos e vacuidade', () => {
  it('classifica corretamente Tautologia, Satisfatível e Contradição', () => {
    expect(classifyFormula(4, 4)).toBe('Tautologia');
    expect(classifyFormula(3, 4)).toBe('Satisfatível');
    expect(classifyFormula(1, 8)).toBe('Satisfatível');
    expect(classifyFormula(0, 4)).toBe('Contradição');
  });

  it('implicacao-contrapositiva: F₁ = P → Q e F₂ = ¬Q → ¬P coincidem em 100% das 4 linhas', () => {
    const rows = buildTruthTable('implicacao-contrapositiva') as EquivalenceRow[];
    expect(rows).toHaveLength(4);

    for (const row of rows) {
      expect(row.f1).toBe(implies(row.p, row.q));
      expect(row.f2).toBe(implies(!row.q, !row.p));
      expect(row.f1).toBe(row.f2);
      expect(row.equivalent).toBe(true);
      expect(row.isCounterexample).toBe(false);
    }

    const analysisFalsifying = analyzeTruthTableSat({
      preset: 'implicacao-contrapositiva',
      p: true,
      q: false,
      r: true,
    });
    expect(analysisFalsifying.classification).toBe('Tautologia');
    expect(analysisFalsifying.trueCount).toBe(4);
    expect(analysisFalsifying.f1TrueCount).toBe(3);
    expect(analysisFalsifying.f2TrueCount).toBe(3);
    expect(analysisFalsifying.isGloballyEquivalent).toBe(true);
    expect(analysisFalsifying.counterexampleRows).toHaveLength(0);
    expect(analysisFalsifying.regime.tone).toBe('ok');

    // Quando P = F em P → Q, anuncia verdade por vacuidade com tom 'info'
    const analysisVacuous = analyzeTruthTableSat({
      preset: 'implicacao-contrapositiva',
      p: false,
      q: false,
      r: true,
    });
    expect(analysisVacuous.regime.tone).toBe('info');
    expect(analysisVacuous.regime.tag.toLowerCase()).toContain('vacuidade');
  });

  it('de-morgan: F₁ = ¬(P ∨ Q) e F₂ = ¬P ∧ ¬Q coincidem em 100% das 4 linhas', () => {
    const rows = buildTruthTable('de-morgan') as EquivalenceRow[];
    expect(rows).toHaveLength(4);

    for (const row of rows) {
      expect(row.f1).toBe(!(row.p || row.q));
      expect(row.f2).toBe(!row.p && !row.q);
      expect(row.f1).toBe(row.f2);
      expect(row.equivalent).toBe(true);
    }

    // Única linha verdadeira de F₁ e F₂ é (F, F)
    expect(rows.filter((r) => r.f1).map((r) => r.key)).toEqual(['FF']);

    const analysis = analyzeTruthTableSat({
      preset: 'de-morgan',
      p: false,
      q: false,
      r: true,
    });
    expect(analysis.classification).toBe('Tautologia');
    expect(analysis.isGloballyEquivalent).toBe(true);
    expect(analysis.trueCount).toBe(4);
    expect(analysis.f1TrueCount).toBe(1);
    expect(analysis.f2TrueCount).toBe(1);
    expect(analysis.regime.tone).toBe('ok');
  });

  it('falacia-reciproca: F₁ = P → Q e F₂ = Q → P divergem exatamente em (V, F) e (F, V)', () => {
    const analysisVF = analyzeTruthTableSat({
      preset: 'falacia-reciproca',
      p: true,
      q: false,
      r: true,
    });

    expect(analysisVF.classification).toBe('Satisfatível');
    expect(analysisVF.isGloballyEquivalent).toBe(false);
    expect(analysisVF.trueCount).toBe(2);
    expect(analysisVF.counterexampleRows.map((r) => [r.p, r.q])).toEqual([
      [true, false],
      [false, true],
    ]);
    expect(analysisVF.regime.tone).toBe('warn');

    const analysisFV = analyzeTruthTableSat({
      preset: 'falacia-reciproca',
      p: false,
      q: true,
      r: true,
    });
    expect(analysisFV.regime.tone).toBe('warn');

    // (F, F): ambas verdadeiras por vacuidade -> tom 'info'
    const analysisFF = analyzeTruthTableSat({
      preset: 'falacia-reciproca',
      p: false,
      q: false,
      r: true,
    });
    expect(analysisFF.regime.tone).toBe('info');
  });
});

describe('invariantes lógicos — instância 3-CNF (SAT)', () => {
  it('avalia exatamente as 4 cláusulas e encontra 4 / 8 valorações satisfatíveis', () => {
    const rows = buildTruthTable('sat-3cnf') as SatRow[];
    expect(rows).toHaveLength(8);

    const models = rows.filter((row) => row.value);
    expect(models).toHaveLength(4);
    expect(models.map((row) => row.key)).toEqual(['VVV', 'VFF', 'FVV', 'FFF']);

    // Cada linha satisfatível equivale a Q === R
    for (const row of rows) {
      expect(row.value).toBe(row.q === row.r);
    }
  });

  it('identifica exatamente qual cláusula é violada em cada valoração não satisfatível', () => {
    const expectedViolations: Array<{
      assignment: { p: boolean; q: boolean; r: boolean };
      violatedClauseId: 'C1' | 'C2' | 'C3' | 'C4';
      violatedLabel: string;
    }> = [
      { assignment: { p: false, q: true, r: false }, violatedClauseId: 'C1', violatedLabel: 'C₁' },
      { assignment: { p: true, q: false, r: true }, violatedClauseId: 'C2', violatedLabel: 'C₂' },
      { assignment: { p: true, q: true, r: false }, violatedClauseId: 'C3', violatedLabel: 'C₃' },
      { assignment: { p: false, q: false, r: true }, violatedClauseId: 'C4', violatedLabel: 'C₄' },
    ];

    for (const testCase of expectedViolations) {
      const sat = evaluateSatFormula(testCase.assignment);
      expect(sat.isSatisfied).toBe(false);
      expect(sat.satisfiedCount).toBe(3);
      expect(sat.violatedLabels).toEqual([testCase.violatedLabel]);

      const clauseDef = SAT_3CNF_CLAUSES.find((c) => c.id === testCase.violatedClauseId)!;
      const clauseEval = evaluateSatClause(clauseDef, testCase.assignment);
      expect(clauseEval.satisfied).toBe(false);
      expect(clauseEval.literals.every((lit) => lit.value === false)).toBe(true);

      const analysis = analyzeTruthTableSat({
        preset: 'sat-3cnf',
        ...testCase.assignment,
      });
      expect(analysis.classification).toBe('Satisfatível');
      expect(analysis.trueCount).toBe(4);
      expect(analysis.regime.tone).toBe('warn');
    }

    // Modelo válido (V, V, V) satisfaz 4 / 4 cláusulas com tom 'ok'
    const satisfiedAnalysis = analyzeTruthTableSat({
      preset: 'sat-3cnf',
      p: true,
      q: true,
      r: true,
    });
    expect(satisfiedAnalysis.satEvaluation?.isSatisfied).toBe(true);
    expect(satisfiedAnalysis.satEvaluation?.satisfiedCount).toBe(4);
    expect(satisfiedAnalysis.regime.tone).toBe('ok');
  });
});

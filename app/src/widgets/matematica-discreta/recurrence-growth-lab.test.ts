// @vitest-environment node
import { describe, expect, it } from 'vitest';
import { isWidgetDefinition } from '../types';
import {
  DEFAULT_RECURRENCE_GROWTH_LAB_PROPS,
  RECURRENCE_PRESETS,
  analyzeRecurrenceState,
  evaluateClosedForm2,
  iterateRecurrence2,
  recurrenceGrowthLabPropsSchema,
  recurrenceGrowthLabWidget,
  resolveInitialState,
  solveRecurrence2,
} from './recurrence-growth-lab';

describe('recurrence-growth-lab widget — contrato, propsSchema e resolveInitialState', () => {
  it('satisfaz WidgetDefinition com metadados e rótulos exatos dos 4 presets em PT-BR', () => {
    expect(isWidgetDefinition(recurrenceGrowthLabWidget)).toBe(true);
    expect(recurrenceGrowthLabWidget.id).toBe('recurrence-growth-lab');
    expect(recurrenceGrowthLabWidget.bookSlug).toBe('matematica-discreta');
    expect(recurrenceGrowthLabWidget.kind).toBe('interactive_lab');
    expect(recurrenceGrowthLabWidget.defaultProps).toEqual({
      preset: 'fibonacci',
      c1: 1,
      c2: 1,
      a0: 0,
      a1: 1,
    });

    expect(RECURRENCE_PRESETS.map((p) => p.label)).toEqual([
      'Fibonacci (Duas Raízes Reais)',
      'Raiz Dupla (Termo n·rⁿ)',
      'Oscilação Complexa',
      'Decaimento Amortecido',
    ]);
  });

  it('valida defaultProps, objeto vazio, presets e fronteiras em propsSchema (.strict())', () => {
    expect(
      recurrenceGrowthLabPropsSchema.safeParse(DEFAULT_RECURRENCE_GROWTH_LAB_PROPS)
        .success,
    ).toBe(true);
    expect(recurrenceGrowthLabPropsSchema.safeParse({}).success).toBe(true);

    for (const preset of RECURRENCE_PRESETS) {
      expect(
        recurrenceGrowthLabPropsSchema.safeParse({
          preset: preset.id,
          c1: preset.c1,
          c2: preset.c2,
          a0: preset.a0,
          a1: preset.a1,
        }).success,
      ).toBe(true);
    }

    expect(
      recurrenceGrowthLabPropsSchema.safeParse({
        c1: -4,
        c2: 4,
        a0: -5,
        a1: 5,
      }).success,
    ).toBe(true);
  });

  it('rejeita valores fora da faixa, presets desconhecidos e props extras', () => {
    expect(
      recurrenceGrowthLabPropsSchema.safeParse({ preset: 'invalido' }).success,
    ).toBe(false);
    expect(recurrenceGrowthLabPropsSchema.safeParse({ c1: 4.1 }).success).toBe(false);
    expect(recurrenceGrowthLabPropsSchema.safeParse({ c1: -4.1 }).success).toBe(false);
    expect(recurrenceGrowthLabPropsSchema.safeParse({ c2: 4.5 }).success).toBe(false);
    expect(recurrenceGrowthLabPropsSchema.safeParse({ c2: -4.5 }).success).toBe(false);
    expect(recurrenceGrowthLabPropsSchema.safeParse({ a0: 5.5 }).success).toBe(false);
    expect(recurrenceGrowthLabPropsSchema.safeParse({ a1: -5.5 }).success).toBe(false);
    expect(
      recurrenceGrowthLabPropsSchema.safeParse({ extraProp: 123 }).success,
    ).toBe(false);
  });

  it('resolveInitialState aplica defaults do preset e respeita overrides explícitos', () => {
    expect(resolveInitialState({})).toEqual({
      preset: 'fibonacci',
      c1: 1,
      c2: 1,
      a0: 0,
      a1: 1,
    });

    expect(resolveInitialState({ preset: 'raiz-dupla' })).toEqual({
      preset: 'raiz-dupla',
      c1: 4,
      c2: -4,
      a0: 1,
      a1: 4,
    });

    expect(
      resolveInitialState({ preset: 'oscilacao-complexa', a0: 2, a1: -1 }),
    ).toEqual({
      preset: 'oscilacao-complexa',
      c1: 1,
      c2: -1,
      a0: 2,
      a1: -1,
    });
  });
});

describe('solveRecurrence2, iterateRecurrence2 e evaluateClosedForm2 — 4 presets', () => {
  it('garante |iterado − fechado| < 1e-8 para n = 0..12 em TODOS os 4 presets', () => {
    for (const preset of RECURRENCE_PRESETS) {
      const solution = solveRecurrence2(preset.c1, preset.c2, preset.a0, preset.a1);
      const iterated = iterateRecurrence2(
        preset.c1,
        preset.c2,
        preset.a0,
        preset.a1,
        12,
      );

      expect(iterated).toHaveLength(13);
      for (let n = 0; n <= 12; n += 1) {
        const closed = evaluateClosedForm2(solution, n);
        expect(Math.abs(iterated[n] - closed)).toBeLessThan(1e-8);
      }

      const analysis = analyzeRecurrenceState(resolveInitialState({ preset: preset.id }), 12);
      expect(analysis.maxAbsError).toBeLessThan(1e-8);
      expect(analysis.matchedPresetId).toBe(preset.id);
    }
  });

  it('preset fibonacci: regime real-distinct, divergente, Δ = 5 e F₁₀ = 55', () => {
    const sol = solveRecurrence2(1, 1, 0, 1);
    const seq = iterateRecurrence2(1, 1, 0, 1, 12);

    expect(sol.discriminant).toBeCloseTo(5, 10);
    expect(sol.regime).toBe('real-distinct');
    expect(sol.stability).toBe('divergente');
    expect(sol.spectralRadius).toBeCloseTo((1 + Math.sqrt(5)) / 2, 10);
    expect(seq[10]).toBe(55);
    expect(evaluateClosedForm2(sol, 10)).toBeCloseTo(55, 9);
    expect(seq[12]).toBe(144);
  });

  it('preset raiz-dupla: regime repeated-root, divergente, r₀ = 2 e aₙ = (1+n)·2ⁿ (a₁₀ = 11264)', () => {
    const sol = solveRecurrence2(4, -4, 1, 4);
    const seq = iterateRecurrence2(4, -4, 1, 4, 12);

    expect(sol.discriminant).toBe(0);
    expect(sol.regime).toBe('repeated-root');
    expect(sol.stability).toBe('divergente');
    expect(sol.repeatedParams?.r0).toBe(2);
    expect(sol.repeatedParams?.A).toBe(1);
    expect(sol.repeatedParams?.B).toBe(1);
    expect(seq[10]).toBe(11264);
    expect(evaluateClosedForm2(sol, 10)).toBeCloseTo(11264, 8);
    expect(seq[12]).toBe(13 * 4096);
  });

  it('preset oscilacao-complexa: regime complex-conjugate, marginal, período 6 (a₆=1, a₇=1, a₈=0)', () => {
    const sol = solveRecurrence2(1, -1, 1, 1);
    const seq = iterateRecurrence2(1, -1, 1, 1, 12);

    expect(sol.discriminant).toBeCloseTo(-3, 10);
    expect(sol.regime).toBe('complex-conjugate');
    expect(sol.stability).toBe('marginal');
    expect(sol.spectralRadius).toBeCloseTo(1, 10);
    expect(sol.complexParams?.thetaDeg).toBeCloseTo(60, 8);

    expect(seq.slice(0, 9)).toEqual([1, 1, 0, -1, -1, 0, 1, 1, 0]);
    expect(seq[6]).toBe(1);
    expect(seq[7]).toBe(1);
    expect(seq[8]).toBe(0);
    expect(evaluateClosedForm2(sol, 6)).toBeCloseTo(1, 9);
    expect(evaluateClosedForm2(sol, 7)).toBeCloseTo(1, 9);
    expect(evaluateClosedForm2(sol, 8)).toBeCloseTo(0, 9);
  });

  it('preset amortecida: regime complex-conjugate, amortecida, ρ = 0,5 e |a₁₂| < 0,05', () => {
    const sol = solveRecurrence2(0.6, -0.25, 4, 1);
    const seq = iterateRecurrence2(0.6, -0.25, 4, 1, 12);

    expect(sol.discriminant).toBeCloseTo(-0.64, 10);
    expect(sol.regime).toBe('complex-conjugate');
    expect(sol.stability).toBe('amortecida');
    expect(sol.spectralRadius).toBeCloseTo(0.5, 10);
    expect(Math.abs(seq[12])).toBeLessThan(0.05);
    expect(Math.abs(evaluateClosedForm2(sol, 12))).toBeLessThan(0.05);
  });
});

describe('Casos limite de classificação de regime e estabilidade', () => {
  it('trata raiz dupla nula (c₁ = 0, c₂ = 0) sem NaN e com concordância exata', () => {
    const sol = solveRecurrence2(0, 0, 3, -2);
    const seq = iterateRecurrence2(0, 0, 3, -2, 8);

    expect(sol.regime).toBe('repeated-root');
    expect(sol.stability).toBe('amortecida');
    expect(sol.spectralRadius).toBe(0);
    expect(sol.repeatedParams?.isZeroRoot).toBe(true);
    for (let n = 0; n <= 8; n += 1) {
      expect(evaluateClosedForm2(sol, n)).toBe(seq[n]);
    }
    expect(seq).toEqual([3, -2, 0, 0, 0, 0, 0, 0, 0]);
  });

  it('classifica raiz dupla sobre o círculo unitário (r₀ = 1, B ≠ 0) como divergente (crescimento linear)', () => {
    // aₙ = 2·aₙ₋₁ − aₙ₋₂ com a₀ = 1, a₁ = 2 => aₙ = 1 + n
    const sol = solveRecurrence2(2, -1, 1, 2);
    const seq = iterateRecurrence2(2, -1, 1, 2, 10);

    expect(sol.regime).toBe('repeated-root');
    expect(sol.stability).toBe('divergente');
    expect(seq[10]).toBe(11);
    expect(evaluateClosedForm2(sol, 10)).toBeCloseTo(11, 9);
  });

  it('trata recorrência degenerada de 1.ª ordem (c₂ = 0, c₁ = 0,5) como real-distinct amortecida', () => {
    const sol = solveRecurrence2(0.5, 0, 4, 2);
    const seq = iterateRecurrence2(0.5, 0, 4, 2, 10);

    expect(sol.regime).toBe('real-distinct');
    expect(sol.stability).toBe('amortecida');
    expect(sol.spectralRadius).toBeCloseTo(0.5, 10);
    for (let n = 0; n <= 10; n += 1) {
      expect(Math.abs(seq[n] - evaluateClosedForm2(sol, n))).toBeLessThan(1e-10);
    }
  });
});

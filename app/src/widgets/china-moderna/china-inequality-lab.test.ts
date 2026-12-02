import { describe, expect, it } from 'vitest';
import { isWidgetDefinition } from '../types';
import {
  CHINA_INEQUALITY_DEFAULT_PROPS,
  CHINA_INEQUALITY_PRESETS,
  chinaInequalityLabWidget,
  chinaInequalityPropsSchema,
  computeKuznetsProfile,
  simulateChinaInequality,
} from './china-inequality-lab';

describe('china-inequality-lab widget definition & schema', () => {
  it('exporta uma WidgetDefinition válida com metadados congelados do SPEC.md', () => {
    expect(isWidgetDefinition(chinaInequalityLabWidget)).toBe(true);
    expect(chinaInequalityLabWidget.id).toBe('china-inequality-lab');
    expect(chinaInequalityLabWidget.bookSlug).toBe('china-moderna');
    expect(chinaInequalityLabWidget.kind).toBe('interactive_lab');
  });

  it('valida defaultProps e aplica defaults corretos para objeto vazio', () => {
    const parsedDefault = chinaInequalityPropsSchema.safeParse(CHINA_INEQUALITY_DEFAULT_PROPS);
    expect(parsedDefault.success).toBe(true);
    if (parsedDefault.success) {
      expect(parsedDefault.data).toEqual({
        periodPreset: '2015',
        urbanRuralRatio: 2.7,
        urbanizationRate: 56,
        fiscalTransfer: 25,
      });
    }

    const parsedEmpty = chinaInequalityPropsSchema.safeParse({});
    expect(parsedEmpty.success).toBe(true);
    if (parsedEmpty.success) {
      expect(parsedEmpty.data).toEqual(CHINA_INEQUALITY_DEFAULT_PROPS);
    }
  });

  it('aceita extremos válidos e todos os 4 presets históricos (1978, 1995, 2008, 2015)', () => {
    expect(
      chinaInequalityPropsSchema.safeParse({
        periodPreset: '1978',
        urbanRuralRatio: 1.5,
        urbanizationRate: 18,
        fiscalTransfer: 0,
      }).success,
    ).toBe(true);

    expect(
      chinaInequalityPropsSchema.safeParse({
        periodPreset: '2008',
        urbanRuralRatio: 3.5,
        urbanizationRate: 75,
        fiscalTransfer: 100,
      }).success,
    ).toBe(true);

    expect(CHINA_INEQUALITY_PRESETS).toHaveLength(4);
    for (const preset of CHINA_INEQUALITY_PRESETS) {
      expect(chinaInequalityPropsSchema.safeParse(preset.params).success).toBe(true);
    }
  });

  it('rejeita períodos fora do enum, números fora da faixa e campos extras (.strict())', () => {
    expect(
      chinaInequalityPropsSchema.safeParse({ periodPreset: '2020' }).success,
    ).toBe(false);
    expect(
      chinaInequalityPropsSchema.safeParse({ urbanRuralRatio: 1.4 }).success,
    ).toBe(false);
    expect(
      chinaInequalityPropsSchema.safeParse({ urbanRuralRatio: 3.6 }).success,
    ).toBe(false);
    expect(
      chinaInequalityPropsSchema.safeParse({ urbanizationRate: 17 }).success,
    ).toBe(false);
    expect(
      chinaInequalityPropsSchema.safeParse({ urbanizationRate: 76 }).success,
    ).toBe(false);
    expect(
      chinaInequalityPropsSchema.safeParse({ fiscalTransfer: -1 }).success,
    ).toBe(false);
    expect(
      chinaInequalityPropsSchema.safeParse({ fiscalTransfer: 101 }).success,
    ).toBe(false);
    expect(
      chinaInequalityPropsSchema.safeParse({
        ...CHINA_INEQUALITY_DEFAULT_PROPS,
        extraProp: 'invalid',
      }).success,
    ).toBe(false);
  });
});

describe('china-inequality-lab modelo bimodal, Curva de Lorenz e efeito Kuznets', () => {
  it('mantém soma dos estratos = 100% e propriedades geométricas da Curva de Lorenz', () => {
    const scenarios = [
      ...CHINA_INEQUALITY_PRESETS.map((p) => p.params),
      { periodPreset: '2015' as const, urbanRuralRatio: 1.5, urbanizationRate: 18, fiscalTransfer: 0 },
      { periodPreset: '2008' as const, urbanRuralRatio: 3.5, urbanizationRate: 75, fiscalTransfer: 100 },
    ];

    for (const params of scenarios) {
      const res = simulateChinaInequality(params);

      // Soma exata dos estratos = 100%
      expect(res.bottom50Share + res.middle40Share + res.top10Share).toBeCloseTo(100, 5);
      expect(res.giniTotal).toBeGreaterThan(0);
      expect(res.giniTotal).toBeLessThan(1);
      expect(res.urbanRuralContributionPct).toBeGreaterThanOrEqual(0);
      expect(res.urbanRuralContributionPct).toBeLessThanOrEqual(100);

      // Curva de Lorenz começa em (0, 0), termina em (1, 1), é monotônica e convexa abaixo da diagonal
      const first = res.lorenzCurve[0];
      const last = res.lorenzCurve[res.lorenzCurve.length - 1];
      expect(first.popShare).toBeCloseTo(0, 6);
      expect(first.incomeShare).toBeCloseTo(0, 6);
      expect(last.popShare).toBeCloseTo(1, 6);
      expect(last.incomeShare).toBeCloseTo(1, 6);

      for (let i = 1; i < res.lorenzCurve.length; i += 1) {
        const prev = res.lorenzCurve[i - 1];
        const curr = res.lorenzCurve[i];
        expect(curr.popShare).toBeGreaterThanOrEqual(prev.popShare);
        expect(curr.incomeShare).toBeGreaterThanOrEqual(prev.incomeShare - 1e-9);
        expect(curr.incomeShare).toBeLessThanOrEqual(curr.popShare + 1e-6);
      }
    }
  });

  it('reproduz a trajetória histórica calibrada (1978 → 1995 → 2008 pico → 2015 moderação parcial)', () => {
    const r1978 = simulateChinaInequality(CHINA_INEQUALITY_PRESETS[0].params);
    const r1995 = simulateChinaInequality(CHINA_INEQUALITY_PRESETS[1].params);
    const r2008 = simulateChinaInequality(CHINA_INEQUALITY_PRESETS[2].params);
    const r2015 = simulateChinaInequality(CHINA_INEQUALITY_PRESETS[3].params);

    expect(r1978.giniTotal).toBeLessThan(0.32);
    expect(r1995.giniTotal).toBeGreaterThan(r1978.giniTotal + 0.06);
    expect(r2008.giniTotal).toBeGreaterThan(r1995.giniTotal + 0.05);
    expect(r2008.giniTotal).toBeGreaterThan(0.45);
    expect(r2015.giniTotal).toBeLessThan(r2008.giniTotal);
    expect(r2015.giniTotal).toBeGreaterThan(r1978.giniTotal + 0.1);

    expect(r2008.top10Share).toBeGreaterThan(r1978.top10Share + 10);
    expect(r2008.bottom50Share).toBeLessThan(r1978.bottom50Share - 8);
  });

  it('reproduz o predict_prompt (efeito Kuznets): com R = 3,0×, urbanização intermediária eleva o Gini antes de cair em urbanização alta', () => {
    const lowUrb = simulateChinaInequality({
      periodPreset: '2015',
      urbanRuralRatio: 3.0,
      urbanizationRate: 18,
      fiscalTransfer: 25,
    });
    const midUrb = simulateChinaInequality({
      periodPreset: '2015',
      urbanRuralRatio: 3.0,
      urbanizationRate: 42,
      fiscalTransfer: 25,
    });
    const highUrb = simulateChinaInequality({
      periodPreset: '2015',
      urbanRuralRatio: 3.0,
      urbanizationRate: 75,
      fiscalTransfer: 25,
    });

    expect(midUrb.giniTotal).toBeGreaterThan(lowUrb.giniTotal);
    expect(midUrb.giniTotal).toBeGreaterThan(highUrb.giniTotal);

    const profile = computeKuznetsProfile('2015', 3.0, 25);
    expect(profile.peak.urbanizationRate).toBeGreaterThan(25);
    expect(profile.peak.urbanizationRate).toBeLessThan(60);
  });

  it('reduz o coeficiente de Gini e eleva a Base 50% ao aumentar a progressividade fiscal', () => {
    const noTransfer = simulateChinaInequality({
      periodPreset: '2015',
      urbanRuralRatio: 3.0,
      urbanizationRate: 50,
      fiscalTransfer: 0,
    });
    const highTransfer = simulateChinaInequality({
      periodPreset: '2015',
      urbanRuralRatio: 3.0,
      urbanizationRate: 50,
      fiscalTransfer: 80,
    });

    expect(highTransfer.giniTotal).toBeLessThan(noTransfer.giniTotal - 0.1);
    expect(highTransfer.bottom50Share).toBeGreaterThan(noTransfer.bottom50Share + 4);
    expect(highTransfer.top10Share).toBeLessThan(noTransfer.top10Share - 4);
  });
});

// @vitest-environment node
import { describe, expect, it } from 'vitest';
import { isWidgetDefinition } from '../types';
import {
  CHINA_MACRO_PRESETS,
  DEFAULT_CHINA_MACRO_REBALANCE_PROPS,
  MACRO_END_YEAR,
  MACRO_HORIZON_YEARS,
  MACRO_START_YEAR,
  chinaMacroRebalancePropsSchema,
  chinaMacroRebalanceWidget,
  simulateChinaMacroRebalance,
  simulateChinaMacroTrajectory,
} from './china-macro-rebalance';

describe('china-macro-rebalance widget — contrato e propsSchema', () => {
  it('satisfaz WidgetDefinition com id, bookSlug, kind e defaultProps congelados', () => {
    expect(isWidgetDefinition(chinaMacroRebalanceWidget)).toBe(true);
    expect(chinaMacroRebalanceWidget.id).toBe('china-macro-rebalance');
    expect(chinaMacroRebalanceWidget.bookSlug).toBe('china-moderna');
    expect(chinaMacroRebalanceWidget.kind).toBe('interactive_lab');
    expect(chinaMacroRebalanceWidget.defaultProps).toEqual({
      propertyShare: 26,
      consumptionBoost: 30,
      techProductivity: 65,
      agingDrag: 60,
    });
  });

  it('valida defaultProps, objeto vazio (com defaults) e todos os presets', () => {
    expect(
      chinaMacroRebalancePropsSchema.safeParse(DEFAULT_CHINA_MACRO_REBALANCE_PROPS).success,
    ).toBe(true);

    const parsedEmpty = chinaMacroRebalancePropsSchema.safeParse({});
    expect(parsedEmpty.success).toBe(true);
    if (parsedEmpty.success) {
      expect(parsedEmpty.data).toEqual(DEFAULT_CHINA_MACRO_REBALANCE_PROPS);
    }

    expect(CHINA_MACRO_PRESETS).toHaveLength(3);
    for (const preset of CHINA_MACRO_PRESETS) {
      const parsed = chinaMacroRebalancePropsSchema.safeParse({
        propertyShare: preset.propertyShare,
        consumptionBoost: preset.consumptionBoost,
        techProductivity: preset.techProductivity,
        agingDrag: preset.agingDrag,
      });
      expect(parsed.success).toBe(true);
    }
  });

  it('rejeita valores fora de faixa, NaN/Infinity, tipos inválidos e campos extras (strict)', () => {
    expect(chinaMacroRebalancePropsSchema.safeParse({ propertyShare: 9 }).success).toBe(false);
    expect(chinaMacroRebalancePropsSchema.safeParse({ propertyShare: 36 }).success).toBe(false);
    expect(chinaMacroRebalancePropsSchema.safeParse({ consumptionBoost: -1 }).success).toBe(false);
    expect(chinaMacroRebalancePropsSchema.safeParse({ consumptionBoost: 101 }).success).toBe(false);
    expect(chinaMacroRebalancePropsSchema.safeParse({ techProductivity: -5 }).success).toBe(false);
    expect(chinaMacroRebalancePropsSchema.safeParse({ techProductivity: 110 }).success).toBe(false);
    expect(chinaMacroRebalancePropsSchema.safeParse({ agingDrag: 19 }).success).toBe(false);
    expect(chinaMacroRebalancePropsSchema.safeParse({ agingDrag: 101 }).success).toBe(false);
    expect(chinaMacroRebalancePropsSchema.safeParse({ propertyShare: Number.NaN }).success).toBe(
      false,
    );
    expect(
      chinaMacroRebalancePropsSchema.safeParse({ techProductivity: Number.POSITIVE_INFINITY })
        .success,
    ).toBe(false);
    expect(chinaMacroRebalancePropsSchema.safeParse({ consumptionBoost: '30' }).success).toBe(
      false,
    );
    expect(chinaMacroRebalancePropsSchema.safeParse({ extraField: true }).success).toBe(false);
  });
});

describe('china-macro-rebalance — invariantes macroeconômicos (2025–2035)', () => {
  it('reduz estritamente o crescimento de longo prazo conforme agingDrag aumenta', () => {
    const agingLevels = [20, 40, 60, 80, 100] as const;
    const results = agingLevels.map((agingDrag) =>
      simulateChinaMacroTrajectory({
        propertyShare: 22,
        consumptionBoost: 45,
        techProductivity: 65,
        agingDrag,
      }),
    );

    for (let i = 1; i < results.length; i += 1) {
      expect(results[i].summary.finalGrowthPct).toBeLessThan(results[i - 1].summary.finalGrowthPct);
      expect(results[i].summary.avgGrowthPct).toBeLessThan(results[i - 1].summary.avgGrowthPct);
    }
  });

  it('eleva o atrito comercial externo quando techProductivity cresce com consumptionBoost baixo', () => {
    const techLevels = [20, 45, 70, 95] as const;
    const frictions = techLevels.map(
      (techProductivity) =>
        simulateChinaMacroTrajectory({
          propertyShare: 22,
          consumptionBoost: 20,
          techProductivity,
          agingDrag: 60,
        }).summary.finalTradeFriction,
    );

    for (let i = 1; i < frictions.length; i += 1) {
      expect(frictions[i]).toBeGreaterThan(frictions[i - 1]);
    }
    expect(frictions[frictions.length - 1]).toBeGreaterThan(65);
  });

  it('reduz atrito comercial, alivia dívida local e melhora sustentabilidade ao elevar consumptionBoost', () => {
    const lowConsumption = simulateChinaMacroTrajectory({
      propertyShare: 20,
      consumptionBoost: 15,
      techProductivity: 75,
      agingDrag: 65,
    });
    const highConsumption = simulateChinaMacroTrajectory({
      propertyShare: 20,
      consumptionBoost: 85,
      techProductivity: 75,
      agingDrag: 65,
    });

    expect(highConsumption.summary.finalTradeFriction).toBeLessThan(
      lowConsumption.summary.finalTradeFriction - 20,
    );
    expect(highConsumption.summary.finalDebtPressure).toBeLessThan(
      lowConsumption.summary.finalDebtPressure - 10,
    );
    expect(highConsumption.summary.sustainabilityScore).toBeGreaterThan(
      lowConsumption.summary.sustainabilityScore + 15,
    );
    expect(highConsumption.summary.finalGrowthPct).toBeGreaterThan(
      lowConsumption.summary.finalGrowthPct,
    );
  });

  it('penaliza crescimento imediato e pressiona LGFVs numa desalavancagem brusca (32→14) sem compensação', () => {
    const highProperty = simulateChinaMacroTrajectory({
      propertyShare: 32,
      consumptionBoost: 20,
      techProductivity: 50,
      agingDrag: 60,
    });
    const abruptDelev = simulateChinaMacroTrajectory({
      propertyShare: 14,
      consumptionBoost: 20,
      techProductivity: 50,
      agingDrag: 60,
    });
    const orderlyWithReform = simulateChinaMacroTrajectory({
      propertyShare: 18,
      consumptionBoost: 80,
      techProductivity: 75,
      agingDrag: 60,
    });

    // Desalavancagem brusca sem compensação reduz fortemente o crescimento imediato (2025)
    expect(abruptDelev.summary.initialGrowthPct).toBeLessThan(
      highProperty.summary.initialGrowthPct - 2.0,
    );
    // Ambos os extremos sem compensação (bolha 32% em 2035 ou queda brusca 14% em 2025) pressionam dívida LGFV mais do que a transição compensada
    expect(highProperty.summary.finalDebtPressure).toBeGreaterThan(
      orderlyWithReform.summary.finalDebtPressure + 25,
    );
    expect(abruptDelev.summary.peakDebtPressure).toBeGreaterThan(
      orderlyWithReform.summary.peakDebtPressure + 10,
    );
  });

  it('mantém séries de 2025 a 2035 finitas, dentro das faixas e com alternância coerente de referência', () => {
    const defaultSim = simulateChinaMacroRebalance(DEFAULT_CHINA_MACRO_REBALANCE_PROPS);
    expect(defaultSim.series).toHaveLength(MACRO_HORIZON_YEARS + 1);
    expect(defaultSim.series[0].year).toBe(MACRO_START_YEAR);
    expect(defaultSim.series[defaultSim.series.length - 1].year).toBe(MACRO_END_YEAR);
    expect(defaultSim.referenceLabel).toBe('Reequilíbrio via consumo');

    const rebalancePreset = CHINA_MACRO_PRESETS.find((p) => p.id === 'reequilibrio-consumo')!;
    const rebalanceSim = simulateChinaMacroRebalance({
      propertyShare: rebalancePreset.propertyShare,
      consumptionBoost: rebalancePreset.consumptionBoost,
      techProductivity: rebalancePreset.techProductivity,
      agingDrag: rebalancePreset.agingDrag,
    });
    expect(rebalanceSim.referenceLabel).toBe('Desalavancagem lenta');

    for (const preset of CHINA_MACRO_PRESETS) {
      const sim = simulateChinaMacroRebalance({
        propertyShare: preset.propertyShare,
        consumptionBoost: preset.consumptionBoost,
        techProductivity: preset.techProductivity,
        agingDrag: preset.agingDrag,
      });
      expect(sim.series).toHaveLength(MACRO_HORIZON_YEARS + 1);
      for (const pt of sim.series) {
        expect(Number.isFinite(pt.gdpGrowthPct)).toBe(true);
        expect(Number.isFinite(pt.lgfvDebtPressure)).toBe(true);
        expect(Number.isFinite(pt.tradeFrictionIndex)).toBe(true);
        expect(Number.isFinite(pt.cumulativeGdpIndex)).toBe(true);
        expect(pt.lgfvDebtPressure).toBeGreaterThanOrEqual(0);
        expect(pt.lgfvDebtPressure).toBeLessThanOrEqual(100);
        expect(pt.tradeFrictionIndex).toBeGreaterThanOrEqual(0);
        expect(pt.tradeFrictionIndex).toBeLessThanOrEqual(100);
        expect(pt.cumulativeGdpIndex).toBeGreaterThan(50);
      }
    }
  });
});

import { describe, expect, it } from 'vitest';
import { isWidgetDefinition } from '../types';
import {
  CHINA_MACRO_PRESETS,
  CHINA_MACRO_REBALANCE_DEFAULT_PROPS,
  chinaMacroRebalanceLabWidget,
  chinaMacroRebalancePropsSchema,
  simulateChinaMacroRebalance,
} from './china-macro-rebalance-lab';

describe('china-macro-rebalance-lab widget definition & schema', () => {
  it('exporta uma WidgetDefinition válida com metadados congelados do SPEC.md', () => {
    expect(isWidgetDefinition(chinaMacroRebalanceLabWidget)).toBe(true);
    expect(chinaMacroRebalanceLabWidget.id).toBe('china-macro-rebalance-lab');
    expect(chinaMacroRebalanceLabWidget.bookSlug).toBe('china-moderna');
    expect(chinaMacroRebalanceLabWidget.kind).toBe('interactive_lab');
  });

  it('valida defaultProps e aplica defaults corretos para objeto vazio', () => {
    const parsedDefault = chinaMacroRebalancePropsSchema.safeParse(
      CHINA_MACRO_REBALANCE_DEFAULT_PROPS,
    );
    expect(parsedDefault.success).toBe(true);
    if (parsedDefault.success) {
      expect(parsedDefault.data).toEqual({
        investmentShare: 42,
        consumptionGrowth: 4.5,
        tfpGrowth: 1.2,
        realInterestRate: 2.5,
      });
    }

    const parsedEmpty = chinaMacroRebalancePropsSchema.safeParse({});
    expect(parsedEmpty.success).toBe(true);
    if (parsedEmpty.success) {
      expect(parsedEmpty.data).toEqual(CHINA_MACRO_REBALANCE_DEFAULT_PROPS);
    }
  });

  it('aceita limites extremos válidos e todos os 3 presets', () => {
    expect(
      chinaMacroRebalancePropsSchema.safeParse({
        investmentShare: 28,
        consumptionGrowth: 1,
        tfpGrowth: 0,
        realInterestRate: 0,
      }).success,
    ).toBe(true);

    expect(
      chinaMacroRebalancePropsSchema.safeParse({
        investmentShare: 46,
        consumptionGrowth: 9,
        tfpGrowth: 4,
        realInterestRate: 6,
      }).success,
    ).toBe(true);

    expect(CHINA_MACRO_PRESETS).toHaveLength(3);
    for (const preset of CHINA_MACRO_PRESETS) {
      expect(chinaMacroRebalancePropsSchema.safeParse(preset.params).success).toBe(true);
    }
  });

  it('rejeita valores fora de faixa, tipos inválidos e campos extras (.strict())', () => {
    expect(
      chinaMacroRebalancePropsSchema.safeParse({ investmentShare: 27.9 }).success,
    ).toBe(false);
    expect(
      chinaMacroRebalancePropsSchema.safeParse({ investmentShare: 46.1 }).success,
    ).toBe(false);
    expect(
      chinaMacroRebalancePropsSchema.safeParse({ consumptionGrowth: 0.9 }).success,
    ).toBe(false);
    expect(
      chinaMacroRebalancePropsSchema.safeParse({ consumptionGrowth: 9.5 }).success,
    ).toBe(false);
    expect(
      chinaMacroRebalancePropsSchema.safeParse({ tfpGrowth: -0.1 }).success,
    ).toBe(false);
    expect(
      chinaMacroRebalancePropsSchema.safeParse({ tfpGrowth: 4.1 }).success,
    ).toBe(false);
    expect(
      chinaMacroRebalancePropsSchema.safeParse({ realInterestRate: 6.2 }).success,
    ).toBe(false);
    expect(
      chinaMacroRebalancePropsSchema.safeParse({ tfpGrowth: '1.2' }).success,
    ).toBe(false);
    expect(
      chinaMacroRebalancePropsSchema.safeParse({
        ...CHINA_MACRO_REBALANCE_DEFAULT_PROPS,
        unexpectedKey: true,
      }).success,
    ).toBe(false);
  });
});

describe('china-macro-rebalance-lab modelo macroeconômico (15 anos)', () => {
  it('gera série completa de 15 anos (0..15) respeitando C/Y + I/Y + (G+NX)/Y = 100%', () => {
    const scenarios = [
      CHINA_MACRO_REBALANCE_DEFAULT_PROPS,
      ...CHINA_MACRO_PRESETS.map((p) => p.params),
      { investmentShare: 46, consumptionGrowth: 9, tfpGrowth: 4, realInterestRate: 0 },
      { investmentShare: 28, consumptionGrowth: 1, tfpGrowth: 0, realInterestRate: 6 },
    ];

    for (const params of scenarios) {
      const sim = simulateChinaMacroRebalance(params);
      expect(sim.horizonYears).toBe(15);
      expect(sim.series).toHaveLength(16);
      expect(sim.series[0].year).toBe(0);
      expect(sim.series[15].year).toBe(15);

      for (const pt of sim.series) {
        const totalShare = pt.consumptionShare + pt.investmentShare + pt.otherShare;
        expect(totalShare).toBeCloseTo(100, 5);
        expect(pt.consumptionShare).toBeGreaterThan(0);
        expect(pt.investmentShare).toBeGreaterThan(0);
        expect(pt.debtToGdp).toBeGreaterThan(0);
      }
    }
  });

  it('reproduz o predict_prompt: insistir em investimento alto com PTF baixa dispara dívida/PIB em 10 anos e perde fôlego frente ao ajuste pró-consumo', () => {
    const pre2020 = simulateChinaMacroRebalance(CHINA_MACRO_PRESETS[0].params);
    const proConsumption = simulateChinaMacroRebalance(CHINA_MACRO_PRESETS[1].params);

    // Modelo Pré-2020 acumula dívida rapidamente em 10 anos e desacelera por retornos decrescentes
    expect(pre2020.year10Debt).toBeGreaterThan(155);
    expect(pre2020.year15GdpGrowth).toBeLessThan(pre2020.series[1].gdpGrowth);

    // Ajuste Ordenado Pró-Consumo mantém maior crescimento, C/Y ultrapassa I/Y e dívida estabiliza/recua
    expect(proConsumption.avgGdpGrowth).toBeGreaterThan(pre2020.avgGdpGrowth);
    expect(proConsumption.year10Debt).toBeLessThan(pre2020.year10Debt - 40);
    expect(proConsumption.year15Debt).toBeLessThan(125);
    expect(proConsumption.year15ConsumptionShare).toBeGreaterThan(
      proConsumption.year15InvestmentShare,
    );
    expect(proConsumption.crossoverYear).not.toBeNull();
  });

  it('evidencia a armadilha de balanço patrimonial (r > g eleva dívida mesmo com investimento baixo)', () => {
    const stagnation = simulateChinaMacroRebalance(CHINA_MACRO_PRESETS[2].params);

    expect(stagnation.avgRMinusG).toBeGreaterThan(1.0);
    expect(stagnation.avgGdpGrowth).toBeLessThan(2.5);
    expect(stagnation.year15Debt).toBeGreaterThan(165);
    expect(stagnation.year15InvestmentShare).toBeLessThan(31);
  });
});

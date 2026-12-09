// @vitest-environment node
import { describe, expect, it } from 'vitest';
import { isWidgetDefinition } from '../types';
import {
  CENTRAL_BANK_TAYLOR_PRESETS,
  DEFAULT_CENTRAL_BANK_TAYLOR_PROPS,
  TAYLOR_HORIZON_QUARTERS,
  centralBankTaylorPropsSchema,
  centralBankTaylorWidget,
  computeExactFisherRealRate,
  computeTaylorNominalRate,
  simulateCentralBankTaylor,
} from './central-bank-taylor';

describe('central-bank-taylor widget — contrato e propsSchema', () => {
  it('satisfaz WidgetDefinition com id, bookSlug, kind e defaultProps congelados', () => {
    expect(isWidgetDefinition(centralBankTaylorWidget)).toBe(true);
    expect(centralBankTaylorWidget.id).toBe('central-bank-taylor');
    expect(centralBankTaylorWidget.bookSlug).toBe('macroeconomia-moeda');
    expect(centralBankTaylorWidget.kind).toBe('interactive_lab');
    expect(centralBankTaylorWidget.defaultProps).toEqual({
      neutralRealRate: 4.5,
      inflationTarget: 3.0,
      currentInflation: 5.5,
      outputGap: 1.0,
      phiPi: 1.5,
    });
  });

  it('valida defaultProps, objeto vazio (com defaults) e todos os presets', () => {
    expect(centralBankTaylorPropsSchema.safeParse(DEFAULT_CENTRAL_BANK_TAYLOR_PROPS).success).toBe(
      true,
    );

    const parsedEmpty = centralBankTaylorPropsSchema.safeParse({});
    expect(parsedEmpty.success).toBe(true);
    if (parsedEmpty.success) {
      expect(parsedEmpty.data).toEqual(DEFAULT_CENTRAL_BANK_TAYLOR_PROPS);
    }

    expect(CENTRAL_BANK_TAYLOR_PRESETS).toHaveLength(3);
    for (const preset of CENTRAL_BANK_TAYLOR_PRESETS) {
      expect(centralBankTaylorPropsSchema.safeParse(preset.params).success).toBe(true);
    }
  });

  it('rejeita valores fora de faixa, NaN, tipos inválidos e chaves extras (strict)', () => {
    expect(centralBankTaylorPropsSchema.safeParse({ neutralRealRate: -0.5 }).success).toBe(false);
    expect(centralBankTaylorPropsSchema.safeParse({ neutralRealRate: 8.5 }).success).toBe(false);
    expect(centralBankTaylorPropsSchema.safeParse({ inflationTarget: 0.5 }).success).toBe(false);
    expect(centralBankTaylorPropsSchema.safeParse({ inflationTarget: 6.5 }).success).toBe(false);
    expect(centralBankTaylorPropsSchema.safeParse({ currentInflation: -1 }).success).toBe(false);
    expect(centralBankTaylorPropsSchema.safeParse({ currentInflation: 16 }).success).toBe(false);
    expect(centralBankTaylorPropsSchema.safeParse({ outputGap: -5.5 }).success).toBe(false);
    expect(centralBankTaylorPropsSchema.safeParse({ outputGap: 5.5 }).success).toBe(false);
    expect(centralBankTaylorPropsSchema.safeParse({ phiPi: 0.4 }).success).toBe(false);
    expect(centralBankTaylorPropsSchema.safeParse({ phiPi: 2.6 }).success).toBe(false);
    expect(centralBankTaylorPropsSchema.safeParse({ phiPi: Number.NaN }).success).toBe(false);
    expect(centralBankTaylorPropsSchema.safeParse({ phiPi: '1.5' }).success).toBe(false);
    expect(centralBankTaylorPropsSchema.safeParse({ extraProp: 123 }).success).toBe(false);
  });
});

describe('central-bank-taylor — invariantes econômicos e Princípio de Taylor', () => {
  it('calcula exatamente a Regra de Taylor e a equação exata de Fisher no ponto padrão', () => {
    const sim = simulateCentralBankTaylor(DEFAULT_CENTRAL_BANK_TAYLOR_PROPS);
    // i_Taylor = 4.5 + 3.0 + 1.5*(5.5 - 3.0) + 0.5*(1.0) = 11.75%
    expect(sim.t0.nominalRate).toBeCloseTo(11.75, 2);
    // r_real = ((1 + 0.1175)/(1 + 0.055) - 1)*100 = 5.92417...%
    const expectedReal = computeExactFisherRealRate(11.75, 5.5);
    expect(sim.t0.realRate).toBeCloseTo(expectedReal, 2);
    expect(sim.t0.realRate).toBeGreaterThan(DEFAULT_CENTRAL_BANK_TAYLOR_PROPS.neutralRealRate);
    expect(sim.t0.stanceGap).toBeGreaterThan(0);
    expect(sim.series).toHaveLength(TAYLOR_HORIZON_QUARTERS + 1);
  });

  it('satisfaz o Princípio de Taylor: para π > π* e φ_π > 1, juro real sobe acima de r* e inflação converge à meta em T8', () => {
    const shock2022 = simulateCentralBankTaylor({
      neutralRealRate: 4.5,
      inflationTarget: 3.0,
      currentInflation: 10.0,
      outputGap: 1.0,
      phiPi: 1.5,
    });

    expect(shock2022.violatesTaylorPrinciple).toBe(false);
    expect(shock2022.t0.realRate).toBeGreaterThan(4.5);
    expect(shock2022.t0.stanceGap).toBeGreaterThan(0);
    // Inflação converge significativamente de 10% rumo à meta de 3%
    expect(shock2022.t8.inflation).toBeLessThan(5.0);
    expect(Math.abs(shock2022.t8.inflation - 3.0)).toBeLessThan(
      Math.abs(shock2022.t0.inflation - 3.0) * 0.25,
    );
  });

  it('viola o Princípio de Taylor: para φ_π < 1 e π > π*, juro real cai abaixo de r* e inflação diverge em T8', () => {
    const lagging = simulateCentralBankTaylor({
      neutralRealRate: 4.5,
      inflationTarget: 3.0,
      currentInflation: 7.0,
      outputGap: 1.0,
      phiPi: 0.7,
    });

    expect(lagging.violatesTaylorPrinciple).toBe(true);
    expect(lagging.t0.realRate).toBeLessThan(4.5);
    expect(lagging.t0.stanceGap).toBeLessThan(0);
    // Inflação diverge acima do nível inicial de 7%, enquanto a referência (φ_π = 1,5) converge
    expect(lagging.t8.inflation).toBeGreaterThan(lagging.t0.inflation);
    expect(lagging.referenceT8.inflation).toBeLessThan(lagging.t0.inflation);
    expect(lagging.t8.inflation).toBeGreaterThan(lagging.referenceT8.inflation + 4.0);
  });

  it('mantém estado estacionário exato no preset Meta ancorada', () => {
    const anchored = simulateCentralBankTaylor({
      neutralRealRate: 4.5,
      inflationTarget: 3.0,
      currentInflation: 3.0,
      outputGap: 0.0,
      phiPi: 1.5,
    });

    expect(anchored.series.every((pt) => pt.inflation === 3.0)).toBe(true);
    expect(anchored.series.every((pt) => pt.nominalRate === 7.5)).toBe(true);
    expect(anchored.series.every((pt) => pt.outputGap === 0.0)).toBe(true);
  });

  it('garante monotonicidade de i_Taylor em π e em ỹ e aplica piso ZLB (i >= 0)', () => {
    const piLevels = [1, 3, 6, 10, 14] as const;
    const ratesByPi = piLevels.map((pi) => computeTaylorNominalRate(4.5, 3.0, pi, 0.0, 1.5));
    for (let i = 1; i < ratesByPi.length; i += 1) {
      expect(ratesByPi[i]).toBeGreaterThan(ratesByPi[i - 1]);
    }

    const gapLevels = [-4, -2, 0, 2, 4] as const;
    const ratesByGap = gapLevels.map((gap) => computeTaylorNominalRate(4.5, 3.0, 5.0, gap, 1.5));
    for (let i = 1; i < ratesByGap.length; i += 1) {
      expect(ratesByGap[i]).toBeGreaterThan(ratesByGap[i - 1]);
    }

    // Piso do limite inferior zero (ZLB): nunca gera taxa nominal negativa
    const zlbRate = computeTaylorNominalRate(0.0, 2.0, 0.0, -5.0, 2.5);
    expect(zlbRate).toBe(0);

    const zlbSim = simulateCentralBankTaylor({
      neutralRealRate: 0.5,
      inflationTarget: 2.0,
      currentInflation: 0.0,
      outputGap: -5.0,
      phiPi: 1.5,
    });
    expect(zlbSim.zlbActiveAtT0).toBe(true);
    expect(zlbSim.series.every((pt) => pt.nominalRate >= 0)).toBe(true);
  });
});

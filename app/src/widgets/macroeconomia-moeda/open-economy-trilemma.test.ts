// @vitest-environment node
import { describe, expect, it } from 'vitest';
import { isWidgetDefinition } from '../types';
import {
  BASELINE_FOREIGN_RATE,
  DEFAULT_OPEN_ECONOMY_TRILEMMA_PROPS,
  OPEN_ECONOMY_PRESETS,
  TRILEMMA_HORIZON_QUARTERS,
  openEconomyTrilemmaPropsSchema,
  openEconomyTrilemmaWidget,
  simulateOpenEconomyTrilemma,
} from './open-economy-trilemma';

describe('open-economy-trilemma widget — contrato e propsSchema', () => {
  it('satisfaz WidgetDefinition com id, bookSlug, kind e defaultProps congelados', () => {
    expect(isWidgetDefinition(openEconomyTrilemmaWidget)).toBe(true);
    expect(openEconomyTrilemmaWidget.id).toBe('open-economy-trilemma');
    expect(openEconomyTrilemmaWidget.bookSlug).toBe('macroeconomia-moeda');
    expect(openEconomyTrilemmaWidget.kind).toBe('interactive_lab');
    expect(openEconomyTrilemmaWidget.defaultProps).toEqual({
      regime: 'float',
      fedRateShock: 2.0,
      countryRiskPremium: 2.0,
    });
  });

  it('valida defaultProps, objeto vazio (com defaults) e todos os 3 presets', () => {
    expect(
      openEconomyTrilemmaPropsSchema.safeParse(DEFAULT_OPEN_ECONOMY_TRILEMMA_PROPS).success,
    ).toBe(true);

    const parsedEmpty = openEconomyTrilemmaPropsSchema.safeParse({});
    expect(parsedEmpty.success).toBe(true);
    if (parsedEmpty.success) {
      expect(parsedEmpty.data).toEqual(DEFAULT_OPEN_ECONOMY_TRILEMMA_PROPS);
    }

    expect(OPEN_ECONOMY_PRESETS).toHaveLength(3);
    for (const preset of OPEN_ECONOMY_PRESETS) {
      expect(openEconomyTrilemmaPropsSchema.safeParse(preset.params).success).toBe(true);
    }
  });

  it('rejeita regime inválido, faixas estouradas, NaN e chaves extras (strict)', () => {
    expect(openEconomyTrilemmaPropsSchema.safeParse({ regime: 'gold' }).success).toBe(false);
    expect(openEconomyTrilemmaPropsSchema.safeParse({ fedRateShock: -2.5 }).success).toBe(false);
    expect(openEconomyTrilemmaPropsSchema.safeParse({ fedRateShock: 4.5 }).success).toBe(false);
    expect(openEconomyTrilemmaPropsSchema.safeParse({ countryRiskPremium: -0.1 }).success).toBe(
      false,
    );
    expect(openEconomyTrilemmaPropsSchema.safeParse({ countryRiskPremium: 8.5 }).success).toBe(
      false,
    );
    expect(openEconomyTrilemmaPropsSchema.safeParse({ fedRateShock: Number.NaN }).success).toBe(
      false,
    );
    expect(openEconomyTrilemmaPropsSchema.safeParse({ extraField: 'x' }).success).toBe(false);
  });
});

describe('open-economy-trilemma — invariantes econômicos dos 3 regimes', () => {
  it('sob float (câmbio flutuante + capital livre): câmbio absorve o choque, reservas ficam estáveis em 100 e BC mantém autonomia', () => {
    const sim = simulateOpenEconomyTrilemma({
      regime: 'float',
      fedRateShock: 2.0,
      countryRiskPremium: 2.5,
    });

    expect(sim.series).toHaveLength(TRILEMMA_HORIZON_QUARTERS + 1);
    expect(sim.regimeMeta.sacrificedVertex).toBe('A');
    expect(sim.autonomyScorePct).toBe(100);
    // Depreciação imediata com overshooting em T1 > T8 > 0
    expect(sim.t1.exchangeChangePct).toBeGreaterThan(sim.t8.exchangeChangePct);
    expect(sim.t8.exchangeChangePct).toBeGreaterThan(5);
    // Reservas intactas em 100 em todos os trimestres
    expect(sim.series.every((pt) => pt.reservesIndex === 100)).toBe(true);
    // Juro doméstico não precisa igualar integralmente a paridade externa
    expect(sim.t8.domesticRatePct).toBeLessThan(sim.parityRatePct);
  });

  it('sob peg (câmbio fixo + capital livre): câmbio fica travado em 0%, juro segue 100% a paridade e reservas sofrem drenagem sob estresse', () => {
    const sim = simulateOpenEconomyTrilemma({
      regime: 'peg',
      fedRateShock: 2.5,
      countryRiskPremium: 4.5,
    });

    expect(sim.regimeMeta.sacrificedVertex).toBe('C');
    expect(sim.autonomyScorePct).toBe(0);
    // Câmbio estritamente fixo em 0%
    expect(sim.series.every((pt) => pt.exchangeChangePct === 0)).toBe(true);
    // Juro doméstico iguala exatamente a paridade (i*0 + Δi* + ρ = 3 + 2.5 + 4.5 = 10.0%)
    const expectedParity = BASELINE_FOREIGN_RATE + 2.5 + 4.5;
    expect(sim.parityRatePct).toBeCloseTo(expectedParity, 2);
    expect(sim.t1.domesticRatePct).toBeCloseTo(expectedParity, 2);
    expect(sim.t8.domesticRatePct).toBeCloseTo(expectedParity, 2);
    // Drenagem severa de reservas e alerta de crise cambial
    expect(sim.t8.reservesIndex).toBeLessThan(55);
    expect(sim.currencyCrisisRisk).toBe(true);
  });

  it('sob controls (controles de capital): câmbio varia pouco, BC retém autonomia parcial e vazamento cresce quando o diferencial alarga', () => {
    const mild = simulateOpenEconomyTrilemma({
      regime: 'controls',
      fedRateShock: 2.0,
      countryRiskPremium: 1.5,
    });
    const stress = simulateOpenEconomyTrilemma({
      regime: 'controls',
      fedRateShock: 4.0,
      countryRiskPremium: 7.0,
    });
    const floatSameShock = simulateOpenEconomyTrilemma({
      regime: 'float',
      fedRateShock: 2.0,
      countryRiskPremium: 1.5,
    });
    const pegSameShock = simulateOpenEconomyTrilemma({
      regime: 'peg',
      fedRateShock: 2.0,
      countryRiskPremium: 1.5,
    });

    expect(mild.regimeMeta.sacrificedVertex).toBe('B');
    expect(mild.autonomyScorePct).toBeGreaterThan(0);
    expect(mild.autonomyScorePct).toBeLessThan(100);
    // Oscilação cambial muito menor que sob flutuação pura
    expect(Math.abs(mild.t8.exchangeChangePct)).toBeLessThan(
      Math.abs(floatSameShock.t8.exchangeChangePct) * 0.25,
    );
    // Reservas preservadas muito melhor do que no peg sob mesmo choque, mas abaixo de 100
    expect(mild.t8.reservesIndex).toBeGreaterThan(pegSameShock.t8.reservesIndex);
    expect(mild.t8.reservesIndex).toBeLessThan(100);
    // Juro doméstico fica abaixo da paridade externa
    expect(mild.t8.domesticRatePct).toBeLessThan(mild.parityRatePct);
    // Vazamento cresce fortemente quando o choque e o risco país disparam
    expect(stress.capitalLeakageLoss).toBeGreaterThan(mild.capitalLeakageLoss * 3);
    expect(stress.t8.reservesIndex).toBeLessThan(mild.t8.reservesIndex);
  });
});

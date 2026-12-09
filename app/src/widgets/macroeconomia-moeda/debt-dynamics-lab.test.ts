// @vitest-environment node
import { describe, expect, it } from 'vitest';
import { isWidgetDefinition } from '../types';
import {
  DEBT_DYNAMICS_PRESETS,
  DEBT_HORIZON_YEARS,
  DEFAULT_DEBT_DYNAMICS_PROPS,
  computeStabilizingPrimary,
  debtDynamicsLabPropsSchema,
  debtDynamicsLabWidget,
  simulateDebtDynamics,
} from './debt-dynamics-lab';

describe('debt-dynamics-lab widget — contrato e propsSchema', () => {
  it('satisfaz WidgetDefinition com id, bookSlug, kind e defaultProps congelados', () => {
    expect(isWidgetDefinition(debtDynamicsLabWidget)).toBe(true);
    expect(debtDynamicsLabWidget.id).toBe('debt-dynamics-lab');
    expect(debtDynamicsLabWidget.bookSlug).toBe('macroeconomia-moeda');
    expect(debtDynamicsLabWidget.kind).toBe('interactive_lab');
    expect(debtDynamicsLabWidget.defaultProps).toEqual({
      initialDebtGdp: 75,
      realRate: 6.0,
      realGrowth: 2.0,
      primaryBalance: 0.5,
    });
  });

  it('valida defaultProps, objeto vazio (com defaults) e todos os 3 presets', () => {
    expect(debtDynamicsLabPropsSchema.safeParse(DEFAULT_DEBT_DYNAMICS_PROPS).success).toBe(true);

    const parsedEmpty = debtDynamicsLabPropsSchema.safeParse({});
    expect(parsedEmpty.success).toBe(true);
    if (parsedEmpty.success) {
      expect(parsedEmpty.data).toEqual(DEFAULT_DEBT_DYNAMICS_PROPS);
    }

    expect(DEBT_DYNAMICS_PRESETS).toHaveLength(3);
    for (const preset of DEBT_DYNAMICS_PRESETS) {
      expect(debtDynamicsLabPropsSchema.safeParse(preset.params).success).toBe(true);
    }
  });

  it('rejeita valores fora de faixa, NaN, tipos inválidos e chaves extras (strict)', () => {
    expect(debtDynamicsLabPropsSchema.safeParse({ initialDebtGdp: 19 }).success).toBe(false);
    expect(debtDynamicsLabPropsSchema.safeParse({ initialDebtGdp: 151 }).success).toBe(false);
    expect(debtDynamicsLabPropsSchema.safeParse({ realRate: -2.5 }).success).toBe(false);
    expect(debtDynamicsLabPropsSchema.safeParse({ realRate: 12.5 }).success).toBe(false);
    expect(debtDynamicsLabPropsSchema.safeParse({ realGrowth: -2.5 }).success).toBe(false);
    expect(debtDynamicsLabPropsSchema.safeParse({ realGrowth: 8.5 }).success).toBe(false);
    expect(debtDynamicsLabPropsSchema.safeParse({ primaryBalance: -5.5 }).success).toBe(false);
    expect(debtDynamicsLabPropsSchema.safeParse({ primaryBalance: 5.5 }).success).toBe(false);
    expect(debtDynamicsLabPropsSchema.safeParse({ realRate: Number.NaN }).success).toBe(false);
    expect(debtDynamicsLabPropsSchema.safeParse({ realRate: '6.0' }).success).toBe(false);
    expect(debtDynamicsLabPropsSchema.safeParse({ extraKey: true }).success).toBe(false);
  });
});

describe('debt-dynamics-lab — invariantes matemáticos da equação r − g', () => {
  it('estabiliza exatamente b_t = b_0 de T0 a T15 quando s = s*', () => {
    const b0 = 75;
    const r = 6.0;
    const g = 2.0;
    const sStar = computeStabilizingPrimary(b0, r, g);
    // s* = (6 - 2) / (100 + 2) * 75 = 300 / 102 ≈ 2.941176...
    expect(sStar).toBeCloseTo(300 / 102, 8);

    const sim = simulateDebtDynamics({
      initialDebtGdp: b0,
      realRate: r,
      realGrowth: g,
      primaryBalance: sStar,
    });

    expect(sim.series).toHaveLength(DEBT_HORIZON_YEARS + 1);
    expect(sim.fiscalGap).toBeCloseTo(0, 8);
    expect(sim.decomposition.netChangeYear1).toBeCloseTo(0, 8);
    for (const pt of sim.series) {
      expect(pt.debtGdp).toBeCloseTo(b0, 6);
    }
  });

  it('gera explosão convexa (bola de neve) quando r > g e s < s* (preset Brasil juro real alto)', () => {
    const sim = simulateDebtDynamics(DEFAULT_DEBT_DYNAMICS_PROPS);
    expect(sim.rateGrowthDiff).toBeCloseTo(4.0, 6);
    expect(sim.stabilizingPrimary).toBeCloseTo(300 / 102, 6);
    expect(sim.fiscalGap).toBeLessThan(0);

    // Dívida cresce monotonicamente e de forma acelerada (Δb_15 > Δb_1)
    for (let t = 1; t < sim.series.length; t += 1) {
      expect(sim.series[t].debtGdp).toBeGreaterThan(sim.series[t - 1].debtGdp);
    }
    expect(sim.series[15].deltaDebt).toBeGreaterThan(sim.series[1].deltaDebt);
    expect(sim.t15.debtGdp).toBeGreaterThan(120);
  });

  it('reduz a dívida mesmo com déficit primário quando r < g (preset EUA r < g 2015)', () => {
    const euaPreset = DEBT_DYNAMICS_PRESETS.find((p) => p.id === 'eua-r-menor-g-2015');
    expect(euaPreset).toBeDefined();
    const sim = simulateDebtDynamics(euaPreset!.params);

    expect(sim.rateGrowthDiff).toBeCloseTo(-1.5, 6);
    expect(sim.stabilizingPrimary).toBeLessThan(-1.0); // ≈ -1,46% do PIB
    expect(sim.params.primaryBalance).toBe(-1.0); // déficit primário
    expect(sim.fiscalGap).toBeGreaterThan(0);
    expect(sim.t15.debtGdp).toBeLessThan(sim.t0.debtGdp);
    for (let t = 1; t < sim.series.length; t += 1) {
      expect(sim.series[t].debtGdp).toBeLessThan(sim.series[t - 1].debtGdp);
    }
  });

  it('preserva a identidade exata de decomposição anual e o piso não negativo (b_t >= 0)', () => {
    const sim = simulateDebtDynamics({
      initialDebtGdp: 75,
      realRate: 5.0,
      realGrowth: 2.5,
      primaryBalance: 2.0,
    });
    const { interestEffect, growthEffect, primaryEffect, netChangeYear1 } = sim.decomposition;
    expect(interestEffect + growthEffect + primaryEffect).toBeCloseTo(netChangeYear1, 8);
    expect(sim.t15.debtGdp).toBeLessThan(sim.t0.debtGdp);

    // Piso inferior em zero mesmo com superávit máximo e dívida inicial mínima
    const floorSim = simulateDebtDynamics({
      initialDebtGdp: 20,
      realRate: -2.0,
      realGrowth: 8.0,
      primaryBalance: 5.0,
    });
    expect(floorSim.hitZeroFloor).toBe(true);
    expect(floorSim.series.every((pt) => pt.debtGdp >= 0)).toBe(true);
    expect(floorSim.t15.debtGdp).toBe(0);
  });
});

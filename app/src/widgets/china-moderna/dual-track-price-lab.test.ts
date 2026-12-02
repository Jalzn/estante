import { describe, expect, it } from 'vitest';
import { isWidgetDefinition } from '../types';
import {
  DUAL_TRACK_DEFAULT_PROPS,
  dualTrackPriceLabWidget,
  dualTrackPricePropsSchema,
  simulateDualTrackEconomy,
  simulateModeAtYear,
} from './dual-track-price-lab';

describe('dual-track-price-lab widget definition & schema', () => {
  it('exporta uma WidgetDefinition válida com metadados congelados do SPEC.md', () => {
    expect(isWidgetDefinition(dualTrackPriceLabWidget)).toBe(true);
    expect(dualTrackPriceLabWidget.id).toBe('dual-track-price-lab');
    expect(dualTrackPriceLabWidget.bookSlug).toBe('china-moderna');
    expect(dualTrackPriceLabWidget.kind).toBe('interactive_lab');
  });

  it('valida defaultProps e aplica defaults corretos para objeto vazio', () => {
    const parsedDefault = dualTrackPricePropsSchema.safeParse(DUAL_TRACK_DEFAULT_PROPS);
    expect(parsedDefault.success).toBe(true);
    if (parsedDefault.success) {
      expect(parsedDefault.data).toEqual({
        mode: 'dual_track',
        planShare: 60,
        supplyElasticity: 1.2,
        reformYear: 4,
      });
    }

    const parsedEmpty = dualTrackPricePropsSchema.safeParse({});
    expect(parsedEmpty.success).toBe(true);
    if (parsedEmpty.success) {
      expect(parsedEmpty.data).toEqual(DUAL_TRACK_DEFAULT_PROPS);
    }
  });

  it('aceita extremos válidos dos controles e ambos os modos', () => {
    expect(
      dualTrackPricePropsSchema.safeParse({
        mode: 'shock_therapy',
        planShare: 0,
        supplyElasticity: 0.2,
        reformYear: 0,
      }).success,
    ).toBe(true);

    expect(
      dualTrackPricePropsSchema.safeParse({
        mode: 'dual_track',
        planShare: 90,
        supplyElasticity: 2.5,
        reformYear: 15,
      }).success,
    ).toBe(true);
  });

  it('rejeita modos desconhecidos, valores fora de faixa e propriedades extras (.strict())', () => {
    expect(
      dualTrackPricePropsSchema.safeParse({ mode: 'big_bang' }).success,
    ).toBe(false);
    expect(
      dualTrackPricePropsSchema.safeParse({ planShare: 95 }).success,
    ).toBe(false);
    expect(
      dualTrackPricePropsSchema.safeParse({ planShare: -5 }).success,
    ).toBe(false);
    expect(
      dualTrackPricePropsSchema.safeParse({ supplyElasticity: 0.1 }).success,
    ).toBe(false);
    expect(
      dualTrackPricePropsSchema.safeParse({ supplyElasticity: 3.0 }).success,
    ).toBe(false);
    expect(
      dualTrackPricePropsSchema.safeParse({ reformYear: 16 }).success,
    ).toBe(false);
    expect(
      dualTrackPricePropsSchema.safeParse({
        ...DUAL_TRACK_DEFAULT_PROPS,
        unknownProp: true,
      }).success,
    ).toBe(false);
  });
});

describe('dual-track-price-lab modelo microeconômico', () => {
  it('evidencia que o Sistema Dual evita a queda de produto e o salto inflacionário da Terapia de Choque no curto prazo', () => {
    const dualY2 = simulateModeAtYear('dual_track', 60, 1.2, 2);
    const shockY2 = simulateModeAtYear('shock_therapy', 60, 1.2, 2);

    expect(dualY2.outputIndex).toBeGreaterThan(100);
    expect(shockY2.outputIndex).toBeLessThan(100);
    expect(dualY2.outputIndex).toBeGreaterThan(shockY2.outputIndex + 15);
    expect(shockY2.shortTermInflationPct).toBeGreaterThan(dualY2.shortTermInflationPct + 15);
    expect(dualY2.efficiencyGainIndex).toBeGreaterThan(shockY2.efficiencyGainIndex);
  });

  it('gera renda de arbitragem (guandao) positiva no curto prazo no modo Dual que se dissolve ao crescer para fora do plano', () => {
    const simY0 = simulateDualTrackEconomy({
      mode: 'dual_track',
      planShare: 60,
      supplyElasticity: 1.2,
      reformYear: 0,
    });
    const simY4 = simulateDualTrackEconomy({
      mode: 'dual_track',
      planShare: 60,
      supplyElasticity: 1.2,
      reformYear: 4,
    });
    const simY15 = simulateDualTrackEconomy({
      mode: 'dual_track',
      planShare: 60,
      supplyElasticity: 1.2,
      reformYear: 15,
    });

    expect(simY0.active.arbitrageRent).toBeGreaterThan(0);
    expect(simY4.active.arbitrageRentSharePct).toBeLessThan(simY0.active.arbitrageRentSharePct);
    expect(simY15.active.arbitrageRentSharePct).toBeLessThan(2);
    expect(simY15.active.effectivePlanSharePct).toBeLessThan(simY0.active.effectivePlanSharePct);
  });

  it('zera a renda de arbitragem na Terapia de Choque e quando planShare = 0', () => {
    const shockSim = simulateDualTrackEconomy({
      mode: 'shock_therapy',
      planShare: 70,
      supplyElasticity: 1.0,
      reformYear: 3,
    });
    expect(shockSim.active.arbitrageRent).toBe(0);
    expect(shockSim.active.arbitrageRentSharePct).toBe(0);
    expect(shockSim.active.effectivePlanSharePct).toBe(0);

    const zeroPlanDual = simulateModeAtYear('dual_track', 0, 1.2, 2);
    expect(zeroPlanDual.arbitrageRent).toBe(0);
    expect(zeroPlanDual.arbitrageRentSharePct).toBe(0);
  });
});

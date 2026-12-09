// @vitest-environment node
import { describe, expect, it } from 'vitest';
import { isWidgetDefinition } from '../types';
import {
  COCKPIT_HORIZON_QUARTERS,
  DEFAULT_MACRO_POLICY_COCKPIT_PROPS,
  INFLATION_TARGET_PCT,
  INITIAL_DEBT_GDP_PCT,
  INITIAL_EXCHANGE_INDEX,
  MACRO_POLICY_COCKPIT_PRESETS,
  macroPolicyCockpitPropsSchema,
  macroPolicyCockpitWidget,
  simulateMacroPolicyCockpit,
} from './macro-policy-cockpit';

describe('macro-policy-cockpit widget — contrato e propsSchema', () => {
  it('satisfaz WidgetDefinition com id, bookSlug, kind e defaultProps congelados', () => {
    expect(isWidgetDefinition(macroPolicyCockpitWidget)).toBe(true);
    expect(macroPolicyCockpitWidget.id).toBe('macro-policy-cockpit');
    expect(macroPolicyCockpitWidget.bookSlug).toBe('macroeconomia-moeda');
    expect(macroPolicyCockpitWidget.kind).toBe('interactive_lab');
    expect(macroPolicyCockpitWidget.defaultProps).toEqual({
      shockType: 'supply',
      policyRateStep: 1.5,
      fiscalImpulse: 0.0,
      credibility: 75,
    });
  });

  it('valida defaultProps, objeto vazio (com defaults) e todos os 3 presets', () => {
    expect(
      macroPolicyCockpitPropsSchema.safeParse(DEFAULT_MACRO_POLICY_COCKPIT_PROPS).success,
    ).toBe(true);

    const parsedEmpty = macroPolicyCockpitPropsSchema.safeParse({});
    expect(parsedEmpty.success).toBe(true);
    if (parsedEmpty.success) {
      expect(parsedEmpty.data).toEqual(DEFAULT_MACRO_POLICY_COCKPIT_PROPS);
    }

    expect(MACRO_POLICY_COCKPIT_PRESETS).toHaveLength(3);
    for (const preset of MACRO_POLICY_COCKPIT_PRESETS) {
      expect(macroPolicyCockpitPropsSchema.safeParse(preset.params).success).toBe(true);
    }
  });

  it('rejeita shockType inválido, faixas estouradas, NaN/Infinity e chaves extras (strict)', () => {
    expect(macroPolicyCockpitPropsSchema.safeParse({ shockType: 'financial' }).success).toBe(false);
    expect(macroPolicyCockpitPropsSchema.safeParse({ policyRateStep: -3.5 }).success).toBe(false);
    expect(macroPolicyCockpitPropsSchema.safeParse({ policyRateStep: 5.5 }).success).toBe(false);
    expect(macroPolicyCockpitPropsSchema.safeParse({ fiscalImpulse: -3.1 }).success).toBe(false);
    expect(macroPolicyCockpitPropsSchema.safeParse({ fiscalImpulse: 4.2 }).success).toBe(false);
    expect(macroPolicyCockpitPropsSchema.safeParse({ credibility: 15 }).success).toBe(false);
    expect(macroPolicyCockpitPropsSchema.safeParse({ credibility: 105 }).success).toBe(false);
    expect(macroPolicyCockpitPropsSchema.safeParse({ policyRateStep: Number.NaN }).success).toBe(
      false,
    );
    expect(
      macroPolicyCockpitPropsSchema.safeParse({ fiscalImpulse: Number.POSITIVE_INFINITY }).success,
    ).toBe(false);
    expect(macroPolicyCockpitPropsSchema.safeParse({ extraKey: 123 }).success).toBe(false);
  });
});

describe('macro-policy-cockpit — invariantes macroeconômicos em 8 trimestres', () => {
  it('choque de oferta gera estagflação inicial (π ↑, ỹ ↓) e aperto monetário reduz inflação ao custo de vale mais fundo em T4', () => {
    const noHike = simulateMacroPolicyCockpit({
      shockType: 'supply',
      policyRateStep: 0.0,
      fiscalImpulse: 0.0,
      credibility: 75,
    });
    const firmHike = simulateMacroPolicyCockpit({
      shockType: 'supply',
      policyRateStep: 2.5,
      fiscalImpulse: 0.0,
      credibility: 75,
    });

    expect(noHike.series).toHaveLength(COCKPIT_HORIZON_QUARTERS + 1);
    expect(noHike.t0.inflationPct).toBe(INFLATION_TARGET_PCT);
    expect(noHike.t0.debtGdpPct).toBe(INITIAL_DEBT_GDP_PCT);
    expect(noHike.t0.exchangeIndex).toBe(INITIAL_EXCHANGE_INDEX);

    // Estagflação imediata em T1: inflação sobe acima da meta e produto cai abaixo do potencial
    expect(noHike.t1.inflationPct).toBeGreaterThan(INFLATION_TARGET_PCT + 2.0);
    expect(noHike.t1.outputGapPct).toBeLessThan(-1.0);

    // Dilema: subir juros derruba inflação em T8, mas aprofunda queda do hiato em T4
    expect(firmHike.t8.inflationPct).toBeLessThan(noHike.t8.inflationPct);
    expect(firmHike.t4.outputGapPct).toBeLessThan(noHike.t4.outputGapPct);
  });

  it('choque de demanda aquece produto e inflação na mesma direção e é estabilizado no preset "Choque de demanda contido"', () => {
    const contained = simulateMacroPolicyCockpit({
      shockType: 'demand',
      policyRateStep: 2.0,
      fiscalImpulse: -0.5,
      credibility: 85,
    });
    const unaddressed = simulateMacroPolicyCockpit({
      shockType: 'demand',
      policyRateStep: 0.0,
      fiscalImpulse: 0.0,
      credibility: 85,
    });

    // Choque inicial puxa π e ỹ ambos para cima
    expect(unaddressed.t1.inflationPct).toBeGreaterThan(INFLATION_TARGET_PCT);
    expect(unaddressed.t1.outputGapPct).toBeGreaterThan(1.5);
    expect(contained.t1.inflationPct).toBeGreaterThan(INFLATION_TARGET_PCT);
    expect(contained.t1.outputGapPct).toBeGreaterThan(1.0);

    // Política coordenada (juros + disciplina fiscal) estabiliza inflação perto da meta sem derrubar atividade
    expect(Math.abs(contained.t8.inflationPct - INFLATION_TARGET_PCT)).toBeLessThan(0.5);
    expect(contained.t8.inflationPct).toBeLessThan(unaddressed.t8.inflationPct);
    expect(contained.t4.outputGapPct).toBeGreaterThan(-0.5);
    expect(contained.t8.debtGdpPct).toBeLessThanOrEqual(INITIAL_DEBT_GDP_PCT);
  });

  it('maior credibilidade reduz desancoragem inflacionária e depreciação cambial sob o mesmo choque e postura', () => {
    const lowCred = simulateMacroPolicyCockpit({
      shockType: 'supply',
      policyRateStep: 1.5,
      fiscalImpulse: 0.0,
      credibility: 30,
    });
    const highCred = simulateMacroPolicyCockpit({
      shockType: 'supply',
      policyRateStep: 1.5,
      fiscalImpulse: 0.0,
      credibility: 95,
    });

    expect(highCred.t8.inflationPct).toBeLessThan(lowCred.t8.inflationPct - 2.0);
    expect(highCred.peakInflationPct).toBeLessThan(lowCred.peakInflationPct);
    expect(highCred.t8.exchangeIndex).toBeLessThan(lowCred.t8.exchangeIndex - 10);
  });

  it('impulso fiscal expansionista sem aperto monetário eleva dívida/PIB e inflação; "Expansão sem âncora" desancora π, E e b', () => {
    const fiscalNeutral = simulateMacroPolicyCockpit({
      shockType: 'demand',
      policyRateStep: 0.0,
      fiscalImpulse: 0.0,
      credibility: 70,
    });
    const fiscalExpansion = simulateMacroPolicyCockpit({
      shockType: 'demand',
      policyRateStep: 0.0,
      fiscalImpulse: 3.0,
      credibility: 70,
    });

    expect(fiscalExpansion.t8.debtGdpPct).toBeGreaterThan(fiscalNeutral.t8.debtGdpPct + 4.0);
    expect(fiscalExpansion.t8.debtGdpPct).toBeGreaterThan(INITIAL_DEBT_GDP_PCT);
    expect(fiscalExpansion.t8.inflationPct).toBeGreaterThan(fiscalNeutral.t8.inflationPct);
    expect(fiscalExpansion.peakInflationPct).toBeGreaterThan(fiscalNeutral.peakInflationPct + 1.0);

    // Preset 3: Expansão sem âncora
    const unanchored = simulateMacroPolicyCockpit({
      shockType: 'supply',
      policyRateStep: -1.0,
      fiscalImpulse: 3.0,
      credibility: 30,
    });

    expect(unanchored.unanchoredInflation).toBe(true);
    expect(unanchored.t8.inflationPct).toBeGreaterThan(8.0);
    expect(unanchored.t8.exchangeChangePct).toBeGreaterThan(25.0);
    expect(unanchored.t8.debtGdpPct).toBeGreaterThan(INITIAL_DEBT_GDP_PCT + 10.0);
  });
});

// @vitest-environment node
import { describe, expect, it } from 'vitest';
import { isWidgetDefinition } from '../types';
import {
  DEFAULT_DUAL_TRACK_REFORM_PROPS,
  DUAL_TRACK_HORIZON_YEARS,
  DUAL_TRACK_PRESETS,
  dualTrackReformPropsSchema,
  dualTrackReformWidget,
  simulateDualTrackReform,
  simulateDualTrackTrajectory,
} from './dual-track-reform';

describe('dual-track-reform widget — contrato e propsSchema', () => {
  it('satisfaz WidgetDefinition com id, bookSlug, kind e defaultProps congelados', () => {
    expect(isWidgetDefinition(dualTrackReformWidget)).toBe(true);
    expect(dualTrackReformWidget.id).toBe('dual-track-reform');
    expect(dualTrackReformWidget.bookSlug).toBe('china-moderna');
    expect(dualTrackReformWidget.kind).toBe('interactive_lab');
    expect(dualTrackReformWidget.defaultProps).toEqual({
      quotaShare: 60,
      marketFlexibility: 70,
      shockMode: false,
    });
  });

  it('valida defaultProps, objeto vazio (com defaults) e combinações válidas', () => {
    expect(dualTrackReformPropsSchema.safeParse(DEFAULT_DUAL_TRACK_REFORM_PROPS).success).toBe(true);

    const parsedEmpty = dualTrackReformPropsSchema.safeParse({});
    expect(parsedEmpty.success).toBe(true);
    if (parsedEmpty.success) {
      expect(parsedEmpty.data).toEqual(DEFAULT_DUAL_TRACK_REFORM_PROPS);
    }

    for (const preset of DUAL_TRACK_PRESETS) {
      const parsed = dualTrackReformPropsSchema.safeParse({
        quotaShare: preset.quotaShare,
        marketFlexibility: preset.marketFlexibility,
        shockMode: preset.shockMode,
      });
      expect(parsed.success).toBe(true);
    }
  });

  it('rejeita valores fora de faixa, tipos inválidos e campos extras (strict)', () => {
    expect(dualTrackReformPropsSchema.safeParse({ quotaShare: -1 }).success).toBe(false);
    expect(dualTrackReformPropsSchema.safeParse({ quotaShare: 101 }).success).toBe(false);
    expect(dualTrackReformPropsSchema.safeParse({ marketFlexibility: -5 }).success).toBe(false);
    expect(dualTrackReformPropsSchema.safeParse({ marketFlexibility: 120 }).success).toBe(false);
    expect(dualTrackReformPropsSchema.safeParse({ quotaShare: Number.NaN }).success).toBe(false);
    expect(dualTrackReformPropsSchema.safeParse({ shockMode: 'true' }).success).toBe(false);
    expect(dualTrackReformPropsSchema.safeParse({ quotaShare: '60' }).success).toBe(false);
    expect(dualTrackReformPropsSchema.safeParse({ extraField: 42 }).success).toBe(false);
  });
});

describe('dual-track-reform — invariantes econômicos do modelo (T0–T10)', () => {
  it('gera choque inflacionário e contração inicial mais severos em shockMode do que no preço duplo', () => {
    const dualTrack = simulateDualTrackReform({
      quotaShare: 60,
      marketFlexibility: 70,
      shockMode: false,
    });
    const shock = simulateDualTrackReform({
      quotaShare: 0,
      marketFlexibility: 100,
      shockMode: true,
    });

    // Terapia de choque gera inflação de pico muito maior e contração inicial abaixo de 100
    expect(shock.summary.peakInflation).toBeGreaterThan(dualTrack.summary.peakInflation * 1.8);
    expect(shock.summary.minOutput).toBeLessThan(90);

    // Preço duplo balanceado evita contração inicial e entrega maior produção acumulada em T10
    expect(dualTrack.summary.minOutput).toBeGreaterThanOrEqual(100);
    expect(dualTrack.summary.finalOutput).toBeGreaterThan(shock.summary.finalOutput);

    // Referência alterna corretamente para comparação direta
    expect(dualTrack.referenceLabel).toBe('Terapia de choque');
    expect(shock.referenceLabel).toBe('Preço duplo (1985)');
  });

  it('zera arbitragem guandao quando cota = 0 ou flexibilidade = 0 e maximiza em cota intermediária com alta flexibilidade', () => {
    const noQuota = simulateDualTrackTrajectory({
      quotaShare: 0,
      marketFlexibility: 80,
      shockMode: false,
    });
    const noFlexibility = simulateDualTrackTrajectory({
      quotaShare: 50,
      marketFlexibility: 0,
      shockMode: false,
    });
    const shock = simulateDualTrackTrajectory({
      quotaShare: 60,
      marketFlexibility: 70,
      shockMode: true,
    });

    expect(noQuota.series.every((p) => p.arbitragePressure === 0)).toBe(true);
    expect(noFlexibility.series.every((p) => p.arbitragePressure === 0)).toBe(true);
    expect(shock.series.every((p) => p.arbitragePressure === 0)).toBe(true);

    // Cota intermediária + alta diferença de preços gera arbitragem maior que extremos e baixa flexibilidade
    const peakMidHighFlex = simulateDualTrackTrajectory({
      quotaShare: 50,
      marketFlexibility: 90,
      shockMode: false,
    }).summary.peakArbitrage;

    const peakRigidPlan = simulateDualTrackTrajectory({
      quotaShare: 95,
      marketFlexibility: 90,
      shockMode: false,
    }).summary.peakArbitrage;

    const peakTinyQuota = simulateDualTrackTrajectory({
      quotaShare: 5,
      marketFlexibility: 90,
      shockMode: false,
    }).summary.peakArbitrage;

    const peakMidLowFlex = simulateDualTrackTrajectory({
      quotaShare: 50,
      marketFlexibility: 15,
      shockMode: false,
    }).summary.peakArbitrage;

    expect(peakMidHighFlex).toBeGreaterThan(peakRigidPlan);
    expect(peakMidHighFlex).toBeGreaterThan(peakTinyQuota);
    expect(peakMidHighFlex).toBeGreaterThan(peakMidLowFlex);
    expect(peakMidHighFlex).toBeGreaterThan(60);
  });

  it('expande estritamente a produção industrial na margem conforme marketFlexibility aumenta', () => {
    const flexLevels = [0, 20, 45, 70, 95] as const;
    const finalOutputs = flexLevels.map(
      (marketFlexibility) =>
        simulateDualTrackTrajectory({
          quotaShare: 60,
          marketFlexibility,
          shockMode: false,
        }).summary.finalOutput,
    );

    for (let i = 1; i < finalOutputs.length; i += 1) {
      expect(finalOutputs[i]).toBeGreaterThan(finalOutputs[i - 1]);
    }
  });

  it('reduz a fatia relativa da cota ao longo do tempo ("crescer para fora do plano") e mantém limites válidos', () => {
    const dualTrack = simulateDualTrackReform(DEFAULT_DUAL_TRACK_REFORM_PROPS);
    expect(dualTrack.series).toHaveLength(DUAL_TRACK_HORIZON_YEARS + 1);
    expect(dualTrack.series[0].year).toBe(0);
    expect(dualTrack.series[0].outputIndex).toBe(100);
    expect(dualTrack.summary.finalQuotaPct).toBeLessThan(DEFAULT_DUAL_TRACK_REFORM_PROPS.quotaShare);

    for (const preset of DUAL_TRACK_PRESETS) {
      const sim = simulateDualTrackReform({
        quotaShare: preset.quotaShare,
        marketFlexibility: preset.marketFlexibility,
        shockMode: preset.shockMode,
      });
      expect(sim.series).toHaveLength(DUAL_TRACK_HORIZON_YEARS + 1);
      for (const pt of sim.series) {
        expect(Number.isFinite(pt.outputIndex)).toBe(true);
        expect(Number.isFinite(pt.inflationPct)).toBe(true);
        expect(Number.isFinite(pt.arbitragePressure)).toBe(true);
        expect(pt.outputIndex).toBeGreaterThan(0);
        expect(pt.inflationPct).toBeGreaterThanOrEqual(0);
        expect(pt.arbitragePressure).toBeGreaterThanOrEqual(0);
        expect(pt.arbitragePressure).toBeLessThanOrEqual(100);
      }
    }
  });
});

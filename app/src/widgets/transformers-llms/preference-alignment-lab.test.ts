// @vitest-environment node
import { describe, expect, it } from 'vitest';
import { isWidgetDefinition } from '../types';
import {
  DEFAULT_PREFERENCE_ALIGNMENT_PROPS,
  DISCRETE_CANDIDATES,
  PREFERENCE_PRESETS,
  classifyPreferenceRegime,
  computeDiscreteOptimalPolicy,
  computePairAlignmentMetrics,
  dpoGradWeightFromMargin,
  dpoLossFromMargin,
  ipoLossFromMargin,
  preferenceAlignmentLabPropsSchema,
  preferenceAlignmentLabWidget,
  resolveInitialPreferenceState,
  sigmoid,
  simulatePreferenceAlignment,
} from './preference-alignment-lab';

describe('preference-alignment-lab widget — contrato e propsSchema (Zod strict)', () => {
  it('satisfaz WidgetDefinition com id, bookSlug e kind corretos', () => {
    expect(isWidgetDefinition(preferenceAlignmentLabWidget)).toBe(true);
    expect(preferenceAlignmentLabWidget.id).toBe('preference-alignment-lab');
    expect(preferenceAlignmentLabWidget.bookSlug).toBe('transformers-llms');
    expect(preferenceAlignmentLabWidget.kind).toBe('interactive_lab');
  });

  it('aceita defaultProps, objeto vazio e combinações válidas', () => {
    expect(
      preferenceAlignmentLabPropsSchema.safeParse(DEFAULT_PREFERENCE_ALIGNMENT_PROPS).success,
    ).toBe(true);
    expect(preferenceAlignmentLabPropsSchema.safeParse({}).success).toBe(true);
    expect(
      preferenceAlignmentLabPropsSchema.safeParse({
        beta: 0.25,
        logRatioW: 2.8,
        logRatioL: -2.0,
        preset: 'margem-correta',
      }).success,
    ).toBe(true);
    expect(
      preferenceAlignmentLabPropsSchema.safeParse({
        beta: 0.45,
        logRatioW: -3.0,
        logRatioL: 3.0,
        preset: 'inversao-severa',
      }).success,
    ).toBe(true);
    expect(
      preferenceAlignmentLabPropsSchema.safeParse({
        beta: 0.85,
        preset: 'beta-alto',
      }).success,
    ).toBe(true);
  });

  it('rejeita entradas inválidas e campos extras (Zod .strict())', () => {
    expect(preferenceAlignmentLabPropsSchema.safeParse({ preset: 'ppo' }).success).toBe(false);
    expect(preferenceAlignmentLabPropsSchema.safeParse({ beta: 0 }).success).toBe(false);
    expect(preferenceAlignmentLabPropsSchema.safeParse({ beta: -0.2 }).success).toBe(false);
    expect(preferenceAlignmentLabPropsSchema.safeParse({ beta: 1.5 }).success).toBe(false);
    expect(preferenceAlignmentLabPropsSchema.safeParse({ beta: Number.NaN }).success).toBe(false);
    expect(preferenceAlignmentLabPropsSchema.safeParse({ logRatioW: 5 }).success).toBe(false);
    expect(preferenceAlignmentLabPropsSchema.safeParse({ logRatioL: -5 }).success).toBe(false);
    expect(preferenceAlignmentLabPropsSchema.safeParse({ extraField: true }).success).toBe(false);
  });

  it('resolve estado inicial para todos os presets e respeita sobrescritas explícitas', () => {
    for (const preset of PREFERENCE_PRESETS) {
      const resolved = resolveInitialPreferenceState({ preset: preset.id });
      expect(resolved).toEqual({
        beta: preset.beta,
        logRatioW: preset.logRatioW,
        logRatioL: preset.logRatioL,
      });
    }

    const overridden = resolveInitialPreferenceState({
      preset: 'inversao-severa',
      beta: 0.2,
      logRatioW: 1.5,
    });
    expect(overridden.beta).toBe(0.2);
    expect(overridden.logRatioW).toBe(1.5);
    expect(overridden.logRatioL).toBe(3.0);
  });
});

describe('Identidades matemáticas do DPO, peso de gradiente e IPO', () => {
  it('satisfaz σ(h) + σ(−h) = 1 para margens negativas, nulas e positivas', () => {
    const margins = [-20, -4, -2.7, -0.5, 0, 0.5, 1.2, 4, 20];
    for (const h of margins) {
      expect(sigmoid(h) + sigmoid(-h)).toBeCloseTo(1, 12);
      expect(sigmoid(h) + dpoGradWeightFromMargin(h)).toBeCloseTo(1, 12);
    }
  });

  it('satisfaz L_DPO(0) = ln 2 e dL_DPO/dh = −w_grad numericamente', () => {
    expect(dpoLossFromMargin(0)).toBeCloseTo(Math.LN2, 12);
    expect(dpoGradWeightFromMargin(0)).toBeCloseTo(0.5, 12);

    const eps = 1e-6;
    for (const h of [-3.5, -1.0, 0, 1.2, 3.0]) {
      const numDeriv = (dpoLossFromMargin(h + eps) - dpoLossFromMargin(h - eps)) / (2 * eps);
      expect(numDeriv).toBeCloseTo(-dpoGradWeightFromMargin(h), 7);
    }
  });

  it('faz w_grad → 1 sob inversão severa e w_grad → 0 sob margem grande positiva', () => {
    const severe = computePairAlignmentMetrics({ beta: 0.8, logRatioW: -4, logRatioL: 4 });
    expect(severe.marginH).toBeCloseTo(-6.4, 12);
    expect(severe.gradWeight).toBeGreaterThan(0.998);
    expect(severe.prefProb).toBeLessThan(0.002);
    expect(severe.dpoLoss).toBeGreaterThan(6.4);

    const largePos = computePairAlignmentMetrics({ beta: 0.8, logRatioW: 4, logRatioL: -4 });
    expect(largePos.marginH).toBeCloseTo(6.4, 12);
    expect(largePos.gradWeight).toBeLessThan(0.002);
    expect(largePos.prefProb).toBeGreaterThan(0.998);
    expect(largePos.dpoLoss).toBeLessThan(0.002);

    // IPO minimiza exatamente em h = 0,5 e penaliza margens excessivas
    expect(ipoLossFromMargin(0.5)).toBeCloseTo(0, 12);
    expect(ipoLossFromMargin(largePos.marginH)).toBeGreaterThan(30);
  });
});

describe('Política ótima fechada π*(β) e monotonicidade de D_KL', () => {
  it('conserva exatamente ∑ π*(y) = 1 em todo o domínio β ∈ [0,02, 1,0]', () => {
    const refSum = DISCRETE_CANDIDATES.reduce((acc, c) => acc + c.piRef, 0);
    expect(refSum).toBeCloseTo(1, 12);

    const betas = [0.02, 0.05, 0.1, 0.25, 0.45, 0.7, 0.85, 1.0];
    for (const beta of betas) {
      const res = computeDiscreteOptimalPolicy(beta);
      const sumStar = res.candidates.reduce((acc, c) => acc + c.piStar, 0);
      expect(sumStar).toBeCloseTo(1, 12);
      for (const c of res.candidates) {
        expect(c.piStar).toBeGreaterThanOrEqual(0);
        expect(c.piStar).toBeLessThanOrEqual(1);
      }
      // Política ótima nunca reduz a recompensa esperada em relação a π_ref
      expect(res.expectedRewardStar).toBeGreaterThan(res.expectedRewardRef);
    }

    // No limite β = 0,02, concentra-se quase totalmente na resposta de maior recompensa (y1)
    const extremeLow = computeDiscreteOptimalPolicy(0.02);
    expect(extremeLow.candidates[0].piStar).toBeGreaterThan(0.999999);
    expect(extremeLow.klNats).toBeCloseTo(Math.log(1 / 0.2), 4);
  });

  it('reduz D_KL(π* ‖ π_ref) estritamente de forma monotônica conforme β cresce', () => {
    const betas = [0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.7, 0.85, 1.0];
    let prevKl = Number.POSITIVE_INFINITY;
    let prevExpectedReward = Number.POSITIVE_INFINITY;

    for (const beta of betas) {
      const res = computeDiscreteOptimalPolicy(beta);
      expect(res.klNats).toBeLessThan(prevKl);
      expect(res.expectedRewardStar).toBeLessThan(prevExpectedReward);
      prevKl = res.klNats;
      prevExpectedReward = res.expectedRewardStar;
    }
  });

  it('classifica corretamente os regimes para os 3 presets e gera curvas válidas', () => {
    const simAligned = simulatePreferenceAlignment(
      resolveInitialPreferenceState({ preset: 'margem-correta' }),
    );
    const simInversion = simulatePreferenceAlignment(
      resolveInitialPreferenceState({ preset: 'inversao-severa' }),
    );
    const simBetaAlto = simulatePreferenceAlignment(
      resolveInitialPreferenceState({ preset: 'beta-alto' }),
    );

    expect(simAligned.regime).toBe('aligned-margin');
    expect(simInversion.regime).toBe('severe-inversion');
    expect(simBetaAlto.regime).toBe('high-beta-anchor');
    expect(classifyPreferenceRegime(0, 0.25)).toBe('uncertain-boundary');
    expect(classifyPreferenceRegime(3.0, 0.3)).toBe('saturated-margin');
    expect(simAligned.curvePoints.length).toBeGreaterThan(100);
    expect(simBetaAlto.discrete.klNats).toBeLessThan(simAligned.discrete.klNats);
  });
});

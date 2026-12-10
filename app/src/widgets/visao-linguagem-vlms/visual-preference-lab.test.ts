import { describe, expect, it } from 'vitest';
import {
  DEFAULT_VISUAL_PREFERENCE_PROPS,
  MDPO_ANCHOR_DELTA,
  VISUAL_PREFERENCE_PRESETS,
  computeVisualPreference,
  visualPreferenceLabPropsSchema,
  visualPreferenceLabWidget,
} from './visual-preference-lab';

describe('visual-preference-lab widget contract & math', () => {
  it('validates defaultProps and presets while rejecting invalid payloads', () => {
    expect(visualPreferenceLabWidget.id).toBe('visual-preference-lab');
    expect(visualPreferenceLabWidget.bookSlug).toBe('visao-linguagem-vlms');
    expect(visualPreferenceLabWidget.kind).toBe('interactive_lab');

    const parsedEmpty = visualPreferenceLabPropsSchema.safeParse({});
    expect(parsedEmpty.success).toBe(true);
    if (parsedEmpty.success) {
      expect(parsedEmpty.data).toEqual(DEFAULT_VISUAL_PREFERENCE_PROPS);
    }

    for (const preset of VISUAL_PREFERENCE_PRESETS) {
      expect(visualPreferenceLabPropsSchema.safeParse(preset.params).success).toBe(true);
    }

    expect(visualPreferenceLabPropsSchema.safeParse({ method: 'ppo' }).success).toBe(false);
    expect(visualPreferenceLabPropsSchema.safeParse({ beta: 0.01 }).success).toBe(false);
    expect(visualPreferenceLabPropsSchema.safeParse({ beta: 0.9 }).success).toBe(false);
    expect(visualPreferenceLabPropsSchema.safeParse({ priorBias: -0.5 }).success).toBe(false);
    expect(visualPreferenceLabPropsSchema.safeParse({ priorBias: 4.5 }).success).toBe(false);
    expect(visualPreferenceLabPropsSchema.safeParse({ imageSignal: -1.5 }).success).toBe(false);
    expect(visualPreferenceLabPropsSchema.safeParse({ imageSignal: 5.0 }).success).toBe(false);
    expect(visualPreferenceLabPropsSchema.safeParse({ unknownProp: 1 }).success).toBe(false);
  });

  it('computes exact DPO, CoPO, anchor and mDPO losses and margins', () => {
    const res = computeVisualPreference(DEFAULT_VISUAL_PREFERENCE_PROPS);
    const { beta, priorBias, imageSignal } = DEFAULT_VISUAL_PREFERENCE_PROPS;

    expect(res.responseMargin).toBeCloseTo(beta * (imageSignal - priorBias), 10);
    expect(res.imageMargin).toBeCloseTo(beta * imageSignal, 10);
    expect(res.anchorMargin).toBeCloseTo(beta * imageSignal - MDPO_ANCHOR_DELTA, 10);
    expect(res.mdpoLoss).toBeCloseTo(res.dpoLoss + res.copoLoss + res.anchorLoss, 10);
    expect(res.activeLoss).toBe(res.dpoLoss);
    expect(res.dpoHallucinationProb).toBeGreaterThan(0.5);
  });

  it('keeps CoPO invariant to linguistic priorBias while DPO degrades monotonically', () => {
    const lowPrior = computeVisualPreference({
      method: 'mdpo',
      beta: 0.3,
      priorBias: 0.5,
      imageSignal: 2.0,
    });
    const highPrior = computeVisualPreference({
      method: 'mdpo',
      beta: 0.3,
      priorBias: 3.5,
      imageSignal: 2.0,
    });

    expect(highPrior.imageMargin).toBeCloseTo(lowPrior.imageMargin, 10);
    expect(highPrior.copoLoss).toBeCloseTo(lowPrior.copoLoss, 10);
    expect(highPrior.anchorLoss).toBeCloseTo(lowPrior.anchorLoss, 10);
    expect(highPrior.dpoLoss).toBeGreaterThan(lowPrior.dpoLoss);
    expect(highPrior.dpoHallucinationProb).toBeGreaterThan(lowPrior.dpoHallucinationProb);
  });

  it('amplifies visual sensitivity and lowers hallucination probability under mDPO when imageSignal > 0', () => {
    const preset2 = VISUAL_PREFERENCE_PRESETS[1].params;
    const res = computeVisualPreference(preset2);

    expect(res.responseMargin).toBeLessThan(0);
    expect(res.dpoHallucinationProb).toBeGreaterThan(0.5);
    expect(res.mdpoEffectiveMargin).toBeGreaterThan(0);
    expect(res.mdpoHallucinationProb).toBeLessThan(0.5);
    expect(res.mdpoVisualSensitivity).toBeGreaterThan(res.dpoVisualSensitivity);
    expect(res.visualSensitivityGain).toBeGreaterThan(1.5);
    expect(res.activeLoss).toBe(res.mdpoLoss);
  });
});

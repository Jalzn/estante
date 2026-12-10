import { describe, expect, it } from 'vitest';
import {
  CONTRASTIVE_CLIP_PRESETS,
  DEFAULT_CONTRASTIVE_CLIP_PROPS,
  EASY_NEGATIVE_SIM,
  POSITIVE_DIAG_SIM,
  computeContrastiveMatrix,
  contrastiveClipLabPropsSchema,
  contrastiveClipLabWidget,
} from './contrastive-clip-lab';

describe('contrastive-clip-lab widget contract & math', () => {
  it('validates defaultProps and presets while rejecting invalid payloads', () => {
    expect(contrastiveClipLabWidget.id).toBe('contrastive-clip-lab');
    expect(contrastiveClipLabWidget.bookSlug).toBe('visao-linguagem-vlms');
    expect(contrastiveClipLabWidget.kind).toBe('interactive_lab');

    const parsedEmpty = contrastiveClipLabPropsSchema.safeParse({});
    expect(parsedEmpty.success).toBe(true);
    if (parsedEmpty.success) {
      expect(parsedEmpty.data).toEqual(DEFAULT_CONTRASTIVE_CLIP_PROPS);
    }

    for (const preset of CONTRASTIVE_CLIP_PRESETS) {
      expect(contrastiveClipLabPropsSchema.safeParse(preset.params).success).toBe(true);
    }

    expect(contrastiveClipLabPropsSchema.safeParse({ lossType: 'triplet' }).success).toBe(false);
    expect(contrastiveClipLabPropsSchema.safeParse({ temperature: 0.001 }).success).toBe(false);
    expect(contrastiveClipLabPropsSchema.safeParse({ temperature: 1.2 }).success).toBe(false);
    expect(contrastiveClipLabPropsSchema.safeParse({ siglipBias: 2 }).success).toBe(false);
    expect(contrastiveClipLabPropsSchema.safeParse({ hardNegativeSim: 0.99 }).success).toBe(false);
    expect(contrastiveClipLabPropsSchema.safeParse({ extraKey: true }).success).toBe(false);
  });

  it('produces valid 4x4 softmax probability distributions and expected diagonal/easy structure', () => {
    const res = computeContrastiveMatrix(DEFAULT_CONTRASTIVE_CLIP_PROPS);
    expect(res.cosineMatrix).toHaveLength(4);
    expect(res.infonceProbs).toHaveLength(4);
    expect(res.siglipProbs).toHaveLength(4);

    for (let i = 0; i < 4; i += 1) {
      expect(res.cosineMatrix[i][i]).toBe(POSITIVE_DIAG_SIM);
      const rowSum = res.infonceProbs[i].reduce((acc, v) => acc + v, 0);
      expect(rowSum).toBeCloseTo(1.0, 10);
      for (let j = 0; j < 4; j += 1) {
        expect(res.siglipProbs[i][j]).toBeGreaterThan(0);
        expect(res.siglipProbs[i][j]).toBeLessThan(1);
      }
    }
    expect(res.cosineMatrix[0][2]).toBe(EASY_NEGATIVE_SIM);
    expect(res.normalizedEntropy).toBeGreaterThanOrEqual(0);
    expect(res.normalizedEntropy).toBeLessThanOrEqual(1);
  });

  it('sharpens diagonal probability and lowers entropy as temperature decreases', () => {
    const sharp = computeContrastiveMatrix({
      lossType: 'infonce',
      temperature: 0.07,
      siglipBias: -10,
      hardNegativeSim: 0.6,
    });
    const smooth = computeContrastiveMatrix({
      lossType: 'infonce',
      temperature: 0.35,
      siglipBias: -10,
      hardNegativeSim: 0.6,
    });

    expect(sharp.infonceDiagProb).toBeGreaterThan(smooth.infonceDiagProb);
    expect(sharp.normalizedEntropy).toBeLessThan(smooth.normalizedEntropy);
    expect(sharp.infonceLoss).toBeLessThan(smooth.infonceLoss);
    expect(sharp.infonceHardNegGrad).toBeGreaterThan(sharp.infonceEasyNegGrad);
  });

  it('amplifies SigLIP hard-negative gradient when hardNegativeSim crosses threshold -b*tau', () => {
    const mild = computeContrastiveMatrix({
      lossType: 'siglip',
      temperature: 0.07,
      siglipBias: -10,
      hardNegativeSim: 0.5,
    });
    const severe = computeContrastiveMatrix({
      lossType: 'siglip',
      temperature: 0.07,
      siglipBias: -10,
      hardNegativeSim: 0.78,
    });

    expect(severe.siglipLoss).toBeGreaterThan(mild.siglipLoss);
    expect(severe.siglipHardNegGrad).toBeGreaterThan(mild.siglipHardNegGrad);
    expect(severe.siglipHardNegGrad).toBeGreaterThan(severe.siglipEasyNegGrad * 100);
    expect(severe.activeLoss).toBe(severe.siglipLoss);
    expect(severe.avgDiagProb).toBe(severe.siglipDiagProb);
  });
});

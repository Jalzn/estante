import { describe, expect, it } from 'vitest';
import {
  DEFAULT_VLM_INFERENCE_PRUNING_PROPS,
  H100_BF16_TFLOPS,
  H100_HBM_TBPS,
  PRISMA_8B_KV_KIB_PER_TOKEN_LAYER,
  PRISMA_8B_LAYERS,
  PRISMA_8B_WEIGHTS_GIB,
  VLM_INFERENCE_PRUNING_PRESETS,
  computeInferencePruning,
  prisma8bLayerPrefillFlops,
  vlmInferencePruningLabPropsSchema,
  vlmInferencePruningLabWidget,
} from './vlm-inference-pruning-lab';

describe('vlm-inference-pruning-lab widget contract & math', () => {
  it('validates widget metadata, defaultProps and presets while rejecting invalid payloads', () => {
    expect(vlmInferencePruningLabWidget.id).toBe('vlm-inference-pruning-lab');
    expect(vlmInferencePruningLabWidget.bookSlug).toBe('visao-linguagem-vlms');
    expect(vlmInferencePruningLabWidget.kind).toBe('interactive_lab');

    const parsedEmpty = vlmInferencePruningLabPropsSchema.safeParse({});
    expect(parsedEmpty.success).toBe(true);
    if (parsedEmpty.success) {
      expect(parsedEmpty.data).toEqual(DEFAULT_VLM_INFERENCE_PRUNING_PROPS);
    }

    expect(VLM_INFERENCE_PRUNING_PRESETS).toHaveLength(3);
    for (const preset of VLM_INFERENCE_PRUNING_PRESETS) {
      expect(vlmInferencePruningLabPropsSchema.safeParse(preset.params).success).toBe(true);
    }

    // Rejeições de fronteira e campo extra
    expect(vlmInferencePruningLabPropsSchema.safeParse({ visualTokens: 128 }).success).toBe(false);
    expect(vlmInferencePruningLabPropsSchema.safeParse({ visualTokens: 8192 }).success).toBe(false);
    expect(vlmInferencePruningLabPropsSchema.safeParse({ textTokens: 32 }).success).toBe(false);
    expect(vlmInferencePruningLabPropsSchema.safeParse({ textTokens: 2048 }).success).toBe(false);
    expect(vlmInferencePruningLabPropsSchema.safeParse({ pruneLayerK: 0 }).success).toBe(false);
    expect(vlmInferencePruningLabPropsSchema.safeParse({ pruneLayerK: 17 }).success).toBe(false);
    expect(vlmInferencePruningLabPropsSchema.safeParse({ retainRatio: 0.05 }).success).toBe(false);
    expect(vlmInferencePruningLabPropsSchema.safeParse({ retainRatio: 1.05 }).success).toBe(false);
    expect(vlmInferencePruningLabPropsSchema.safeParse({ batchSize: 0 }).success).toBe(false);
    expect(vlmInferencePruningLabPropsSchema.safeParse({ batchSize: 64 }).success).toBe(false);
    expect(vlmInferencePruningLabPropsSchema.safeParse({ unknownProp: true }).success).toBe(false);
  });

  it('computes exact Prisma-8B FLOPs, KV cache, TTFT and TPOT across the 3 presets', () => {
    expect(PRISMA_8B_WEIGHTS_GIB).toBeCloseTo((8_030_261_248 * 2) / 1024 ** 3, 12);
    expect(PRISMA_8B_WEIGHTS_GIB).toBeCloseTo(14.957527, 5);

    // Preset 1: Sem poda (1024 vis, 256 txt, K=2, R=1.0, B=4)
    const base = computeInferencePruning(VLM_INFERENCE_PRUNING_PRESETS[0].params);
    expect(base.seqLenBefore).toBe(1280);
    expect(base.seqLenAfter).toBe(1280);
    expect(base.keptVisualTokens).toBe(1024);
    expect(base.prunedVisualTokens).toBe(0);
    expect(base.flopsReductionRatio).toBe(0);
    expect(base.kvReductionRatio).toBe(0);
    expect(base.prefillSpeedup).toBeCloseTo(1.0, 10);
    expect(base.baseKvCacheMib).toBeCloseTo(640.0, 10);
    expect(base.fastvKvCacheMib).toBeCloseTo(640.0, 10);
    expect(base.baseTtftMs).toBeCloseTo((base.basePrefillTflops / H100_BF16_TFLOPS) * 1000, 10);
    expect(base.fastvTtftMs).toBeCloseTo(base.baseTtftMs, 10);
    expect(base.baseTpotMs).toBeCloseTo(4.9945108, 5);
    expect(base.fastvTpotMs).toBeCloseTo(4.9945108, 5);
    expect(base.attentionRetentionRatio).toBe(1.0);

    // Preset 2: FastV padrão (1024 vis, 256 txt, K=2, R=0.5, B=4)
    const std = computeInferencePruning(VLM_INFERENCE_PRUNING_PRESETS[1].params);
    expect(std.keptVisualTokens).toBe(512);
    expect(std.prunedVisualTokens).toBe(512);
    expect(std.seqLenBefore).toBe(1280);
    expect(std.seqLenAfter).toBe(768);
    expect(std.layers).toHaveLength(PRISMA_8B_LAYERS);
    expect(std.layers[1].totalTokensActive).toBe(1280); // L2 densa
    expect(std.layers[2].totalTokensActive).toBe(768); // L3 podada

    const expectedKvKibStd =
      4 * (2 * 1280 + 30 * 768) * PRISMA_8B_KV_KIB_PER_TOKEN_LAYER;
    expect(std.fastvKvCacheMib).toBeCloseTo(expectedKvKibStd / 1024, 10);
    // Redução de KV exata: (30 * 512) / (32 * 1280) = 15360 / 40960 = 0.375 = 37.5%
    expect(std.kvReductionRatio).toBeCloseTo(0.375, 10);

    const expectedFlopsStd =
      (4 * (2 * prisma8bLayerPrefillFlops(1280) + 30 * prisma8bLayerPrefillFlops(768))) / 1e12;
    expect(std.fastvPrefillTflops).toBeCloseTo(expectedFlopsStd, 10);
    expect(std.flopsReductionRatio).toBeGreaterThan(0.38);
    expect(std.flopsReductionRatio).toBeLessThan(0.41);

    const expectedTpotStd =
      (PRISMA_8B_WEIGHTS_GIB * 1024 ** 3 + expectedKvKibStd * 1024) /
      ((H100_HBM_TBPS * 1e12) / 1000);
    expect(std.baseTpotMs).toBeCloseTo(4.9945108, 5);
    expect(std.fastvTpotMs).toBeCloseTo(expectedTpotStd, 10);
    expect(std.fastvTpotMs).toBeCloseTo(4.9193889, 5);

    // Preset 3: Poda agressiva 4K (4096 vis, 256 txt, K=2, R=0.25, B=4)
    const agg = computeInferencePruning(VLM_INFERENCE_PRUNING_PRESETS[2].params);
    expect(agg.keptVisualTokens).toBe(1024);
    expect(agg.prunedVisualTokens).toBe(3072);
    expect(agg.seqLenBefore).toBe(4352);
    expect(agg.seqLenAfter).toBe(1280);
    // Redução de KV exata: (30 * 3072) / (32 * 4352) = 92160 / 139264
    expect(agg.kvReductionRatio).toBeCloseTo(92160 / 139264, 10);
    expect(agg.flopsReductionRatio).toBeGreaterThan(0.68);
    expect(agg.prefillSpeedup).toBeGreaterThan(3.1);
    expect(agg.baseTpotMs).toBeCloseTo(5.4752907, 5);
    expect(agg.fastvTpotMs).toBeCloseTo(5.0245595, 5);
  });

  it('enforces ceiling rounding, linear batch scaling and monotonic tradeoffs in K and R', () => {
    // Arredondamento ceil(0.15 * 384) = ceil(57.6) = 58
    const odd = computeInferencePruning({
      visualTokens: 384,
      textTokens: 128,
      pruneLayerK: 2,
      retainRatio: 0.15,
      batchSize: 1,
    });
    expect(odd.keptVisualTokens).toBe(58);
    expect(odd.seqLenAfter).toBe(186);

    // Escala linear com batchSize B em FLOPs, TTFT e KV cache; TPOT cresce com B
    const b1 = computeInferencePruning({ ...DEFAULT_VLM_INFERENCE_PRUNING_PROPS, batchSize: 1 });
    const b16 = computeInferencePruning({ ...DEFAULT_VLM_INFERENCE_PRUNING_PROPS, batchSize: 16 });
    expect(b16.fastvPrefillTflops).toBeCloseTo(b1.fastvPrefillTflops * 16, 10);
    expect(b16.fastvKvCacheMib).toBeCloseTo(b1.fastvKvCacheMib * 16, 10);
    expect(b16.fastvTpotMs).toBeGreaterThan(b1.fastvTpotMs);
    expect(b16.kvDecodeBandwidthShare).toBeGreaterThan(b1.kvDecodeBandwidthShare);

    // Monotonicidade em K (podar mais tarde reduz economia mas aumenta retenção de atenção)
    const k1 = computeInferencePruning({ ...DEFAULT_VLM_INFERENCE_PRUNING_PROPS, pruneLayerK: 1 });
    const k2 = computeInferencePruning({ ...DEFAULT_VLM_INFERENCE_PRUNING_PROPS, pruneLayerK: 2 });
    const k8 = computeInferencePruning({ ...DEFAULT_VLM_INFERENCE_PRUNING_PROPS, pruneLayerK: 8 });
    expect(k1.flopsReductionRatio).toBeGreaterThan(k2.flopsReductionRatio);
    expect(k2.flopsReductionRatio).toBeGreaterThan(k8.flopsReductionRatio);
    expect(k1.attentionRetentionRatio).toBeLessThan(k2.attentionRetentionRatio);
    expect(k2.attentionRetentionRatio).toBeLessThan(k8.attentionRetentionRatio);

    // Monotonicidade em R (reter mais tokens aumenta FLOPs, KV e retenção de atenção)
    const r25 = computeInferencePruning({ ...DEFAULT_VLM_INFERENCE_PRUNING_PROPS, retainRatio: 0.25 });
    const r50 = computeInferencePruning({ ...DEFAULT_VLM_INFERENCE_PRUNING_PROPS, retainRatio: 0.5 });
    const r75 = computeInferencePruning({ ...DEFAULT_VLM_INFERENCE_PRUNING_PROPS, retainRatio: 0.75 });
    expect(r25.fastvPrefillTflops).toBeLessThan(r50.fastvPrefillTflops);
    expect(r50.fastvPrefillTflops).toBeLessThan(r75.fastvPrefillTflops);
    expect(r25.attentionRetentionRatio).toBeLessThan(r50.attentionRetentionRatio);
    expect(r50.attentionRetentionRatio).toBeLessThan(r75.attentionRetentionRatio);
  });
});

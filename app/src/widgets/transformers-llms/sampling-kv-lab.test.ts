// @vitest-environment node
import { describe, expect, it } from 'vitest';
import { isWidgetDefinition } from '../types';
import {
  BYTES_PER_GIB,
  DEFAULT_SAMPLING_KV_PROPS,
  DISTRIBUTION_PRESETS,
  H100_RIDGE_POINT,
  H100_VRAM_GIB,
  LUMEN_7B_COMPUTE_CEILING_TOKS,
  LUMEN_7B_WEIGHTS_GIB,
  buildThroughputComparisonSeries,
  computeKvCacheBytes,
  computeKvRooflineMetrics,
  getDistributionPreset,
  resolveInitialSamplingKvState,
  samplingKvLabPropsSchema,
  samplingKvLabWidget,
  shannonEntropyBits,
  simulateSampling,
  softmaxWithTemperature,
} from './sampling-kv-lab';

describe('sampling-kv-lab widget — contrato e propsSchema (Zod .strict())', () => {
  it('satisfaz WidgetDefinition com id, bookSlug e kind corretos', () => {
    expect(isWidgetDefinition(samplingKvLabWidget)).toBe(true);
    expect(samplingKvLabWidget.id).toBe('sampling-kv-lab');
    expect(samplingKvLabWidget.bookSlug).toBe('transformers-llms');
    expect(samplingKvLabWidget.kind).toBe('interactive_lab');
  });

  it('aceita defaultProps, objeto vazio e combinações válidas', () => {
    expect(samplingKvLabPropsSchema.safeParse(DEFAULT_SAMPLING_KV_PROPS).success).toBe(true);
    expect(samplingKvLabPropsSchema.safeParse({}).success).toBe(true);
    expect(
      samplingKvLabPropsSchema.safeParse({
        temperature: 0.1,
        topK: 1,
        topP: 0.1,
        minP: 0.0,
        batchSize: 1,
        contextLen: 256,
        attentionType: 'mha',
      }).success,
    ).toBe(true);
    expect(
      samplingKvLabPropsSchema.safeParse({
        temperature: 2.0,
        topK: 8,
        topP: 1.0,
        minP: 0.5,
        batchSize: 256,
        contextLen: 32768,
        attentionType: 'mqa',
      }).success,
    ).toBe(true);
  });

  it('rejeita valores fora de faixa, não-inteiros e campos extras (Zod .strict())', () => {
    expect(samplingKvLabPropsSchema.safeParse({ temperature: 0 }).success).toBe(false);
    expect(samplingKvLabPropsSchema.safeParse({ temperature: 2.5 }).success).toBe(false);
    expect(samplingKvLabPropsSchema.safeParse({ temperature: Number.NaN }).success).toBe(false);
    expect(samplingKvLabPropsSchema.safeParse({ topK: 0 }).success).toBe(false);
    expect(samplingKvLabPropsSchema.safeParse({ topK: 9 }).success).toBe(false);
    expect(samplingKvLabPropsSchema.safeParse({ topK: 3.5 }).success).toBe(false);
    expect(samplingKvLabPropsSchema.safeParse({ topP: 0.05 }).success).toBe(false);
    expect(samplingKvLabPropsSchema.safeParse({ topP: 1.05 }).success).toBe(false);
    expect(samplingKvLabPropsSchema.safeParse({ minP: -0.01 }).success).toBe(false);
    expect(samplingKvLabPropsSchema.safeParse({ minP: 0.6 }).success).toBe(false);
    expect(samplingKvLabPropsSchema.safeParse({ batchSize: 0 }).success).toBe(false);
    expect(samplingKvLabPropsSchema.safeParse({ batchSize: 1024 }).success).toBe(false);
    expect(samplingKvLabPropsSchema.safeParse({ contextLen: 128 }).success).toBe(false);
    expect(samplingKvLabPropsSchema.safeParse({ contextLen: 65536 }).success).toBe(false);
    expect(samplingKvLabPropsSchema.safeParse({ attentionType: 'mla' }).success).toBe(false);
    expect(samplingKvLabPropsSchema.safeParse({ preset: 'confiante' }).success).toBe(false);
    expect(samplingKvLabPropsSchema.safeParse({ extraField: true }).success).toBe(false);
  });

  it('resolve estado inicial respeitando sobrescritas parciais', () => {
    const resolved = resolveInitialSamplingKvState({
      temperature: 1.2,
      attentionType: 'mqa',
      batchSize: 64,
    });
    expect(resolved.temperature).toBe(1.2);
    expect(resolved.attentionType).toBe('mqa');
    expect(resolved.batchSize).toBe(64);
    expect(resolved.topK).toBe(DEFAULT_SAMPLING_KV_PROPS.topK);
    expect(resolved.contextLen).toBe(DEFAULT_SAMPLING_KV_PROPS.contextLen);
  });
});

describe('Simulador de Amostragem — conservação, entropia e filtros', () => {
  it('conserva exatamente ∑ p̃ = 1 em todos os presets e combinações de filtros', () => {
    const configs = [
      { temperature: 0.2, topK: 8, topP: 1.0, minP: 0.0 },
      { temperature: 0.8, topK: 5, topP: 0.85, minP: 0.05 },
      { temperature: 1.5, topK: 3, topP: 0.6, minP: 0.2 },
      { temperature: 2.0, topK: 8, topP: 0.5, minP: 0.5 },
    ];

    for (const preset of DISTRIBUTION_PRESETS) {
      expect(preset.candidates).toHaveLength(8);
      for (const cfg of configs) {
        const res = simulateSampling({ candidates: preset.candidates, ...cfg });
        const rawSum = res.tokens.reduce((acc, t) => acc + t.rawProb, 0);
        const finalSum = res.tokens.reduce((acc, t) => acc + t.finalProb, 0);

        expect(rawSum).toBeCloseTo(1, 12);
        expect(finalSum).toBeCloseTo(1, 12);
        expect(res.activeCount).toBeGreaterThanOrEqual(1);
        for (const tok of res.tokens) {
          expect(tok.finalProb).toBeGreaterThanOrEqual(0);
          expect(tok.finalProb).toBeLessThanOrEqual(1);
          if (!tok.kept) {
            expect(tok.finalProb).toBe(0);
            expect(tok.prunedBy.length).toBeGreaterThan(0);
          }
        }
      }
    }
  });

  it('garante monotonicidade estrita da entropia bruta H(τ) com a temperatura', () => {
    const temps = [0.1, 0.25, 0.5, 0.8, 1.0, 1.4, 2.0];

    for (const preset of DISTRIBUTION_PRESETS) {
      const logits = preset.candidates.map((c) => c.logit);
      let prevH = -1;
      for (const temp of temps) {
        const probs = softmaxWithTemperature(logits, temp);
        const h = shannonEntropyBits(probs);
        expect(h).toBeGreaterThan(prevH);
        expect(h).toBeLessThanOrEqual(Math.log2(logits.length) + 1e-12);
        prevH = h;
      }
    }
  });

  it('produz decodificação gulosa (suporte = 1, p_max = 1, H = 0) quando topK = 1', () => {
    for (const preset of DISTRIBUTION_PRESETS) {
      const res = simulateSampling({
        candidates: preset.candidates,
        temperature: 1.4,
        topK: 1,
        topP: 1.0,
        minP: 0.0,
      });

      expect(res.activeCount).toBe(1);
      expect(res.finalMaxProb).toBeCloseTo(1, 12);
      expect(res.truncatedEntropyBits).toBeCloseTo(0, 12);
      expect(res.tokens[0].kept).toBe(true);
      for (let i = 1; i < res.tokens.length; i += 1) {
        expect(res.tokens[i].kept).toBe(false);
        expect(res.tokens[i].finalProb).toBe(0);
        expect(res.tokens[i].prunedBy).toContain('top-k');
      }
    }
  });

  it('garante que minP preserva sempre o token máximo e poda tokens abaixo de minP · p_max', () => {
    const preset = getDistributionPreset('confiante');
    const res = simulateSampling({
      candidates: preset.candidates,
      temperature: 1.0,
      topK: 8,
      topP: 1.0,
      minP: 0.5,
    });

    expect(res.activeCount).toBeGreaterThanOrEqual(1);
    expect(res.tokens[0].kept).toBe(true);
    expect(res.tokens[0].finalProb).toBeGreaterThan(0);

    const threshold = 0.5 * res.rawMaxProb;
    expect(res.minPThreshold).toBeCloseTo(threshold, 12);
    for (let i = 1; i < res.tokens.length; i += 1) {
      const tok = res.tokens[i];
      if (tok.rawProb < threshold - 1e-12) {
        expect(tok.kept).toBe(false);
        expect(tok.prunedBy).toContain('min-p');
      }
    }
  });
});

describe('Física do KV Cache & Roofline — Lumen-7B em H100 SXM5', () => {
  it('calcula exatamente 1,0 GiB de KV cache para Lumen-7B GQA-8 (B=1, T=8192, BF16), 4× menor que MHA e 8× maior que MQA', () => {
    const gqa = computeKvRooflineMetrics({
      attentionType: 'gqa8',
      batchSize: 1,
      contextLen: 8192,
    });
    const mha = computeKvRooflineMetrics({
      attentionType: 'mha',
      batchSize: 1,
      contextLen: 8192,
    });
    const mqa = computeKvRooflineMetrics({
      attentionType: 'mqa',
      batchSize: 1,
      contextLen: 8192,
    });

    expect(computeKvCacheBytes('gqa8', 1, 8192)).toBe(BYTES_PER_GIB);
    expect(gqa.kvCacheGib).toBeCloseTo(1.0, 12);
    expect(mha.kvCacheGib).toBeCloseTo(4.0, 12);
    expect(mqa.kvCacheGib).toBeCloseTo(0.125, 12);

    expect(mha.kvCacheBytes / gqa.kvCacheBytes).toBe(4);
    expect(gqa.kvCacheBytes / mqa.kvCacheBytes).toBe(8);

    // Pesos BF16 congelados do Lumen-7B e ridge point da H100 SXM5
    expect(LUMEN_7B_WEIGHTS_GIB).toBeCloseTo(11.0629959106, 6);
    expect(H100_RIDGE_POINT).toBeCloseTo(295.2238806, 4);
  });

  it('transita corretamente de memory-bound para compute-bound e detecta OOM (> 80 GiB)', () => {
    // 1) Memory-bandwidth-bound (lote pequeno)
    const memBound = computeKvRooflineMetrics({
      attentionType: 'gqa8',
      batchSize: 1,
      contextLen: 8192,
    });
    expect(memBound.isOom).toBe(false);
    expect(memBound.regime).toBe('memory-bound');
    expect(memBound.arithmeticIntensity).toBeLessThan(H100_RIDGE_POINT);
    expect(memBound.memoryTimeMs).toBeGreaterThan(memBound.computeTimeMs);
    expect(memBound.tpotMs).toBeCloseTo(memBound.memoryTimeMs, 12);

    // 2) Compute-bound (lote alto + KV compacto em MQA, cabendo nos 80 GiB)
    const computeBound = computeKvRooflineMetrics({
      attentionType: 'mqa',
      batchSize: 400,
      contextLen: 256,
    });
    expect(computeBound.isOom).toBe(false);
    expect(computeBound.totalVramGib).toBeLessThan(H100_VRAM_GIB);
    expect(computeBound.arithmeticIntensity).toBeGreaterThan(H100_RIDGE_POINT);
    expect(computeBound.regime).toBe('compute-bound');
    expect(computeBound.tpotMs).toBeCloseTo(computeBound.computeTimeMs, 12);
    expect(computeBound.throughputTokPerSec).toBeCloseTo(LUMEN_7B_COMPUTE_CEILING_TOKS, 6);

    // 3) Alerta OOM (MHA com B = 32, T = 8192 -> 128 GiB KV + 11,06 GiB pesos > 80 GiB)
    const oom = computeKvRooflineMetrics({
      attentionType: 'mha',
      batchSize: 32,
      contextLen: 8192,
    });
    expect(oom.isOom).toBe(true);
    expect(oom.regime).toBe('oom');
    expect(oom.totalVramGib).toBeGreaterThan(H100_VRAM_GIB);
    expect(oom.maxBatchBeforeOom).toBe(17);
  });

  it('gera curvas comparativas de vazão monotônicas em B respeitando cortes OOM de MHA/GQA-8/MQA', () => {
    const series = buildThroughputComparisonSeries(8192, 512);
    expect(series).toHaveLength(3);

    const mhaSeries = series.find((s) => s.attentionType === 'mha');
    const gqaSeries = series.find((s) => s.attentionType === 'gqa8');
    const mqaSeries = series.find((s) => s.attentionType === 'mqa');

    expect(mhaSeries?.maxBatchBeforeOom).toBe(17);
    expect(gqaSeries?.maxBatchBeforeOom).toBe(68);
    expect(mqaSeries?.maxBatchBeforeOom).toBe(551);

    for (const s of series) {
      let prevThroughput = 0;
      for (const pt of s.feasiblePoints) {
        expect(pt.isOom).toBe(false);
        expect(pt.throughputTokPerSec).toBeGreaterThanOrEqual(prevThroughput - 1e-9);
        prevThroughput = pt.throughputTokPerSec;
      }
    }
  });
});

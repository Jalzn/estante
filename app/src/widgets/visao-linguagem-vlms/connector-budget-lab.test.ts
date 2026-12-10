import { describe, expect, it } from 'vitest';
import {
  CONNECTOR_BUDGET_PRESETS,
  DEFAULT_CONNECTOR_BUDGET_PROPS,
  PRISMA_8B_KV_MIB_PER_TOKEN,
  computeConnectorBudget,
  connectorBudgetLabPropsSchema,
  connectorBudgetLabWidget,
} from './connector-budget-lab';

describe('connector-budget-lab widget contract & math', () => {
  it('validates defaultProps and presets while rejecting invalid payloads', () => {
    expect(connectorBudgetLabWidget.id).toBe('connector-budget-lab');
    expect(connectorBudgetLabWidget.bookSlug).toBe('visao-linguagem-vlms');
    expect(connectorBudgetLabWidget.kind).toBe('interactive_lab');

    const parsedEmpty = connectorBudgetLabPropsSchema.safeParse({});
    expect(parsedEmpty.success).toBe(true);
    if (parsedEmpty.success) {
      expect(parsedEmpty.data).toEqual(DEFAULT_CONNECTOR_BUDGET_PROPS);
    }

    for (const preset of CONNECTOR_BUDGET_PRESETS) {
      expect(connectorBudgetLabPropsSchema.safeParse(preset.params).success).toBe(true);
    }

    expect(connectorBudgetLabPropsSchema.safeParse({ connector: 'cnn' }).success).toBe(false);
    expect(connectorBudgetLabPropsSchema.safeParse({ rawPatches: 64 }).success).toBe(false);
    expect(connectorBudgetLabPropsSchema.safeParse({ rawPatches: 8192 }).success).toBe(false);
    expect(connectorBudgetLabPropsSchema.safeParse({ queryCount: 8 }).success).toBe(false);
    expect(connectorBudgetLabPropsSchema.safeParse({ queryCount: 512 }).success).toBe(false);
    expect(connectorBudgetLabPropsSchema.safeParse({ extraField: 42 }).success).toBe(false);
  });

  it('computes exact output token counts, compression and KV cache across all 4 connectors', () => {
    expect(PRISMA_8B_KV_MIB_PER_TOKEN).toBeCloseTo(0.125, 10);

    const mlp = computeConnectorBudget({ connector: 'mlp', rawPatches: 1024, queryCount: 64 });
    const merger = computeConnectorBudget({
      connector: 'patch_merger',
      rawPatches: 1024,
      queryCount: 64,
    });
    const perceiver = computeConnectorBudget({
      connector: 'perceiver',
      rawPatches: 1024,
      queryCount: 64,
    });
    const qformer = computeConnectorBudget({
      connector: 'qformer',
      rawPatches: 1024,
      queryCount: 64,
    });

    expect(mlp.outputTokens).toBe(1024);
    expect(mlp.compressionFactor).toBeCloseTo(1.0, 10);
    expect(mlp.kvCacheMiB).toBeCloseTo(128.0, 10);

    expect(merger.outputTokens).toBe(256);
    expect(merger.compressionFactor).toBeCloseTo(4.0, 10);
    expect(merger.kvCacheMiB).toBeCloseTo(32.0, 10);

    expect(perceiver.outputTokens).toBe(64);
    expect(perceiver.compressionFactor).toBeCloseTo(16.0, 10);
    expect(perceiver.kvCacheMiB).toBeCloseTo(8.0, 10);

    expect(qformer.outputTokens).toBe(64);
    expect(qformer.compressionFactor).toBeCloseTo(16.0, 10);
    expect(qformer.kvCacheMiB).toBeCloseTo(8.0, 10);

    // Parâmetros alinhados à Tabela 6.1 e Exemplo 6.1 do cap06 (Q=64):
    // MLP = 21,504 M; PatchMerger = 35,662 M; Perceiver = 36,681 M; Q-Former (ramo visual) = ~105,82 M
    expect(mlp.connectorParamsM).toBeCloseTo(21.504, 5);
    expect(merger.connectorParamsM).toBeCloseTo(35.66208, 5);
    expect(perceiver.connectorParamsM).toBeCloseTo(36.681472, 5);
    expect(qformer.connectorParamsM).toBeCloseTo(105.824256, 5);
    expect(qformer.connectorParamsM).toBeGreaterThan(perceiver.connectorParamsM);
    expect(perceiver.connectorParamsM).toBeGreaterThan(merger.connectorParamsM);
    expect(merger.connectorParamsM).toBeGreaterThan(mlp.connectorParamsM);

    // Preservação OCR: MLP > PatchMerger > Perceiver > Q-Former
    expect(mlp.ocrScore).toBeGreaterThan(merger.ocrScore);
    expect(merger.ocrScore).toBeGreaterThan(perceiver.ocrScore);
    expect(perceiver.ocrScore).toBeGreaterThan(qformer.ocrScore);
  });

  it('scales prefill FLOPs monotonically with outputTokens and queryCount', () => {
    const lowRes = computeConnectorBudget({
      connector: 'patch_merger',
      rawPatches: 576,
      queryCount: 64,
    });
    const highRes = computeConnectorBudget({
      connector: 'patch_merger',
      rawPatches: 2304,
      queryCount: 64,
    });

    expect(highRes.outputTokens).toBe(lowRes.outputTokens * 4);
    expect(highRes.relativePrefillFlops).toBeGreaterThan(lowRes.relativePrefillFlops);
    expect(highRes.kvCacheMiB).toBeCloseTo(lowRes.kvCacheMiB * 4, 10);

    const q32 = computeConnectorBudget({ connector: 'perceiver', rawPatches: 1024, queryCount: 32 });
    const q192 = computeConnectorBudget({
      connector: 'perceiver',
      rawPatches: 1024,
      queryCount: 192,
    });

    expect(q192.outputTokens).toBe(192);
    expect(q192.relativePrefillFlops).toBeGreaterThan(q32.relativePrefillFlops);
    expect(q192.ocrScore).toBeGreaterThan(q32.ocrScore);
  });
});

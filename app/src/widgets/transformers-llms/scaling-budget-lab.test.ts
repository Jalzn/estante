// @vitest-environment node
import { describe, expect, it } from 'vitest';
import { isWidgetDefinition } from '../types';
import {
  BYTES_PER_GIB,
  CHINCHILLA_EXP_A,
  CHINCHILLA_EXP_B,
  DEFAULT_SCALING_BUDGET_PROPS,
  HOFFMANN_ALPHA,
  HOFFMANN_BETA,
  HOFFMANN_E,
  SCALING_PRESETS,
  allocateFromComputeAndRatio,
  classifyScalingRegime,
  computeChinchillaOptimum,
  computeClusterTime,
  computeKaplanAllocation,
  computeTrainingMemory,
  hoffmannIsoFlopDerivativeWrtN,
  hoffmannLoss,
  resolveInitialScalingState,
  scalingBudgetLabPropsSchema,
  scalingBudgetLabWidget,
  simulateScalingBudget,
} from './scaling-budget-lab';

describe('scaling-budget-lab widget — contrato e propsSchema (Zod strict)', () => {
  it('satisfaz WidgetDefinition com id, bookSlug e kind corretos', () => {
    expect(isWidgetDefinition(scalingBudgetLabWidget)).toBe(true);
    expect(scalingBudgetLabWidget.id).toBe('scaling-budget-lab');
    expect(scalingBudgetLabWidget.bookSlug).toBe('transformers-llms');
    expect(scalingBudgetLabWidget.kind).toBe('interactive_lab');
  });

  it('aceita defaultProps, objeto vazio e combinações válidas', () => {
    expect(scalingBudgetLabPropsSchema.safeParse(DEFAULT_SCALING_BUDGET_PROPS).success).toBe(true);
    expect(scalingBudgetLabPropsSchema.safeParse({}).success).toBe(true);
    expect(
      scalingBudgetLabPropsSchema.safeParse({
        computeLog10: 23.77,
        ratioDperN: 20,
        precision: 'bf16',
        preset: 'chinchilla-70b',
      }).success,
    ).toBe(true);
    expect(
      scalingBudgetLabPropsSchema.safeParse({
        computeLog10: 22.95,
        ratioDperN: 300,
        precision: 'fp8',
        preset: 'overtrained-7b',
      }).success,
    ).toBe(true);
    expect(
      scalingBudgetLabPropsSchema.safeParse({
        preset: 'lumen-nano',
        precision: 'bf16',
      }).success,
    ).toBe(true);
  });

  it('rejeita entradas inválidas e campos extras (Zod .strict())', () => {
    expect(scalingBudgetLabPropsSchema.safeParse({ preset: 'gpt4' }).success).toBe(false);
    expect(scalingBudgetLabPropsSchema.safeParse({ precision: 'int4' }).success).toBe(false);
    expect(scalingBudgetLabPropsSchema.safeParse({ computeLog10: 5 }).success).toBe(false);
    expect(scalingBudgetLabPropsSchema.safeParse({ computeLog10: Number.NaN }).success).toBe(false);
    expect(scalingBudgetLabPropsSchema.safeParse({ ratioDperN: 0 }).success).toBe(false);
    expect(scalingBudgetLabPropsSchema.safeParse({ ratioDperN: -10 }).success).toBe(false);
    expect(scalingBudgetLabPropsSchema.safeParse({ extraKey: 42 }).success).toBe(false);
  });

  it('resolve estado inicial para todos os presets e respeita sobrescritas explícitas', () => {
    for (const preset of SCALING_PRESETS) {
      const resolved = resolveInitialScalingState({ preset: preset.id });
      expect(resolved).toEqual({
        computeLog10: preset.computeLog10,
        ratioDperN: preset.ratioDperN,
        precision: preset.precision,
      });
    }

    const overridden = resolveInitialScalingState({
      preset: 'chinchilla-70b',
      ratioDperN: 150,
      precision: 'fp8',
    });
    expect(overridden.computeLog10).toBe(23.77);
    expect(overridden.ratioDperN).toBe(150);
    expect(overridden.precision).toBe('fp8');
  });
});

describe('Leis de escala (Hoffmann Abordagem 3, Lagrange e Kaplan)', () => {
  it('conserva exatamente 6 N D = C em toda alocação do usuário, Chinchilla e Kaplan', () => {
    const budgets = [1e17, 1e19, 1e21, 5.88e23, 1e25];
    const ratios = [5, 20, 92.8, 200, 500];

    for (const C of budgets) {
      for (const r of ratios) {
        const alloc = allocateFromComputeAndRatio(C, r);
        const relErr = Math.abs(6 * alloc.paramsN * alloc.tokensD - C) / C;
        expect(relErr).toBeLessThan(1e-12);
        expect(Math.abs(alloc.tokensD / alloc.paramsN - r) / r).toBeLessThan(1e-12);
      }

      const opt = computeChinchillaOptimum(C);
      expect(Math.abs(6 * opt.paramsN * opt.tokensD - C) / C).toBeLessThan(1e-12);

      const kap = computeKaplanAllocation(C);
      expect(Math.abs(6 * kap.paramsN * kap.tokensD - C) / C).toBeLessThan(1e-12);
    }
  });

  it('minimiza exatamente L(N, C/(6N)) no ótimo analítico de Lagrange (derivada ≈ 0 e menor que 0,5 N_opt e 2 N_opt)', () => {
    expect(CHINCHILLA_EXP_A).toBeCloseTo(HOFFMANN_BETA / (HOFFMANN_ALPHA + HOFFMANN_BETA), 12);
    expect(CHINCHILLA_EXP_B).toBeCloseTo(HOFFMANN_ALPHA / (HOFFMANN_ALPHA + HOFFMANN_BETA), 12);
    expect(CHINCHILLA_EXP_A + CHINCHILLA_EXP_B).toBeCloseTo(1, 12);

    for (const logC of [17, 19, 21, 23, 23.77, 25]) {
      const C = Math.pow(10, logC);
      const opt = computeChinchillaOptimum(C);

      // Condição de primeira ordem: dL/d(ln N) = N * dL/dN == 0
      const dLdN = hoffmannIsoFlopDerivativeWrtN(opt.paramsN, C);
      const dLdLnN = opt.paramsN * dLdN;
      expect(Math.abs(dLdLnN)).toBeLessThan(1e-12);

      // Vizinhos 0,5 * N_opt e 2 * N_opt devem apresentar perda estritamente maior
      const nHalf = 0.5 * opt.paramsN;
      const dHalf = C / (6 * nHalf);
      const lossHalf = hoffmannLoss(nHalf, dHalf);

      const nDouble = 2 * opt.paramsN;
      const dDouble = C / (6 * nDouble);
      const lossDouble = hoffmannLoss(nDouble, dDouble);

      expect(opt.loss).toBeLessThan(lossHalf);
      expect(opt.loss).toBeLessThan(lossDouble);
      expect(opt.loss).toBeGreaterThan(HOFFMANN_E);

      // Diferença finita centrada confirma derivada nula numericamente
      const eps = opt.paramsN * 1e-6;
      const lPlus = hoffmannLoss(opt.paramsN + eps, C / (6 * (opt.paramsN + eps)));
      const lMinus = hoffmannLoss(opt.paramsN - eps, C / (6 * (opt.paramsN - eps)));
      const numSlope = ((lPlus - lMinus) / (2 * eps)) * opt.paramsN;
      expect(Math.abs(numSlope)).toBeLessThan(1e-8);
    }
  });

  it('reduz monotonicamente a perda prevista à medida que o orçamento C cresce', () => {
    const logCs = [17, 18, 19, 20, 21, 22, 23, 24, 25];
    let prevOptLoss = Number.POSITIVE_INFINITY;
    let prevFixedRatioLoss = Number.POSITIVE_INFINITY;

    for (const logC of logCs) {
      const C = Math.pow(10, logC);
      const opt = computeChinchillaOptimum(C);
      const fixed = allocateFromComputeAndRatio(C, 20);

      expect(opt.loss).toBeLessThan(prevOptLoss);
      expect(fixed.loss).toBeLessThan(prevFixedRatioLoss);
      expect(opt.loss).toBeLessThanOrEqual(fixed.loss + 1e-12);

      prevOptLoss = opt.loss;
      prevFixedRatioLoss = fixed.loss;
    }
  });

  it('mostra superdimensionamento de parâmetros por Kaplan em escalas grandes (C >= 10^21)', () => {
    for (const logC of [21, 23, 23.77, 25]) {
      const C = Math.pow(10, logC);
      const opt = computeChinchillaOptimum(C);
      const kap = computeKaplanAllocation(C);
      expect(kap.paramsN).toBeGreaterThan(opt.paramsN);
      expect(kap.loss).toBeGreaterThan(opt.loss);
    }
  });
});

describe('Memória estática (BF16 vs. FP8), tempo de cluster e regimes', () => {
  it('reduz exatamente a memória estática de 16Ψ (BF16) para 14Ψ (FP8)', () => {
    const params70B = 70e9;
    const memBf16 = computeTrainingMemory(params70B, 'bf16');
    const memFp8 = computeTrainingMemory(params70B, 'fp8');

    expect(memBf16.bytesPerParam).toBe(16);
    expect(memFp8.bytesPerParam).toBe(14);
    expect(memBf16.totalGiB).toBeCloseTo((16 * params70B) / BYTES_PER_GIB, 8);
    expect(memFp8.totalGiB).toBeCloseTo((14 * params70B) / BYTES_PER_GIB, 8);
    expect(memFp8.totalGiB).toBeLessThan(memBf16.totalGiB);
    expect(memFp8.totalGiB / memBf16.totalGiB).toBeCloseTo(14 / 16, 12);
    expect(memFp8.minGpus80GiB).toBeLessThanOrEqual(memBf16.minGpus80GiB);
    expect(memBf16.minGpus80GiB).toBe(14);
    expect(memFp8.minGpus80GiB).toBe(12);

    // Tempo de treino em 64 H100s (40% MFU) cai em FP8 devido ao maior pico de Tensor Cores
    const timeBf16 = computeClusterTime(5.88e23, 'bf16');
    const timeFp8 = computeClusterTime(5.88e23, 'fp8');
    expect(timeFp8.days).toBeLessThan(timeBf16.days);
    expect(timeBf16.days).toBeGreaterThan(200);
  });

  it('classifica corretamente os regimes subtreinado, ótimo-Chinchilla e overtrained', () => {
    expect(classifyScalingRegime(5, 92.8)).toBe('undertrained');
    expect(classifyScalingRegime(20, 92.8)).toBe('chinchilla-optimal');
    expect(classifyScalingRegime(92.8, 92.8)).toBe('chinchilla-optimal');
    expect(classifyScalingRegime(300, 77.3)).toBe('overtrained');

    const simChinchilla = simulateScalingBudget(
      resolveInitialScalingState({ preset: 'chinchilla-70b' }),
    );
    const simOvertrained = simulateScalingBudget(
      resolveInitialScalingState({ preset: 'overtrained-7b' }),
    );
    const simNano = simulateScalingBudget(resolveInitialScalingState({ preset: 'lumen-nano' }));

    expect(simChinchilla.regime).toBe('chinchilla-optimal');
    expect(simOvertrained.regime).toBe('overtrained');
    expect(simNano.regime).toBe('chinchilla-optimal');
    expect(simNano.memory.minGpus80GiB).toBe(1);
    expect(simChinchilla.curvePoints.length).toBeGreaterThan(50);
  });
});

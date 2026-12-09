// @vitest-environment node
import { describe, expect, it } from 'vitest';
import { isWidgetDefinition } from '../types';
import {
  ATTENTION_DK_OPTIONS,
  ATTENTION_PRESETS,
  DEFAULT_ATTENTION_MATRIX_PROPS,
  attentionMatrixLabPropsSchema,
  attentionMatrixLabWidget,
  computeAttentionMatrix,
  entropyBits,
  resolveInitialAttentionState,
  softmaxGradientRatio,
  softmaxStable,
} from './attention-matrix-lab';

describe('attention-matrix-lab widget — contrato e propsSchema', () => {
  it('satisfaz WidgetDefinition com id, bookSlug e kind corretos', () => {
    expect(isWidgetDefinition(attentionMatrixLabWidget)).toBe(true);
    expect(attentionMatrixLabWidget.id).toBe('attention-matrix-lab');
    expect(attentionMatrixLabWidget.bookSlug).toBe('transformers-llms');
    expect(attentionMatrixLabWidget.kind).toBe('interactive_lab');
  });

  it('valida defaultProps, objeto vazio e combinações válidas no propsSchema', () => {
    expect(attentionMatrixLabPropsSchema.safeParse(DEFAULT_ATTENTION_MATRIX_PROPS).success).toBe(
      true,
    );
    expect(attentionMatrixLabPropsSchema.safeParse({}).success).toBe(true);
    expect(
      attentionMatrixLabPropsSchema.safeParse({
        scaleMode: 'unscaled',
        causal: false,
        temperature: 0.5,
        preset: 'copia-anterior',
      }).success,
    ).toBe(true);
    expect(
      attentionMatrixLabPropsSchema.safeParse({ preset: 'uniforme', temperature: 2.5 }).success,
    ).toBe(true);
  });

  it('rejeita entradas inválidas e propriedades extras (Zod strict)', () => {
    expect(attentionMatrixLabPropsSchema.safeParse({ scaleMode: 'sqrt' }).success).toBe(false);
    expect(attentionMatrixLabPropsSchema.safeParse({ causal: 'true' }).success).toBe(false);
    expect(attentionMatrixLabPropsSchema.safeParse({ temperature: 0.1 }).success).toBe(false);
    expect(attentionMatrixLabPropsSchema.safeParse({ temperature: 3.0 }).success).toBe(false);
    expect(attentionMatrixLabPropsSchema.safeParse({ preset: 'desconhecido' }).success).toBe(false);
    expect(attentionMatrixLabPropsSchema.safeParse({ extraProp: 123 }).success).toBe(false);
  });

  it('resolve estado inicial coerente para todos os presets', () => {
    for (const preset of ATTENTION_PRESETS) {
      const state = resolveInitialAttentionState({ preset: preset.id });
      expect(state.preset).toBe(preset.id);
      expect(state.selectedRow).toBeGreaterThanOrEqual(0);
      expect(state.selectedRow).toBeLessThan(preset.tokens.length);
    }
  });
});

describe('computeAttentionMatrix — invariantes matemáticos e numéricos', () => {
  it('garante soma exata = 1 em cada linha e pesos não negativos em todos os modos e presets', () => {
    for (const preset of ATTENTION_PRESETS) {
      for (const scaleMode of ['scaled', 'unscaled'] as const) {
        for (const causal of [true, false]) {
          const res = computeAttentionMatrix({
            preset: preset.id,
            scaleMode,
            causal,
            temperature: 1,
            dk: 64,
          });
          for (const row of res.rows) {
            const sum = row.weights.reduce((acc, w) => acc + w, 0);
            expect(sum).toBeCloseTo(1, 12);
            for (const w of row.weights) {
              expect(w).toBeGreaterThanOrEqual(0);
              expect(w).toBeLessThanOrEqual(1);
            }
          }
        }
      }
    }
  });

  it('zera estritamente toda posição futura (j > i) quando causal = true e força P_00 = 1', () => {
    for (const preset of ATTENTION_PRESETS) {
      const res = computeAttentionMatrix({
        preset: preset.id,
        scaleMode: 'scaled',
        causal: true,
        temperature: 1,
        dk: 64,
      });

      const n = preset.tokens.length;
      expect(res.maskedCellCount).toBe((n * (n - 1)) / 2);

      // Linha 0: apenas token 0 visível -> P_00 = 1 e entropia = 0
      expect(res.rows[0].weights[0]).toBe(1);
      expect(res.rows[0].entropyBits).toBe(0);

      for (let i = 0; i < n; i += 1) {
        for (let j = i + 1; j < n; j += 1) {
          expect(res.rows[i].preSoftmaxLogits[j]).toBe(-Infinity);
          expect(res.rows[i].weights[j]).toBe(0);
        }
      }
    }
  });

  it('satisfaz invariância à translação de logits no softmax estável (inclusive com mascarados)', () => {
    const base = [2.4, -1.3, 0.7, -Infinity, -Infinity];
    const pBase = softmaxStable(base);
    for (const shift of [-1000, -12.5, 42, 1000]) {
      const shifted = base.map((z) => (Number.isFinite(z) ? z + shift : z));
      const pShifted = softmaxStable(shifted);
      expect(pShifted).toHaveLength(pBase.length);
      for (let i = 0; i < pBase.length; i += 1) {
        expect(pShifted[i]).toBeCloseTo(pBase[i], 12);
      }
      expect(pShifted[3]).toBe(0);
      expect(pShifted[4]).toBe(0);
    }
  });

  it('evidencia queda acentuada de entropia e gradiente sem escala para d_k alto, mas estabilidade com 1/√d_k', () => {
    for (const preset of ATTENTION_PRESETS) {
      // Modo escalado: entropia permanece invariante ao aumentar d_k de 4 para 256
      const scaled4 = computeAttentionMatrix({
        preset: preset.id,
        scaleMode: 'scaled',
        causal: true,
        temperature: 1,
        dk: 4,
      });
      const scaled256 = computeAttentionMatrix({
        preset: preset.id,
        scaleMode: 'scaled',
        causal: true,
        temperature: 1,
        dk: 256,
      });
      expect(scaled256.meanEntropyBits).toBeCloseTo(scaled4.meanEntropyBits, 12);

      // Modo sem escala: entropia cai estritamente à medida que d_k cresce
      const entropiesUnscaled = ATTENTION_DK_OPTIONS.map(
        (dk) =>
          computeAttentionMatrix({
            preset: preset.id,
            scaleMode: 'unscaled',
            causal: true,
            temperature: 1,
            dk,
          }).meanNonTrivialEntropyBits,
      );
      for (let i = 1; i < entropiesUnscaled.length; i += 1) {
        expect(entropiesUnscaled[i]).toBeLessThan(entropiesUnscaled[i - 1]);
      }

      const unscaled256 = computeAttentionMatrix({
        preset: preset.id,
        scaleMode: 'unscaled',
        causal: true,
        temperature: 1,
        dk: 256,
      });
      expect(unscaled256.meanNonTrivialEntropyBits).toBeLessThan(
        scaled256.meanNonTrivialEntropyBits * 0.5,
      );
      expect(unscaled256.meanGradientRatio).toBeLessThan(scaled256.meanGradientRatio);
    }
  });

  it('calcula exatamente a combinação convexa O_i = sum_j P_ij V_j e métricas de entropia/gradiente', () => {
    const res = computeAttentionMatrix({
      preset: 'concordancia',
      scaleMode: 'scaled',
      causal: true,
      temperature: 1,
      dk: 64,
    });
    const row = res.rows[3];
    for (let d = 0; d < 4; d += 1) {
      const expected = row.weights.reduce((acc, w, j) => acc + w * res.preset.values[j][d], 0);
      expect(row.outputVector[d]).toBeCloseTo(expected, 12);
    }

    // Casos extremos de entropia e gradiente: uniforme vs. one-hot
    const uniform4 = [0.25, 0.25, 0.25, 0.25];
    expect(entropyBits(uniform4)).toBeCloseTo(2, 12);
    expect(softmaxGradientRatio(uniform4, 4)).toBeCloseTo(1, 12);

    const oneHot4 = [0, 1, 0, 0];
    expect(entropyBits(oneHot4)).toBe(0);
    expect(softmaxGradientRatio(oneHot4, 4)).toBe(0);
  });
});

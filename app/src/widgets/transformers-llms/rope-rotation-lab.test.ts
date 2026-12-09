// @vitest-environment node
import { describe, expect, it } from 'vitest';
import { isWidgetDefinition } from '../types';
import {
  DEFAULT_ROPE_ROTATION_PROPS,
  ROPE_BASE_THETA_OPTIONS,
  ROPE_DIM,
  ROPE_PRESETS,
  applyRope,
  buildCanonicalRopeVectors,
  l2Norm,
  resolveInitialRopeState,
  ropeDotProduct,
  ropeFrequency,
  ropeRotationLabPropsSchema,
  ropeRotationLabWidget,
  ropeWavelength,
  simulateRopeState,
} from './rope-rotation-lab';

describe('rope-rotation-lab widget — contrato e propsSchema', () => {
  it('satisfaz WidgetDefinition com id, bookSlug e kind corretos', () => {
    expect(isWidgetDefinition(ropeRotationLabWidget)).toBe(true);
    expect(ropeRotationLabWidget.id).toBe('rope-rotation-lab');
    expect(ropeRotationLabWidget.bookSlug).toBe('transformers-llms');
    expect(ropeRotationLabWidget.kind).toBe('interactive_lab');
  });

  it('valida defaultProps, objeto vazio e combinações válidas no propsSchema', () => {
    expect(ropeRotationLabPropsSchema.safeParse(DEFAULT_ROPE_ROTATION_PROPS).success).toBe(true);
    expect(ropeRotationLabPropsSchema.safeParse({}).success).toBe(true);
    expect(
      ropeRotationLabPropsSchema.safeParse({
        posQ: 48,
        posK: 8,
        baseTheta: 500000,
        shiftAll: 15,
        preset: 'base-alta',
      }).success,
    ).toBe(true);
    expect(
      ropeRotationLabPropsSchema.safeParse({ preset: 'longa-distancia', shiftAll: -20 }).success,
    ).toBe(true);
  });

  it('rejeita entradas inválidas e propriedades extras (Zod strict)', () => {
    expect(ropeRotationLabPropsSchema.safeParse({ preset: 'invalido' }).success).toBe(false);
    expect(ropeRotationLabPropsSchema.safeParse({ posQ: -1 }).success).toBe(false);
    expect(ropeRotationLabPropsSchema.safeParse({ posK: 2.5 }).success).toBe(false);
    expect(ropeRotationLabPropsSchema.safeParse({ baseTheta: 0 }).success).toBe(false);
    expect(ropeRotationLabPropsSchema.safeParse({ shiftAll: 1.2 }).success).toBe(false);
    expect(ropeRotationLabPropsSchema.safeParse({ extraField: 'nope' }).success).toBe(false);
  });

  it('resolve estado inicial coerente para todos os presets e sobrescritas explícitas', () => {
    for (const preset of ROPE_PRESETS) {
      const state = resolveInitialRopeState({ preset: preset.id });
      expect(state).toEqual({
        posQ: preset.posQ,
        posK: preset.posK,
        baseTheta: preset.baseTheta,
        shiftAll: preset.shiftAll,
      });
    }
    const overridden = resolveInitialRopeState({ preset: 'vizinhos', posQ: 22, shiftAll: 7 });
    expect(overridden.posQ).toBe(22);
    expect(overridden.posK).toBe(4);
    expect(overridden.shiftAll).toBe(7);
  });
});

describe('RoPE — ortogonalidade, invariância à translação e efeito da base θ', () => {
  it('preserva exatamente a norma euclidiana (matriz de rotação ortogonal)', () => {
    const genericVec = [
      1.2, -0.7, 0.4, 2.1, -1.5, 0.8, 0.3, -0.9, 1.7, 0.2, -0.6, 1.1, 0.5, -1.3, 0.9, -0.4,
    ];
    const baseNorm = l2Norm(genericVec);

    for (const theta of ROPE_BASE_THETA_OPTIONS) {
      for (const pos of [-123, 0, 1, 17, 64, 512]) {
        const rotated = applyRope(genericVec, pos, theta);
        expect(Math.abs(l2Norm(rotated) - baseNorm)).toBeLessThan(1e-12);
      }
    }

    const sim = simulateRopeState({ posQ: 48, posK: 8, baseTheta: 10000, shiftAll: 33 });
    expect(sim.normError).toBeLessThan(1e-12);
  });

  it('satisfaz invariância exata sob shiftAll arbitrário (< 1e-10) para vetores canônicos e genéricos', () => {
    const q = [0.7, -1.1, 0.5, 0.9, -0.4, 1.3, 0.2, -0.8, 1.0, 0.3, -0.6, 0.4, -0.2, 0.8, 0.1, -0.5];
    const k = [-0.3, 0.8, 1.2, -0.5, 0.6, 0.1, -0.9, 0.7, 0.4, -1.1, 0.5, 0.2, 0.9, -0.3, -0.7, 0.6];

    for (const theta of ROPE_BASE_THETA_OPTIONS) {
      const refDot = ropeDotProduct(q, k, 19, 7, theta);
      for (const shift of [-100, -17, 0, 13, 42, 250]) {
        const shiftedDot = ropeDotProduct(q, k, 19 + shift, 7 + shift, theta);
        expect(Math.abs(shiftedDot - refDot)).toBeLessThan(1e-10);
      }
    }

    for (const preset of ROPE_PRESETS) {
      const sim = simulateRopeState({
        posQ: preset.posQ,
        posK: preset.posK,
        baseTheta: preset.baseTheta,
        shiftAll: 37,
      });
      expect(sim.translationInvarianceError).toBeLessThan(1e-12);
    }
  });

  it('depende exclusivamente da distância relativa m − n', () => {
    const { q, k } = buildCanonicalRopeVectors(ROPE_DIM);
    const asymmetricK = k.map((val, idx) => val * (idx % 2 === 0 ? 1.3 : -0.7));

    // Pares distintos com a mesma distância relativa m - n = 11
    const pairs: readonly [number, number][] = [
      [11, 0],
      [15, 4],
      [30, 19],
      [64, 53],
      [5, -6],
    ];
    const baseline = ropeDotProduct(q, asymmetricK, pairs[0][0], pairs[0][1], 10000);
    for (const [m, n] of pairs) {
      const val = ropeDotProduct(q, asymmetricK, m, n, 10000);
      expect(Math.abs(val - baseline)).toBeLessThan(1e-10);
    }

    // Para vetores alinhados (q = k), o produto escalar atinge o máximo 1 em m = n
    const atZero = ropeDotProduct(q, k, 25, 25, 10000);
    expect(atZero).toBeCloseTo(1, 12);
  });

  it('aumenta estritamente o comprimento de onda das bandas i >= 1 ao elevar baseTheta', () => {
    // Banda i = 0 tem omega_0 = 1 (wavelength = 2*pi) independente de theta
    for (const theta of ROPE_BASE_THETA_OPTIONS) {
      expect(ropeFrequency(0, ROPE_DIM, theta)).toBeCloseTo(1, 12);
      expect(ropeWavelength(0, ROPE_DIM, theta)).toBeCloseTo(2 * Math.PI, 12);
    }

    // Para todas as demais bandas i >= 1, elevar baseTheta reduz omega_i e aumenta wavelength_i
    for (let i = 1; i < ROPE_DIM / 2; i += 1) {
      const w100 = ropeWavelength(i, ROPE_DIM, 100);
      const w10k = ropeWavelength(i, ROPE_DIM, 10000);
      const w500k = ropeWavelength(i, ROPE_DIM, 500000);
      expect(w10k).toBeGreaterThan(w100);
      expect(w500k).toBeGreaterThan(w10k);
    }

    // Em longa distância (m - n = 40), a banda média (i = 4) retém cosseno mais próximo de 1 sob θ = 500.000
    const sim10k = simulateRopeState({ posQ: 48, posK: 8, baseTheta: 10000, shiftAll: 0 });
    const sim500k = simulateRopeState({ posQ: 48, posK: 8, baseTheta: 500000, shiftAll: 0 });
    expect(sim500k.featuredBands[1].bandCosine).toBeGreaterThan(
      sim10k.featuredBands[1].bandCosine,
    );
  });
});

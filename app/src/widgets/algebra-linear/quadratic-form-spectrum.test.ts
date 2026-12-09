// @vitest-environment node
import { describe, expect, it } from 'vitest';
import { isWidgetDefinition } from '../types';
import {
  DEFAULT_QUADRATIC_FORM_PROPS,
  NEGATIVE_LEVELS,
  POSITIVE_LEVELS,
  QUADRATIC_PRESETS,
  type SymmetricMatrix2x2Params,
  analyzeSymmetric2x2,
  computeZeroLevelLines,
  evaluateQuadraticForm,
  findMatchingPreset,
  getPresetMatrix,
  quadraticFormSpectrumPropsSchema,
  quadraticFormSpectrumWidget,
  reconstructFromSpectral,
  resolveInitialState,
  sampleLevelCurveBranches,
} from './quadratic-form-spectrum';

function assertSpectralInvariants(matrix: SymmetricMatrix2x2Params): ReturnType<typeof analyzeSymmetric2x2> {
  const res = analyzeSymmetric2x2(matrix);

  // Ordenação e invariantes de Vieta
  expect(res.lambda1).toBeGreaterThanOrEqual(res.lambda2);
  expect(res.lambda1 + res.lambda2).toBeCloseTo(res.trace, 10);
  expect(res.lambda1 * res.lambda2).toBeCloseTo(res.det, 10);
  expect(res.delta1).toBeCloseTo(matrix.s11, 12);
  expect(res.delta2).toBeCloseTo(matrix.s11 * matrix.s22 - matrix.s12 * matrix.s12, 12);

  // Ortonormalidade de Q = [q₁ q₂] ∈ SO(2)
  const norm1 = Math.hypot(res.q1[0], res.q1[1]);
  const norm2 = Math.hypot(res.q2[0], res.q2[1]);
  const dot = res.q1[0] * res.q2[0] + res.q1[1] * res.q2[1];
  const detQ = res.q1[0] * res.q2[1] - res.q1[1] * res.q2[0];
  expect(norm1).toBeCloseTo(1, 12);
  expect(norm2).toBeCloseTo(1, 12);
  expect(dot).toBeCloseTo(0, 12);
  expect(detQ).toBeCloseTo(1, 12);

  // Reconstrução exata S = QΛQᵀ
  const rebuilt = reconstructFromSpectral(res);
  expect(rebuilt.s11).toBeCloseTo(matrix.s11, 10);
  expect(rebuilt.s12).toBeCloseTo(matrix.s12, 10);
  expect(rebuilt.s22).toBeCloseTo(matrix.s22, 10);

  // Equação de autovetores Sqᵢ = λᵢqᵢ
  const sq1x = matrix.s11 * res.q1[0] + matrix.s12 * res.q1[1];
  const sq1y = matrix.s12 * res.q1[0] + matrix.s22 * res.q1[1];
  expect(sq1x).toBeCloseTo(res.lambda1 * res.q1[0], 10);
  expect(sq1y).toBeCloseTo(res.lambda1 * res.q1[1], 10);

  const sq2x = matrix.s11 * res.q2[0] + matrix.s12 * res.q2[1];
  const sq2y = matrix.s12 * res.q2[0] + matrix.s22 * res.q2[1];
  expect(sq2x).toBeCloseTo(res.lambda2 * res.q2[0], 10);
  expect(sq2y).toBeCloseTo(res.lambda2 * res.q2[1], 10);

  // Soma da assinatura de Sylvester igual à dimensão 2
  expect(res.signature[0] + res.signature[1] + res.signature[2]).toBe(2);

  return res;
}

describe('quadratic-form-spectrum widget — contrato e propsSchema', () => {
  it('satisfaz WidgetDefinition com metadados exatos', () => {
    expect(isWidgetDefinition(quadraticFormSpectrumWidget)).toBe(true);
    expect(quadraticFormSpectrumWidget.id).toBe('quadratic-form-spectrum');
    expect(quadraticFormSpectrumWidget.bookSlug).toBe('algebra-linear');
    expect(quadraticFormSpectrumWidget.kind).toBe('interactive_lab');
  });

  it('valida defaultProps, objeto vazio, limites [-4, 4] e todos os 4 presets', () => {
    expect(quadraticFormSpectrumPropsSchema.safeParse(DEFAULT_QUADRATIC_FORM_PROPS).success).toBe(
      true,
    );
    expect(quadraticFormSpectrumPropsSchema.safeParse({}).success).toBe(true);
    expect(
      quadraticFormSpectrumPropsSchema.safeParse({
        s11: -4,
        s12: 4,
        s22: 0,
        preset: 'sela-indefinida',
      }).success,
    ).toBe(true);

    for (const preset of QUADRATIC_PRESETS) {
      expect(quadraticFormSpectrumPropsSchema.safeParse({ preset: preset.id }).success).toBe(true);
    }
  });

  it('rejeita entradas inválidas, fora de [-4, 4] e propriedades extras (Zod strict)', () => {
    expect(quadraticFormSpectrumPropsSchema.safeParse({ s11: Number.NaN }).success).toBe(false);
    expect(
      quadraticFormSpectrumPropsSchema.safeParse({ s12: Number.POSITIVE_INFINITY }).success,
    ).toBe(false);
    expect(quadraticFormSpectrumPropsSchema.safeParse({ s11: -4.1 }).success).toBe(false);
    expect(quadraticFormSpectrumPropsSchema.safeParse({ s12: 4.1 }).success).toBe(false);
    expect(quadraticFormSpectrumPropsSchema.safeParse({ s22: 5 }).success).toBe(false);
    expect(quadraticFormSpectrumPropsSchema.safeParse({ preset: 'inexistente' }).success).toBe(
      false,
    );
    expect(quadraticFormSpectrumPropsSchema.safeParse({ extraProp: true }).success).toBe(false);
  });

  it('resolveInitialState aplica preset base e permite sobrescrever entradas individuais', () => {
    const fromPreset = resolveInitialState({ preset: 'sela-indefinida' });
    expect(fromPreset).toEqual(getPresetMatrix('sela-indefinida'));
    expect(findMatchingPreset(fromPreset)).toBe('sela-indefinida');

    const overridden = resolveInitialState({ preset: 'definida-positiva', s12: 2.5 });
    expect(overridden).toEqual({ s11: 3, s12: 2.5, s22: 2 });
    expect(findMatchingPreset(overridden)).toBeNull();
  });
});

describe('analyzeSymmetric2x2 — decomposição espectral, Sylvester e menores líderes', () => {
  it('preset "definida-positiva" (S = [[3, 1], [1, 2]]): elipses, (2,0,0), Δ₁ > 0, Δ₂ > 0 e Cholesky', () => {
    const m = getPresetMatrix('definida-positiva');
    const res = assertSpectralInvariants(m);

    expect(res.regime).toBe('definida-positiva');
    expect(res.signature).toEqual([2, 0, 0]);
    expect(res.lambda1).toBeCloseTo((5 + Math.sqrt(5)) / 2, 10);
    expect(res.lambda2).toBeCloseTo((5 - Math.sqrt(5)) / 2, 10);
    expect(res.delta1).toBeCloseTo(3, 12);
    expect(res.delta2).toBeCloseTo(5, 12);
    expect(res.sylvesterLeadingMinorsPassPosDef).toBe(true);
    expect(res.sylvesterLeadingMinorsPassNegDef).toBe(false);
    expect(res.hasCholesky).toBe(true);
    expect(res.cholesky).not.toBeNull();

    // Verifica fatoração de Cholesky LLᵀ = S
    if (res.cholesky) {
      const { l11, l21, l22 } = res.cholesky;
      expect(l11 * l11).toBeCloseTo(m.s11, 10);
      expect(l11 * l21).toBeCloseTo(m.s12, 10);
      expect(l21 * l21 + l22 * l22).toBeCloseTo(m.s22, 10);
    }

    // Sem retas q(x) = 0
    expect(computeZeroLevelLines(res, 3)).toHaveLength(0);
  });

  it('preset "sela-indefinida" (S = [[1, 2], [2, 1]]): λ₁ = 3, λ₂ = −1, (1,1,0), Δ₂ = −3 e 2 assíntotas', () => {
    const m = getPresetMatrix('sela-indefinida');
    const res = assertSpectralInvariants(m);

    expect(res.regime).toBe('indefinida');
    expect(res.signature).toEqual([1, 1, 0]);
    expect(res.lambda1).toBeCloseTo(3, 12);
    expect(res.lambda2).toBeCloseTo(-1, 12);
    expect(res.thetaDeg).toBeCloseTo(45, 10);
    expect(res.delta1).toBeCloseTo(1, 12);
    expect(res.delta2).toBeCloseTo(-3, 12);
    expect(res.sylvesterLeadingMinorsPassPosDef).toBe(false);
    expect(res.hasCholesky).toBe(false);

    const asym = computeZeroLevelLines(res, 3);
    expect(asym).toHaveLength(2);
    for (const line of asym) {
      expect(line.kind).toBe('asymptote');
      expect(evaluateQuadraticForm(m, line.direction)).toBeCloseTo(0, 10);
      expect(evaluateQuadraticForm(m, line.segment[0])).toBeCloseTo(0, 9);
      expect(evaluateQuadraticForm(m, line.segment[1])).toBeCloseTo(0, 9);
    }
  });

  it('preset "semidefinida" (S = [[2, 2], [2, 2]]): λ₁ = 4, λ₂ = 0, (1,0,1), Δ₂ = 0 e direção nula', () => {
    const m = getPresetMatrix('semidefinida');
    const res = assertSpectralInvariants(m);

    expect(res.regime).toBe('semidefinida-positiva');
    expect(res.signature).toEqual([1, 0, 1]);
    expect(res.lambda1).toBeCloseTo(4, 12);
    expect(res.lambda2).toBeCloseTo(0, 12);
    expect(res.delta1).toBeCloseTo(2, 12);
    expect(res.delta2).toBeCloseTo(0, 12);
    expect(res.sylvesterLeadingMinorsPassPosDef).toBe(false);
    expect(res.hasCholesky).toBe(false);

    const nullLines = computeZeroLevelLines(res, 3);
    expect(nullLines).toHaveLength(1);
    expect(nullLines[0].kind).toBe('nullspace');
    expect(evaluateQuadraticForm(m, nullLines[0].direction)).toBeCloseTo(0, 10);
  });

  it('preset "isotropica" (S = [[2, 0], [0, 2]]): λ₁ = λ₂ = 2, (2,0,0) e círculos exatos', () => {
    const m = getPresetMatrix('isotropica');
    const res = assertSpectralInvariants(m);

    expect(res.regime).toBe('definida-positiva');
    expect(res.isIsotropic).toBe(true);
    expect(res.signature).toEqual([2, 0, 0]);
    expect(res.lambda1).toBeCloseTo(2, 12);
    expect(res.lambda2).toBeCloseTo(2, 12);
    expect(res.delta1).toBeCloseTo(2, 12);
    expect(res.delta2).toBeCloseTo(4, 12);
    expect(res.sylvesterLeadingMinorsPassPosDef).toBe(true);
    expect(res.hasCholesky).toBe(true);
  });

  it('matriz definida negativa (S = [[−3, 1], [1, −2]]): (0,2,0), Δ₁ < 0 e Δ₂ > 0', () => {
    const m: SymmetricMatrix2x2Params = { s11: -3, s12: 1, s22: -2 };
    const res = assertSpectralInvariants(m);

    expect(res.regime).toBe('definida-negativa');
    expect(res.signature).toEqual([0, 2, 0]);
    expect(res.lambda1).toBeLessThan(0);
    expect(res.lambda2).toBeLessThan(0);
    expect(res.delta1).toBeCloseTo(-3, 12);
    expect(res.delta2).toBeCloseTo(5, 12);
    expect(res.sylvesterLeadingMinorsPassPosDef).toBe(false);
    expect(res.sylvesterLeadingMinorsPassNegDef).toBe(true);
    expect(res.hasCholesky).toBe(false);
    expect(computeZeroLevelLines(res, 3)).toHaveLength(0);
  });

  it('casos limite: semidefinida negativa, diagonal com s₁₁ < s₂₂ e matriz nula S = 0', () => {
    const negSemi = assertSpectralInvariants({ s11: -2, s12: -2, s22: -2 });
    expect(negSemi.regime).toBe('semidefinida-negativa');
    expect(negSemi.signature).toEqual([0, 1, 1]);
    expect(computeZeroLevelLines(negSemi, 3)).toHaveLength(1);

    const swappedDiag = assertSpectralInvariants({ s11: 1, s12: 0, s22: 3 });
    expect(swappedDiag.lambda1).toBeCloseTo(3, 12);
    expect(swappedDiag.lambda2).toBeCloseTo(1, 12);
    expect(swappedDiag.thetaDeg).toBeCloseTo(90, 10);

    const zero = assertSpectralInvariants({ s11: 0, s12: 0, s22: 0 });
    expect(zero.regime).toBe('nula');
    expect(zero.signature).toEqual([0, 0, 2]);
    expect(computeZeroLevelLines(zero, 3)).toHaveLength(0);
  });
});

describe('sampleLevelCurveBranches — fidelidade geométrica das curvas de nível q(x) = c', () => {
  it('todos os pontos amostrados satisfazem q(x) = c com precisão numérica nos 4 presets e definida negativa', () => {
    const testCases: SymmetricMatrix2x2Params[] = [
      ...QUADRATIC_PRESETS.map((p) => p.matrix),
      { s11: -3, s12: 1, s22: -2 },
      { s11: -2, s12: -2, s22: -2 },
    ];

    for (const m of testCases) {
      const analysis = analyzeSymmetric2x2(m);
      for (const c of [...POSITIVE_LEVELS, ...NEGATIVE_LEVELS]) {
        const sampled = sampleLevelCurveBranches(analysis, c, 3);
        for (const branch of sampled.branches) {
          expect(branch.points.length).toBeGreaterThanOrEqual(2);
          for (const pt of branch.points) {
            expect(evaluateQuadraticForm(m, pt)).toBeCloseTo(c, 8);
          }
        }
      }
    }

    // Confirma presença de ramos esperados em cada regime
    const posDef = analyzeSymmetric2x2(getPresetMatrix('definida-positiva'));
    expect(sampleLevelCurveBranches(posDef, 1, 3).branches).toHaveLength(1);
    expect(sampleLevelCurveBranches(posDef, -1, 3).branches).toHaveLength(0);

    const saddle = analyzeSymmetric2x2(getPresetMatrix('sela-indefinida'));
    expect(sampleLevelCurveBranches(saddle, 1, 3).branches).toHaveLength(2);
    expect(sampleLevelCurveBranches(saddle, -1, 3).branches).toHaveLength(2);

    const semi = analyzeSymmetric2x2(getPresetMatrix('semidefinida'));
    expect(sampleLevelCurveBranches(semi, 1, 3).branches).toHaveLength(2);
    expect(sampleLevelCurveBranches(semi, -1, 3).branches).toHaveLength(0);
  });
});

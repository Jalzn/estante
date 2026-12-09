// @vitest-environment node
import { describe, expect, it } from 'vitest';
import { isWidgetDefinition } from '../types';
import {
  DEFAULT_SVD_GEOMETRY_PROPS,
  type Mat2Tuple,
  type Matrix2x2,
  SVD_PRESETS,
  SVD_STAGE_IDS,
  applyMatrix2x2,
  computeSvd2x2,
  findMatchingPreset,
  frobeniusNormDiff,
  getPresetMatrix,
  getStageMatrix,
  matrixToTuple,
  multiplyMat2,
  resolveInitialState,
  sampleUnitCircleImage,
  svdGeometryLabPropsSchema,
  svdGeometryLabWidget,
  transposeMat2,
} from './svd-geometry-lab';

const IDENTITY_2: Mat2Tuple = [
  [1, 0],
  [0, 1],
];

function reconstructFromSvd(svd: ReturnType<typeof computeSvd2x2>): Mat2Tuple {
  const sigma: Mat2Tuple = [
    [svd.sigma1, 0],
    [0, svd.sigma2],
  ];
  const uSigma = multiplyMat2(svd.U, sigma);
  return multiplyMat2(uSigma, transposeMat2(svd.V));
}

function assertSvdInvariants(matrix: Matrix2x2): ReturnType<typeof computeSvd2x2> {
  const svd = computeSvd2x2(matrix);

  // 1. Valores singulares ordenados e não negativos: σ₁ ≥ σ₂ ≥ 0
  expect(svd.sigma1).toBeGreaterThanOrEqual(svd.sigma2);
  expect(svd.sigma2).toBeGreaterThanOrEqual(0);

  // 2. Ortogonalidade exata: UᵀU = I₂ e VᵀV = I₂
  const utu = multiplyMat2(transposeMat2(svd.U), svd.U);
  const vtv = multiplyMat2(transposeMat2(svd.V), svd.V);
  expect(frobeniusNormDiff(utu, IDENTITY_2)).toBeLessThan(1e-12);
  expect(frobeniusNormDiff(vtv, IDENTITY_2)).toBeLessThan(1e-12);

  // 3. Reconstrução exata: ‖U Σ Vᵀ − A‖_F < 10⁻¹¹
  const reconstructed = reconstructFromSvd(svd);
  const reconErr = frobeniusNormDiff(reconstructed, matrixToTuple(matrix));
  expect(reconErr).toBeLessThan(1e-11);

  // 4. Ação nos vetores singulares: A vᵢ = σᵢ uᵢ
  const av1 = applyMatrix2x2(matrix, svd.v1);
  const av2 = applyMatrix2x2(matrix, svd.v2);
  expect(Math.hypot(av1[0] - svd.sigma1 * svd.u1[0], av1[1] - svd.sigma1 * svd.u1[1])).toBeLessThan(
    1e-11,
  );
  expect(Math.hypot(av2[0] - svd.sigma2 * svd.u2[0], av2[1] - svd.sigma2 * svd.u2[1])).toBeLessThan(
    1e-11,
  );

  // 5. Conservação de norma de Frobenius e determinante
  expect(svd.sigma1 * svd.sigma1 + svd.sigma2 * svd.sigma2).toBeCloseTo(svd.frobeniusNormSq, 11);
  expect(svd.sigma1 * svd.sigma2).toBeCloseTo(Math.abs(matrix.a * matrix.d - matrix.b * matrix.c), 11);

  // 6. Teorema de Eckart–Young–Mirsky para A₁ = σ₁ u₁ v₁ᵀ
  const diffMatrix: Matrix2x2 = {
    a: matrix.a - svd.rank1Matrix.a,
    b: matrix.b - svd.rank1Matrix.b,
    c: matrix.c - svd.rank1Matrix.c,
    d: matrix.d - svd.rank1Matrix.d,
  };
  const frobErrDirect = Math.hypot(diffMatrix.a, diffMatrix.b, diffMatrix.c, diffMatrix.d);
  const spectralErrDirect = computeSvd2x2(diffMatrix).sigma1;

  // det(A₁) = 0 (posto <= 1)
  const detA1 = svd.rank1Matrix.a * svd.rank1Matrix.d - svd.rank1Matrix.b * svd.rank1Matrix.c;
  expect(Math.abs(detA1)).toBeLessThan(1e-11);

  expect(frobErrDirect).toBeCloseTo(svd.sigma2, 11);
  expect(spectralErrDirect).toBeCloseTo(svd.sigma2, 11);
  expect(svd.rank1FrobeniusError).toBeCloseTo(svd.sigma2, 12);
  expect(svd.rank1SpectralError).toBeCloseTo(svd.sigma2, 12);

  return svd;
}

describe('svd-geometry-lab widget — contrato e propsSchema', () => {
  it('satisfaz WidgetDefinition com metadados exatos', () => {
    expect(isWidgetDefinition(svdGeometryLabWidget)).toBe(true);
    expect(svdGeometryLabWidget.id).toBe('svd-geometry-lab');
    expect(svdGeometryLabWidget.bookSlug).toBe('algebra-linear');
    expect(svdGeometryLabWidget.kind).toBe('interactive_lab');
  });

  it('valida defaultProps, objeto vazio, todos os presets, estágios e limites [-4, 4]', () => {
    expect(svdGeometryLabPropsSchema.safeParse(DEFAULT_SVD_GEOMETRY_PROPS).success).toBe(true);
    expect(svdGeometryLabPropsSchema.safeParse({}).success).toBe(true);
    expect(
      svdGeometryLabPropsSchema.safeParse({
        a: -4,
        b: 4,
        c: 0,
        d: 1.75,
        stage: 'rank1',
        preset: 'quase-singular',
      }).success,
    ).toBe(true);

    for (const preset of SVD_PRESETS) {
      expect(svdGeometryLabPropsSchema.safeParse({ preset: preset.id }).success).toBe(true);
    }
    for (const stage of SVD_STAGE_IDS) {
      expect(svdGeometryLabPropsSchema.safeParse({ stage }).success).toBe(true);
    }
  });

  it('rejeita entradas inválidas, fora de [-4, 4] e chaves desconhecidas (Zod strict)', () => {
    expect(svdGeometryLabPropsSchema.safeParse({ a: Number.NaN }).success).toBe(false);
    expect(svdGeometryLabPropsSchema.safeParse({ b: Number.POSITIVE_INFINITY }).success).toBe(false);
    expect(svdGeometryLabPropsSchema.safeParse({ c: -4.01 }).success).toBe(false);
    expect(svdGeometryLabPropsSchema.safeParse({ d: 4.1 }).success).toBe(false);
    expect(svdGeometryLabPropsSchema.safeParse({ a: '2' }).success).toBe(false);
    expect(svdGeometryLabPropsSchema.safeParse({ stage: 'invalido' }).success).toBe(false);
    expect(svdGeometryLabPropsSchema.safeParse({ preset: 'desconhecido' }).success).toBe(false);
    expect(svdGeometryLabPropsSchema.safeParse({ extraProp: 123 }).success).toBe(false);
  });

  it('resolveInitialState aplica preset base, sobrescreve entradas explícitas e stage padrão', () => {
    const fromPreset = resolveInitialState({ preset: 'ortogonal', stage: 'vt' });
    expect(fromPreset).toEqual({ ...getPresetMatrix('ortogonal'), stage: 'vt' });
    expect(findMatchingPreset(fromPreset)).toBe('ortogonal');

    const overridden = resolveInitialState({ preset: 'elipse-geral', d: 2.5 });
    expect(overridden).toEqual({ a: 2, b: 1, c: 0.5, d: 2.5, stage: 'u' });
    expect(findMatchingPreset(overridden)).toBeNull();
  });
});

describe('computeSvd2x2 — ortogonalidade, reconstrução exata e Eckart–Young–Mirsky', () => {
  it('verifica todos os invariantes nos 4 presets nomeados', () => {
    // 1. Elipse geral
    const elipse = assertSvdInvariants(getPresetMatrix('elipse-geral'));
    expect(elipse.rank).toBe(2);
    expect(elipse.regime).toBe('bem-condicionada');
    expect(elipse.conditionNumber).toBeLessThan(15);
    expect(elipse.rank1EnergyRatio).toBeCloseTo(
      (elipse.sigma1 ** 2) / (elipse.sigma1 ** 2 + elipse.sigma2 ** 2),
      12,
    );

    // 2. Quase singular (alto κ₂): σ₁ ≫ σ₂ e posto 1 captura >99% da energia
    const quaseSing = assertSvdInvariants(getPresetMatrix('quase-singular'));
    expect(quaseSing.rank).toBe(2);
    expect(quaseSing.regime).toBe('mal-condicionada');
    expect(quaseSing.conditionNumber).toBeGreaterThan(15);
    expect(quaseSing.rank1EnergyRatio).toBeGreaterThan(0.99);

    // 3. Matriz ortogonal (κ₂ = 1): isometria com σ₁ = σ₂ = 1
    const ortogonal = assertSvdInvariants(getPresetMatrix('ortogonal'));
    expect(ortogonal.rank).toBe(2);
    expect(ortogonal.sigma1).toBeCloseTo(1, 12);
    expect(ortogonal.sigma2).toBeCloseTo(1, 12);
    expect(ortogonal.conditionNumber).toBeCloseTo(1, 12);
    expect(ortogonal.isIsometry).toBe(true);
    expect(ortogonal.regime).toBe('isometria');
    expect(ortogonal.rank1EnergyRatio).toBeCloseTo(0.5, 12);

    // 4. Simétrica definida positiva: U = V
    const simetrica = assertSvdInvariants(getPresetMatrix('simetrica'));
    expect(simetrica.rank).toBe(2);
    expect(simetrica.isSymmetric).toBe(true);
    expect(simetrica.uEqualsV).toBe(true);
    expect(frobeniusNormDiff(simetrica.U, simetrica.V)).toBeLessThan(1e-12);
    expect(simetrica.regime).toBe('bem-condicionada');
  });

  it('trata matrizes singulares (posto 1), determinantes negativos e matriz nula com precisão < 10⁻¹¹', () => {
    // Singular de posto 1 (colunas proporcionais)
    const sing1 = assertSvdInvariants({ a: 2, b: 4, c: 1, d: 2 });
    expect(sing1.rank).toBe(1);
    expect(sing1.sigma1).toBeCloseTo(5, 12);
    expect(sing1.sigma2).toBe(0);
    expect(sing1.conditionNumber).toBe(Number.POSITIVE_INFINITY);
    expect(sing1.rank1EnergyRatio).toBeCloseTo(1, 12);
    expect(sing1.regime).toBe('singular');

    // Singular com 1.ª coluna nula
    const sing2 = assertSvdInvariants({ a: 0, b: -2, c: 0, d: 0 });
    expect(sing2.rank).toBe(1);
    expect(sing2.sigma1).toBeCloseTo(2, 12);
    expect(sing2.sigma2).toBe(0);
    expect(sing2.regime).toBe('singular');

    // Determinante negativo (reflexão pura e matriz geral com det < 0)
    const reflexao = assertSvdInvariants({ a: 0, b: 1, c: 1, d: 0 });
    expect(reflexao.det).toBeCloseTo(-1, 12);
    expect(reflexao.detU).toBe(-1);
    expect(reflexao.sigma1).toBeCloseTo(1, 12);
    expect(reflexao.sigma2).toBeCloseTo(1, 12);
    expect(reflexao.regime).toBe('isometria');

    const negDet = assertSvdInvariants({ a: 1, b: 3, c: 2, d: 1 });
    expect(negDet.det).toBeCloseTo(-5, 12);
    expect(negDet.detU).toBe(-1);
    expect(negDet.rank).toBe(2);

    // Simétrica negativa definida
    const negSym = assertSvdInvariants({ a: -2, b: 0, c: 0, d: -1 });
    expect(negSym.sigma1).toBeCloseTo(2, 12);
    expect(negSym.sigma2).toBeCloseTo(1, 12);

    // Matriz nula (posto 0)
    const zero = assertSvdInvariants({ a: 0, b: 0, c: 0, d: 0 });
    expect(zero.rank).toBe(0);
    expect(zero.sigma1).toBe(0);
    expect(zero.sigma2).toBe(0);
    expect(zero.conditionNumber).toBe(Number.POSITIVE_INFINITY);
    expect(zero.rank1EnergyRatio).toBe(0);
    expect(zero.regime).toBe('singular');
  });

  it('mapeia corretamente cada um dos 5 estágios (original → Vᵀ → Σ → U → A₁)', () => {
    const svd = computeSvd2x2(getPresetMatrix('elipse-geral'));

    // Estágio vt: Vᵀ v₁ = e₁, Vᵀ v₂ = e₂
    const mVt = getStageMatrix(svd, 'vt');
    const vtV1 = applyMatrix2x2(mVt, svd.v1);
    const vtV2 = applyMatrix2x2(mVt, svd.v2);
    expect(vtV1[0]).toBeCloseTo(1, 12);
    expect(vtV1[1]).toBeCloseTo(0, 12);
    expect(vtV2[0]).toBeCloseTo(0, 12);
    expect(vtV2[1]).toBeCloseTo(1, 12);

    // Estágio sigma: ΣVᵀ v₁ = (σ₁, 0), ΣVᵀ v₂ = (0, σ₂)
    const mSigma = getStageMatrix(svd, 'sigma');
    const sV1 = applyMatrix2x2(mSigma, svd.v1);
    const sV2 = applyMatrix2x2(mSigma, svd.v2);
    expect(sV1[0]).toBeCloseTo(svd.sigma1, 12);
    expect(sV1[1]).toBeCloseTo(0, 12);
    expect(sV2[0]).toBeCloseTo(0, 12);
    expect(sV2[1]).toBeCloseTo(svd.sigma2, 12);

    // Estágio u: coincide com A
    const mU = getStageMatrix(svd, 'u');
    expect(frobeniusNormDiff(matrixToTuple(mU), matrixToTuple(svd.matrix))).toBeLessThan(1e-12);

    // Estágio rank1: distância máxima sobre S¹ entre A(x) e A₁(x) é σ₂
    const fullPts = sampleUnitCircleImage(svd.matrix, 360);
    const rank1Pts = sampleUnitCircleImage(getStageMatrix(svd, 'rank1'), 360);
    let maxDist = 0;
    for (let i = 0; i < fullPts.length; i += 1) {
      const dist = Math.hypot(fullPts[i][0] - rank1Pts[i][0], fullPts[i][1] - rank1Pts[i][1]);
      if (dist > maxDist) maxDist = dist;
    }
    expect(maxDist).toBeCloseTo(svd.sigma2, 3);
  });
});

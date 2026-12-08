// @vitest-environment node
import { describe, expect, it } from 'vitest';
import { isWidgetDefinition } from '../types';
import {
  ALIGNMENT_CROSS_TOL,
  DEFAULT_EIGEN_EXPLORER_PROPS,
  EIGEN_PRESETS,
  type Matrix2x2Params,
  analyzeEigen2x2,
  analyzeProbeVector,
  applyMatrix2x2,
  eigenExplorer2dPropsSchema,
  eigenExplorer2dWidget,
  findMatchingPreset,
  getPresetMatrix,
  resolveInitialState,
} from './eigen-explorer-2d';

describe('eigen-explorer-2d widget — contrato e propsSchema', () => {
  it('satisfaz WidgetDefinition com metadados exatos', () => {
    expect(isWidgetDefinition(eigenExplorer2dWidget)).toBe(true);
    expect(eigenExplorer2dWidget.id).toBe('eigen-explorer-2d');
    expect(eigenExplorer2dWidget.bookSlug).toBe('algebra-linear');
    expect(eigenExplorer2dWidget.kind).toBe('interactive_lab');
  });

  it('valida defaultProps, objeto vazio, limites [-4, 4] / [0, 360] e todos os 4 presets', () => {
    expect(eigenExplorer2dPropsSchema.safeParse(DEFAULT_EIGEN_EXPLORER_PROPS).success).toBe(true);
    expect(eigenExplorer2dPropsSchema.safeParse({}).success).toBe(true);
    expect(
      eigenExplorer2dPropsSchema.safeParse({
        a: -4,
        b: 4,
        c: 0,
        d: -2.5,
        probeAngleDeg: 360,
        preset: 'hiperbolico',
      }).success,
    ).toBe(true);
    expect(eigenExplorer2dPropsSchema.safeParse({ probeAngleDeg: 0 }).success).toBe(true);

    for (const preset of EIGEN_PRESETS) {
      expect(eigenExplorer2dPropsSchema.safeParse({ preset: preset.id }).success).toBe(true);
    }
  });

  it('rejeita entradas inválidas, fora de domínio e propriedades extras (Zod strict)', () => {
    expect(eigenExplorer2dPropsSchema.safeParse({ a: Number.NaN }).success).toBe(false);
    expect(eigenExplorer2dPropsSchema.safeParse({ b: Number.POSITIVE_INFINITY }).success).toBe(
      false,
    );
    expect(eigenExplorer2dPropsSchema.safeParse({ c: -4.1 }).success).toBe(false);
    expect(eigenExplorer2dPropsSchema.safeParse({ d: 4.1 }).success).toBe(false);
    expect(eigenExplorer2dPropsSchema.safeParse({ probeAngleDeg: -1 }).success).toBe(false);
    expect(eigenExplorer2dPropsSchema.safeParse({ probeAngleDeg: 361 }).success).toBe(false);
    expect(eigenExplorer2dPropsSchema.safeParse({ preset: 'desconhecido' }).success).toBe(false);
    expect(eigenExplorer2dPropsSchema.safeParse({ extraProp: 123 }).success).toBe(false);
  });

  it('resolveInitialState aplica preset base e permite sobrescrever entradas e probeAngleDeg', () => {
    const fromPreset = resolveInitialState({ preset: 'rotacao', probeAngleDeg: 120 });
    expect(fromPreset).toEqual({ ...getPresetMatrix('rotacao'), probeAngleDeg: 120 });
    expect(findMatchingPreset(fromPreset)).toBe('rotacao');

    const overridden = resolveInitialState({ preset: 'simetrico', d: 0 });
    expect(overridden).toEqual({ a: 2, b: 1, c: 1, d: 0, probeAngleDeg: 30 });
    expect(findMatchingPreset(overridden)).toBeNull();
  });
});

describe('analyzeEigen2x2 — análise espectral dos 4 presets e matriz escalar 2I₂', () => {
  it('preset "simetrico": λ₁ = 3, λ₂ = 1, autovetores ortogonais em 45° e 135°', () => {
    const m = getPresetMatrix('simetrico');
    const res = analyzeEigen2x2(m);

    expect(res.regime).toBe('real-distintos');
    expect(res.isDiagonalizableOverR).toBe(true);
    expect(res.isSymmetric).toBe(true);
    expect(res.trace).toBeCloseTo(4, 12);
    expect(res.det).toBeCloseTo(3, 12);
    expect(res.discriminant).toBeCloseTo(4, 12);
    expect(res.eigenvalues).toEqual({ kind: 'real-distinct', lambda1: 3, lambda2: 1 });

    // Invariantes de Vieta
    if (res.eigenvalues.kind === 'real-distinct') {
      expect(res.eigenvalues.lambda1 + res.eigenvalues.lambda2).toBeCloseTo(res.trace, 12);
      expect(res.eigenvalues.lambda1 * res.eigenvalues.lambda2).toBeCloseTo(res.det, 12);
    }

    // Autovetores unitários, ortogonais e satisfazendo Av = λv
    expect(res.eigendirections).toHaveLength(2);
    const [d1, d2] = res.eigendirections;
    expect(d1.angleDeg).toBeCloseTo(45, 10);
    expect(d2.angleDeg).toBeCloseTo(135, 10);
    expect(d1.vector[0] * d2.vector[0] + d1.vector[1] * d2.vector[1]).toBeCloseTo(0, 12);

    for (const dir of res.eigendirections) {
      const av = applyMatrix2x2(m, dir.vector);
      expect(av[0]).toBeCloseTo(dir.lambda * dir.vector[0], 10);
      expect(av[1]).toBeCloseTo(dir.lambda * dir.vector[1], 10);
    }
  });

  it('preset "hiperbolico": 2 autovalores reais de sinais opostos e sela não ortogonal', () => {
    const m = getPresetMatrix('hiperbolico');
    const res = analyzeEigen2x2(m);

    expect(res.regime).toBe('real-distintos');
    expect(res.isDiagonalizableOverR).toBe(true);
    expect(res.trace).toBeCloseTo(1, 12);
    expect(res.det).toBeCloseTo(-2.5, 12);
    expect(res.discriminant).toBeCloseTo(11, 12);
    expect(res.eigenvalues.kind).toBe('real-distinct');

    if (res.eigenvalues.kind === 'real-distinct') {
      expect(res.eigenvalues.lambda1).toBeGreaterThan(0);
      expect(res.eigenvalues.lambda2).toBeLessThan(0);
      expect(res.eigenvalues.lambda1 + res.eigenvalues.lambda2).toBeCloseTo(res.trace, 12);
      expect(res.eigenvalues.lambda1 * res.eigenvalues.lambda2).toBeCloseTo(res.det, 12);
    }

    expect(res.eigendirections).toHaveLength(2);
    for (const dir of res.eigendirections) {
      const av = applyMatrix2x2(m, dir.vector);
      expect(av[0]).toBeCloseTo(dir.lambda * dir.vector[0], 10);
      expect(av[1]).toBeCloseTo(dir.lambda * dir.vector[1], 10);
    }
  });

  it('preset "rotacao": λ = ±i, Δ = −4 e nenhuma direção invariante real', () => {
    const m = getPresetMatrix('rotacao');
    const res = analyzeEigen2x2(m);

    expect(res.regime).toBe('complexos');
    expect(res.isDiagonalizableOverR).toBe(false);
    expect(res.trace).toBeCloseTo(0, 12);
    expect(res.det).toBeCloseTo(1, 12);
    expect(res.discriminant).toBeCloseTo(-4, 12);
    expect(res.eigendirections).toHaveLength(0);
    expect(res.geometricMultiplicity).toEqual([]);

    expect(res.eigenvalues.kind).toBe('complex-conjugate');
    if (res.eigenvalues.kind === 'complex-conjugate') {
      expect(res.eigenvalues.real).toBeCloseTo(0, 12);
      expect(res.eigenvalues.imag).toBeCloseTo(1, 12);
      expect(2 * res.eigenvalues.real).toBeCloseTo(res.trace, 12);
      expect(res.eigenvalues.real ** 2 + res.eigenvalues.imag ** 2).toBeCloseTo(res.det, 12);
    }
  });

  it('preset "cisalhamento-defeituoso": λ = 1 com mₐ = 2, m_g = 1 e única reta invariante (eixo x)', () => {
    const m = getPresetMatrix('cisalhamento-defeituoso');
    const res = analyzeEigen2x2(m);

    expect(res.regime).toBe('defeituoso');
    expect(res.isDiagonalizableOverR).toBe(false);
    expect(res.trace).toBeCloseTo(2, 12);
    expect(res.det).toBeCloseTo(1, 12);
    expect(res.discriminant).toBe(0);
    expect(res.algebraicMultiplicity).toEqual([2]);
    expect(res.geometricMultiplicity).toEqual([1]);
    expect(res.eigenvalues).toEqual({ kind: 'real-repeated', lambda: 1 });

    expect(res.eigendirections).toHaveLength(1);
    expect(res.eigendirections[0].angleDeg).toBeCloseTo(0, 10);
    expect(res.eigendirections[0].vector).toEqual([1, 0]);
  });

  it('matriz escalar 2I₂: λ = 2 repetido com mₐ = 2, m_g = 2 e todo ℝ² é autoespaço', () => {
    const scalar: Matrix2x2Params = { a: 2, b: 0, c: 0, d: 2 };
    const res = analyzeEigen2x2(scalar);

    expect(res.regime).toBe('escalar');
    expect(res.isDiagonalizableOverR).toBe(true);
    expect(res.isFullPlaneEigenspace).toBe(true);
    expect(res.trace).toBeCloseTo(4, 12);
    expect(res.det).toBeCloseTo(4, 12);
    expect(res.discriminant).toBe(0);
    expect(res.algebraicMultiplicity).toEqual([2]);
    expect(res.geometricMultiplicity).toEqual([2]);
    expect(res.eigenvalues).toEqual({ kind: 'real-repeated', lambda: 2 });

    // Invariantes de Vieta: λ₁ + λ₂ = 2λ = tr e λ₁λ₂ = λ² = det
    if (res.eigenvalues.kind === 'real-repeated') {
      expect(2 * res.eigenvalues.lambda).toBeCloseTo(res.trace, 12);
      expect(res.eigenvalues.lambda ** 2).toBeCloseTo(res.det, 12);
    }
  });

  it('preserva λ₁ + λ₂ = tr(A) e λ₁λ₂ = det(A) em bateria de matrizes reais e complexas', () => {
    const matrices: Matrix2x2Params[] = [
      ...EIGEN_PRESETS.map((p) => p.matrix),
      { a: 2, b: 0, c: 0, d: 2 },
      { a: 1, b: -2, c: 2, d: 1 }, // complexos 1 ± 2i
      { a: 3, b: 0, c: 0, d: -1 }, // diagonal
      { a: -2, b: 1, c: 0, d: -2 }, // defeituosa λ = -2
      { a: 0, b: 0, c: 0, d: 0 }, // nula
    ];

    for (const m of matrices) {
      const res = analyzeEigen2x2(m);
      if (res.eigenvalues.kind === 'real-distinct') {
        expect(res.eigenvalues.lambda1 + res.eigenvalues.lambda2).toBeCloseTo(res.trace, 10);
        expect(res.eigenvalues.lambda1 * res.eigenvalues.lambda2).toBeCloseTo(res.det, 10);
      } else if (res.eigenvalues.kind === 'real-repeated') {
        expect(2 * res.eigenvalues.lambda).toBeCloseTo(res.trace, 10);
        expect(res.eigenvalues.lambda ** 2).toBeCloseTo(res.det, 10);
      } else {
        expect(2 * res.eigenvalues.real).toBeCloseTo(res.trace, 10);
        expect(res.eigenvalues.real ** 2 + res.eigenvalues.imag ** 2).toBeCloseTo(res.det, 10);
      }
    }
  });
});

describe('analyzeProbeVector — detecção de alinhamento e quociente de Rayleigh', () => {
  it('detecta alinhamento exato nos autovetores da matriz simétrica e rejeita ângulo desalinhado', () => {
    const m = getPresetMatrix('simetrico');

    const aligned1 = analyzeProbeVector(m, 45);
    expect(aligned1.isAligned).toBe(true);
    expect(aligned1.absCross).toBeLessThan(1e-12);
    expect(aligned1.rayleigh).toBeCloseTo(3, 12);
    expect(aligned1.angleBetweenDeg).toBeCloseTo(0, 10);
    expect(aligned1.matchedEigenIndex).toBe(0);

    const aligned2 = analyzeProbeVector(m, 135);
    expect(aligned2.isAligned).toBe(true);
    expect(aligned2.absCross).toBeLessThan(1e-12);
    expect(aligned2.rayleigh).toBeCloseTo(1, 12);
    expect(aligned2.angleBetweenDeg).toBeCloseTo(0, 10);
    expect(aligned2.matchedEigenIndex).toBe(1);

    const misaligned = analyzeProbeVector(m, 30);
    expect(misaligned.isAligned).toBe(false);
    expect(misaligned.absCross).toBeGreaterThanOrEqual(ALIGNMENT_CROSS_TOL);
  });

  it('detecta alinhamento com λ < 0 (ângulo de 180°) no preset hiperbólico', () => {
    const m = getPresetMatrix('hiperbolico');
    const analysis = analyzeEigen2x2(m);
    const negDir = analysis.eigendirections[1];

    const probe = analyzeProbeVector(m, negDir.angleDeg, analysis);
    expect(probe.isAligned).toBe(true);
    expect(probe.absCross).toBeLessThan(1e-10);
    expect(probe.rayleigh).toBeCloseTo(negDir.lambda, 10);
    expect(probe.angleBetweenDeg).toBeCloseTo(180, 10);
  });

  it('nunca detecta alinhamento real na rotação pura para nenhum ângulo em [0°, 360°]', () => {
    const m = getPresetMatrix('rotacao');
    const analysis = analyzeEigen2x2(m);

    for (let deg = 0; deg <= 360; deg += 15) {
      const probe = analyzeProbeVector(m, deg, analysis);
      expect(probe.isAligned).toBe(false);
      expect(probe.absCross).toBeCloseTo(1, 12);
      expect(probe.angleBetweenDeg).toBeCloseTo(90, 10);
      expect(probe.rayleigh).toBeCloseTo(0, 12);
    }
  });

  it('detecta alinhamento apenas na direção invariante do cisalhamento defeituoso e em toda direção de 2I₂', () => {
    const shear = getPresetMatrix('cisalhamento-defeituoso');
    expect(analyzeProbeVector(shear, 0).isAligned).toBe(true);
    expect(analyzeProbeVector(shear, 180).isAligned).toBe(true);
    expect(analyzeProbeVector(shear, 0).rayleigh).toBeCloseTo(1, 12);
    expect(analyzeProbeVector(shear, 90).isAligned).toBe(false);

    const scalar: Matrix2x2Params = { a: 2, b: 0, c: 0, d: 2 };
    for (const deg of [0, 37, 90, 215, 310]) {
      const probe = analyzeProbeVector(scalar, deg);
      expect(probe.isAligned).toBe(true);
      expect(probe.rayleigh).toBeCloseTo(2, 12);
      expect(probe.angleBetweenDeg).toBeCloseTo(0, 10);
    }
  });
});

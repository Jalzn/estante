// @vitest-environment node
import { describe, expect, it } from 'vitest';
import { isWidgetDefinition } from '../types';
import {
  DEFAULT_LINEAR_TRANSFORM_PROPS,
  LINEAR_TRANSFORM_PRESETS,
  analyzeLinearTransform2d,
  applyMatrix2x2,
  clipParametricLineToBox,
  findMatchingPreset,
  getPresetMatrix,
  linearTransform2dPropsSchema,
  linearTransform2dWidget,
  resolveInitialState,
  sampleUnitCircleImage,
} from './linear-transform-2d';

describe('linear-transform-2d widget — contrato e propsSchema', () => {
  it('satisfaz WidgetDefinition com metadados exatos', () => {
    expect(isWidgetDefinition(linearTransform2dWidget)).toBe(true);
    expect(linearTransform2dWidget.id).toBe('linear-transform-2d');
    expect(linearTransform2dWidget.bookSlug).toBe('algebra-linear');
    expect(linearTransform2dWidget.kind).toBe('interactive_lab');
  });

  it('valida defaultProps, objeto vazio, presets válidos e limites [-4, 4]', () => {
    expect(linearTransform2dPropsSchema.safeParse(DEFAULT_LINEAR_TRANSFORM_PROPS).success).toBe(
      true,
    );
    expect(linearTransform2dPropsSchema.safeParse({}).success).toBe(true);
    expect(
      linearTransform2dPropsSchema.safeParse({
        a: -4,
        b: 4,
        c: 0,
        d: 2.5,
        showUnitCircle: false,
        preset: 'escala',
      }).success,
    ).toBe(true);

    for (const preset of LINEAR_TRANSFORM_PRESETS) {
      expect(linearTransform2dPropsSchema.safeParse({ preset: preset.id }).success).toBe(true);
    }
  });

  it('rejeita entradas inválidas, fora de [-4, 4] e chaves desconhecidas (Zod strict)', () => {
    expect(linearTransform2dPropsSchema.safeParse({ a: Number.NaN }).success).toBe(false);
    expect(linearTransform2dPropsSchema.safeParse({ b: Number.POSITIVE_INFINITY }).success).toBe(
      false,
    );
    expect(linearTransform2dPropsSchema.safeParse({ c: -4.01 }).success).toBe(false);
    expect(linearTransform2dPropsSchema.safeParse({ d: 4.5 }).success).toBe(false);
    expect(linearTransform2dPropsSchema.safeParse({ a: '1' }).success).toBe(false);
    expect(linearTransform2dPropsSchema.safeParse({ showUnitCircle: 'sim' }).success).toBe(false);
    expect(linearTransform2dPropsSchema.safeParse({ preset: 'invalido' }).success).toBe(false);
    expect(linearTransform2dPropsSchema.safeParse({ extraProp: true }).success).toBe(false);
  });

  it('resolveInitialState aplica preset base, sobrescreve entradas explícitas e preserva showUnitCircle', () => {
    const fromPreset = resolveInitialState({ preset: 'reflexao', showUnitCircle: false });
    expect(fromPreset).toEqual({ ...getPresetMatrix('reflexao'), showUnitCircle: false });
    expect(findMatchingPreset(fromPreset)).toBe('reflexao');

    const overridden = resolveInitialState({ preset: 'cisalhamento', d: 2 });
    expect(overridden).toEqual({ a: 1, b: 1, c: 0, d: 2, showUnitCircle: true });
    expect(findMatchingPreset(overridden)).toBeNull();
  });
});

describe('analyzeLinearTransform2d — invariantes matemáticos dos 5 presets e casos limite', () => {
  it('preset "cisalhamento": det = 1, tr = 2, posto 2, preserva área e inclina e₂', () => {
    const m = getPresetMatrix('cisalhamento');
    const res = analyzeLinearTransform2d(m);
    expect(res.det).toBeCloseTo(1, 12);
    expect(res.areaFactor).toBeCloseTo(1, 12);
    expect(res.trace).toBeCloseTo(2, 12);
    expect(res.rank).toBe(2);
    expect(res.nullity).toBe(0);
    expect(res.orientation).toBe('preservada');
    expect(res.orientationLabel).toBe('Preservada');
    expect(res.regime).toBe('invertivel-positiva');
    expect(res.basisImages.e1).toEqual([1, 0]);
    expect(res.basisImages.e2).toEqual([1, 1]);
  });

  it('preset "rotacao": matriz ortogonal escalada (κ₂ = 1, colunas ortogonais a 90°), orientação preservada', () => {
    const m = getPresetMatrix('rotacao');
    const res = analyzeLinearTransform2d(m);
    expect(res.det).toBeCloseTo(1.0082, 10);
    expect(res.trace).toBeCloseTo(1.42, 10);
    expect(res.rank).toBe(2);
    expect(res.nullity).toBe(0);
    expect(res.orientation).toBe('preservada');
    expect(res.regime).toBe('invertivel-positiva');
    expect(res.conditionNumber).toBeCloseTo(1, 10);
    expect(res.colAngleDeg).toBeCloseTo(90, 10);
    expect(res.basisImages.e1).toEqual([0.71, 0.71]);
    expect(res.basisImages.e2).toEqual([-0.71, 0.71]);
  });

  it('preset "reflexao": det = -1, tr = 0, preserva área (|det| = 1) mas inverte orientação', () => {
    const m = getPresetMatrix('reflexao');
    const res = analyzeLinearTransform2d(m);
    expect(res.det).toBeCloseTo(-1, 12);
    expect(res.areaFactor).toBeCloseTo(1, 12);
    expect(res.trace).toBeCloseTo(0, 12);
    expect(res.rank).toBe(2);
    expect(res.nullity).toBe(0);
    expect(res.orientation).toBe('invertida');
    expect(res.orientationLabel).toBe('Invertida');
    expect(res.regime).toBe('invertivel-negativa');
    expect(res.basisImages.e1).toEqual([0, 1]);
    expect(res.basisImages.e2).toEqual([1, 0]);
  });

  it('preset "projecao": det = 0, tr = 1, posto 1, nulidade 1, colapsa sobre y = x e ker(A) satisfaz Av = 0', () => {
    const m = getPresetMatrix('projecao');
    const res = analyzeLinearTransform2d(m);
    expect(res.det).toBe(0);
    expect(res.areaFactor).toBe(0);
    expect(res.trace).toBeCloseTo(1, 12);
    expect(res.rank).toBe(1);
    expect(res.nullity).toBe(1);
    expect(res.orientation).toBe('colapsada');
    expect(res.orientationLabel).toBe('Colapsada');
    expect(res.regime).toBe('singular');
    expect(res.basisImages.e1).toEqual([0.5, 0.5]);
    expect(res.basisImages.e2).toEqual([0.5, 0.5]);

    // Direção do núcleo realmente pertence a ker(A)
    expect(res.kernelDirection).not.toBeNull();
    const imgKer = applyMatrix2x2(m, res.kernelDirection!);
    expect(Math.hypot(imgKer[0], imgKer[1])).toBeLessThan(1e-12);

    // Projeção idempotente: A(Ax) = Ax e todos os pontos de A(S¹) caem na reta y = x
    const circleImg = sampleUnitCircleImage(m, 32);
    for (const pt of circleImg) {
      expect(pt[0]).toBeCloseTo(pt[1], 10);
      const twice = applyMatrix2x2(m, pt);
      expect(twice[0]).toBeCloseTo(pt[0], 10);
      expect(twice[1]).toBeCloseTo(pt[1], 10);
    }
  });

  it('preset "escala": det = 1, tr = 2,5, valores singulares [2; 0,5] e imagem de S¹ é a elipse (x/2)² + (2y)² = 1', () => {
    const m = getPresetMatrix('escala');
    const res = analyzeLinearTransform2d(m);
    expect(res.det).toBeCloseTo(1, 12);
    expect(res.areaFactor).toBeCloseTo(1, 12);
    expect(res.trace).toBeCloseTo(2.5, 12);
    expect(res.rank).toBe(2);
    expect(res.orientation).toBe('preservada');
    expect(res.regime).toBe('invertivel-positiva');
    expect(res.singularValues[0]).toBeCloseTo(2, 12);
    expect(res.singularValues[1]).toBeCloseTo(0.5, 12);
    expect(res.conditionNumber).toBeCloseTo(4, 12);

    const circleImg = sampleUnitCircleImage(m, 64);
    for (const [x, y] of circleImg) {
      expect((x / 2) ** 2 + (y / 0.5) ** 2).toBeCloseTo(1, 10);
    }
  });

  it('matriz nula: posto 0, nulidade 2, det = 0, tr = 0 e colapso total na origem', () => {
    const zero = { a: 0, b: 0, c: 0, d: 0 };
    const res = analyzeLinearTransform2d(zero);
    expect(res.rank).toBe(0);
    expect(res.nullity).toBe(2);
    expect(res.det).toBe(0);
    expect(res.trace).toBe(0);
    expect(res.orientation).toBe('colapsada');
    expect(res.regime).toBe('singular');
    expect(res.singularValues).toEqual([0, 0]);

    const circleImg = sampleUnitCircleImage(zero, 16);
    for (const [x, y] of circleImg) {
      expect(x).toBe(0);
      expect(y).toBe(0);
    }
  });

  it('detecta regime quase singular (warn) em colunas quase colineares ou área muito comprimida', () => {
    const nearCollinear = analyzeLinearTransform2d({ a: 2, b: 2, c: 1, d: 1.05 });
    expect(nearCollinear.rank).toBe(2);
    expect(nearCollinear.det).toBeCloseTo(0.1, 12);
    expect(nearCollinear.regime).toBe('quase-singular');
    expect(nearCollinear.isNearCollinear).toBe(true);

    const compressed = analyzeLinearTransform2d({ a: 0.2, b: 0, c: 0, d: 0.2 });
    expect(compressed.rank).toBe(2);
    expect(compressed.det).toBeCloseTo(0.04, 12);
    expect(compressed.regime).toBe('quase-singular');
    expect(compressed.isAreaCompressed).toBe(true);
    expect(compressed.isNearCollinear).toBe(false);
  });

  it('respeita Teorema do Núcleo e da Imagem (posto + nul = 2), origem fixa e linearidade', () => {
    const matrices = [
      ...LINEAR_TRANSFORM_PRESETS.map((p) => p.matrix),
      { a: 0, b: 0, c: 0, d: 0 },
      { a: 0, b: 2, c: 0, d: -1 },
      { a: 1.5, b: -0.5, c: 0.25, d: -2 },
    ];

    const u: [number, number] = [1.5, -2];
    const v: [number, number] = [-0.5, 3];
    const alpha = 2;
    const beta = -1.5;

    for (const m of matrices) {
      const res = analyzeLinearTransform2d(m);
      expect(res.rank + res.nullity).toBe(2);

      // Conservação da origem T(0) = 0
      const zeroImg = applyMatrix2x2(m, [0, 0]);
      expect(zeroImg[0]).toBeCloseTo(0, 12);
      expect(zeroImg[1]).toBeCloseTo(0, 12);

      // Linearidade T(αu + βv) = αT(u) + βT(v)
      const lhs = applyMatrix2x2(m, [alpha * u[0] + beta * v[0], alpha * u[1] + beta * v[1]]);
      const tu = applyMatrix2x2(m, u);
      const tv = applyMatrix2x2(m, v);
      expect(lhs[0]).toBeCloseTo(alpha * tu[0] + beta * tv[0], 10);
      expect(lhs[1]).toBeCloseTo(alpha * tu[1] + beta * tv[1], 10);
    }
  });

  it('clipParametricLineToBox recorta retas horizontais, verticais, diagonais e rejeita degeneradas', () => {
    expect(clipParametricLineToBox([0, 0], [0, 0], -3, 3)).toBeNull();
    expect(clipParametricLineToBox([5, 0], [0, 1], -3, 3)).toBeNull();

    const diag = clipParametricLineToBox([0, 0], [1, 1], -3, 3);
    expect(diag).not.toBeNull();
    expect(diag![0][0]).toBeCloseTo(-3, 12);
    expect(diag![0][1]).toBeCloseTo(-3, 12);
    expect(diag![1][0]).toBeCloseTo(3, 12);
    expect(diag![1][1]).toBeCloseTo(3, 12);

    const vert = clipParametricLineToBox([1.5, 0], [0, 2], -3, 3);
    expect(vert).not.toBeNull();
    expect(vert![0]).toEqual([1.5, -3]);
    expect(vert![1]).toEqual([1.5, 3]);
  });
});

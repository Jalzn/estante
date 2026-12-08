// @vitest-environment node
import { describe, expect, it } from 'vitest';
import { isWidgetDefinition } from '../types';
import {
  DEFAULT_LINEAR_SYSTEM_PROPS,
  LINEAR_SYSTEM_PRESETS,
  analyzeLinearSystem2x2,
  clipLineToBox,
  findMatchingPreset,
  getPresetParams,
  linearSystemGeometryPropsSchema,
  linearSystemGeometryWidget,
  resolveInitialParams,
} from './linear-system-geometry';

describe('linear-system-geometry widget — contrato e propsSchema', () => {
  it('satisfaz WidgetDefinition com metadados esperados', () => {
    expect(isWidgetDefinition(linearSystemGeometryWidget)).toBe(true);
    expect(linearSystemGeometryWidget.id).toBe('linear-system-geometry');
    expect(linearSystemGeometryWidget.bookSlug).toBe('algebra-linear');
    expect(linearSystemGeometryWidget.kind).toBe('interactive_lab');
  });

  it('valida defaultProps, objeto vazio e presets parciais no propsSchema', () => {
    expect(linearSystemGeometryPropsSchema.safeParse(DEFAULT_LINEAR_SYSTEM_PROPS).success).toBe(
      true,
    );
    expect(linearSystemGeometryPropsSchema.safeParse({}).success).toBe(true);
    expect(linearSystemGeometryPropsSchema.safeParse({ preset: 'quase-paralelo' }).success).toBe(
      true,
    );
    expect(
      linearSystemGeometryPropsSchema.safeParse({ a11: -5, b2: 6, preset: 'singular-infinito' })
        .success,
    ).toBe(true);
  });

  it('rejeita entradas inválidas e propriedades desconhecidas (Zod strict)', () => {
    expect(linearSystemGeometryPropsSchema.safeParse({ a11: Number.NaN }).success).toBe(false);
    expect(
      linearSystemGeometryPropsSchema.safeParse({ b1: Number.POSITIVE_INFINITY }).success,
    ).toBe(false);
    expect(linearSystemGeometryPropsSchema.safeParse({ a12: '2' }).success).toBe(false);
    expect(linearSystemGeometryPropsSchema.safeParse({ a11: 42 }).success).toBe(false);
    expect(linearSystemGeometryPropsSchema.safeParse({ preset: 'desconhecido' }).success).toBe(
      false,
    );
    expect(linearSystemGeometryPropsSchema.safeParse({ extraProp: 1 }).success).toBe(false);
  });

  it('resolveInitialParams aplica preset base e sobrescreve coeficientes explícitos', () => {
    const fromPreset = resolveInitialParams({ preset: 'impossivel' });
    expect(fromPreset).toEqual(getPresetParams('impossivel'));
    expect(findMatchingPreset(fromPreset)).toBe('impossivel');

    const overridden = resolveInitialParams({ preset: 'unico', b2: 5 });
    expect(overridden.a11).toBe(2);
    expect(overridden.b2).toBe(5);
    expect(findMatchingPreset(overridden)).toBeNull();
  });
});

describe('analyzeLinearSystem2x2 — invariantes matemáticos e regimes', () => {
  it('resolve exatamente o preset "unico" com solução (2, 1), det = 5 e resíduo < 1e-10', () => {
    const res = analyzeLinearSystem2x2(getPresetParams('unico'));
    expect(res.regime).toBe('unico');
    expect(res.rank).toBe(2);
    expect(res.det).toBeCloseTo(5, 12);
    expect(res.rowSwapped).toBe(false);
    expect(res.pivots[0]).toBeCloseTo(2, 12);
    expect(res.pivots[1]).toBeCloseTo(2.5, 12);
    expect(res.solution).not.toBeNull();
    expect(res.solution![0]).toBeCloseTo(2, 12);
    expect(res.solution![1]).toBeCloseTo(1, 12);
    expect(res.residualNorm).toBeLessThan(1e-10);
    expect(res.conditionNumber).toBeCloseTo(1, 10);
    expect(res.rowAngleDeg).toBeCloseTo(90, 10);
  });

  it('classifica "quase-paralelo" com alta sensibilidade e resíduo < 1e-10', () => {
    const baseParams = getPresetParams('quase-paralelo');
    const res = analyzeLinearSystem2x2(baseParams);
    expect(res.regime).toBe('quase-paralelo');
    expect(res.rank).toBe(2);
    expect(res.det).toBeCloseTo(0.1, 12);
    expect(res.pivots[0]).toBeCloseTo(2, 12);
    expect(res.pivots[1]).toBeCloseTo(0.05, 12);
    expect(res.solution![0]).toBeCloseTo(1, 10);
    expect(res.solution![1]).toBeCloseTo(1, 10);
    expect(res.residualNorm).toBeLessThan(1e-10);
    expect(res.conditionNumber).toBeGreaterThan(90);

    // Perturbação pequena Δb₂ = +0,05 desloca x₂ em +1,0 (amplificação de 20×)
    const perturbed = analyzeLinearSystem2x2({ ...baseParams, b2: baseParams.b2 + 0.05 });
    expect(perturbed.solution![0]).toBeCloseTo(0.5, 10);
    expect(perturbed.solution![1]).toBeCloseTo(2, 10);
    expect(perturbed.residualNorm).toBeLessThan(1e-10);
  });

  it('classifica "singular-infinito" com pivoteamento parcial L₁ ↔ L₂ e resíduo nulo', () => {
    const res = analyzeLinearSystem2x2(getPresetParams('singular-infinito'));
    expect(res.regime).toBe('singular-infinito');
    expect(res.rank).toBe(1);
    expect(res.det).toBe(0);
    expect(res.rowSwapped).toBe(true);
    expect(res.pivots[0]).toBeCloseTo(4, 12);
    expect(res.pivots[1]).toBeNull();
    expect(res.solution).toBeNull();
    expect(res.residualNorm).toBe(0);
  });

  it('classifica "impossivel" e calcula a distância mínima exata de b ao espaço coluna C(A)', () => {
    const res = analyzeLinearSystem2x2(getPresetParams('impossivel'));
    expect(res.regime).toBe('impossivel');
    expect(res.rank).toBe(1);
    expect(res.det).toBe(0);
    expect(res.rowSwapped).toBe(true);
    expect(res.pivots[0]).toBeCloseTo(4, 12);
    expect(res.pivots[1]).toBeNull();
    expect(res.solution).toBeNull();
    // Distância de b = (3, 2) à reta gerada por (2, 4): |2*2 - 4*3| / sqrt(20) = 4 / sqrt(5)
    expect(res.residualNorm).toBeCloseTo(4 / Math.sqrt(5), 10);
  });

  it('garante que todos os 4 presets declarados batem com seu próprio regime', () => {
    for (const preset of LINEAR_SYSTEM_PRESETS) {
      const res = analyzeLinearSystem2x2(preset.params);
      expect(res.regime).toBe(preset.id);
    }
  });

  it('aplica pivoteamento parcial quando a₁₁ = 0 e preserva p₁·p₂ = (−1)^trocas · det(A)', () => {
    const res = analyzeLinearSystem2x2({
      a11: 0,
      a12: 1,
      a21: 2,
      a22: 3,
      b1: 4,
      b2: 10,
    });
    expect(res.regime).toBe('unico');
    expect(res.rowSwapped).toBe(true);
    expect(res.pivots[0]).toBeCloseTo(2, 12);
    expect(res.pivots[1]).toBeCloseTo(1, 12);
    expect(res.pivots[0]! * res.pivots[1]!).toBeCloseTo(-res.det, 12);
    // x₂ = 4, 2x₁ + 12 = 10 => x₁ = -1
    expect(res.solution![0]).toBeCloseTo(-1, 12);
    expect(res.solution![1]).toBeCloseTo(4, 12);
    expect(res.residualNorm).toBeLessThan(1e-10);
  });

  it('não confunde determinante pequeno por escala (0,05·I₂) com sistema mal condicionado', () => {
    const res = analyzeLinearSystem2x2({
      a11: 0.05,
      a12: 0,
      a21: 0,
      a22: 0.05,
      b1: 0.1,
      b2: 0.15,
    });
    expect(res.det).toBeCloseTo(0.0025, 12);
    expect(res.conditionNumber).toBeCloseTo(1, 10);
    expect(res.regime).toBe('unico');
    expect(res.solution![0]).toBeCloseTo(2, 10);
    expect(res.solution![1]).toBeCloseTo(3, 10);
    expect(res.residualNorm).toBeLessThan(1e-10);
  });

  it('trata corretamente matriz nula (posto 0) e 1.ª coluna nula (posto 1)', () => {
    const zeroCompatible = analyzeLinearSystem2x2({
      a11: 0,
      a12: 0,
      a21: 0,
      a22: 0,
      b1: 0,
      b2: 0,
    });
    expect(zeroCompatible.rank).toBe(0);
    expect(zeroCompatible.regime).toBe('singular-infinito');
    expect(zeroCompatible.residualNorm).toBe(0);

    const zeroIncompatible = analyzeLinearSystem2x2({
      a11: 0,
      a12: 0,
      a21: 0,
      a22: 0,
      b1: 3,
      b2: 4,
    });
    expect(zeroIncompatible.rank).toBe(0);
    expect(zeroIncompatible.regime).toBe('impossivel');
    expect(zeroIncompatible.residualNorm).toBeCloseTo(5, 12);

    const firstColZero = analyzeLinearSystem2x2({
      a11: 0,
      a12: 2,
      a21: 0,
      a22: 4,
      b1: 1,
      b2: 2,
    });
    expect(firstColZero.rank).toBe(1);
    expect(firstColZero.rowSwapped).toBe(true);
    expect(firstColZero.pivots).toEqual([null, 4]);
    expect(firstColZero.regime).toBe('singular-infinito');
  });

  it('recorta retas verticais, horizontais e inclinadas dentro da caixa sem falhar em casos degenerados', () => {
    expect(clipLineToBox(0, 0, 1, -5, 5)).toBeNull();

    const horiz = clipLineToBox(0, 2, 4, -5, 5);
    expect(horiz).not.toBeNull();
    expect(horiz![0][1]).toBeCloseTo(2, 12);
    expect(horiz![1][1]).toBeCloseTo(2, 12);

    const vert = clipLineToBox(3, 0, -6, -5, 5);
    expect(vert).not.toBeNull();
    expect(vert![0][0]).toBeCloseTo(-2, 12);
    expect(vert![1][0]).toBeCloseTo(-2, 12);
  });
});

// @vitest-environment node
import { describe, expect, it } from 'vitest';
import { isWidgetDefinition } from '../types';
import {
  DEFAULT_LEAST_SQUARES_PROPS,
  LEAST_SQUARES_PRESETS,
  OUTLIER_INDEX,
  TRUE_INTERCEPT,
  TRUE_SLOPE,
  analyzeLeastSquares,
  generateSensorDataset,
  getPresetConfig,
  leastSquaresProjPropsSchema,
  leastSquaresProjWidget,
  resolveInitialState,
  solveNormalEquations,
} from './least-squares-proj';

describe('least-squares-proj widget — contrato e propsSchema', () => {
  it('satisfaz WidgetDefinition com metadados exatos', () => {
    expect(isWidgetDefinition(leastSquaresProjWidget)).toBe(true);
    expect(leastSquaresProjWidget.id).toBe('least-squares-proj');
    expect(leastSquaresProjWidget.bookSlug).toBe('algebra-linear');
    expect(leastSquaresProjWidget.kind).toBe('interactive_lab');
  });

  it('valida defaultProps, objeto vazio, extremos de domínio e todos os 3 presets', () => {
    expect(leastSquaresProjPropsSchema.safeParse(DEFAULT_LEAST_SQUARES_PROPS).success).toBe(true);
    expect(leastSquaresProjPropsSchema.safeParse({}).success).toBe(true);
    expect(
      leastSquaresProjPropsSchema.safeParse({
        slope: -3,
        intercept: -4,
        noiseScale: 0,
        showOptimal: false,
        preset: 'colinear',
      }).success,
    ).toBe(true);
    expect(
      leastSquaresProjPropsSchema.safeParse({
        slope: 5,
        intercept: 4,
        noiseScale: 2,
        showOptimal: true,
        preset: 'outlier-extremo',
      }).success,
    ).toBe(true);
  });

  it('rejeita entradas fora do domínio, não finitas, tipos inválidos e chaves desconhecidas', () => {
    expect(leastSquaresProjPropsSchema.safeParse({ slope: -3.1 }).success).toBe(false);
    expect(leastSquaresProjPropsSchema.safeParse({ slope: 5.01 }).success).toBe(false);
    expect(leastSquaresProjPropsSchema.safeParse({ intercept: -4.5 }).success).toBe(false);
    expect(leastSquaresProjPropsSchema.safeParse({ intercept: 4.5 }).success).toBe(false);
    expect(leastSquaresProjPropsSchema.safeParse({ noiseScale: -0.1 }).success).toBe(false);
    expect(leastSquaresProjPropsSchema.safeParse({ noiseScale: 2.1 }).success).toBe(false);
    expect(leastSquaresProjPropsSchema.safeParse({ slope: Number.NaN }).success).toBe(false);
    expect(
      leastSquaresProjPropsSchema.safeParse({ intercept: Number.POSITIVE_INFINITY }).success,
    ).toBe(false);
    expect(leastSquaresProjPropsSchema.safeParse({ showOptimal: 'true' }).success).toBe(false);
    expect(leastSquaresProjPropsSchema.safeParse({ preset: 'invalido' }).success).toBe(false);
    expect(leastSquaresProjPropsSchema.safeParse({ extraField: 123 }).success).toBe(false);
  });

  it('resolveInitialState combina defaults do preset com sobrescritas explícitas', () => {
    const fromPreset = resolveInitialState({ preset: 'outlier-extremo' });
    const cfg = getPresetConfig('outlier-extremo');
    expect(fromPreset.preset).toBe('outlier-extremo');
    expect(fromPreset.slope).toBe(cfg.params.slope);
    expect(fromPreset.intercept).toBe(cfg.params.intercept);
    expect(fromPreset.noiseScale).toBe(cfg.params.noiseScale);
    expect(fromPreset.showOptimal).toBe(true);

    const overridden = resolveInitialState({
      preset: 'colinear',
      slope: 2.5,
      showOptimal: false,
    });
    expect(overridden.preset).toBe('colinear');
    expect(overridden.slope).toBe(2.5);
    expect(overridden.showOptimal).toBe(false);
  });
});

describe('equações normais, ortogonalidade e Teorema de Pitágoras', () => {
  it('resolve exatamente AᵀA x̂* = Aᵀb com ‖Aᵀe*‖₂ < 10⁻¹⁰ em todos os presets e ruídos', () => {
    const noiseLevels = [0, 0.05, 0.4, 1.2, 2.0];
    for (const preset of LEAST_SQUARES_PRESETS) {
      for (const noiseScale of noiseLevels) {
        const points = generateSensorDataset(preset.id, noiseScale);
        expect(points).toHaveLength(6);

        const sol = solveNormalEquations(points);

        // Matriz normal AᵀA para t = [0, 1, 2, 3, 4, 5] é [[6, 15], [15, 55]]
        expect(sol.ata).toEqual([
          [6, 15],
          [15, 55],
        ]);

        // Verifica AᵀA x̂* = Aᵀb
        const lhs0 = sol.ata[0][0] * sol.intercept + sol.ata[0][1] * sol.slope;
        const lhs1 = sol.ata[1][0] * sol.intercept + sol.ata[1][1] * sol.slope;
        expect(Math.hypot(lhs0 - sol.atb[0], lhs1 - sol.atb[1])).toBeLessThan(1e-11);

        // Verifica ortogonalidade exata ‖Aᵀe*‖₂ < 10⁻¹⁰
        expect(sol.optimalNormalEqNorm).toBeLessThan(1e-10);
        expect(Math.abs(sol.optimalNormalEqResidual[0])).toBeLessThan(1e-10);
        expect(Math.abs(sol.optimalNormalEqResidual[1])).toBeLessThan(1e-10);

        // Garante que a solução ótima sempre permanece dentro dos limites dos sliders
        expect(sol.slope).toBeGreaterThanOrEqual(-3);
        expect(sol.slope).toBeLessThanOrEqual(5);
        expect(sol.intercept).toBeGreaterThanOrEqual(-4);
        expect(sol.intercept).toBeLessThanOrEqual(4);
      }
    }
  });

  it('recupera a reta exata e resíduo nulo quando σ = 0 sem outlier', () => {
    const points = generateSensorDataset('sensores-base', 0);
    const sol = solveNormalEquations(points);
    expect(sol.slope).toBeCloseTo(TRUE_SLOPE, 12);
    expect(sol.intercept).toBeCloseTo(TRUE_INTERCEPT, 12);
    expect(sol.optimalSse).toBeLessThan(1e-24);

    const exactAnalysis = analyzeLeastSquares({
      preset: 'sensores-base',
      noiseScale: 0,
      slope: sol.slope,
      intercept: sol.intercept,
    });
    expect(exactAnalysis.isExactOptimal).toBe(true);
    expect(exactAnalysis.angleDeg).toBeNull();
    expect(exactAnalysis.regime).toBe('optimal');
  });

  it('satisfaz minimalidade ‖e(m,c)‖₂² ≥ ‖e*‖₂² e Pitágoras ‖e‖₂² = ‖e*‖₂² + ‖A(x − x̂*)‖₂²', () => {
    const candidates: Array<[number, number]> = [
      [-2.5, 3.0],
      [0.0, 0.0],
      [1.5, 0.5],
      [3.2, -1.8],
      [4.5, 2.0],
    ];

    for (const preset of LEAST_SQUARES_PRESETS) {
      const points = generateSensorDataset(preset.id, preset.params.noiseScale);
      const opt = solveNormalEquations(points);

      // No ponto ótimo: igualdade exata, ângulo 90,0° e ‖Aᵀe‖₂ < 10⁻¹⁰
      const atOpt = analyzeLeastSquares({
        preset: preset.id,
        noiseScale: preset.params.noiseScale,
        slope: opt.slope,
        intercept: opt.intercept,
      });
      expect(atOpt.userSse).toBeCloseTo(opt.optimalSse, 12);
      expect(atOpt.colSpaceComponentSq).toBeLessThan(1e-24);
      expect(atOpt.normalEqNorm).toBeLessThan(1e-10);
      expect(atOpt.angleDeg).toBeCloseTo(90, 10);
      expect(atOpt.isExactOptimal).toBe(true);

      // Para qualquer (m, c) ≠ (m̂*, ĉ*): decomposição pitagórica exata e estritamente maior
      for (const [m, c] of candidates) {
        const res = analyzeLeastSquares({
          preset: preset.id,
          noiseScale: preset.params.noiseScale,
          slope: m,
          intercept: c,
        });

        expect(res.userSse).toBeGreaterThanOrEqual(opt.optimalSse);
        expect(res.userSse).toBeCloseTo(opt.optimalSse + res.colSpaceComponentSq, 11);

        // Ortogonalidade ⟨e*, A(x̂* − x)⟩ = 0
        const dot = res.optimal.optimalResiduals.reduce(
          (acc, eStar, idx) => acc + eStar * res.colSpaceComponent[idx],
          0,
        );
        expect(Math.abs(dot)).toBeLessThan(1e-11);

        if (Math.hypot(m - opt.slope, c - opt.intercept) > 1e-6) {
          expect(res.userSse).toBeGreaterThan(opt.optimalSse);
          expect(res.angleDeg!).toBeLessThan(90);
        }
      }
    }
  });
});

describe('comportamento pedagógico dos 3 presets', () => {
  it('preset "sensores-base" começa subótimo e atinge regime "optimal" no MQO', () => {
    const cfg = getPresetConfig('sensores-base');
    const initial = analyzeLeastSquares({ preset: 'sensores-base', ...cfg.params });
    expect(initial.hasOutlier).toBe(false);
    expect(initial.regime).toBe('suboptimal');
    expect(initial.angleDeg!).toBeGreaterThan(0);
    expect(initial.angleDeg!).toBeLessThan(89);

    const snapped = analyzeLeastSquares({
      preset: 'sensores-base',
      noiseScale: cfg.params.noiseScale,
      slope: initial.optimal.slope,
      intercept: initial.optimal.intercept,
    });
    expect(snapped.regime).toBe('optimal');
    expect(snapped.angleDeg).toBeCloseTo(90, 10);
    expect(snapped.normalEqNorm).toBeLessThan(1e-10);
  });

  it('preset "outlier-extremo" marca o último sensor como outlier e puxa a reta ℓ₂ fortemente', () => {
    const cfg = getPresetConfig('outlier-extremo');
    const res = analyzeLeastSquares({ preset: 'outlier-extremo', ...cfg.params });

    expect(res.hasOutlier).toBe(true);
    expect(res.regime).toBe('outlier');
    expect(res.points[OUTLIER_INDEX].isOutlier).toBe(true);
    expect(res.points.filter((p) => p.isOutlier)).toHaveLength(1);

    // A anomalia negativa em t = 5 puxa m̂* bem abaixo da tendência saudável (1,2)
    expect(res.optimal.slope).toBeLessThan(0.5);
    expect(res.optimal.intercept).toBeGreaterThan(2.0);
    expect(res.optimal.optimalSse).toBeGreaterThan(10);

    // Mesmo no ótimo MQO, o regime continua alertando sobre o efeito do outlier na norma ℓ₂
    const snapped = analyzeLeastSquares({
      preset: 'outlier-extremo',
      noiseScale: cfg.params.noiseScale,
      slope: res.optimal.slope,
      intercept: res.optimal.intercept,
    });
    expect(snapped.regime).toBe('outlier');
    expect(snapped.isExactOptimal).toBe(true);
    expect(snapped.angleDeg).toBeCloseTo(90, 10);
  });

  it('preset "colinear" tem resíduo mínimo próximo de zero e atinge 90,0° no ótimo', () => {
    const cfg = getPresetConfig('colinear');
    const res = analyzeLeastSquares({ preset: 'colinear', ...cfg.params });

    expect(res.hasOutlier).toBe(false);
    expect(res.optimal.optimalSse).toBeGreaterThan(0);
    expect(res.optimal.optimalSse).toBeLessThan(0.02);
    expect(res.regime).toBe('suboptimal');

    const snapped = analyzeLeastSquares({
      preset: 'colinear',
      noiseScale: cfg.params.noiseScale,
      slope: res.optimal.slope,
      intercept: res.optimal.intercept,
    });
    expect(snapped.regime).toBe('optimal');
    expect(snapped.angleDeg).toBeCloseTo(90, 10);
    expect(snapped.normalEqNorm).toBeLessThan(1e-10);
  });
});

import { describe, expect, it } from 'vitest';
import {
  evaluateMathExpression,
  evaluateNumericCheck,
  normalizeMathInput,
} from './mathEval';

describe('normalizeMathInput', () => {
  it('normaliza vírgula decimal PT-BR, espaços e símbolos Unicode', () => {
    expect(normalizeMathInput('  0,707  ')).toBe('0.707');
    expect(normalizeMathInput('-1,5e-3')).toBe('-1.5e-3');
    expect(normalizeMathInput('−2 × π ÷ 4')).toBe('-2 * pi / 4');
    expect(normalizeMathInput('3·(1–0,5)')).toBe('3*(1-0.5)');
    expect(normalizeMathInput(',25')).toBe('.25');
  });

  it('não converte vírgula seguida de espaço em ponto decimal', () => {
    expect(normalizeMathInput('1, 2')).toBe('1, 2');
  });
});

describe('evaluateMathExpression', () => {
  it('avalia aritmética básica e precedência de operadores', () => {
    expect(evaluateMathExpression('1 + 2 * 3')).toEqual({ ok: true, value: 7 });
    expect(evaluateMathExpression('(1 + 2) * 3')).toEqual({
      ok: true,
      value: 9,
    });
    expect(evaluateMathExpression('10 - 3 - 2')).toEqual({
      ok: true,
      value: 5,
    });
    expect(evaluateMathExpression('20 / 4 / 2')).toEqual({
      ok: true,
      value: 2.5,
    });
  });

  it('avalia potências associativas à direita e operadores unários', () => {
    expect(evaluateMathExpression('2^3^2')).toEqual({ ok: true, value: 512 });
    expect(evaluateMathExpression('2**3')).toEqual({ ok: true, value: 8 });
    expect(evaluateMathExpression('-2^2')).toEqual({ ok: true, value: -4 });
    expect(evaluateMathExpression('(-2)^2')).toEqual({ ok: true, value: 4 });
    expect(evaluateMathExpression('2^-3')).toEqual({ ok: true, value: 0.125 });
    expect(evaluateMathExpression('2 * -3')).toEqual({ ok: true, value: -6 });
    expect(evaluateMathExpression('+5')).toEqual({ ok: true, value: 5 });
    expect(evaluateMathExpression('--3')).toEqual({ ok: true, value: 3 });

    const gaussian = evaluateMathExpression('exp(-2^2)');
    expect(gaussian.ok).toBe(true);
    if (gaussian.ok) {
      expect(gaussian.value).toBeCloseTo(Math.exp(-4), 12);
    }
  });

  it('suporta constantes, funções matemáticas e notação científica PT-BR', () => {
    const cases: Array<[string, number]> = [
      ['pi', Math.PI],
      ['PI', Math.PI],
      ['π', Math.PI],
      ['e', Math.E],
      ['E', Math.E],
      ['sqrt(2)', Math.SQRT2],
      ['abs(-3,5)', 3.5],
      ['sin(pi/2)', 1],
      ['cos(0)', 1],
      ['tan(pi/4)', 1],
      ['ln(e)', 1],
      ['log(1000)', 3],
      ['exp(1)', Math.E],
      ['1e-3', 0.001],
      ['2,5E+4', 25000],
      ['-1,5e-3', -0.0015],
      ['sqrt(abs(-16))', 4],
      ['ln(exp(3))', 3],
    ];

    for (const [expr, expected] of cases) {
      const res = evaluateMathExpression(expr);
      expect(res.ok, `Falhou para "${expr}"`).toBe(true);
      if (res.ok) {
        expect(res.value).toBeCloseTo(expected, 10);
      }
    }
  });

  it('suporta multiplicação implícita simples', () => {
    const cases: Array<[string, number]> = [
      ['2pi', 2 * Math.PI],
      ['2π', 2 * Math.PI],
      ['3sqrt(2)', 3 * Math.SQRT2],
      ['3sqrt(2)^2', 6],
      ['2(1+3)', 8],
      ['(1+2)(3+4)', 21],
      ['(1+2)pi', 3 * Math.PI],
      ['(1+2)3', 9],
      ['2e', 2 * Math.E],
      ['2exp(1)', 2 * Math.E],
      ['pi(2)', 2 * Math.PI],
      ['-2pi', -2 * Math.PI],
    ];

    for (const [expr, expected] of cases) {
      const res = evaluateMathExpression(expr);
      expect(res.ok, `Falhou para "${expr}"`).toBe(true);
      if (res.ok) {
        expect(res.value).toBeCloseTo(expected, 10);
      }
    }
  });

  it('rejeita entradas vazias, divisão por zero, NaN, Infinity e sintaxe inválida', () => {
    const invalidInputs = [
      '',
      '   ',
      '1 / 0',
      'sqrt(-1)',
      'ln(0)',
      'ln(-5)',
      '10^1000',
      '(-1)^0.5',
      '(1 + 2',
      '1 + 2)',
      '()',
      'sin()',
      'sin pi',
      '1 +',
      '2 *',
      '1 2',
      '1, 2',
      '1.2.3',
      'foo(2)',
      '2; alert(1)',
      'x + 1',
      '('.repeat(80) + '1' + ')'.repeat(80),
      '1+'.repeat(300) + '1',
    ];

    for (const expr of invalidInputs) {
      const res = evaluateMathExpression(expr);
      expect(res.ok, `Deveria rejeitar "${expr}"`).toBe(false);
      if (!res.ok) {
        expect(res.error.length).toBeGreaterThan(0);
      }
    }
  });
});

describe('evaluateNumericCheck', () => {
  it('usa tol_abs padrão de 1e-3 quando nenhuma tolerância é informada', () => {
    const spec = { expected: 0.7071 };
    expect(evaluateNumericCheck('1/sqrt(2)', spec)).toMatchObject({
      kind: 'correct',
    });
    expect(evaluateNumericCheck('0,707', spec)).toMatchObject({
      kind: 'correct',
    });
    expect(evaluateNumericCheck('0,71', spec)).toMatchObject({
      kind: 'incorrect',
    });
  });

  it('aplica tol_abs e tol_rel corretamente', () => {
    const relSpec = { expected: 1000, tol_rel: 0.01 };
    expect(evaluateNumericCheck('1009', relSpec)).toEqual({
      kind: 'correct',
      parsedValue: 1009,
    });
    expect(evaluateNumericCheck('1015', relSpec)).toEqual({
      kind: 'incorrect',
      parsedValue: 1015,
    });

    const zeroSpec = { expected: 0, tol_rel: 0.05 };
    expect(evaluateNumericCheck('0,04', zeroSpec)).toEqual({
      kind: 'correct',
      parsedValue: 0.04,
    });
  });

  it('verifica expected antes de traps e retorna o primeiro trap correspondente', () => {
    const spec = {
      expected: 0.5,
      tol_abs: 0.01,
      traps: [
        {
          value: 0.5,
          feedback: 'Não deve disparar quando expected bate',
        },
        {
          value: -0.5,
          feedback: 'Sinal invertido.',
        },
        {
          value: 2,
          tol_abs: 0.05,
          feedback: 'Você inverteu numerador e denominador.',
        },
        {
          value: 2.02,
          tol_abs: 0.1,
          feedback: 'Segundo trap sobreposto.',
        },
      ],
    };

    expect(evaluateNumericCheck('0,5', spec)).toEqual({
      kind: 'correct',
      parsedValue: 0.5,
    });

    // Trap 1 herda tol_abs: 0.01 do spec
    expect(evaluateNumericCheck('-0,505', spec)).toEqual({
      kind: 'trap',
      parsedValue: -0.505,
      feedback: 'Sinal invertido.',
      trapIndex: 1,
    });

    // Trap 2 tem tol_abs: 0.05 própria e vem antes do trap 3
    expect(evaluateNumericCheck('2,04', spec)).toEqual({
      kind: 'trap',
      parsedValue: 2.04,
      feedback: 'Você inverteu numerador e denominador.',
      trapIndex: 2,
    });

    // Trap 3 dispara quando trap 2 não cobre
    expect(evaluateNumericCheck('2,09', spec)).toEqual({
      kind: 'trap',
      parsedValue: 2.09,
      feedback: 'Segundo trap sobreposto.',
      trapIndex: 3,
    });
  });

  it('retorna kind invalid quando a expressão não é válida', () => {
    const res = evaluateNumericCheck('1 / 0', { expected: 1 });
    expect(res.kind).toBe('invalid');
  });
});

// @vitest-environment node
import { describe, expect, it } from 'vitest';
import { isWidgetDefinition } from '../types';
import {
  DEFAULT_EUCLID_RSA_LAB_PROPS,
  EUCLID_RSA_PRESETS,
  MINI_RSA_PARAMS,
  analyzeEuclidRsaState,
  detectConsecutiveFibonacci,
  euclidRsaLabPropsSchema,
  euclidRsaLabWidget,
  extendedEuclidTrace,
  modInverse,
  modPow,
  resolveInitialState,
  runMiniRsa,
} from './euclid-rsa-lab';

describe('euclid-rsa-lab widget — contrato, propsSchema e resolveInitialState', () => {
  it('satisfaz WidgetDefinition com metadados e rótulos exatos dos 4 presets em PT-BR', () => {
    expect(isWidgetDefinition(euclidRsaLabWidget)).toBe(true);
    expect(euclidRsaLabWidget.id).toBe('euclid-rsa-lab');
    expect(euclidRsaLabWidget.bookSlug).toBe('matematica-discreta');
    expect(euclidRsaLabWidget.kind).toBe('interactive_lab');
    expect(euclidRsaLabWidget.defaultProps).toEqual({
      preset: 'coprimos-classico',
      a: 107,
      b: 42,
      message: 19,
    });

    expect(EUCLID_RSA_PRESETS.map((p) => p.label)).toEqual([
      'Coprimos Clássico',
      'Fibonacci (Pior Caso)',
      'Fator Comum (Sem Inverso)',
      'Mini-RSA (n = 323)',
    ]);
  });

  it('valida defaultProps, objeto vazio e entradas válidas em propsSchema', () => {
    expect(
      euclidRsaLabPropsSchema.safeParse(DEFAULT_EUCLID_RSA_LAB_PROPS).success,
    ).toBe(true);
    expect(euclidRsaLabPropsSchema.safeParse({}).success).toBe(true);

    for (const preset of EUCLID_RSA_PRESETS) {
      expect(
        euclidRsaLabPropsSchema.safeParse({
          preset: preset.id,
          a: preset.a,
          b: preset.b,
          message: preset.message,
        }).success,
      ).toBe(true);
    }

    expect(
      euclidRsaLabPropsSchema.safeParse({ a: 1, b: 2000, message: 0 }).success,
    ).toBe(true);
    expect(
      euclidRsaLabPropsSchema.safeParse({ a: 2000, b: 1, message: 322 }).success,
    ).toBe(true);
  });

  it('rejeita valores fora de faixa, não inteiros e props extras (.strict())', () => {
    expect(euclidRsaLabPropsSchema.safeParse({ preset: 'invalido' }).success).toBe(false);
    expect(euclidRsaLabPropsSchema.safeParse({ a: 0 }).success).toBe(false);
    expect(euclidRsaLabPropsSchema.safeParse({ a: 2001 }).success).toBe(false);
    expect(euclidRsaLabPropsSchema.safeParse({ a: 10.5 }).success).toBe(false);
    expect(euclidRsaLabPropsSchema.safeParse({ b: 0 }).success).toBe(false);
    expect(euclidRsaLabPropsSchema.safeParse({ b: 2001 }).success).toBe(false);
    expect(euclidRsaLabPropsSchema.safeParse({ message: -1 }).success).toBe(false);
    expect(euclidRsaLabPropsSchema.safeParse({ message: 323 }).success).toBe(false);
    expect(euclidRsaLabPropsSchema.safeParse({ extraProp: true }).success).toBe(false);
  });

  it('resolveInitialState aplica defaults do preset e respeita a/b/message explícitos do YAML', () => {
    const empty = resolveInitialState({});
    expect(empty).toEqual({
      preset: 'coprimos-classico',
      a: 107,
      b: 42,
      message: 19,
      rsaMode: false,
    });

    const fromDefaultProps = resolveInitialState(DEFAULT_EUCLID_RSA_LAB_PROPS);
    expect(fromDefaultProps).toEqual({
      preset: 'coprimos-classico',
      a: 107,
      b: 42,
      message: 19,
      rsaMode: false,
    });

    const withExplicitOverride = resolveInitialState({
      preset: 'coprimos-classico',
      a: 252,
      b: 105,
      message: 19,
    });
    expect(withExplicitOverride).toEqual({
      preset: 'coprimos-classico',
      a: 252,
      b: 105,
      message: 19,
      rsaMode: false,
    });

    const fib = resolveInitialState({ preset: 'fibonacci-pior-caso' });
    expect(fib).toEqual({
      preset: 'fibonacci-pior-caso',
      a: 144,
      b: 89,
      message: 19,
      rsaMode: false,
    });

    const rsa = resolveInitialState({ preset: 'mini-rsa', message: 34 });
    expect(rsa).toEqual({
      preset: 'mini-rsa',
      a: 288,
      b: 5,
      message: 34,
      rsaMode: true,
    });
  });
});

describe('Algoritmo de Euclides Estendido — invariante de Bézout e 4 presets', () => {
  it('preserva o invariante sᵢ·a + tᵢ·b = rᵢ em TODOS os passos dos 4 presets', () => {
    for (const preset of EUCLID_RSA_PRESETS) {
      const trace = extendedEuclidTrace(preset.a, preset.b);
      expect(trace.allInvariantsHold).toBe(true);
      expect(trace.steps.length).toBeGreaterThanOrEqual(3);

      for (const step of trace.steps) {
        expect(step.s * preset.a + step.t * preset.b).toBe(step.r);
        expect(step.invariantValue).toBe(step.r);
        expect(step.invariantHolds).toBe(true);
      }

      const lastStep = trace.steps[trace.steps.length - 1];
      const gcdStep = trace.steps[trace.steps.length - 2];
      expect(lastStep.r).toBe(0);
      expect(lastStep.isTerminalZero).toBe(true);
      expect(gcdStep.r).toBe(trace.gcd);
      expect(gcdStep.isGcdRow).toBe(true);
      expect(trace.s * preset.a + trace.t * preset.b).toBe(trace.gcd);
    }
  });

  it('coprimos-classico (107, 42): mdc = 1 em 6 divisões e inverso 42⁻¹ mod 107 = 79', () => {
    const trace = extendedEuclidTrace(107, 42);
    expect(trace.gcd).toBe(1);
    expect(trace.divisionCount).toBe(6);
    expect(trace.s).toBe(11);
    expect(trace.t).toBe(-28);
    expect(trace.s * 107 + trace.t * 42).toBe(1);
    expect(trace.inverseBModA).toBe(79);
    expect(modInverse(42, 107)).toBe(79);
    expect((42 * 79) % 107).toBe(1);
  });

  it('fibonacci-pior-caso (144, 89): mdc = 1 e exatamente 10 divisões (cota de Lamé)', () => {
    const trace = extendedEuclidTrace(144, 89);
    expect(trace.gcd).toBe(1);
    expect(trace.divisionCount).toBe(10);
    expect(trace.lameBound).toBe(10);
    expect(trace.s).toBe(34);
    expect(trace.t).toBe(-55);
    expect(trace.s * 144 + trace.t * 89).toBe(1);
    expect(trace.inverseBModA).toBe(89);
    expect(modInverse(89, 144)).toBe(89);
    expect((89 * 89) % 144).toBe(1);

    // Todos os quocientes são 1 exceto o último (2 = 2·1 + 0)
    const quotients = trace.steps.slice(2).map((step) => step.q);
    expect(quotients).toEqual([1, 1, 1, 1, 1, 1, 1, 1, 1, 2]);

    const fibInfo = detectConsecutiveFibonacci(144, 89);
    expect(fibInfo).toEqual({
      isConsecutiveFibonacci: true,
      upperIndex: 12,
      lowerIndex: 11,
    });
  });

  it('fator-comum (252, 105): mdc = 21, s·252 + t·105 = 21 e modInverse === null', () => {
    const trace = extendedEuclidTrace(252, 105);
    expect(trace.gcd).toBe(21);
    expect(trace.divisionCount).toBe(3);
    expect(trace.s).toBe(-2);
    expect(trace.t).toBe(5);
    expect(trace.s * 252 + trace.t * 105).toBe(21);
    expect(trace.inverseBModA).toBeNull();
    expect(modInverse(105, 252)).toBeNull();

    const analysis = analyzeEuclidRsaState(
      resolveInitialState({ preset: 'fator-comum' }),
    );
    expect(analysis.regime.tone).toBe('warn');
  });

  it('trata casos limite corretamente: a < b, a = b, b = 1 e módulo trivial a = 1', () => {
    const swapped = extendedEuclidTrace(42, 107);
    expect(swapped.gcd).toBe(1);
    expect(swapped.allInvariantsHold).toBe(true);
    expect(swapped.inverseBModA).toBe(modInverse(107, 42));
    expect((107 * (swapped.inverseBModA ?? 0)) % 42).toBe(1);

    const equal = extendedEuclidTrace(37, 37);
    expect(equal.gcd).toBe(37);
    expect(equal.divisionCount).toBe(1);
    expect(equal.inverseBModA).toBeNull();
    expect(equal.allInvariantsHold).toBe(true);

    const trivialMod = extendedEuclidTrace(1, 7);
    expect(trivialMod.gcd).toBe(1);
    expect(trivialMod.inverseBModA).toBeNull();
    expect(modInverse(7, 1)).toBeNull();
  });
});

describe('Exponenciação modular (modPow) e Mini-RSA (n = 323, e = 5, d = 173)', () => {
  it('modPow calcula potências modulares exatas inclusive casos de borda', () => {
    expect(modPow(19, 5, 323)).toBe(304);
    expect(modPow(304, 173, 323)).toBe(19);
    expect(modPow(0, 5, 323)).toBe(0);
    expect(modPow(25, 0, 323)).toBe(1);
    expect(modPow(42, 10, 1)).toBe(0);
    expect(modPow(-1, 3, 17)).toBe(16);
  });

  it('mini-rsa (288, 5) encontra d = 173 e recupera m para TODOS os 323 valores m ∈ {0, ..., 322}', () => {
    const euclid = extendedEuclidTrace(MINI_RSA_PARAMS.phi, MINI_RSA_PARAMS.defaultE);
    expect(euclid.gcd).toBe(1);
    expect(euclid.inverseBModA).toBe(MINI_RSA_PARAMS.defaultD);
    expect(modInverse(5, 288)).toBe(173);
    expect((5 * 173) % 288).toBe(1);

    // Verifica m = 19 (múltiplo do fator primo q = 19)
    const sample19 = runMiniRsa(19);
    expect(sample19.validKeyPair).toBe(true);
    expect(sample19.d).toBe(173);
    expect(sample19.ciphertext).toBe(304);
    expect(sample19.decrypted).toBe(19);
    expect(sample19.recovered).toBe(true);
    expect(sample19.divisibleByQ).toBe(true);
    expect(sample19.isMultipleOfPrimeFactor).toBe(true);

    // Verificação exaustiva sobre todo o espaço ℤ_323 (inclusive múltiplos de 17 e 19)
    let multiplesOf17 = 0;
    let multiplesOf19 = 0;
    for (let m = 0; m < MINI_RSA_PARAMS.n; m += 1) {
      const res = runMiniRsa(m);
      expect(res.validKeyPair).toBe(true);
      expect(res.d).toBe(173);
      expect(res.decrypted).toBe(m);
      expect(res.recovered).toBe(true);
      if (m % 17 === 0) multiplesOf17 += 1;
      if (m % 19 === 0) multiplesOf19 += 1;
    }

    expect(multiplesOf17).toBe(19);
    expect(multiplesOf19).toBe(17);
  });

  it('sinaliza chave RSA bloqueada quando expoente e não é coprimo com φ(323) = 288', () => {
    const invalid = runMiniRsa(19, 6);
    expect(invalid.validKeyPair).toBe(false);
    expect(invalid.gcdEPhi).toBe(6);
    expect(invalid.d).toBeNull();
    expect(invalid.ciphertext).toBeNull();
    expect(invalid.decrypted).toBeNull();
    expect(invalid.recovered).toBe(false);

    const analysis = analyzeEuclidRsaState({
      preset: 'mini-rsa',
      a: 288,
      b: 6,
      message: 19,
      rsaMode: true,
    });
    expect(analysis.regime.tone).toBe('warn');
  });
});

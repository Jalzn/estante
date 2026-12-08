/**
 * Avaliador matemático seguro em TypeScript puro (zero `eval` / `Function`).
 * Suporta notação decimal PT-BR, operadores Unicode, constantes (`pi`, `e`),
 * funções elementares, notação científica e multiplicação implícita simples.
 */

export interface NumericTrapSpec {
  value: number;
  tol_abs?: number;
  tol_rel?: number;
  feedback: string;
}

export interface NumericCheckSpec {
  expected: number;
  tol_abs?: number;
  tol_rel?: number;
  unit?: string;
  traps?: readonly NumericTrapSpec[];
}

export type NumericCheckResult =
  | { kind: 'invalid'; error: string }
  | { kind: 'correct'; parsedValue: number }
  | { kind: 'trap'; parsedValue: number; feedback: string; trapIndex: number }
  | { kind: 'incorrect'; parsedValue: number };

export type MathEvalResult =
  | { ok: true; value: number }
  | { ok: false; error: string };

const MAX_EXPRESSION_LENGTH = 512;
const MAX_PARSE_DEPTH = 64;
const DEFAULT_TOL_ABS = 1e-3;

const CONSTANTS: Readonly<Record<string, number>> = {
  pi: Math.PI,
  e: Math.E,
};

const FUNCTIONS: Readonly<Record<string, (x: number) => number>> = {
  sqrt: (x) => Math.sqrt(x),
  abs: (x) => Math.abs(x),
  sin: (x) => Math.sin(x),
  cos: (x) => Math.cos(x),
  tan: (x) => Math.tan(x),
  ln: (x) => Math.log(x),
  log: (x) => Math.log10(x),
  exp: (x) => Math.exp(x),
};

/**
 * Normaliza entrada matemática para formato ASCII canônico:
 * - remove espaços nas pontas;
 * - converte sinais de menos Unicode (`−`, `–`, `—`) em `-`;
 * - converte multiplicação (`×`, `·`, `⋅`) em `*` e divisão (`÷`) em `/`;
 * - converte `π` em `pi`;
 * - converte vírgula decimal PT-BR em ponto (ex.: `0,707` -> `0.707`, `-1,5e-3` -> `-1.5e-3`).
 */
export function normalizeMathInput(raw: string): string {
  return raw
    .trim()
    .replace(/[\u2212\u2013\u2014]/g, '-')
    .replace(/[\u00D7\u00B7\u22C5]/g, '*')
    .replace(/\u00F7/g, '/')
    .replace(/[\u03C0\u03A0]/g, 'pi')
    .replace(/,(\d)/g, '.$1');
}

type Token =
  | { kind: 'number'; value: number; raw: string }
  | { kind: 'ident'; name: string; raw: string }
  | { kind: 'op'; op: '+' | '-' | '*' | '/' | '^' }
  | { kind: 'lparen' }
  | { kind: 'rparen' };

function isDigit(ch: string): boolean {
  return ch >= '0' && ch <= '9';
}

function isLetter(ch: string): boolean {
  return (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z');
}

function tokenize(
  input: string,
): { ok: true; tokens: Token[] } | { ok: false; error: string } {
  const tokens: Token[] = [];
  let i = 0;

  while (i < input.length) {
    const ch = input[i];

    if (ch === ' ' || ch === '\t' || ch === '\n' || ch === '\r') {
      i += 1;
      continue;
    }

    if (isDigit(ch) || (ch === '.' && i + 1 < input.length && isDigit(input[i + 1]))) {
      const start = i;
      let hasDot = false;

      while (i < input.length && isDigit(input[i])) {
        i += 1;
      }
      if (i < input.length && input[i] === '.') {
        hasDot = true;
        i += 1;
        while (i < input.length && isDigit(input[i])) {
          i += 1;
        }
      }

      // Notação científica: só consome `e`/`E` se houver expoente numérico `[+-]?\d+`,
      // preservando multiplicação implícita como `2e` ou `2exp(1)`.
      if (i < input.length && (input[i] === 'e' || input[i] === 'E')) {
        let expIdx = i + 1;
        if (
          expIdx < input.length &&
          (input[expIdx] === '+' || input[expIdx] === '-')
        ) {
          expIdx += 1;
        }
        if (expIdx < input.length && isDigit(input[expIdx])) {
          i = expIdx;
          while (i < input.length && isDigit(input[i])) {
            i += 1;
          }
        }
      }

      // Rejeita segundo ponto decimal colado (ex.: `1.2.3`)
      if (hasDot && i < input.length && input[i] === '.') {
        return {
          ok: false,
          error: 'Número inválido: múltiplos separadores decimais.',
        };
      }

      const raw = input.slice(start, i);
      const value = Number(raw);
      if (!Number.isFinite(value)) {
        return {
          ok: false,
          error: `Número fora do intervalo suportado: "${raw}".`,
        };
      }
      tokens.push({ kind: 'number', value, raw });
      continue;
    }

    if (isLetter(ch)) {
      const start = i;
      while (i < input.length && isLetter(input[i])) {
        i += 1;
      }
      const raw = input.slice(start, i);
      tokens.push({ kind: 'ident', name: raw.toLowerCase(), raw });
      continue;
    }

    if (ch === '*' && input[i + 1] === '*') {
      tokens.push({ kind: 'op', op: '^' });
      i += 2;
      continue;
    }

    if (ch === '+' || ch === '-' || ch === '*' || ch === '/' || ch === '^') {
      tokens.push({ kind: 'op', op: ch });
      i += 1;
      continue;
    }

    if (ch === '(') {
      tokens.push({ kind: 'lparen' });
      i += 1;
      continue;
    }

    if (ch === ')') {
      tokens.push({ kind: 'rparen' });
      i += 1;
      continue;
    }

    return {
      ok: false,
      error: `Caractere inválido na expressão: "${ch}".`,
    };
  }

  return { ok: true, tokens };
}

class ParseError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'ParseError';
  }
}

class MathParser {
  private readonly tokens: readonly Token[];
  private pos = 0;
  private depth = 0;

  constructor(tokens: readonly Token[]) {
    this.tokens = tokens;
  }

  parse(): number {
    const value = this.parseExpr();
    if (this.pos < this.tokens.length) {
      const leftover = this.tokens[this.pos];
      if (leftover.kind === 'rparen') {
        throw new ParseError('Parêntese ")" sem abertura correspondente.');
      }
      throw new ParseError(
        `Token inesperado "${this.describeToken(leftover)}" na expressão.`,
      );
    }
    return value;
  }

  private peek(): Token | undefined {
    return this.tokens[this.pos];
  }

  private prev(): Token | undefined {
    return this.pos > 0 ? this.tokens[this.pos - 1] : undefined;
  }

  private consume(): Token {
    const token = this.tokens[this.pos];
    this.pos += 1;
    return token;
  }

  private describeToken(token: Token): string {
    switch (token.kind) {
      case 'number':
        return token.raw;
      case 'ident':
        return token.raw;
      case 'op':
        return token.op;
      case 'lparen':
        return '(';
      case 'rparen':
        return ')';
    }
  }

  private enterDepth(): void {
    this.depth += 1;
    if (this.depth > MAX_PARSE_DEPTH) {
      throw new ParseError('Expressão excessivamente aninhada.');
    }
  }

  private exitDepth(): void {
    this.depth -= 1;
  }

  private canStartImplicitMultiplication(): boolean {
    const previous = this.prev();
    const next = this.peek();
    if (!previous || !next) return false;

    if (previous.kind === 'number') {
      return next.kind === 'ident' || next.kind === 'lparen';
    }
    if (previous.kind === 'rparen') {
      return (
        next.kind === 'lparen' ||
        next.kind === 'ident' ||
        next.kind === 'number'
      );
    }
    if (previous.kind === 'ident' && previous.name in CONSTANTS) {
      return next.kind === 'lparen' || next.kind === 'ident';
    }
    return false;
  }

  // Expr -> Term (('+' | '-') Term)*
  private parseExpr(): number {
    this.enterDepth();
    try {
      let left = this.parseTerm();
      while (true) {
        const tok = this.peek();
        if (tok && tok.kind === 'op' && (tok.op === '+' || tok.op === '-')) {
          this.consume();
          const right = this.parseTerm();
          left = tok.op === '+' ? left + right : left - right;
        } else {
          break;
        }
      }
      return left;
    } finally {
      this.exitDepth();
    }
  }

  // Term -> Unary (('*' | '/') Unary | [implicit '*'] Power)*
  private parseTerm(): number {
    this.enterDepth();
    try {
      let left = this.parseUnary();
      while (true) {
        const tok = this.peek();
        if (tok && tok.kind === 'op' && (tok.op === '*' || tok.op === '/')) {
          this.consume();
          const right = this.parseUnary();
          if (tok.op === '*') {
            left *= right;
          } else {
            if (right === 0) {
              throw new ParseError('Divisão por zero na expressão.');
            }
            left /= right;
          }
        } else if (this.canStartImplicitMultiplication()) {
          const right = this.parsePower();
          left *= right;
        } else {
          break;
        }
      }
      return left;
    } finally {
      this.exitDepth();
    }
  }

  // Unary -> ('+' | '-') Unary | Power
  private parseUnary(): number {
    this.enterDepth();
    try {
      const tok = this.peek();
      if (tok && tok.kind === 'op' && (tok.op === '+' || tok.op === '-')) {
        this.consume();
        const operand = this.parseUnary();
        return tok.op === '-' ? -operand : operand;
      }
      return this.parsePower();
    } finally {
      this.exitDepth();
    }
  }

  // Power -> Primary ('^' Unary)?   (associativo à direita)
  private parsePower(): number {
    this.enterDepth();
    try {
      const base = this.parsePrimary();
      const tok = this.peek();
      if (tok && tok.kind === 'op' && tok.op === '^') {
        this.consume();
        const exponent = this.parseUnary();
        return Math.pow(base, exponent);
      }
      return base;
    } finally {
      this.exitDepth();
    }
  }

  // Primary -> Number | Constant | Func '(' Expr ')' | '(' Expr ')'
  private parsePrimary(): number {
    this.enterDepth();
    try {
      const tok = this.peek();
      if (!tok) {
        throw new ParseError('Expressão incompleta.');
      }

      if (tok.kind === 'number') {
        this.consume();
        return tok.value;
      }

      if (tok.kind === 'ident') {
        this.consume();
        if (tok.name in CONSTANTS) {
          return CONSTANTS[tok.name];
        }
        const fn = FUNCTIONS[tok.name];
        if (fn) {
          const open = this.peek();
          if (!open || open.kind !== 'lparen') {
            throw new ParseError(
              `Esperado "(" após a função "${tok.raw}".`,
            );
          }
          this.consume();
          const arg = this.parseExpr();
          const close = this.peek();
          if (!close || close.kind !== 'rparen') {
            throw new ParseError(
              `Parêntese "(" da função "${tok.raw}" sem fechamento ")".`,
            );
          }
          this.consume();
          return fn(arg);
        }
        throw new ParseError(`Identificador desconhecido: "${tok.raw}".`);
      }

      if (tok.kind === 'lparen') {
        this.consume();
        const value = this.parseExpr();
        const close = this.peek();
        if (!close || close.kind !== 'rparen') {
          throw new ParseError(
            'Parêntese "(" sem fechamento correspondente ")".',
          );
        }
        this.consume();
        return value;
      }

      throw new ParseError(
        `Expressão inválida próxima a "${this.describeToken(tok)}".`,
      );
    } finally {
      this.exitDepth();
    }
  }
}

/**
 * Avalia uma expressão matemática segura sem usar `eval` ou `Function`.
 */
export function evaluateMathExpression(raw: string): MathEvalResult {
  const normalized = normalizeMathInput(raw);
  if (normalized.length === 0) {
    return { ok: false, error: 'Digite uma expressão ou valor numérico.' };
  }
  if (normalized.length > MAX_EXPRESSION_LENGTH) {
    return {
      ok: false,
      error: `Expressão longa demais (máximo de ${MAX_EXPRESSION_LENGTH} caracteres).`,
    };
  }

  const lexed = tokenize(normalized);
  if (!lexed.ok) {
    return lexed;
  }
  if (lexed.tokens.length === 0) {
    return { ok: false, error: 'Digite uma expressão ou valor numérico.' };
  }

  try {
    const parser = new MathParser(lexed.tokens);
    const value = parser.parse();
    if (!Number.isFinite(value)) {
      return {
        ok: false,
        error:
          'O cálculo resultou em um valor não finito ou fora do domínio real.',
      };
    }
    return { ok: true, value: Object.is(value, -0) ? 0 : value };
  } catch (err) {
    if (err instanceof ParseError) {
      return { ok: false, error: err.message };
    }
    return { ok: false, error: 'Não foi possível interpretar a expressão.' };
  }
}

function matchesTarget(
  value: number,
  target: number,
  tolAbs?: number,
  tolRel?: number,
): boolean {
  const effectiveTolAbs =
    tolAbs === undefined && tolRel === undefined ? DEFAULT_TOL_ABS : tolAbs;
  const diff = Math.abs(value - target);

  if (effectiveTolAbs !== undefined && diff <= effectiveTolAbs) {
    return true;
  }
  if (tolRel !== undefined && diff <= tolRel * Math.max(1, Math.abs(target))) {
    return true;
  }
  return false;
}

/**
 * Avalia a resposta numérica do estudante contra o gabarito e armadilhas (`traps`).
 */
export function evaluateNumericCheck(
  rawInput: string,
  spec: NumericCheckSpec,
): NumericCheckResult {
  const evaluated = evaluateMathExpression(rawInput);
  if (!evaluated.ok) {
    return { kind: 'invalid', error: evaluated.error };
  }

  const parsedValue = evaluated.value;

  if (matchesTarget(parsedValue, spec.expected, spec.tol_abs, spec.tol_rel)) {
    return { kind: 'correct', parsedValue };
  }

  const traps = spec.traps ?? [];
  for (let i = 0; i < traps.length; i += 1) {
    const trap = traps[i];
    const hasOwnTol =
      trap.tol_abs !== undefined || trap.tol_rel !== undefined;
    const trapTolAbs = hasOwnTol ? trap.tol_abs : spec.tol_abs;
    const trapTolRel = hasOwnTol ? trap.tol_rel : spec.tol_rel;
    if (matchesTarget(parsedValue, trap.value, trapTolAbs, trapTolRel)) {
      return {
        kind: 'trap',
        parsedValue,
        feedback: trap.feedback,
        trapIndex: i,
      };
    }
  }

  return { kind: 'incorrect', parsedValue };
}

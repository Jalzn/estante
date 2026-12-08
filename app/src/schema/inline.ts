/**
 * Parser e validadores da microssintaxe inline (`InlineText`) conforme `.agents/skills/chapter-author/references/blocks-cheatsheet.md`.
 *
 * Precedência estrita (da mais alta para a mais baixa):
 * 1. `` `code` `` (interior literal)
 * 2. `$math$` (regras Pandoc; `\$` vira `$` literal fora de code/math)
 * 3. `[@chave]` / `[texto](destino)`
 * 4. `**bold**`
 * 5. `*italic*`
 */

export interface CiteItem {
  key: string;
  locator?: string;
}

export type InlineToken =
  | { type: 'text'; value: string }
  | { type: 'code'; value: string }
  | { type: 'math'; latex: string }
  | { type: 'cite'; items: CiteItem[] }
  | { type: 'link'; label: InlineToken[]; href: string }
  | { type: 'bold'; children: InlineToken[] }
  | { type: 'italic'; children: InlineToken[] };

export interface ValidateInlineOptions {
  allowLinks?: boolean;
}

// Rejeita caracteres de controle ASCII (preservando \t=0x09, \n=0x0a e \r=0x0d).
// Captura escapes YAML corrompidos em aspas duplas (ex.: "\approx" -> \x07pprox).
const ASCII_CONTROL_REGEX = /[\x00-\x08\x0b\x0c\x0e-\x1f]/;
const RAW_HTML_TAG_REGEX = /<\/?[a-zA-Z][^>]*>/;
const PARAGRAPH_BREAK_REGEX = /\r?\n[ \t]*\r?\n/;
const CITE_SEGMENT_REGEX = /^@([A-Za-z0-9_.:-]+)(?:\s*,\s*(.+))?$/;

const BLOCK_MARKDOWN_PATTERNS: ReadonlyArray<{
  regex: RegExp;
  label: string;
}> = [
  { regex: /^#{1,6}\s/, label: 'título Markdown (#)' },
  { regex: /^[-*+]\s/, label: 'lista não ordenada Markdown (-, *, +)' },
  { regex: /^\d+\.\s/, label: 'lista numerada Markdown (1.)' },
  { regex: /^>\s/, label: 'bloco de citação Markdown (>)' },
  { regex: /^```/, label: 'cerca de código Markdown (```)' },
  { regex: /^\$\$/, label: 'equação em bloco ($$)' },
  { regex: /^---+$/, label: 'régua horizontal Markdown (---)' },
  { regex: /^\|.*\|$/, label: 'tabela Markdown (|...|)' },
];

function countPrecedingBackslashes(str: string, index: number): number {
  let count = 0;
  let pos = index - 1;
  while (pos >= 0 && str[pos] === '\\') {
    count += 1;
    pos -= 1;
  }
  return count;
}

function findClosingBacktick(str: string, openIdx: number): number {
  for (let j = openIdx + 1; j < str.length; j += 1) {
    if (str[j] === '`') {
      return j > openIdx + 1 ? j : -1;
    }
  }
  return -1;
}

function findClosingMath(str: string, openIdx: number): number {
  if (openIdx + 1 >= str.length) return -1;
  const afterOpen = str[openIdx + 1];
  if (afterOpen === undefined || /\s/.test(afterOpen) || afterOpen === '$') {
    return -1;
  }

  let j = openIdx + 1;
  while (j < str.length) {
    // Código inline tem precedência superior a $math$, então protege seu interior
    if (str[j] === '`' && countPrecedingBackslashes(str, j) % 2 === 0) {
      const closeTick = findClosingBacktick(str, j);
      if (closeTick !== -1) {
        j = closeTick + 1;
        continue;
      }
    }

    if (str[j] === '$' && countPrecedingBackslashes(str, j) % 2 === 0) {
      const prevChar = str[j - 1];
      const nextChar = str[j + 1];
      const validBefore = prevChar !== undefined && !/\s/.test(prevChar);
      const validAfter = nextChar === undefined || !/\d/.test(nextChar);
      if (j > openIdx + 1 && validBefore && validAfter) {
        return j;
      }
    }

    j += 1;
  }

  return -1;
}

function tryParseCitation(
  str: string,
  openIdx: number,
): { token: Extract<InlineToken, { type: 'cite' }>; nextIdx: number } | null {
  if (str[openIdx] !== '[' || str[openIdx + 1] !== '@') return null;

  const closeIdx = str.indexOf(']', openIdx + 2);
  if (closeIdx === -1) return null;
  if (str[closeIdx + 1] === '(') return null;

  const inner = str.slice(openIdx + 1, closeIdx).trim();
  if (inner.length === 0) return null;

  const segments = inner.split(';');
  const items: CiteItem[] = [];

  for (const rawSegment of segments) {
    const segment = rawSegment.trim();
    const match = CITE_SEGMENT_REGEX.exec(segment);
    if (!match) return null;

    const key = match[1];
    const locator = match[2]?.trim();
    if (!key) return null;

    if (locator && locator.length > 0) {
      items.push({ key, locator });
    } else {
      items.push({ key });
    }
  }

  if (items.length === 0) return null;
  return {
    token: { type: 'cite', items },
    nextIdx: closeIdx + 1,
  };
}

function tryParseLink(
  str: string,
  openIdx: number,
  allowLinks: boolean,
): { token: Extract<InlineToken, { type: 'link' }>; nextIdx: number } | null {
  if (!allowLinks || str[openIdx] !== '[') return null;

  let bracketDepth = 1;
  let closeBracket = -1;
  let j = openIdx + 1;

  while (j < str.length) {
    if (str[j] === '\\' && str[j + 1] === '$') {
      j += 2;
      continue;
    }
    if (str[j] === '`') {
      const closeTick = findClosingBacktick(str, j);
      if (closeTick !== -1) {
        j = closeTick + 1;
        continue;
      }
    }
    if (str[j] === '$') {
      const closeMath = findClosingMath(str, j);
      if (closeMath !== -1) {
        j = closeMath + 1;
        continue;
      }
    }
    if (str[j] === '[') {
      bracketDepth += 1;
    } else if (str[j] === ']') {
      bracketDepth -= 1;
      if (bracketDepth === 0) {
        closeBracket = j;
        break;
      }
    }
    j += 1;
  }

  if (closeBracket === -1 || closeBracket === openIdx + 1) return null;
  if (str[closeBracket + 1] !== '(') return null;

  let parenDepth = 1;
  let closeParen = -1;
  for (let k = closeBracket + 2; k < str.length; k += 1) {
    const ch = str[k];
    if (ch === '\n' || ch === '\r') return null;
    if (ch === '(') {
      parenDepth += 1;
    } else if (ch === ')') {
      parenDepth -= 1;
      if (parenDepth === 0) {
        closeParen = k;
        break;
      }
    }
  }

  if (closeParen === -1) return null;

  const href = str.slice(closeBracket + 2, closeParen).trim();
  if (href.length === 0 || /\s/.test(href)) return null;

  const rawLabel = str.slice(openIdx + 1, closeBracket);
  const label = parseInlineInternal(rawLabel, false);

  return {
    token: { type: 'link', label, href },
    nextIdx: closeParen + 1,
  };
}

function findClosingBold(
  str: string,
  openIdx: number,
  allowLinks: boolean,
): number {
  if (openIdx + 2 >= str.length) return -1;
  const afterOpen = str[openIdx + 2];
  if (afterOpen === undefined || /\s/.test(afterOpen)) return -1;

  let j = openIdx + 2;
  while (j <= str.length - 2) {
    if (str[j] === '\\' && str[j + 1] === '$') {
      j += 2;
      continue;
    }
    if (str[j] === '`') {
      const closeTick = findClosingBacktick(str, j);
      if (closeTick !== -1) {
        j = closeTick + 1;
        continue;
      }
    }
    if (str[j] === '$') {
      const closeMath = findClosingMath(str, j);
      if (closeMath !== -1) {
        j = closeMath + 1;
        continue;
      }
    }
    if (str[j] === '[') {
      const cite = tryParseCitation(str, j);
      if (cite) {
        j = cite.nextIdx;
        continue;
      }
      const link = tryParseLink(str, j, allowLinks);
      if (link) {
        j = link.nextIdx;
        continue;
      }
    }

    if (str[j] === '*' && str[j + 1] === '*') {
      let runEnd = j + 2;
      while (runEnd < str.length && str[runEnd] === '*') {
        runEnd += 1;
      }
      const prevChar = str[j - 1];
      if (j > openIdx + 2 && prevChar !== undefined && !/\s/.test(prevChar)) {
        // Para casos como ***negrito e itálico***, consome os dois últimos `*`
        if (runEnd - j >= 3 && runEnd - 2 > openIdx + 2) {
          return runEnd - 2;
        }
        return j;
      }
      j = runEnd;
      continue;
    }

    j += 1;
  }

  return -1;
}

function findClosingItalic(
  str: string,
  openIdx: number,
  allowLinks: boolean,
): number {
  if (openIdx + 1 >= str.length) return -1;
  const afterOpen = str[openIdx + 1];
  if (afterOpen === undefined || /\s/.test(afterOpen) || afterOpen === '*') {
    return -1;
  }

  let j = openIdx + 1;
  while (j < str.length) {
    if (str[j] === '\\' && str[j + 1] === '$') {
      j += 2;
      continue;
    }
    if (str[j] === '`') {
      const closeTick = findClosingBacktick(str, j);
      if (closeTick !== -1) {
        j = closeTick + 1;
        continue;
      }
    }
    if (str[j] === '$') {
      const closeMath = findClosingMath(str, j);
      if (closeMath !== -1) {
        j = closeMath + 1;
        continue;
      }
    }
    if (str[j] === '[') {
      const cite = tryParseCitation(str, j);
      if (cite) {
        j = cite.nextIdx;
        continue;
      }
      const link = tryParseLink(str, j, allowLinks);
      if (link) {
        j = link.nextIdx;
        continue;
      }
    }

    if (str[j] === '*' && str[j + 1] === '*') {
      const closeBold = findClosingBold(str, j, allowLinks);
      if (closeBold !== -1) {
        j = closeBold + 2;
        continue;
      }
    }

    if (str[j] === '*') {
      const prevChar = str[j - 1];
      if (j > openIdx + 1 && prevChar !== undefined && !/\s/.test(prevChar)) {
        return j;
      }
    }

    j += 1;
  }

  return -1;
}

function pushText(tokens: InlineToken[], value: string): void {
  if (value.length === 0) return;
  const last = tokens[tokens.length - 1];
  if (last && last.type === 'text') {
    last.value += value;
  } else {
    tokens.push({ type: 'text', value });
  }
}

function parseInlineInternal(input: string, allowLinks: boolean): InlineToken[] {
  const tokens: InlineToken[] = [];
  let i = 0;

  while (i < input.length) {
    const ch = input[i];

    // Escape de cifrão literal (`\$` -> `$`)
    if (ch === '\\' && input[i + 1] === '$') {
      pushText(tokens, '$');
      i += 2;
      continue;
    }

    // 1. Código inline (`...`) — precedência mais alta
    if (ch === '`') {
      const closeTick = findClosingBacktick(input, i);
      if (closeTick !== -1) {
        tokens.push({ type: 'code', value: input.slice(i + 1, closeTick) });
        i = closeTick + 1;
        continue;
      }
    }

    // 2. Matemática inline ($...$) — regras Pandoc
    if (ch === '$') {
      const closeMath = findClosingMath(input, i);
      if (closeMath !== -1) {
        tokens.push({ type: 'math', latex: input.slice(i + 1, closeMath) });
        i = closeMath + 1;
        continue;
      }
    }

    // 3. Citação ([@chave]) e Link ([texto](destino))
    if (ch === '[') {
      const cite = tryParseCitation(input, i);
      if (cite) {
        tokens.push(cite.token);
        i = cite.nextIdx;
        continue;
      }

      const link = tryParseLink(input, i, allowLinks);
      if (link) {
        tokens.push(link.token);
        i = link.nextIdx;
        continue;
      }
    }

    // 4. Negrito (**...**)
    if (ch === '*' && input[i + 1] === '*') {
      const closeBold = findClosingBold(input, i, allowLinks);
      if (closeBold !== -1) {
        const inner = input.slice(i + 2, closeBold);
        tokens.push({
          type: 'bold',
          children: parseInlineInternal(inner, allowLinks),
        });
        i = closeBold + 2;
        continue;
      }
    }

    // 5. Itálico (*...*)
    if (ch === '*') {
      const closeItalic = findClosingItalic(input, i, allowLinks);
      if (closeItalic !== -1) {
        const inner = input.slice(i + 1, closeItalic);
        tokens.push({
          type: 'italic',
          children: parseInlineInternal(inner, allowLinks),
        });
        i = closeItalic + 1;
        continue;
      }
    }

    pushText(tokens, ch ?? '');
    i += 1;
  }

  return tokens;
}

/**
 * Converte uma string `InlineText` em uma árvore de tokens tipados.
 */
export function parseInlineText(input: string): InlineToken[] {
  return parseInlineInternal(input, true);
}

/**
 * Detecta caracteres de controle ASCII proibidos (`[\x00-\x08\x0b\x0c\x0e-\x1f]`),
 * típicos de escapes YAML corrompidos em aspas duplas (ex.: `\a` -> `\x07`).
 */
export function hasAsciiControlChars(str: string): boolean {
  return ASCII_CONTROL_REGEX.test(str);
}

function stripProtectedSpans(input: string, stripMath: boolean): string {
  let result = '';
  let i = 0;

  while (i < input.length) {
    if (input[i] === '\\' && input[i + 1] === '$') {
      result += '  ';
      i += 2;
      continue;
    }

    if (input[i] === '`') {
      const closeTick = findClosingBacktick(input, i);
      if (closeTick !== -1) {
        result += ' '.repeat(closeTick - i + 1);
        i = closeTick + 1;
        continue;
      }
    }

    if (stripMath && input[i] === '$') {
      const closeMath = findClosingMath(input, i);
      if (closeMath !== -1) {
        result += ' '.repeat(closeMath - i + 1);
        i = closeMath + 1;
        continue;
      }
    }

    result += input[i] ?? '';
    i += 1;
  }

  return result;
}

/**
 * Valida regras determinísticas de `InlineText` (`.agents/skills/chapter-author/references/blocks-cheatsheet.md`).
 * Retorna uma lista de mensagens de erro (vazia se o texto for válido).
 */
export function validateInlineText(
  input: string,
  opts?: ValidateInlineOptions,
): string[] {
  const errors: string[] = [];

  if (hasAsciiControlChars(input)) {
    errors.push(
      'Texto contém caractere de controle ASCII proibido (possível escape YAML corrompido em aspas duplas, como "\\approx" -> \\x07).',
    );
  }

  if (PARAGRAPH_BREAK_REGEX.test(input)) {
    errors.push(
      'Quebra de parágrafo ("\\n\\n") é proibida em InlineText; divida em blocos paragraph separados.',
    );
  }

  const withoutCodeAndMath = stripProtectedSpans(input, true);
  if (RAW_HTML_TAG_REGEX.test(withoutCodeAndMath)) {
    errors.push('Tags HTML cruas são proibidas em InlineText.');
  }

  const lines = input.split(/\r?\n/);
  let reportedBlockMath = false;
  for (const line of lines) {
    for (const pattern of BLOCK_MARKDOWN_PATTERNS) {
      if (pattern.regex.test(line)) {
        errors.push(
          `Markdown de nível de bloco proibido em InlineText: ${pattern.label}.`,
        );
        if (pattern.regex.source === '^\\$\\$') {
          reportedBlockMath = true;
        }
      }
    }
  }

  if (!reportedBlockMath) {
    const withoutCode = stripProtectedSpans(input, false);
    if (withoutCode.includes('$$')) {
      errors.push(
        'Equação em bloco ("$$...$$") é proibida em InlineText; use o bloco formula.',
      );
    }
  }

  if (opts?.allowLinks === false && extractLinks(input).length > 0) {
    errors.push('Links "[texto](destino)" são proibidos neste campo InlineText.');
  }

  return errors;
}

function walkTokens(
  tokens: readonly InlineToken[],
  visitor: (token: InlineToken) => void,
): void {
  for (const token of tokens) {
    visitor(token);
    switch (token.type) {
      case 'bold':
      case 'italic':
        walkTokens(token.children, visitor);
        break;
      case 'link':
        walkTokens(token.label, visitor);
        break;
      case 'text':
      case 'code':
      case 'math':
      case 'cite':
        break;
    }
  }
}

/**
 * Extrai todas as chaves de citação (`[@chave]`) em ordem de ocorrência.
 */
export function extractCitations(input: string): string[] {
  const keys: string[] = [];
  walkTokens(parseInlineText(input), (token) => {
    if (token.type === 'cite') {
      for (const item of token.items) {
        keys.push(item.key);
      }
    }
  });
  return keys;
}

/**
 * Extrai todas as expressões matemáticas inline (`$...$`) em ordem de ocorrência.
 */
export function extractInlineMath(input: string): string[] {
  const formulas: string[] = [];
  walkTokens(parseInlineText(input), (token) => {
    if (token.type === 'math') {
      formulas.push(token.latex);
    }
  });
  return formulas;
}

/**
 * Extrai todos os destinos (`href`) de links inline (`[texto](destino)`) em ordem de ocorrência.
 */
export function extractLinks(input: string): string[] {
  const hrefs: string[] = [];
  walkTokens(parseInlineText(input), (token) => {
    if (token.type === 'link') {
      hrefs.push(token.href);
    }
  });
  return hrefs;
}

function tokensToPlainText(tokens: readonly InlineToken[]): string {
  let out = '';
  for (const token of tokens) {
    switch (token.type) {
      case 'text':
      case 'code':
        out += token.value;
        break;
      case 'math':
        out += token.latex;
        break;
      case 'cite':
        break;
      case 'link':
        out += tokensToPlainText(token.label);
        break;
      case 'bold':
      case 'italic':
        out += tokensToPlainText(token.children);
        break;
    }
  }
  return out;
}

/**
 * Remove marcações inline (`**`, `*`, `` ` ``, `$`, links e citações),
 * produzindo texto limpo para `<title>` HTML, metatags e índice de busca.
 */
export function stripInlineMarkup(input: string): string {
  return tokensToPlainText(parseInlineText(input))
    .replace(/[ \t]{2,}/g, ' ')
    .replace(/ +([.,;:!?])/g, '$1')
    .trim();
}

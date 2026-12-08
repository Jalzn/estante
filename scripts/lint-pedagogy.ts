import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseDocument } from '../app/node_modules/yaml/dist/index.js';
import {
  BookMetaSchema,
  ChapterDocumentSchema,
  parseInlineText,
  stripInlineMarkup,
  type Block,
  type BookProfile,
  type ChapterDocument,
  type CodewalkBlock,
  type EpistemicMode,
  type ExerciseBlock,
  type InlineToken,
  type SubBlock,
} from '../app/src/schema/index';

const SCRIPT_DIR = path.dirname(fileURLToPath(import.meta.url));
const DEFAULT_REPO_ROOT = path.resolve(SCRIPT_DIR, '..');

// ============================================================================
// Tipos Públicos
// ============================================================================

export type Severity = 'RED' | 'AMBER';
export type TrafficLight = 'VERDE' | 'ÂMBAR' | 'VERMELHO';

export interface LintFinding {
  severity: Severity;
  rule: string;
  location: string;
  message: string;
}

export interface ChapterMetrics {
  visibleWords: number;
  practiceWords: number;
  paragraphCount: number;
  paragraphMedian: number;
  paragraphP90: number;
  maxDrySpellWords: number;
  emDashCount: number;
  emDashPer1k: number;
  exclamationCount: number;
  crutchCount: number;
  crutchPer1k: number;
  hardcodedRefCount: number;
  richVisualCount: number;
}

export interface ChapterLintResult {
  bookSlug: string;
  chapterId: string;
  file: string;
  epistemicMode: EpistemicMode | null;
  relaxed: boolean;
  status: TrafficLight;
  metrics: ChapterMetrics;
  findings: LintFinding[];
}

export interface BookLintResult {
  slug: string;
  bookMode: EpistemicMode | null;
  chapters: ChapterLintResult[];
  counts: {
    red: number;
    amber: number;
    green: number;
    redFindings: number;
    amberFindings: number;
  };
}

// ============================================================================
// Constantes de Calibração (Semáforo Anti-Goodhart)
// ============================================================================

const ASIDE_CALLOUT_VARIANTS = new Set(['intuition', 'pitfall', 'note']);
const FORMAL_CALLOUT_VARIANTS = new Set(['definition', 'theorem', 'proposition']);

const DRY_SPELL_BREAKER_TOP_TYPES = new Set([
  'formula',
  'table',
  'diagram',
  'figure',
  'gallery',
  'chart',
  'timeline',
  'interactive_lab',
  'animation',
  'worked_example',
  'codewalk',
  'checkpoint',
]);

const DRY_SPELL_BREAKER_SUB_TYPES = new Set([
  'formula',
  'table',
  'diagram',
  'figure',
  'chart',
  'codewalk',
]);

const RICH_VISUAL_TYPES = new Set([
  'diagram',
  'figure',
  'gallery',
  'timeline',
  'chart',
  'interactive_lab',
  'animation',
]);

const PTBR_CRUTCH_PATTERNS: ReadonlyArray<{ label: string; regex: RegExp }> = [
  { label: 'vale ressaltar que', regex: /\bvale\s+ressaltar\s+que\b/gi },
  { label: 'é crucial notar', regex: /\bé\s+crucial\s+notar\b/gi },
  { label: 'é fundamental compreender', regex: /\bé\s+fundamental\s+compreender\b/gi },
  { label: 'no cenário atual', regex: /\bno\s+cenário\s+atual\b/gi },
  { label: 'mergulhar fundo', regex: /\bmergulhar\s+fundo\b/gi },
];

const HARDCODED_REF_REGEX =
  /\b(?:Teorema|Proposição|Definição|Lema|Corolário|Equação|Eq\.|Figura|Tabela|Exercício|Exemplo|Seção|Capítulo)\s+(?:\(\d+(?:\.\d+)*\)|\d+(?:\.\d+)*)/g;

const STITCHING_CUE_REGEX =
  /\b(?:laboratório|lab|simulador|interativ[oa]|animação|animações|widget|painel|abaixo|acima|a\s+seguir|anterior|observe|explore|preveja|experimente|manipule|teste|ajuste|arraste|visualize|veja|repare|compare|quadro|passo\s+a\s+passo|movimento|vídeo)\b/i;

const STOPWORDS_PT = new Set([
  'para', 'como', 'sobre', 'entre', 'com', 'sem', 'pela', 'pelo', 'pelas', 'pelos',
  'numa', 'neste', 'nesta', 'nesse', 'nessa', 'deste', 'desta', 'desse', 'dessa',
  'quando', 'onde', 'qual', 'quais', 'mais', 'menos', 'muito', 'cada', 'todo', 'toda',
  'todos', 'todas', 'apenas', 'mesmo', 'mesma', 'ainda', 'depois', 'antes', 'durante',
]);

// ============================================================================
// Utilitários de Texto, Tokens e Estatística
// ============================================================================

function countWords(text: string): number {
  const plain = stripInlineMarkup(text);
  if (plain.length === 0) return 0;
  return plain.split(/\s+/).filter((token) => token.length > 0).length;
}

/**
 * Extrai apenas texto de prosa (excluindo `code`, `math` e `cite`).
 * Quando `includeLinkLabels` é false, também exclui o texto interno de links `[label](href)`.
 */
function extractProseOnly(input: string, includeLinkLabels: boolean = true): string {
  const tokens = parseInlineText(input);
  const parts: string[] = [];

  const walk = (list: readonly InlineToken[]): void => {
    for (const token of list) {
      switch (token.type) {
        case 'text':
          parts.push(token.value);
          break;
        case 'bold':
        case 'italic':
          walk(token.children);
          break;
        case 'link':
          if (includeLinkLabels) {
            walk(token.label);
          } else {
            parts.push(' ');
          }
          break;
        case 'code':
        case 'math':
        case 'cite':
          parts.push(' ');
          break;
      }
    }
  };

  walk(tokens);
  return parts.join('');
}

function countEmDashes(text: string): number {
  const prose = extractProseOnly(text, true);
  // Ignora célula de tabela vazia/placeholder composta apenas por travessão isolado
  if (prose.trim() === '—') return 0;
  let count = 0;
  for (let i = 0; i < prose.length; i += 1) {
    if (prose[i] === '—') count += 1;
  }
  return count;
}

function countExclamations(text: string): number {
  const prose = extractProseOnly(text, true);
  let count = 0;
  for (let i = 0; i < prose.length; i += 1) {
    if (prose[i] === '!') count += 1;
  }
  return count;
}

function countMatches(text: string, regex: RegExp): number {
  const flags = regex.flags.includes('g') ? regex.flags : `${regex.flags}g`;
  const cloned = new RegExp(regex.source, flags);
  let count = 0;
  while (cloned.exec(text) !== null) {
    count += 1;
  }
  return count;
}

function computeMedian(values: readonly number[]): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  if (sorted.length % 2 === 1) {
    return sorted[mid] ?? 0;
  }
  return ((sorted[mid - 1] ?? 0) + (sorted[mid] ?? 0)) / 2;
}

function computePercentile(values: readonly number[], p: number): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const rank = Math.ceil((p / 100) * sorted.length) - 1;
  const idx = Math.max(0, Math.min(sorted.length - 1, rank));
  return sorted[idx] ?? 0;
}

function countCodeLines(code: string): number {
  const normalized = code.endsWith('\n') ? code.slice(0, -1) : code;
  if (normalized.length === 0) return 0;
  return normalized.split(/\r?\n/).length;
}

// ============================================================================
// Coleta Estruturada de Textos por Bloco
// ============================================================================

interface TextSample {
  text: string;
  location: string;
  isQuote: boolean;
  isReferences: boolean;
  isPractice: boolean;
  isTableCell: boolean;
  skipHardcodedRefCheck: boolean;
}

function collectSubBlockSamples(
  sub: SubBlock,
  loc: string,
  opts: { isPractice: boolean },
  out: TextSample[],
): void {
  const push = (
    text: string | undefined,
    field: string,
    extra?: { isQuote?: boolean; isTableCell?: boolean; skipHardcodedRefCheck?: boolean },
  ) => {
    if (text === undefined || text.length === 0) return;
    out.push({
      text,
      location: `${loc}.${field}`,
      isQuote: extra?.isQuote ?? false,
      isReferences: false,
      isPractice: opts.isPractice,
      isTableCell: extra?.isTableCell ?? false,
      skipHardcodedRefCheck: extra?.skipHardcodedRefCheck ?? false,
    });
  };

  switch (sub.type) {
    case 'paragraph':
      push(sub.text, 'text');
      break;
    case 'list':
      sub.items.forEach((item, idx) => {
        push(item.title, `items[${idx}].title`);
        push(item.text, `items[${idx}].text`);
      });
      break;
    case 'formula':
      push(sub.intuition, 'intuition');
      sub.annotations?.forEach((ann, idx) => {
        push(ann.meaning, `annotations[${idx}].meaning`);
      });
      break;
    case 'codewalk':
      push(sub.title, 'title', { skipHardcodedRefCheck: true });
      sub.annotations?.forEach((ann, idx) => {
        push(ann.note, `annotations[${idx}].note`);
      });
      break;
    case 'table':
      push(sub.caption, 'caption', { skipHardcodedRefCheck: true });
      sub.columns.forEach((col, idx) => {
        push(col, `columns[${idx}]`, { isTableCell: true });
      });
      sub.rows.forEach((row, rIdx) => {
        row.forEach((cell, cIdx) => {
          push(cell, `rows[${rIdx}][${cIdx}]`, { isTableCell: true });
        });
      });
      push(sub.source, 'source');
      break;
    case 'diagram':
      push(sub.title, 'title', { skipHardcodedRefCheck: true });
      push(sub.caption, 'caption');
      push(sub.credit, 'credit');
      break;
    case 'quote':
      push(sub.text, 'text', { isQuote: true });
      push(sub.attribution, 'attribution', { isQuote: true });
      push(sub.source_meta?.context, 'source_meta.context');
      push(sub.sourcing_note, 'sourcing_note');
      break;
    case 'figure':
      push(sub.title, 'title', { skipHardcodedRefCheck: true });
      push(sub.body, 'body');
      sub.hotspots?.forEach((hs, idx) => {
        push(hs.label, `hotspots[${idx}].label`);
        push(hs.note, `hotspots[${idx}].note`);
      });
      push(sub.caption, 'caption');
      push(sub.credit, 'credit');
      break;
    case 'chart':
      push(sub.title, 'title', { skipHardcodedRefCheck: true });
      push(sub.caption, 'caption');
      push(sub.source, 'source');
      break;
  }
}

function collectTopBlockSamples(block: Block, idx: number, out: TextSample[]): void {
  const loc = `blocks[${idx}]`;
  const push = (
    text: string | undefined,
    field: string,
    extra?: {
      isQuote?: boolean;
      isReferences?: boolean;
      isPractice?: boolean;
      skipHardcodedRefCheck?: boolean;
    },
  ) => {
    if (text === undefined || text.length === 0) return;
    out.push({
      text,
      location: `${loc}.${field}`,
      isQuote: extra?.isQuote ?? false,
      isReferences: extra?.isReferences ?? false,
      isPractice: extra?.isPractice ?? false,
      isTableCell: false,
      skipHardcodedRefCheck: extra?.skipHardcodedRefCheck ?? false,
    });
  };

  switch (block.type) {
    case 'chapter_contract':
      push(block.context, 'context');
      block.prerequisites.forEach((p, i) => push(p, `prerequisites[${i}]`));
      block.objectives.forEach((o, i) => push(o, `objectives[${i}]`));
      block.key_terms?.forEach((kt, i) => {
        push(kt.term, `key_terms[${i}].term`);
        push(kt.role, `key_terms[${i}].role`);
      });
      break;
    case 'heading':
      push(block.text, 'text', { skipHardcodedRefCheck: true });
      break;
    case 'divider':
      push(block.label, 'label', { skipHardcodedRefCheck: true });
      break;
    case 'paragraph':
      push(block.text, 'text');
      break;
    case 'list':
    case 'formula':
    case 'codewalk':
    case 'table':
    case 'diagram':
    case 'quote':
    case 'figure':
    case 'chart':
      collectSubBlockSamples(block, loc, { isPractice: false }, out);
      break;
    case 'callout':
      push(block.title, 'title', { skipHardcodedRefCheck: true });
      block.blocks.forEach((sub, sIdx) => {
        collectSubBlockSamples(sub, `${loc}.blocks[${sIdx}]`, { isPractice: false }, out);
      });
      if (block.proof) {
        push(block.proof.idea, 'proof.idea');
        block.proof.blocks.forEach((sub, sIdx) => {
          collectSubBlockSamples(sub, `${loc}.proof.blocks[${sIdx}]`, { isPractice: false }, out);
        });
      }
      break;
    case 'worked_example':
      push(block.title, 'title', { skipHardcodedRefCheck: true });
      push(block.setup, 'setup');
      block.steps.forEach((step, sIdx) => {
        push(step.label, `steps[${sIdx}].label`, { skipHardcodedRefCheck: true });
        push(step.subgoal, `steps[${sIdx}].subgoal`, { skipHardcodedRefCheck: true });
        push(step.text, `steps[${sIdx}].text`);
        push(step.prompt, `steps[${sIdx}].prompt`);
        step.blocks?.forEach((sub, bIdx) => {
          collectSubBlockSamples(
            sub,
            `${loc}.steps[${sIdx}].blocks[${bIdx}]`,
            { isPractice: false },
            out,
          );
        });
      });
      push(block.takeaway, 'takeaway');
      break;
    case 'checkpoint':
      push(block.title, 'title');
      push(block.prompt, 'prompt');
      block.answer.forEach((sub, sIdx) => {
        collectSubBlockSamples(sub, `${loc}.answer[${sIdx}]`, { isPractice: false }, out);
      });
      block.numeric_check?.traps?.forEach((trap, tIdx) => {
        push(trap.feedback, `numeric_check.traps[${tIdx}].feedback`, { isPractice: true });
      });
      break;
    case 'interactive_lab':
      push(block.title, 'title', { isPractice: true });
      push(block.predict_prompt, 'predict_prompt', { isPractice: true });
      push(block.instructions, 'instructions', { isPractice: true });
      break;
    case 'animation':
      push(block.title, 'title');
      push(block.caption, 'caption');
      block.steps?.forEach((step, sIdx) => {
        push(step.label, `steps[${sIdx}].label`);
        push(step.note, `steps[${sIdx}].note`);
      });
      break;
    case 'gallery':
      push(block.title, 'title');
      block.items.forEach((item, iIdx) => {
        push(item.label, `items[${iIdx}].label`);
        push(item.caption, `items[${iIdx}].caption`);
        push(item.credit, `items[${iIdx}].credit`);
      });
      push(block.caption, 'caption');
      break;
    case 'timeline':
      push(block.title, 'title');
      block.events.forEach((ev, eIdx) => {
        push(ev.title, `events[${eIdx}].title`);
        push(ev.summary, `events[${eIdx}].summary`);
        push(ev.details, `events[${eIdx}].details`);
      });
      push(block.caption, 'caption');
      break;
    case 'exercise':
      push(block.title, 'title', { isPractice: true });
      block.prompt.forEach((sub, sIdx) => {
        collectSubBlockSamples(sub, `${loc}.prompt[${sIdx}]`, { isPractice: true }, out);
      });
      block.hint?.forEach((sub, sIdx) => {
        collectSubBlockSamples(sub, `${loc}.hint[${sIdx}]`, { isPractice: true }, out);
      });
      block.hints?.forEach((layer, lIdx) => {
        layer.blocks.forEach((sub, sIdx) => {
          collectSubBlockSamples(
            sub,
            `${loc}.hints[${lIdx}].blocks[${sIdx}]`,
            { isPractice: true },
            out,
          );
        });
      });
      block.numeric_check?.traps?.forEach((trap, tIdx) => {
        push(trap.feedback, `numeric_check.traps[${tIdx}].feedback`, { isPractice: true });
      });
      if (block.solution) {
        push(block.solution.verdict, 'solution.verdict', { isPractice: true });
        push(block.solution.strategy, 'solution.strategy', { isPractice: true });
        block.solution.steps.forEach((sub, sIdx) => {
          collectSubBlockSamples(
            sub,
            `${loc}.solution.steps[${sIdx}]`,
            { isPractice: true },
            out,
          );
        });
        block.solution.audit_points?.forEach((pt, pIdx) => {
          push(pt, `solution.audit_points[${pIdx}]`, { isPractice: true });
        });
        push(block.solution.common_pitfall, 'solution.common_pitfall', { isPractice: true });
        if (block.solution.alternative_approach) {
          push(
            block.solution.alternative_approach.title,
            'solution.alternative_approach.title',
            { isPractice: true },
          );
          block.solution.alternative_approach.steps.forEach((sub, sIdx) => {
            collectSubBlockSamples(
              sub,
              `${loc}.solution.alternative_approach.steps[${sIdx}]`,
              { isPractice: true },
              out,
            );
          });
        }
        push(block.solution.sanity_check, 'solution.sanity_check', { isPractice: true });
        push(block.solution.insight, 'solution.insight', { isPractice: true });
      }
      break;
    case 'references':
      block.items?.forEach((item, iIdx) => {
        push(item.context, `items[${iIdx}].context`, { isReferences: true });
      });
      break;
  }
}

function countSubBlocksWords(subBlocks: readonly SubBlock[]): number {
  const samples: TextSample[] = [];
  subBlocks.forEach((sub, idx) => {
    collectSubBlockSamples(sub, `sub[${idx}]`, { isPractice: false }, samples);
  });
  return samples.reduce((acc, s) => acc + countWords(s.text), 0);
}

function collectAllCodewalks(doc: ChapterDocument): Array<{ block: CodewalkBlock; location: string }> {
  const result: Array<{ block: CodewalkBlock; location: string }> = [];

  const scanSubBlocks = (subs: readonly SubBlock[], baseLoc: string) => {
    subs.forEach((sub, idx) => {
      if (sub.type === 'codewalk') {
        result.push({ block: sub, location: `${baseLoc}[${idx}]` });
      }
    });
  };

  doc.blocks.forEach((block, idx) => {
    const loc = `blocks[${idx}]`;
    if (block.type === 'codewalk') {
      result.push({ block, location: loc });
    } else if (block.type === 'callout') {
      scanSubBlocks(block.blocks, `${loc}.blocks`);
      if (block.proof) {
        scanSubBlocks(block.proof.blocks, `${loc}.proof.blocks`);
      }
    } else if (block.type === 'worked_example') {
      block.steps.forEach((step, sIdx) => {
        if (step.blocks) {
          scanSubBlocks(step.blocks, `${loc}.steps[${sIdx}].blocks`);
        }
      });
    } else if (block.type === 'checkpoint') {
      scanSubBlocks(block.answer, `${loc}.answer`);
    } else if (block.type === 'exercise') {
      scanSubBlocks(block.prompt, `${loc}.prompt`);
      if (block.hint) scanSubBlocks(block.hint, `${loc}.hint`);
      block.hints?.forEach((layer, lIdx) => {
        scanSubBlocks(layer.blocks, `${loc}.hints[${lIdx}].blocks`);
      });
      if (block.solution) {
        scanSubBlocks(block.solution.steps, `${loc}.solution.steps`);
        if (block.solution.alternative_approach) {
          scanSubBlocks(
            block.solution.alternative_approach.steps,
            `${loc}.solution.alternative_approach.steps`,
          );
        }
      }
    }
  });

  return result;
}

function countRichVisualBlocks(doc: ChapterDocument): number {
  let count = 0;

  const scanSubBlocks = (subs: readonly SubBlock[]) => {
    for (const sub of subs) {
      if (RICH_VISUAL_TYPES.has(sub.type)) count += 1;
    }
  };

  for (const block of doc.blocks) {
    if (RICH_VISUAL_TYPES.has(block.type)) {
      count += 1;
    } else if (block.type === 'callout') {
      scanSubBlocks(block.blocks);
      if (block.proof) scanSubBlocks(block.proof.blocks);
    } else if (block.type === 'worked_example') {
      for (const step of block.steps) {
        if (step.blocks) scanSubBlocks(step.blocks);
      }
    } else if (block.type === 'checkpoint') {
      scanSubBlocks(block.answer);
    } else if (block.type === 'exercise') {
      scanSubBlocks(block.prompt);
      if (block.hint) scanSubBlocks(block.hint);
      block.hints?.forEach((layer) => scanSubBlocks(layer.blocks));
      if (block.solution) {
        scanSubBlocks(block.solution.steps);
        if (block.solution.alternative_approach) {
          scanSubBlocks(block.solution.alternative_approach.steps);
        }
      }
    }
  }

  return count;
}

function extractBlockRawProse(block: Block | undefined): string | null {
  if (!block) return null;
  if (block.type === 'paragraph') {
    return block.text;
  }
  if (block.type === 'list') {
    return block.items.map((item) => `${item.title ?? ''} ${item.text}`).join(' ');
  }
  return null;
}

function hasStitchingMention(
  adjacentText: string | null,
  targetId: string | undefined,
  targetTitle: string,
): boolean {
  if (!adjacentText) return false;
  if (targetId && adjacentText.includes(`#${targetId}`)) {
    return true;
  }
  const prose = extractProseOnly(adjacentText, true);
  if (STITCHING_CUE_REGEX.test(prose)) {
    return true;
  }
  const titleWords = extractProseOnly(targetTitle, true)
    .toLowerCase()
    .split(/[^a-záàâãéêíóôõúç0-9]+/i)
    .filter((w) => w.length >= 5 && !STOPWORDS_PT.has(w));
  if (titleWords.length === 0) return false;
  const lowerProse = prose.toLowerCase();
  let matched = 0;
  for (const w of new Set(titleWords)) {
    if (lowerProse.includes(w)) matched += 1;
  }
  return matched >= 2;
}

const HINT_VERDICT_SPOILER_RE =
  /(?<![\p{L}\p{N}_])(?:é\s+verdadeir[ao]|é\s+fals[ao]|afirmação\s+é\s+fals[ao]|logo\s+(?:é\s+)?(?:verdadeir|fals)[ao])(?![\p{L}\p{N}_])/iu;

const NUMERIC_LEAK_CONTEXT_RE =
  /(?:=|\\approx|≈|(?<![\p{L}\p{N}_])vale(?![\p{L}\p{N}_]))\s*(?:[$*]*\s*)([+-−]?\d+(?:(?:\{,\}|\\,|[.,])\d+)*)/giu;

function stripQuotedSpans(text: string): string {
  return text.replace(/“[^”]*”/g, ' ').replace(/"[^"]*"/g, ' ');
}

function collectRawStringsFromSubBlocks(subs: readonly SubBlock[]): string[] {
  const samples: TextSample[] = [];
  subs.forEach((sub, idx) => {
    collectSubBlockSamples(sub, `sub[${idx}]`, { isPractice: true }, samples);
  });
  const texts = samples.map((s) => s.text);
  for (const sub of subs) {
    if (sub.type === 'formula') {
      texts.push(sub.latex);
    }
  }
  return texts;
}

function extractProseWordsForOverlap(subs: readonly SubBlock[]): string[] {
  const samples: TextSample[] = [];
  subs.forEach((sub, idx) => {
    collectSubBlockSamples(sub, `sub[${idx}]`, { isPractice: true }, samples);
  });
  const words: string[] = [];
  for (const s of samples) {
    const prose = extractProseOnly(s.text, false).toLowerCase();
    const tokens = prose.match(/[\p{L}\p{N}]+/gu);
    if (tokens) {
      words.push(...tokens);
    }
  }
  return words;
}

function matchesNumericToken(token: string, expected: number): boolean {
  const cleaned = token
    .replace(/−/g, '-')
    .replace(/\\,/g, '')
    .replace(/\{,\}/g, '.');
  const tol = Math.max(1e-6, Math.abs(expected) * 1e-6);

  const asDecimal = Number(cleaned.replace(',', '.'));
  if (Number.isFinite(asDecimal) && Math.abs(asDecimal - expected) <= tol) {
    return true;
  }

  if (/^[+-]?\d{1,3}(?:\.\d{3})+(?:,\d+)?$/.test(cleaned)) {
    const asThousandPt = Number(cleaned.replace(/\./g, '').replace(',', '.'));
    if (Number.isFinite(asThousandPt) && Math.abs(asThousandPt - expected) <= tol) {
      return true;
    }
  }

  return false;
}

function findNumericLeakInTexts(texts: readonly string[], expected: number): string | null {
  for (const raw of texts) {
    const regex = new RegExp(NUMERIC_LEAK_CONTEXT_RE.source, NUMERIC_LEAK_CONTEXT_RE.flags);
    let match: RegExpExecArray | null = regex.exec(raw);
    while (match !== null) {
      const token = match[1];
      if (token && matchesNumericToken(token, expected)) {
        return match[0].trim();
      }
      match = regex.exec(raw);
    }
  }
  return null;
}

function buildNGrams(words: readonly string[], n: number): string[] {
  const grams: string[] = [];
  for (let i = 0; i <= words.length - n; i += 1) {
    grams.push(words.slice(i, i + n).join(' '));
  }
  return grams;
}

function lintExerciseHintQuality(doc: ChapterDocument, findings: LintFinding[]): void {
  doc.blocks.forEach((block, idx) => {
    if (block.type !== 'exercise' || block.level === 'guiding') return;

    const hintLayers: Array<{ location: string; blocks: readonly SubBlock[] }> = [];
    if (block.hint) {
      hintLayers.push({ location: `blocks[${idx}].hint`, blocks: block.hint });
    }
    if (block.hints) {
      block.hints.forEach((layer, lIdx) => {
        hintLayers.push({
          location: `blocks[${idx}].hints[${lIdx}]`,
          blocks: layer.blocks,
        });
      });
    }
    if (hintLayers.length === 0) return;

    // 1. AMBER: amber-hint-verdict-spoiler em archetype === 'claim_eval'
    if (block.archetype === 'claim_eval') {
      for (const layer of hintLayers) {
        const samples: TextSample[] = [];
        layer.blocks.forEach((sub, sIdx) => {
          collectSubBlockSamples(sub, `sub[${sIdx}]`, { isPractice: true }, samples);
        });
        const unquotedProse = samples
          .map((s) => stripQuotedSpans(extractProseOnly(s.text, true)))
          .join(' ');
        const spoilerMatch = HINT_VERDICT_SPOILER_RE.exec(unquotedProse);
        if (spoilerMatch) {
          findings.push({
            severity: 'AMBER',
            rule: 'amber-hint-verdict-spoiler',
            location: layer.location,
            message: `Dica de exercício "claim_eval" ("${block.id}") entrega veredito explícito fora de aspas ("${spoilerMatch[0]}").`,
          });
        }
      }
    }

    // 2. AMBER: amber-hint-numeric-leak quando numeric_check existe e |expected| >= 10 ou não inteiro
    if (block.numeric_check) {
      const expected = block.numeric_check.expected;
      if (Math.abs(expected) >= 10 || !Number.isInteger(expected)) {
        for (const layer of hintLayers) {
          const rawTexts = collectRawStringsFromSubBlocks(layer.blocks);
          const leaked = findNumericLeakInTexts(rawTexts, expected);
          if (leaked !== null) {
            findings.push({
              severity: 'AMBER',
              rule: 'amber-hint-numeric-leak',
              location: layer.location,
              message: `Dica do exercício "${block.id}" vaza o valor esperado (${expected}) em "${leaked}".`,
            });
          }
        }
      }
    }

    // 3. AMBER: amber-hint-solution-overlap (contenção de 4-gramas > 0,45 ou total de palavras > 75% de solution.steps)
    if (block.solution) {
      const solutionWords = extractProseWordsForOverlap(block.solution.steps);
      if (solutionWords.length > 0) {
        const solution4Grams =
          solutionWords.length >= 4 ? new Set(buildNGrams(solutionWords, 4)) : null;

        let totalHintWords = 0;
        for (const layer of hintLayers) {
          const hintWords = extractProseWordsForOverlap(layer.blocks);
          totalHintWords += hintWords.length;

          if (hintWords.length >= 8 && solution4Grams && solution4Grams.size > 0) {
            const hint4Grams = buildNGrams(hintWords, 4);
            let matched = 0;
            for (const g of hint4Grams) {
              if (solution4Grams.has(g)) matched += 1;
            }
            const containment = hint4Grams.length > 0 ? matched / hint4Grams.length : 0;
            if (containment > 0.45) {
              findings.push({
                severity: 'AMBER',
                rule: 'amber-hint-solution-overlap',
                location: layer.location,
                message: `Dica do exercício "${block.id}" replica ${(containment * 100).toFixed(0)}% dos 4-gramas de prosa de solution.steps (limite: 45%).`,
              });
            }
          }
        }

        if (totalHintWords >= 8 && totalHintWords > 0.75 * solutionWords.length) {
          const ratioPct = ((totalHintWords / solutionWords.length) * 100).toFixed(0);
          findings.push({
            severity: 'AMBER',
            rule: 'amber-hint-solution-overlap',
            location: `blocks[${idx}]`,
            message: `Total de palavras de prosa das dicas (${totalHintWords}) do exercício "${block.id}" excede 75% de solution.steps (${solutionWords.length} pal., ${ratioPct}%).`,
          });
        }
      }
    }
  });
}

// ============================================================================
// Núcleo de Análise Pedagógica de um Capítulo
// ============================================================================

export function lintChapterDocument(
  bookSlug: string,
  file: string,
  doc: ChapterDocument,
  bookMode: EpistemicMode | null,
): ChapterLintResult {
  const effectiveMode: EpistemicMode | null =
    doc.epistemic_mode_override ?? bookMode ?? null;
  const isRelaxed = doc.id === 'cap00';
  const findings: LintFinding[] = [];

  // Coletar todos os textos estruturados
  const samples: TextSample[] = [];
  doc.blocks.forEach((block, idx) => {
    collectTopBlockSamples(block, idx, samples);
  });

  // Contagens de palavras (visíveis vs. prática)
  let visibleWords = 0;
  let practiceWords = 0;
  let emDashCount = 0;
  let exclamationCount = 0;
  let crutchCount = 0;
  let hardcodedRefCount = 0;
  const hardcodedExamples: string[] = [];

  for (const sample of samples) {
    const words = countWords(sample.text);
    if (sample.isPractice) {
      practiceWords += words;
    } else {
      visibleWords += words;
    }

    // Travessões apenas em texto visível (excluindo código, LaTeX e célula '—')
    if (!sample.isPractice) {
      emDashCount += countEmDashes(sample.text);
    }

    // Exclamações em prosa e soluções (excluindo citações diretas, código e LaTeX)
    if (!sample.isQuote) {
      exclamationCount += countExclamations(sample.text);
    }

    // Bordões literais de AI-slop (RED #3) e muletas PT-BR (AMBER)
    const proseAll = extractProseOnly(sample.text, true);

    if (!sample.isQuote) {
      if (/onde\s+a\s+analogia\s+deixa\s+de\s+valer\s*:/i.test(proseAll)) {
        findings.push({
          severity: 'RED',
          rule: 'red-ai-slop-catchphrase',
          location: sample.location,
          message: 'Bordão literal proibido detectado: "Onde a analogia deixa de valer:".',
        });
      }
      if (/(?:^|[.!?…]\s+|—\s*)dominamos\s+agora\b/i.test(proseAll)) {
        findings.push({
          severity: 'RED',
          rule: 'red-ai-slop-catchphrase',
          location: sample.location,
          message: 'Bordão literal proibido detectado no início de frase: "Dominamos agora".',
        });
      }

      for (const crutch of PTBR_CRUTCH_PATTERNS) {
        crutchCount += countMatches(proseAll, crutch.regex);
      }
    }

    // Referências numeradas hardcoded soltas (fora de links Markdown, títulos próprios, citações e bloco references)
    if (!sample.isQuote && !sample.isReferences && !sample.skipHardcodedRefCheck) {
      const proseOutsideLinks = extractProseOnly(sample.text, false);
      const regex = new RegExp(HARDCODED_REF_REGEX.source, 'g');
      let match: RegExpExecArray | null = regex.exec(proseOutsideLinks);
      while (match !== null) {
        hardcodedRefCount += 1;
        if (hardcodedExamples.length < 5) {
          hardcodedExamples.push(`"${match[0]}" (${sample.location})`);
        }
        match = regex.exec(proseOutsideLinks);
      }
    }
  }

  // Comprimento de parágrafos (blocos paragraph de topo)
  const paragraphLengths: number[] = [];
  for (const block of doc.blocks) {
    if (block.type === 'paragraph') {
      paragraphLengths.push(countWords(block.text));
    }
  }
  const paragraphMedian = computeMedian(paragraphLengths);
  const paragraphP90 = computePercentile(paragraphLengths, 90);

  // --------------------------------------------------------------------------
  // RED #1: Empilhamento extremo de apartes / caixas formais
  // --------------------------------------------------------------------------
  let asideRunStart = -1;
  let asideRunLen = 0;
  let formalRunStart = -1;
  let formalRunLen = 0;

  const flushAsideRun = (endIdx: number) => {
    if (asideRunLen >= 3) {
      findings.push({
        severity: 'RED',
        rule: 'red-aside-stacking',
        location: `blocks[${asideRunStart}..${endIdx}]`,
        message: `${asideRunLen} apartes (callout intuition/pitfall/note) consecutivos sem prosa, exemplo ou mídia entre eles (limite < 3).`,
      });
    }
    asideRunStart = -1;
    asideRunLen = 0;
  };

  const flushFormalRun = (endIdx: number) => {
    if (
      formalRunLen >= 3 &&
      (effectiveMode === 'formal' || effectiveMode === 'construtivo')
    ) {
      findings.push({
        severity: 'RED',
        rule: 'red-formal-callout-stacking',
        location: `blocks[${formalRunStart}..${endIdx}]`,
        message: `${formalRunLen} callouts formais (definition/theorem/proposition) consecutivos em modo "${effectiveMode}" sem prosa, exemplo ou mídia entre eles (limite < 3).`,
      });
    }
    formalRunStart = -1;
    formalRunLen = 0;
  };

  doc.blocks.forEach((block, idx) => {
    if (block.type === 'callout' && ASIDE_CALLOUT_VARIANTS.has(block.variant)) {
      flushFormalRun(idx - 1);
      if (asideRunLen === 0) asideRunStart = idx;
      asideRunLen += 1;
    } else if (
      block.type === 'callout' &&
      FORMAL_CALLOUT_VARIANTS.has(block.variant)
    ) {
      flushAsideRun(idx - 1);
      if (formalRunLen === 0) formalRunStart = idx;
      formalRunLen += 1;
    } else if (block.type === 'divider') {
      // Divider não quebra empilhamento visual de caixas
    } else {
      flushAsideRun(idx - 1);
      flushFormalRun(idx - 1);
    }
  });
  flushAsideRun(doc.blocks.length - 1);
  flushFormalRun(doc.blocks.length - 1);

  // --------------------------------------------------------------------------
  // RED #2: Dry spell extremo (> 550 palavras visíveis consecutivas de paragraph/list)
  // --------------------------------------------------------------------------
  let currentDryWords = 0;
  let dryRunStart = -1;
  let dryRunLast = -1;
  let maxDrySpellWords = 0;

  const flushDrySpell = () => {
    if (currentDryWords > 550 && dryRunStart !== -1) {
      findings.push({
        severity: 'RED',
        rule: 'red-dry-spell',
        location: `blocks[${dryRunStart}..${dryRunLast}]`,
        message: `Dry spell extremo: ${currentDryWords} palavras consecutivas de paragraph/list sem fórmula, tabela, mídia, exemplo, codewalk ou checkpoint (teto: 550).`,
      });
    }
    currentDryWords = 0;
    dryRunStart = -1;
    dryRunLast = -1;
  };

  const calloutBreaksDrySpell = (block: Extract<Block, { type: 'callout' }>): boolean => {
    if (block.blocks.some((sub) => DRY_SPELL_BREAKER_SUB_TYPES.has(sub.type))) {
      return true;
    }
    if (
      block.proof &&
      block.proof.blocks.some((sub) => DRY_SPELL_BREAKER_SUB_TYPES.has(sub.type))
    ) {
      return true;
    }
    return false;
  };

  doc.blocks.forEach((block, idx) => {
    if (
      DRY_SPELL_BREAKER_TOP_TYPES.has(block.type) ||
      block.type === 'exercise' ||
      block.type === 'references' ||
      block.type === 'chapter_contract'
    ) {
      flushDrySpell();
      return;
    }
    if (block.type === 'callout' && calloutBreaksDrySpell(block)) {
      flushDrySpell();
      return;
    }
    if (block.type === 'paragraph') {
      const w = countWords(block.text);
      if (dryRunStart === -1) dryRunStart = idx;
      dryRunLast = idx;
      currentDryWords += w;
      if (currentDryWords > maxDrySpellWords) {
        maxDrySpellWords = currentDryWords;
      }
    } else if (block.type === 'list') {
      const w = block.items.reduce(
        (acc, item) => acc + countWords(item.title ?? '') + countWords(item.text),
        0,
      );
      if (dryRunStart === -1) dryRunStart = idx;
      dryRunLast = idx;
      currentDryWords += w;
      if (currentDryWords > maxDrySpellWords) {
        maxDrySpellWords = currentDryWords;
      }
    }
  });
  flushDrySpell();

  // --------------------------------------------------------------------------
  // RED #4: Densidade extrema de travessões (> 12 por 1.000 palavras visíveis)
  // --------------------------------------------------------------------------
  const emDashPer1k = visibleWords > 0 ? (emDashCount / visibleWords) * 1000 : 0;
  if (emDashPer1k > 12) {
    findings.push({
      severity: 'RED',
      rule: 'red-em-dash-density',
      location: doc.id,
      message: `Densidade extrema de travessões ("—"): ${emDashPer1k.toFixed(1)}/1k palavras (${emDashCount} em ${visibleWords} pal. visíveis; limite estrito: 12/1k).`,
    });
  } else if (emDashPer1k > 8) {
    findings.push({
      severity: 'AMBER',
      rule: 'amber-em-dash-density',
      location: doc.id,
      message: `Densidade elevada de travessões ("—"): ${emDashPer1k.toFixed(1)}/1k palavras (${emDashCount} em ${visibleWords} pal. visíveis; faixa alvo ≤ 8/1k).`,
    });
  }

  // --------------------------------------------------------------------------
  // RED #5: Prova longa (> 70 palavras nos blocks) sem proof.idea
  // --------------------------------------------------------------------------
  doc.blocks.forEach((block, idx) => {
    if (block.type === 'callout' && block.proof) {
      const proofWords = countSubBlocksWords(block.proof.blocks);
      const hasIdea =
        typeof block.proof.idea === 'string' && block.proof.idea.trim().length > 0;
      if (proofWords > 70 && !hasIdea) {
        findings.push({
          severity: 'RED',
          rule: 'red-long-proof-no-idea',
          location: `blocks[${idx}].proof`,
          message: `Prova longa (${proofWords} palavras > 70) sem campo "proof.idea" preenchido (callout "${block.id ?? block.title}").`,
        });
      }
    }
  });

  // --------------------------------------------------------------------------
  // RED #6: codewalk monolítico (> 85 linhas) em modo construtivo (exceto cap00)
  // --------------------------------------------------------------------------
  if (!isRelaxed && effectiveMode === 'construtivo') {
    for (const { block: cw, location } of collectAllCodewalks(doc)) {
      const lines = countCodeLines(cw.code);
      if (lines > 85) {
        findings.push({
          severity: 'RED',
          rule: 'red-monolithic-codewalk',
          location,
          message: `codewalk monolítico em modo "construtivo": ${lines} linhas de código (limite: 85 linhas; id "${cw.id ?? cw.title}").`,
        });
      }
    }
  }

  // --------------------------------------------------------------------------
  // Regras ÂMBAR (diagnósticas — nunca falham --strict)
  // --------------------------------------------------------------------------

  // AMBER #1: Extensão fora da faixa elástica
  if (visibleWords > 3200) {
    findings.push({
      severity: 'AMBER',
      rule: 'amber-visible-words-high',
      location: doc.id,
      message: `visible_words (${visibleWords}) acima da faixa elástica (≤ 3.200 palavras).`,
    });
  } else if (visibleWords < 900) {
    findings.push({
      severity: 'AMBER',
      rule: 'amber-visible-words-low',
      location: doc.id,
      message: `visible_words (${visibleWords}) abaixo da faixa elástica (≥ 900 palavras).`,
    });
  }

  if (practiceWords > 1600) {
    findings.push({
      severity: 'AMBER',
      rule: 'amber-practice-words-high',
      location: doc.id,
      message: `practice_words (${practiceWords}) acima de 1.600 palavras.`,
    });
  }

  // AMBER #2: Comprimento de parágrafos (mediana > 75 ou p90 > 105)
  if (paragraphMedian > 75 || paragraphP90 > 105) {
    findings.push({
      severity: 'AMBER',
      rule: 'amber-paragraph-length',
      location: doc.id,
      message: `Parágrafos longos: mediana=${paragraphMedian.toFixed(0)} pal. (alvo ≤ 75), p90=${paragraphP90.toFixed(0)} pal. (alvo ≤ 105).`,
    });
  }

  // AMBER #4: Pontos de exclamação > 2
  if (exclamationCount > 2) {
    findings.push({
      severity: 'AMBER',
      rule: 'amber-exclamations',
      location: doc.id,
      message: `${exclamationCount} pontos de exclamação ("!") na prosa/soluções (alvo ≤ 2).`,
    });
  }

  // AMBER #5: Muletas PT-BR > 2 por 1.000 palavras visíveis
  const crutchPer1k = visibleWords > 0 ? (crutchCount / visibleWords) * 1000 : 0;
  if (crutchPer1k > 2) {
    findings.push({
      severity: 'AMBER',
      rule: 'amber-ptbr-crutches',
      location: doc.id,
      message: `Muletas PT-BR acima do alvo: ${crutchPer1k.toFixed(2)}/1k palavras (${crutchCount} ocorrências; alvo ≤ 2/1k).`,
    });
  }

  // AMBER #6: Referências numeradas hardcoded soltas
  if (hardcodedRefCount > 0) {
    findings.push({
      severity: 'AMBER',
      rule: 'amber-hardcoded-refs',
      location: doc.id,
      message: `${hardcodedRefCount} referência(s) numerada(s) solta(s) sem link Markdown: ${hardcodedExamples.join(', ')}${hardcodedRefCount > hardcodedExamples.length ? ' ...' : ''}.`,
    });
  }

  // AMBER #7: Ausência de bloco visual rico ou interactive_lab/animation sem costura adjacente
  const richVisualCount = countRichVisualBlocks(doc);
  if (richVisualCount === 0) {
    findings.push({
      severity: 'AMBER',
      rule: 'amber-no-rich-visual',
      location: doc.id,
      message: 'Capítulo sem nenhum bloco visual rico (diagram, figure, gallery, timeline, chart, interactive_lab ou animation).',
    });
  }

  doc.blocks.forEach((block, idx) => {
    if (block.type === 'interactive_lab' || block.type === 'animation') {
      const prevProse = extractBlockRawProse(doc.blocks[idx - 1]);
      const nextProse = extractBlockRawProse(doc.blocks[idx + 1]);
      const stitchedPrev = hasStitchingMention(prevProse, block.id, block.title);
      const stitchedNext = hasStitchingMention(nextProse, block.id, block.title);
      if (!stitchedPrev && !stitchedNext) {
        findings.push({
          severity: 'AMBER',
          rule: 'amber-unstitched-media',
          location: `blocks[${idx}]`,
          message: `Bloco "${block.type}" (${block.id ?? block.title}) sem menção ou costura narrativa nos blocos adjacentes.`,
        });
      }
    }
  });

  // Qualidade das dicas em exercícios (detectores anti-bottom-out)
  lintExerciseHintQuality(doc, findings);

  const hasRed = findings.some((f) => f.severity === 'RED');
  const hasAmber = findings.some((f) => f.severity === 'AMBER');
  const status: TrafficLight = hasRed ? 'VERMELHO' : hasAmber ? 'ÂMBAR' : 'VERDE';

  return {
    bookSlug,
    chapterId: doc.id,
    file,
    epistemicMode: effectiveMode,
    relaxed: isRelaxed,
    status,
    metrics: {
      visibleWords,
      practiceWords,
      paragraphCount: paragraphLengths.length,
      paragraphMedian,
      paragraphP90,
      maxDrySpellWords,
      emDashCount,
      emDashPer1k,
      exclamationCount,
      crutchCount,
      crutchPer1k,
      hardcodedRefCount,
      richVisualCount,
    },
    findings,
  };
}

// ============================================================================
// Núcleo de Análise Pedagógica de um Caderno de Prática (`practice/*.yaml`)
// ============================================================================

export type PracticeScope = 'part' | 'book';

const DIFFICULTY_SPREAD_THRESHOLDS: Record<
  BookProfile,
  { maxLowRatio: number; minHighLevel: number }
> = {
  introdutorio: { maxLowRatio: 0.85, minHighLevel: 3 },
  pratico: { maxLowRatio: 0.70, minHighLevel: 4 },
  academico: { maxLowRatio: 0.60, minHighLevel: 4 },
};

export function lintPracticeDocument(
  bookSlug: string,
  file: string,
  doc: ChapterDocument,
  bookMode: EpistemicMode | null,
  bookProfile: BookProfile = 'academico',
  scope: PracticeScope = 'part',
): ChapterLintResult {
  const effectiveMode: EpistemicMode | null =
    doc.epistemic_mode_override ?? bookMode ?? null;
  const effectiveProfile: BookProfile = doc.profile_override ?? bookProfile;
  const findings: LintFinding[] = [];

  const samples: TextSample[] = [];
  doc.blocks.forEach((block, idx) => {
    collectTopBlockSamples(block, idx, samples);
  });

  let visibleWords = 0;
  let practiceWords = 0;
  let emDashCount = 0;
  let exclamationCount = 0;
  let crutchCount = 0;

  for (const sample of samples) {
    const words = countWords(sample.text);
    if (sample.isPractice) {
      practiceWords += words;
    } else {
      visibleWords += words;
      emDashCount += countEmDashes(sample.text);
    }

    if (!sample.isQuote) {
      exclamationCount += countExclamations(sample.text);
      const proseAll = extractProseOnly(sample.text, true);
      if (/onde\s+a\s+analogia\s+deixa\s+de\s+valer\s*:/i.test(proseAll)) {
        findings.push({
          severity: 'RED',
          rule: 'red-ai-slop-catchphrase',
          location: sample.location,
          message: 'Bordão literal proibido detectado: "Onde a analogia deixa de valer:".',
        });
      }
      if (/(?:^|[.!?…]\s+|—\s*)dominamos\s+agora\b/i.test(proseAll)) {
        findings.push({
          severity: 'RED',
          rule: 'red-ai-slop-catchphrase',
          location: sample.location,
          message: 'Bordão literal proibido detectado no início de frase: "Dominamos agora".',
        });
      }
      for (const crutch of PTBR_CRUTCH_PATTERNS) {
        crutchCount += countMatches(proseAll, crutch.regex);
      }
    }
  }

  const paragraphLengths: number[] = [];
  for (const block of doc.blocks) {
    if (block.type === 'paragraph') {
      paragraphLengths.push(countWords(block.text));
    }
  }
  const paragraphMedian = computeMedian(paragraphLengths);
  const paragraphP90 = computePercentile(paragraphLengths, 90);
  const emDashPer1k = visibleWords > 0 ? (emDashCount / visibleWords) * 1000 : 0;
  const crutchPer1k = visibleWords > 0 ? (crutchCount / visibleWords) * 1000 : 0;
  const richVisualCount = countRichVisualBlocks(doc);

  const numberedExercises = doc.blocks.filter(
    (b): b is ExerciseBlock => b.type === 'exercise' && b.level !== 'guiding',
  );

  // RED #1: Caderno de Prática deve ter pelo menos 5 exercícios numerados
  if (numberedExercises.length < 5) {
    findings.push({
      severity: 'RED',
      rule: 'red-practice-min-exercises',
      location: doc.id,
      message: `Caderno de prática possui apenas ${numberedExercises.length} exercício(s) numerado(s) (mínimo exigido: 5).`,
    });
  }

  // RED #2: Falha de intercalação quando covers_chapters.length >= 2
  if (
    doc.covers_chapters &&
    doc.covers_chapters.length >= 2 &&
    numberedExercises.length > 0
  ) {
    const distinctSourceChapters = new Set<string>();
    for (const ex of numberedExercises) {
      for (const chId of ex.source_chapters ?? []) {
        distinctSourceChapters.add(chId);
      }
    }
    if (distinctSourceChapters.size === 1) {
      const onlyChapter = [...distinctSourceChapters][0]!;
      findings.push({
        severity: 'RED',
        rule: 'red-practice-no-interleaving',
        location: doc.id,
        message: `Falha de intercalação: covers_chapters declara ${doc.covers_chapters.length} capítulos (${doc.covers_chapters.join(', ')}), mas todos os exercícios pertencem apenas a "${onlyChapter}".`,
      });
    }
  }

  // AMBER: Detectores anti-bottom-out de dicas em exercícios
  lintExerciseHintQuality(doc, findings);

  // AMBER: Distribuição de dificuldade calibrada por effectiveProfile (apenas quando >= 6 exercícios anotados)
  const difficultyAnnotated = numberedExercises.filter(
    (ex) => ex.difficulty !== undefined,
  );
  if (difficultyAnnotated.length >= 6) {
    const { maxLowRatio, minHighLevel } =
      DIFFICULTY_SPREAD_THRESHOLDS[effectiveProfile];
    const lowCount = difficultyAnnotated.filter((ex) => ex.difficulty! <= 2).length;
    const highCount = difficultyAnnotated.filter(
      (ex) => ex.difficulty! >= minHighLevel,
    ).length;
    const lowRatio = lowCount / difficultyAnnotated.length;

    if (lowRatio > maxLowRatio || highCount === 0) {
      const reasons: string[] = [];
      if (lowRatio > maxLowRatio) {
        reasons.push(
          `${(lowRatio * 100).toFixed(0)}% nos níveis 1–2 (${lowCount}/${difficultyAnnotated.length} > ${(maxLowRatio * 100).toFixed(0)}%)`,
        );
      }
      if (highCount === 0) {
        reasons.push(`nenhum exercício no nível >= ${minHighLevel}`);
      }
      findings.push({
        severity: 'AMBER',
        rule: 'amber-problem-difficulty-spread',
        location: doc.id,
        message: `Distribuição de dificuldade desequilibrada para perfil "${effectiveProfile}": ${reasons.join('; ')}.`,
      });
    }
  }

  // AMBER: Variedade de arquétipos (apenas quando >= 8 exercícios anotados com archetype)
  const archetypeAnnotated = numberedExercises.filter(
    (ex) => ex.archetype !== undefined,
  );
  if (archetypeAnnotated.length >= 8) {
    const distinctArchetypes = new Set(
      archetypeAnnotated.map((ex) => ex.archetype!),
    );
    const minDistinct = scope !== 'book' ? 3 : 2;
    if (distinctArchetypes.size < minDistinct) {
      findings.push({
        severity: 'AMBER',
        rule: 'amber-problem-archetype-variety',
        location: doc.id,
        message: `Baixa variedade de arquétipos (${distinctArchetypes.size} distinto(s) em ${archetypeAnnotated.length} exercícios anotados; mínimo recomendado para ${scope === 'book' ? 'problem_sets' : 'lista de parte'}: ${minDistinct}).`,
      });
    }
  }

  const hasRed = findings.some((f) => f.severity === 'RED');
  const hasAmber = findings.some((f) => f.severity === 'AMBER');
  const status: TrafficLight = hasRed ? 'VERMELHO' : hasAmber ? 'ÂMBAR' : 'VERDE';

  return {
    bookSlug,
    chapterId: doc.id,
    file,
    epistemicMode: effectiveMode,
    relaxed: false,
    status,
    metrics: {
      visibleWords,
      practiceWords,
      paragraphCount: paragraphLengths.length,
      paragraphMedian,
      paragraphP90,
      maxDrySpellWords: 0,
      emDashCount,
      emDashPer1k,
      exclamationCount,
      crutchCount,
      crutchPer1k,
      hardcodedRefCount: 0,
      richVisualCount,
    },
    findings,
  };
}

// ============================================================================
// Carregamento de Livros e Capítulos
// ============================================================================

function parseYamlFile(absPath: string): unknown {
  const raw = fs.readFileSync(absPath, 'utf8');
  const doc = parseDocument(raw, {
    version: '1.2',
    uniqueKeys: true,
    strict: true,
  });
  if (doc.errors.length > 0) {
    throw new Error(
      `Erro YAML em ${absPath}: ${doc.errors[0]?.message ?? 'sintaxe inválida'}`,
    );
  }
  return doc.toJS();
}

function discoverAllBookDirs(booksRoot: string): string[] {
  if (!fs.existsSync(booksRoot) || !fs.statSync(booksRoot).isDirectory()) {
    return [];
  }
  return fs
    .readdirSync(booksRoot)
    .sort()
    .filter((entry) => !entry.startsWith('_') && !entry.startsWith('.'))
    .map((entry) => path.join(booksRoot, entry))
    .filter((fullPath) => {
      try {
        return (
          fs.statSync(fullPath).isDirectory() &&
          fs.existsSync(path.join(fullPath, 'book.yaml'))
        );
      } catch {
        return false;
      }
    });
}

function resolveBookTarget(arg: string, booksRoot: string): string {
  if (fs.existsSync(arg) && fs.statSync(arg).isDirectory()) {
    return path.resolve(arg);
  }
  return path.join(booksRoot, arg);
}

export function lintBook(
  bookDir: string,
  chapterFilter: Set<string> | null = null,
): BookLintResult {
  const resolvedBookDir = path.resolve(bookDir);
  const bookYamlPath = path.join(resolvedBookDir, 'book.yaml');
  if (!fs.existsSync(bookYamlPath)) {
    throw new Error(`book.yaml não encontrado em "${resolvedBookDir}".`);
  }

  const rawBook = parseYamlFile(bookYamlPath);
  const parsedBook = BookMetaSchema.safeParse(rawBook);
  if (!parsedBook.success) {
    const issue = parsedBook.error.issues[0];
    throw new Error(
      `book.yaml inválido em "${resolvedBookDir}" (${issue?.path.join('.') || 'raiz'}): ${issue?.message ?? 'erro de schema'}`,
    );
  }

  const meta = parsedBook.data;
  const bookMode: EpistemicMode | null = meta.epistemic_mode ?? null;

  // Ordem canônica definida em parts[].chapters, parts[].practice e problem_sets[]
  const orderedChapterIds: string[] = [];
  const seen = new Set<string>();
  const orderedPracticeEntries: Array<{ id: string; scope: PracticeScope }> = [];
  const seenPractice = new Set<string>();
  for (const part of meta.parts) {
    for (const chapId of part.chapters) {
      if (!seen.has(chapId)) {
        seen.add(chapId);
        orderedChapterIds.push(chapId);
      }
    }
    if (part.practice && !seenPractice.has(part.practice)) {
      seenPractice.add(part.practice);
      orderedPracticeEntries.push({ id: part.practice, scope: 'part' });
    }
  }
  for (const psId of meta.problem_sets ?? []) {
    if (!seenPractice.has(psId)) {
      seenPractice.add(psId);
      orderedPracticeEntries.push({ id: psId, scope: 'book' });
    }
  }

  const chaptersDir = path.join(resolvedBookDir, 'chapters');
  const practiceDir = path.join(resolvedBookDir, 'practice');
  if (fs.existsSync(practiceDir) && fs.statSync(practiceDir).isDirectory()) {
    const physicalPractice = fs
      .readdirSync(practiceDir)
      .filter((name) => name.endsWith('.yaml') || name.endsWith('.yml'))
      .sort()
      .map((name) => name.replace(/\.ya?ml$/i, ''));
    for (const pId of physicalPractice) {
      if (!seenPractice.has(pId)) {
        seenPractice.add(pId);
        orderedPracticeEntries.push({ id: pId, scope: 'part' });
      }
    }
  }

  const results: ChapterLintResult[] = [];

  for (const chapId of orderedChapterIds) {
    if (chapterFilter !== null && !chapterFilter.has(chapId)) {
      continue;
    }

    const relFile = `chapters/${chapId}.yaml`;
    const absPath = path.join(chaptersDir, `${chapId}.yaml`);
    if (!fs.existsSync(absPath)) {
      continue;
    }

    const rawDoc = parseYamlFile(absPath);
    const parsedDoc = ChapterDocumentSchema.safeParse(rawDoc);
    if (!parsedDoc.success) {
      const issue = parsedDoc.error.issues[0];
      throw new Error(
        `Schema inválido em ${meta.slug}/${relFile} (${issue?.path.join('.') || 'raiz'}): ${issue?.message ?? 'erro'}`,
      );
    }

    const doc = parsedDoc.data;
    // Isenção: pular kind: appendix
    if (doc.kind === 'appendix') {
      continue;
    }

    results.push(lintChapterDocument(meta.slug, relFile, doc, bookMode));
  }

  for (const { id: practiceId, scope } of orderedPracticeEntries) {
    if (chapterFilter !== null && !chapterFilter.has(practiceId)) {
      continue;
    }

    const relFile = `practice/${practiceId}.yaml`;
    const absPath = path.join(practiceDir, `${practiceId}.yaml`);
    if (!fs.existsSync(absPath)) {
      continue;
    }

    const rawDoc = parseYamlFile(absPath);
    const parsedDoc = ChapterDocumentSchema.safeParse(rawDoc);
    if (!parsedDoc.success) {
      const issue = parsedDoc.error.issues[0];
      throw new Error(
        `Schema inválido em ${meta.slug}/${relFile} (${issue?.path.join('.') || 'raiz'}): ${issue?.message ?? 'erro'}`,
      );
    }

    const doc = parsedDoc.data;
    if (doc.kind !== 'practice') {
      continue;
    }

    const effectiveProfile: BookProfile = doc.profile_override ?? meta.profile;
    const effectiveMode: EpistemicMode | null =
      doc.epistemic_mode_override ?? bookMode;
    results.push(
      lintPracticeDocument(
        meta.slug,
        relFile,
        doc,
        effectiveMode,
        effectiveProfile,
        scope,
      ),
    );
  }

  let red = 0;
  let amber = 0;
  let green = 0;
  let redFindings = 0;
  let amberFindings = 0;

  for (const ch of results) {
    if (ch.status === 'VERMELHO') red += 1;
    else if (ch.status === 'ÂMBAR') amber += 1;
    else green += 1;

    for (const f of ch.findings) {
      if (f.severity === 'RED') redFindings += 1;
      else amberFindings += 1;
    }
  }

  return {
    slug: meta.slug,
    bookMode,
    chapters: results,
    counts: { red, amber, green, redFindings, amberFindings },
  };
}

// ============================================================================
// Formatação de Relatório e CLI
// ============================================================================

function pad(str: string, width: number, rightAlign: boolean = false): string {
  if (str.length >= width) return str;
  const spaces = ' '.repeat(width - str.length);
  return rightAlign ? spaces + str : str + spaces;
}

function printBookSummary(book: BookLintResult, showReport: boolean): void {
  const modeLabel = book.bookMode ?? '—';
  console.log(`\n=== ${book.slug} (modo: ${modeLabel} | ${book.chapters.length} capítulos) ===`);

  if (book.chapters.length === 0) {
    console.log('  (nenhum capítulo correspondente ao filtro)');
    return;
  }

  const header = [
    pad('Capítulo', 10),
    pad('Modo', 14),
    pad('Vis.Pal', 8, true),
    pad('Prát.Pal', 9, true),
    pad('Med/p90', 9, true),
    pad('DrySpell', 9, true),
    pad('—/1k', 6, true),
    pad('Semáforo', 18),
  ].join('  ');

  console.log(header);
  console.log('-'.repeat(header.length));

  for (const ch of book.chapters) {
    const m = ch.metrics;
    const redCnt = ch.findings.filter((f) => f.severity === 'RED').length;
    const amberCnt = ch.findings.filter((f) => f.severity === 'AMBER').length;
    const statusText =
      ch.status === 'VERMELHO'
        ? `VERMELHO (${redCnt}R/${amberCnt}A)`
        : ch.status === 'ÂMBAR'
          ? `ÂMBAR (${amberCnt}A)`
          : 'VERDE';

    const row = [
      pad(ch.relaxed ? `${ch.chapterId}*` : ch.chapterId, 10),
      pad(ch.epistemicMode ?? '—', 14),
      pad(String(m.visibleWords), 8, true),
      pad(String(m.practiceWords), 9, true),
      pad(`${Math.round(m.paragraphMedian)}/${Math.round(m.paragraphP90)}`, 9, true),
      pad(String(m.maxDrySpellWords), 9, true),
      pad(m.emDashPer1k.toFixed(1), 6, true),
      pad(statusText, 18),
    ].join('  ');

    console.log(row);
  }

  console.log(
    `Resumo ${book.slug}: VERMELHO=${book.counts.red} (${book.counts.redFindings} ocorr.) | ÂMBAR=${book.counts.amber} (${book.counts.amberFindings} ocorr.) | VERDE=${book.counts.green}`,
  );

  // Imprimir detalhes de ocorrências no modo --report ou quando houver VERMELHO
  for (const ch of book.chapters) {
    const toPrint = showReport
      ? ch.findings
      : ch.findings.filter((f) => f.severity === 'RED');
    if (toPrint.length === 0) continue;

    for (const f of toPrint) {
      const tag = f.severity === 'RED' ? 'VERMELHO' : 'ÂMBAR';
      console.log(`  [${tag}] ${ch.chapterId} > ${f.location} (${f.rule}): ${f.message}`);
    }
  }
}

function printUsage(): void {
  console.log(
    [
      'Uso: lint-pedagogy (<slug>... | --all) [--chapters cap01,cap18] [--report] [--strict] [--json]',
      '',
      'Opções:',
      '  --all                  Analisa todos os livros em books/.',
      '  --chapters <ids>       Filtra capítulos por IDs separados por vírgula (ex.: cap01,cap18).',
      '  --report               Imprime todas as ocorrências VERMELHO e ÂMBAR detalhadas (exit 0 sem --strict).',
      '  --strict               Retorna exit 1 se houver qualquer violação VERMELHA nos capítulos filtrados.',
      '  --json                 Emite saída JSON estruturada no stdout.',
      '  -h, --help             Exibe esta ajuda.',
    ].join('\n'),
  );
}

function runCli(argv: string[]): number {
  const booksRoot = path.join(DEFAULT_REPO_ROOT, 'books');
  let runAll = false;
  let reportMode = false;
  let strictMode = false;
  let jsonMode = false;
  let chapterFilter: Set<string> | null = null;
  const targets: string[] = [];

  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i]!;
    if (arg === '--all') {
      runAll = true;
    } else if (arg === '--report') {
      reportMode = true;
    } else if (arg === '--strict') {
      strictMode = true;
    } else if (arg === '--json') {
      jsonMode = true;
    } else if (arg === '--chapters') {
      const next = argv[i + 1];
      if (!next || next.startsWith('-')) {
        console.error('[ERRO] --chapters exige uma lista de IDs separados por vírgula (ex.: --chapters cap01,cap18).');
        return 1;
      }
      const ids = next
        .split(',')
        .map((s) => s.trim())
        .filter((s) => s.length > 0);
      chapterFilter = new Set([...(chapterFilter ?? []), ...ids]);
      i += 1;
    } else if (arg.startsWith('--chapters=')) {
      const rawIds = arg.slice('--chapters='.length);
      const ids = rawIds
        .split(',')
        .map((s) => s.trim())
        .filter((s) => s.length > 0);
      if (ids.length === 0) {
        console.error('[ERRO] --chapters= exige ao menos um ID de capítulo.');
        return 1;
      }
      chapterFilter = new Set([...(chapterFilter ?? []), ...ids]);
    } else if (arg === '--help' || arg === '-h') {
      printUsage();
      return 0;
    } else if (arg.startsWith('-')) {
      console.error(`[ERRO] Opção desconhecida: "${arg}". Use --help para ver as opções.`);
      return 1;
    } else {
      targets.push(arg);
    }
  }

  const bookDirs = runAll
    ? discoverAllBookDirs(booksRoot)
    : targets.map((t) => resolveBookTarget(t, booksRoot));

  if (bookDirs.length === 0) {
    if (runAll) {
      console.log('[OK] Nenhum livro encontrado em books/ para auditar.');
      return 0;
    }
    console.error('[ERRO] Informe --all ou ao menos um <slug> de livro.');
    return 1;
  }

  const bookResults: BookLintResult[] = [];
  for (const dir of bookDirs) {
    try {
      bookResults.push(lintBook(dir, chapterFilter));
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      console.error(`[ERRO] ${msg}`);
      return 1;
    }
  }

  const totals = bookResults.reduce(
    (acc, b) => ({
      chapters: acc.chapters + b.chapters.length,
      red: acc.red + b.counts.red,
      amber: acc.amber + b.counts.amber,
      green: acc.green + b.counts.green,
      redFindings: acc.redFindings + b.counts.redFindings,
      amberFindings: acc.amberFindings + b.counts.amberFindings,
    }),
    { chapters: 0, red: 0, amber: 0, green: 0, redFindings: 0, amberFindings: 0 },
  );

  if (jsonMode) {
    console.log(JSON.stringify({ totals, books: bookResults }, null, 2));
  } else {
    for (const book of bookResults) {
      printBookSummary(book, reportMode);
    }
    console.log(
      `\n=== TOTAL GERAL (${bookResults.length} livro(s), ${totals.chapters} capítulo(s)) ===`,
    );
    console.log(
      `VERMELHO: ${totals.red} cap. (${totals.redFindings} ocorr.) | ÂMBAR: ${totals.amber} cap. (${totals.amberFindings} ocorr.) | VERDE: ${totals.green} cap.`,
    );
  }

  if (strictMode && totals.redFindings > 0) {
    return 1;
  }
  return 0;
}

const isMain =
  typeof process !== 'undefined' &&
  process.argv[1] !== undefined &&
  path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);

if (isMain) {
  process.exit(runCli(process.argv.slice(2)));
}

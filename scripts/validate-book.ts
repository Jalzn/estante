import fs from 'node:fs';
import { createRequire } from 'node:module';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import type { KatexOptions } from '../app/node_modules/katex/types/katex.d.ts';
import { parseDocument } from '../app/node_modules/yaml/dist/index.js';
import type { z } from '../app/node_modules/zod/index.js';
import {
  BookMetaSchema,
  ChapterDocumentSchema,
  CollectionsFileSchema,
  ReferencesFileSchema,
  extractCitations,
  extractInlineMath,
  extractLinks,
  hasAsciiControlChars,
  parseInlineText,
  stripInlineMarkup,
  type Block,
  type BookMeta,
  type BookProfile,
  type ChapterDocument,
  type ChapterKind,
  type InlineToken,
  type NumericCheck,
  type ParagraphBlock,
  type ReferencesFile,
  type SubBlock,
} from '../app/src/schema/index';
import { getWidget, validateWidgetProps } from '../app/src/widgets/registry.node';

// ============================================================================
// Tipos Públicos
// ============================================================================

export type ValidationSeverity = 'error' | 'warning';

export interface ValidationIssue {
  severity: ValidationSeverity;
  rule: number;
  file: string;
  path: string;
  message: string;
}

export interface DocumentReadingStats {
  words: number;
  visibleWords: number;
  practiceWords: number;
  estimatedMin: number;
  declaredMin?: number;
}

export interface ValidationStats {
  slug: string;
  chapters: number;
  appendices: number;
  practice: number;
  totalBlocks: number;
  totalWords: number;
  visibleWords: number;
  practiceWords: number;
  readingTimeByDoc: Record<string, DocumentReadingStats>;
}

export interface ValidationResult {
  ok: boolean;
  slug: string;
  bookDir: string;
  errors: ValidationIssue[];
  warnings: ValidationIssue[];
  stats: ValidationStats;
}

export interface ValidateBookOptions {
  checkCatalog?: boolean;
  catalogPath?: string;
  repoRoot?: string;
}

// ============================================================================
// Constantes e Schemas Auxiliares
// ============================================================================

const SCRIPT_DIR = path.dirname(fileURLToPath(import.meta.url));
const DEFAULT_REPO_ROOT = path.resolve(SCRIPT_DIR, '..');
const appRequire = createRequire(path.join(DEFAULT_REPO_ROOT, 'app', 'package.json'));
const katex = appRequire('katex') as {
  renderToString(tex: string, options?: KatexOptions): string;
};

/**
 * Aceita slugs kebab-case padrão e volumes internos prefixados com `_`
 * (ex.: `_platform-demo`), mantendo estrita validação de kebab-case via BookMetaSchema.
 */
const INTERNAL_SLUG_REGEX = /^_[a-z0-9]+(?:-[a-z0-9]+)*$/;

function parseBookMeta(raw: unknown): z.SafeParseReturnType<unknown, BookMeta> {
  if (
    raw !== null &&
    typeof raw === 'object' &&
    !Array.isArray(raw) &&
    'slug' in raw &&
    typeof (raw as Record<string, unknown>).slug === 'string'
  ) {
    const originalSlug = (raw as Record<string, unknown>).slug as string;
    if (INTERNAL_SLUG_REGEX.test(originalSlug)) {
      const candidate = {
        ...(raw as Record<string, unknown>),
        slug: originalSlug.slice(1),
      };
      const parsed = BookMetaSchema.safeParse(candidate);
      if (parsed.success) {
        return {
          success: true,
          data: {
            ...parsed.data,
            slug: originalSlug,
          },
        };
      }
      return parsed;
    }
  }
  return BookMetaSchema.safeParse(raw);
}

const ASCII_CONTROL_REGEX = /[\x00-\x08\x0b\x0c\x0e-\x1f]/;
const KEBAB_ID_REGEX = /^[a-z0-9]+(?:-[a-z0-9]+)*$/;
const EXTERNAL_URL_REGEX = /^https?:\/\/\S+$/i;

const IMAGE_EXTENSIONS = ['.png', '.webp', '.jpg', '.jpeg'] as const;
const FIGURE_IMAGE_EXTENSIONS = ['.png', '.webp', '.jpg', '.jpeg', '.svg'] as const;
const VIDEO_EXTENSIONS = ['.mp4', '.webm'] as const;

export const RESERVED_DOC_IDS = new Set(['problemas']);

// ============================================================================
// Utilitários de Caminho, YAML e Diagnóstico
// ============================================================================

function formatPath(segments: ReadonlyArray<string | number>): string {
  if (segments.length === 0) return '(raiz)';
  let out = '';
  for (const seg of segments) {
    if (typeof seg === 'number') {
      out += `[${seg}]`;
    } else if (out.length === 0) {
      out = seg;
    } else {
      out += `.${seg}`;
    }
  }
  return out;
}

function createIssueCollector() {
  const errors: ValidationIssue[] = [];
  const warnings: ValidationIssue[] = [];
  const seen = new Set<string>();

  const push = (
    severity: ValidationSeverity,
    rule: number,
    file: string,
    issuePath: string,
    message: string,
  ): void => {
    const key = `${severity}|${file}|${issuePath}|${message}`;
    if (seen.has(key)) return;
    seen.add(key);
    const issue: ValidationIssue = {
      severity,
      rule,
      file,
      path: issuePath,
      message,
    };
    if (severity === 'error') {
      errors.push(issue);
    } else {
      warnings.push(issue);
    }
  };

  return {
    errors,
    warnings,
    addError: (rule: number, file: string, issuePath: string, message: string) =>
      push('error', rule, file, issuePath, message),
    addWarning: (rule: number, file: string, issuePath: string, message: string) =>
      push('warning', rule, file, issuePath, message),
  };
}

type IssueCollector = ReturnType<typeof createIssueCollector>;

function inferRuleFromZodIssue(issue: z.ZodIssue): number {
  const msg = issue.message;
  const pathStr = issue.path.join('.');

  if (
    msg.includes('caractere de controle ASCII') ||
    msg.includes('InlineText') ||
    msg.includes('Tags HTML') ||
    msg.includes('Links "[texto](destino)"') ||
    msg.includes('Markdown de nível de bloco') ||
    msg.includes('Equação em bloco') ||
    msg.includes('Quebra de parágrafo')
  ) {
    return 5;
  }
  if (
    msg.includes('chapter_contract') ||
    msg.includes('lead: true') ||
    msg.includes('bloco references') ||
    msg.includes('references.include_all') ||
    msg.includes('references.items[].context')
  ) {
    return 3;
  }
  if (msg.includes('ID de bloco duplicado') || msg.includes('kebab-case')) {
    return 4;
  }
  if (msg.includes('Chave de referência duplicada')) {
    return 7;
  }
  if (msg.includes('animation.steps[') && msg.includes('time_s')) {
    return 10;
  }
  if (
    msg.includes('callout.id') ||
    msg.includes('callout.proof') ||
    msg.includes('worked_example.steps[].prompt') ||
    msg.includes('codewalk.annotations') ||
    msg.includes('Intervalo de linhas inválido') ||
    msg.includes('excede o total de linhas') ||
    msg.includes('figure.body') ||
    msg.includes('gallery.items') ||
    msg.includes('chart.series[') ||
    msg.includes('chart.y_min') ||
    msg.includes('chart.y_max') ||
    msg.includes('chart.y_scale') ||
    msg.includes('chart.annotations[') ||
    msg.includes('checkpoint.verified_by')
  ) {
    return 11;
  }
  if (
    msg.includes('exercise.') ||
    msg.includes('exercise deve declarar') ||
    msg.includes('exercise não pode declarar') ||
    msg.includes('exercise com level') ||
    msg.includes('Numeração sequencial de exercícios')
  ) {
    return 12;
  }
  if (msg.includes('table.align') || msg.includes('da tabela possui')) {
    return 14;
  }
  if (
    pathStr.includes('blocks') &&
    (pathStr.includes('answer') ||
      pathStr.includes('prompt') ||
      pathStr.includes('hint') ||
      pathStr.includes('hints') ||
      pathStr.includes('solution.steps') ||
      pathStr.includes('alternative_approach.steps') ||
      pathStr.includes('proof.blocks') ||
      /steps\.\d+\.blocks/.test(pathStr))
  ) {
    return 13;
  }
  return 1;
}

function reportZodError(
  error: z.ZodError,
  file: string,
  collector: IssueCollector,
  overrideRule?: number,
): void {
  for (const issue of error.issues) {
    const rule = overrideRule ?? inferRuleFromZodIssue(issue);
    const issuePath = formatPath(issue.path);
    collector.addError(rule, file, issuePath, issue.message);
  }
}

/**
 * Regra 1 + Regra 5: parse YAML 1.2 estrito e varredura recursiva de caracteres
 * de controle ASCII (`[\x00-\x08\x0b\x0c\x0e-\x1f]`) em toda string pós-parse.
 */
function readAndParseYaml(
  absPath: string,
  relFile: string,
  collector: IssueCollector,
): { ok: true; data: unknown } | { ok: false } {
  if (!fs.existsSync(absPath)) {
    collector.addError(1, relFile, '(arquivo)', `Arquivo obrigatório não encontrado: "${relFile}".`);
    return { ok: false };
  }

  let raw: string;
  try {
    raw = fs.readFileSync(absPath, 'utf8');
  } catch (err) {
    const detail = err instanceof Error ? err.message : String(err);
    collector.addError(1, relFile, '(arquivo)', `Falha ao ler arquivo: ${detail}`);
    return { ok: false };
  }

  const doc = parseDocument(raw, {
    version: '1.2',
    uniqueKeys: true,
    strict: true,
  });

  if (doc.errors.length > 0) {
    for (const yamlErr of doc.errors) {
      collector.addError(
        1,
        relFile,
        '(yaml)',
        `Erro de sintaxe YAML 1.2: ${yamlErr.message}`,
      );
    }
    return { ok: false };
  }

  const data: unknown = doc.toJS();

  // Regra 5: bloqueia caracteres de controle ASCII em TODA string pós-parse recursivamente
  scanAsciiControlChars(data, relFile, [], collector);

  return { ok: true, data };
}

function scanAsciiControlChars(
  value: unknown,
  file: string,
  currentPath: (string | number)[],
  collector: IssueCollector,
): void {
  if (typeof value === 'string') {
    if (hasAsciiControlChars(value)) {
      const match = ASCII_CONTROL_REGEX.exec(value);
      const codeHex = match
        ? `\\x${match[0].charCodeAt(0).toString(16).padStart(2, '0')}`
        : 'desconhecido';
      collector.addError(
        5,
        file,
        formatPath(currentPath),
        `Caractere de controle ASCII proibido (${codeHex}) detectado em string pós-parse (possível escape YAML corrompido em aspas duplas, como "\\approx" -> \\x07).`,
      );
    }
    return;
  }

  if (Array.isArray(value)) {
    value.forEach((item, idx) => {
      scanAsciiControlChars(item, file, [...currentPath, idx], collector);
    });
    return;
  }

  if (value !== null && typeof value === 'object') {
    for (const [key, val] of Object.entries(value as Record<string, unknown>)) {
      if (hasAsciiControlChars(key)) {
        collector.addError(
          5,
          file,
          formatPath([...currentPath, key]),
          'Chave YAML contém caractere de controle ASCII proibido.',
        );
      }
      scanAsciiControlChars(val, file, [...currentPath, key], collector);
    }
  }
}

// ============================================================================
// Validações Semânticas (Regras 6–12)
// ============================================================================

function validateKatexExpression(
  latex: string,
  displayMode: boolean,
  file: string,
  fieldPath: string,
  collector: IssueCollector,
): void {
  try {
    katex.renderToString(latex, {
      displayMode,
      strict: 'error',
      throwOnError: true,
    });
  } catch (err) {
    const detail = err instanceof Error ? err.message : String(err);
    collector.addError(
      6,
      file,
      fieldPath,
      `Expressão KaTeX inválida (${displayMode ? 'display' : 'inline'}): ${detail}`,
    );
  }
}

function checkPhysicalAsset(
  bookDir: string,
  relAssetPath: string,
  expectedPrefix: string,
  allowedExtensions: readonly string[],
  file: string,
  fieldPath: string,
  collector: IssueCollector,
): void {
  const normalized = relAssetPath.replace(/\\/g, '/');

  if (path.isAbsolute(normalized) || normalized.split('/').includes('..')) {
    collector.addError(
      8,
      file,
      fieldPath,
      `Caminho de asset inválido (use caminho relativo sob "${expectedPrefix}"): "${relAssetPath}".`,
    );
    return;
  }

  if (!normalized.startsWith(expectedPrefix)) {
    collector.addError(
      8,
      file,
      fieldPath,
      `Asset "${relAssetPath}" deve residir sob "${expectedPrefix}".`,
    );
  }

  const ext = path.extname(normalized).toLowerCase();
  if (allowedExtensions.length > 0 && !allowedExtensions.includes(ext)) {
    collector.addError(
      8,
      file,
      fieldPath,
      `Extensão "${ext || '(sem extensão)'}" inválida para "${relAssetPath}". Esperado: ${allowedExtensions.join(', ')}.`,
    );
  }

  const absAsset = path.resolve(bookDir, normalized);
  const resolvedBookDir = path.resolve(bookDir);
  if (!absAsset.startsWith(`${resolvedBookDir}${path.sep}`)) {
    collector.addError(
      8,
      file,
      fieldPath,
      `Asset "${relAssetPath}" escapa do diretório do livro.`,
    );
    return;
  }

  if (!fs.existsSync(absAsset) || !fs.statSync(absAsset).isFile()) {
    collector.addError(
      8,
      file,
      fieldPath,
      `Arquivo de asset não encontrado fisicamente em "${normalized}".`,
    );
  }
}

function checkWidgetRegistration(
  widgetId: string,
  expectedKind: 'interactive_lab' | 'diagram' | 'animation',
  props: unknown,
  file: string,
  widgetFieldPath: string,
  propsFieldPath: string,
  collector: IssueCollector,
): void {
  const def = getWidget(widgetId);
  if (!def) {
    collector.addError(
      9,
      file,
      widgetFieldPath,
      `Widget/componente "${widgetId}" não está registrado em app/src/widgets/registry.ts.`,
    );
    return;
  }

  if (def.kind !== expectedKind) {
    collector.addError(
      9,
      file,
      widgetFieldPath,
      `Widget "${widgetId}" tem kind "${def.kind}", mas o bloco exige "${expectedKind}".`,
    );
  }

  const result = validateWidgetProps(widgetId, props);
  if (!result.success) {
    collector.addError(9, file, propsFieldPath, result.error);
  }
}

type WordBucket = 'visible' | 'practice';

interface InlineFieldEntry {
  text: string;
  path: string;
  bucket: WordBucket;
}

interface EqRefEntry {
  eqRef: string;
  path: string;
}

interface LoadedDoc {
  docId: string;
  file: string;
  doc: ChapterDocument;
  blockIds: Set<string>;
  inlineFields: InlineFieldEntry[];
  eqRefs: EqRefEntry[];
}

function validateVerifiedBy(
  rawValue: string,
  bookDir: string,
  file: string,
  fieldPath: string,
  fileCache: Map<string, string>,
  collector: IssueCollector,
  requireVerificationScript: boolean = false,
): void {
  const trimmed = rawValue.trim();
  if (trimmed.length === 0 || /^N\/A\b/i.test(trimmed)) {
    if (requireVerificationScript) {
      collector.addError(
        8,
        file,
        fieldPath,
        'verified_by com numeric_check exige referência a um script real sob "verification/" (N/A ou vazio não é permitido).',
      );
    }
    return;
  }

  const checkScriptAndSymbol = (
    relFilePath: string,
    symbol: string | undefined,
    hasDoubleColon: boolean,
  ): void => {
    const normalized = relFilePath.replace(/\\/g, '/');
    if (path.isAbsolute(normalized) || normalized.split('/').includes('..')) {
      collector.addError(
        8,
        file,
        fieldPath,
        `Caminho de script inválido em verified_by: "${relFilePath}".`,
      );
      return;
    }

    if (requireVerificationScript && !normalized.startsWith('verification/')) {
      collector.addError(
        8,
        file,
        fieldPath,
        `Script em verified_by com numeric_check deve residir sob "verification/" (recebido "${relFilePath}").`,
      );
      return;
    }

    const absPath = path.resolve(bookDir, normalized);
    const resolvedBookDir = path.resolve(bookDir);
    if (!absPath.startsWith(`${resolvedBookDir}${path.sep}`)) {
      collector.addError(
        8,
        file,
        fieldPath,
        `Script de verificação "${relFilePath}" escapa do diretório do livro.`,
      );
      return;
    }

    if (!fs.existsSync(absPath) || !fs.statSync(absPath).isFile()) {
      collector.addError(
        8,
        file,
        fieldPath,
        `Script de verificação referenciado em verified_by não encontrado fisicamente em "${normalized}".`,
      );
      return;
    }

    if (hasDoubleColon) {
      const sym = symbol?.trim() ?? '';
      if (sym.length === 0) {
        collector.addError(
          8,
          file,
          fieldPath,
          `Símbolo vazio após "::" em verified_by: "${rawValue}".`,
        );
        return;
      }

      let content = fileCache.get(absPath);
      if (content === undefined) {
        content = fs.readFileSync(absPath, 'utf8');
        fileCache.set(absPath, content);
      }

      const escaped = sym.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
      const symRegex = new RegExp(`\\b${escaped}\\b`);
      if (!symRegex.test(content)) {
        collector.addError(
          8,
          file,
          fieldPath,
          `Símbolo "${sym}" referenciado em verified_by não encontrado em "${normalized}".`,
        );
      }
    }
  };

  // Caso 1: começa diretamente com verification/
  if (trimmed.startsWith('verification/')) {
    const colonIdx = trimmed.indexOf('::');
    if (colonIdx !== -1) {
      const relPath = trimmed.slice(0, colonIdx).trim();
      const sym = trimmed.slice(colonIdx + 2).trim();
      checkScriptAndSymbol(relPath, sym, true);
    } else {
      checkScriptAndSymbol(trimmed, undefined, false);
    }
    return;
  }

  // Caso 2: texto documental que menciona explicitamente verification/<arquivo>.(py|ts|js)(::simbolo)?
  const embeddedRegex =
    /\b(verification\/[A-Za-z0-9_./-]+\.(?:py|ts|js))(?:::([A-Za-z0-9_]*))?/g;
  let matchedEmbedded = false;
  for (const match of trimmed.matchAll(embeddedRegex)) {
    matchedEmbedded = true;
    const relPath = match[1]!;
    const hasColon = match[0].includes('::');
    const sym = match[2];
    checkScriptAndSymbol(relPath, sym, hasColon);
  }
  if (matchedEmbedded) {
    return;
  }

  // Caso 3: caminho direto para arquivo .py/.ts/.js (com ou sem ::simbolo)
  const standaloneScriptMatch = /^([^\s:]+\.(?:py|ts|js))(?:::(.*))?$/.exec(
    trimmed,
  );
  if (standaloneScriptMatch) {
    const relPath = standaloneScriptMatch[1]!;
    const hasColon = standaloneScriptMatch[2] !== undefined;
    const sym = standaloneScriptMatch[2];
    checkScriptAndSymbol(relPath, sym, hasColon);
    return;
  }

  if (requireVerificationScript) {
    collector.addError(
      8,
      file,
      fieldPath,
      `verified_by com numeric_check deve referenciar um script real em "verification/" (recebido "${rawValue}").`,
    );
  }
}

function collectBlockIdsFromSubBlocks(
  subBlocks: readonly SubBlock[],
  blockIds: Set<string>,
): void {
  for (const sub of subBlocks) {
    if ('id' in sub && typeof sub.id === 'string') {
      blockIds.add(sub.id);
    }
  }
}

function collectBlockIdsFromDoc(doc: ChapterDocument): Set<string> {
  const ids = new Set<string>();
  for (const block of doc.blocks) {
    if ('id' in block && typeof block.id === 'string') {
      ids.add(block.id);
    }
    if (block.type === 'callout') {
      collectBlockIdsFromSubBlocks(block.blocks, ids);
      if (block.proof) {
        collectBlockIdsFromSubBlocks(block.proof.blocks, ids);
      }
    } else if (block.type === 'worked_example') {
      for (const step of block.steps) {
        if (step.blocks) {
          collectBlockIdsFromSubBlocks(step.blocks, ids);
        }
      }
    } else if (block.type === 'checkpoint') {
      collectBlockIdsFromSubBlocks(block.answer, ids);
    } else if (block.type === 'exercise') {
      collectBlockIdsFromSubBlocks(block.prompt, ids);
      if (block.hint) {
        collectBlockIdsFromSubBlocks(block.hint, ids);
      }
      if (block.hints) {
        for (const layer of block.hints) {
          collectBlockIdsFromSubBlocks(layer.blocks, ids);
        }
      }
      if (block.solution) {
        collectBlockIdsFromSubBlocks(block.solution.steps, ids);
        if (block.solution.alternative_approach) {
          collectBlockIdsFromSubBlocks(
            block.solution.alternative_approach.steps,
            ids,
          );
        }
      }
    }
  }
  return ids;
}

function countWords(text: string): number {
  const plain = stripInlineMarkup(text);
  if (plain.length === 0) return 0;
  return plain.split(/\s+/).filter((token) => token.length > 0).length;
}

function validateInternalHref(
  href: string,
  currentDocId: string | null,
  docBlockIndex: Map<string, Set<string>>,
  file: string,
  fieldPath: string,
  collector: IssueCollector,
): void {
  if (EXTERNAL_URL_REGEX.test(href)) {
    return;
  }

  // Link de âncora local: #<id>
  if (href.startsWith('#')) {
    const anchor = href.slice(1);
    if (!KEBAB_ID_REGEX.test(anchor)) {
      collector.addError(
        8,
        file,
        fieldPath,
        `Âncora interna inválida "${href}" (esperado "#<id>" em kebab-case).`,
      );
      return;
    }
    if (currentDocId === null) {
      collector.addError(
        8,
        file,
        fieldPath,
        `Link local "${href}" exige "<docId>#<id>" fora de um capítulo/apêndice.`,
      );
      return;
    }
    const localIds = docBlockIndex.get(currentDocId);
    if (!localIds || !localIds.has(anchor)) {
      collector.addError(
        8,
        file,
        fieldPath,
        `Âncora interna "${href}" não existe no documento "${currentDocId}".`,
      );
    }
    return;
  }

  // Link para documento ou documento + âncora: <docId> ou <docId>#<id>
  const hashIdx = href.indexOf('#');
  if (hashIdx !== -1) {
    const targetDoc = href.slice(0, hashIdx);
    const targetAnchor = href.slice(hashIdx + 1);
    if (!KEBAB_ID_REGEX.test(targetDoc) || !KEBAB_ID_REGEX.test(targetAnchor)) {
      collector.addError(
        8,
        file,
        fieldPath,
        `Link interno malformado "${href}" (esperado "<docId>#<id>").`,
      );
      return;
    }
    const targetIds = docBlockIndex.get(targetDoc);
    if (!targetIds) {
      collector.addError(
        8,
        file,
        fieldPath,
        `Link interno "${href}" aponta para documento inexistente "${targetDoc}".`,
      );
      return;
    }
    if (!targetIds.has(targetAnchor)) {
      collector.addError(
        8,
        file,
        fieldPath,
        `Link interno "${href}" aponta para âncora inexistente "#${targetAnchor}" em "${targetDoc}".`,
      );
    }
    return;
  }

  // Apenas <docId>
  if (!KEBAB_ID_REGEX.test(href)) {
    collector.addError(
      8,
      file,
      fieldPath,
      `Destino de link inválido "${href}" (use "<docId>", "#<id>", "<docId>#<id>" ou URL http/https).`,
    );
    return;
  }

  if (!docBlockIndex.has(href)) {
    collector.addError(
      8,
      file,
      fieldPath,
      `Link interno "${href}" aponta para documento inexistente.`,
    );
  }
}

function inspectSubBlock(
  sub: SubBlock | ParagraphBlock,
  basePath: (string | number)[],
  file: string,
  bookDir: string,
  refKeys: Set<string> | null,
  inlineFields: InlineFieldEntry[],
  eqRefs: EqRefEntry[],
  collector: IssueCollector,
  bucket: WordBucket = 'visible',
): void {
  const pushInline = (text: string, subPath: (string | number)[]) => {
    inlineFields.push({ text, path: formatPath(subPath), bucket });
  };

  switch (sub.type) {
    case 'paragraph':
      pushInline(sub.text, [...basePath, 'text']);
      break;

    case 'list':
      sub.items.forEach((item, idx) => {
        if (item.title !== undefined) {
          pushInline(item.title, [...basePath, 'items', idx, 'title']);
        }
        pushInline(item.text, [...basePath, 'items', idx, 'text']);
      });
      break;

    case 'formula':
      validateKatexExpression(
        sub.latex,
        true,
        file,
        formatPath([...basePath, 'latex']),
        collector,
      );
      if (sub.intuition !== undefined) {
        pushInline(sub.intuition, [...basePath, 'intuition']);
      }
      sub.annotations?.forEach((ann, idx) => {
        validateKatexExpression(
          ann.symbol,
          false,
          file,
          formatPath([...basePath, 'annotations', idx, 'symbol']),
          collector,
        );
        pushInline(ann.meaning, [...basePath, 'annotations', idx, 'meaning']);
      });
      break;

    case 'codewalk':
      pushInline(sub.title, [...basePath, 'title']);
      sub.annotations?.forEach((ann, idx) => {
        pushInline(ann.note, [...basePath, 'annotations', idx, 'note']);
        if (ann.eq_ref !== undefined) {
          eqRefs.push({
            eqRef: ann.eq_ref,
            path: formatPath([...basePath, 'annotations', idx, 'eq_ref']),
          });
        }
      });
      break;

    case 'table':
      pushInline(sub.caption, [...basePath, 'caption']);
      sub.columns.forEach((col, idx) => {
        pushInline(col, [...basePath, 'columns', idx]);
      });
      sub.rows.forEach((row, rIdx) => {
        row.forEach((cell, cIdx) => {
          if (cell.length > 0) {
            pushInline(cell, [...basePath, 'rows', rIdx, cIdx]);
          }
        });
      });
      if (sub.source !== undefined) {
        pushInline(sub.source, [...basePath, 'source']);
      }
      break;

    case 'diagram':
      pushInline(sub.title, [...basePath, 'title']);
      if (sub.credit !== undefined) {
        pushInline(sub.credit, [...basePath, 'credit']);
      }
      pushInline(sub.caption, [...basePath, 'caption']);

      if (sub.alt.trim().length === 0) {
        collector.addError(
          10,
          file,
          formatPath([...basePath, 'alt']),
          'diagram.alt não pode ser vazio.',
        );
      }

      if (sub.engine === 'svg_asset') {
        checkPhysicalAsset(
          bookDir,
          sub.src,
          'assets/diagrams/',
          ['.svg'],
          file,
          formatPath([...basePath, 'src']),
          collector,
        );
        if (sub.src_dark !== undefined) {
          checkPhysicalAsset(
            bookDir,
            sub.src_dark,
            'assets/diagrams/',
            ['.svg'],
            file,
            formatPath([...basePath, 'src_dark']),
            collector,
          );
        }
      } else if (sub.engine === 'image_asset') {
        checkPhysicalAsset(
          bookDir,
          sub.src,
          'assets/images/',
          IMAGE_EXTENSIONS,
          file,
          formatPath([...basePath, 'src']),
          collector,
        );
        if (sub.src_dark !== undefined) {
          checkPhysicalAsset(
            bookDir,
            sub.src_dark,
            'assets/images/',
            IMAGE_EXTENSIONS,
            file,
            formatPath([...basePath, 'src_dark']),
            collector,
          );
        }
      } else if (sub.engine === 'react_component') {
        checkWidgetRegistration(
          sub.component,
          'diagram',
          sub.props,
          file,
          formatPath([...basePath, 'component']),
          formatPath([...basePath, 'props']),
          collector,
        );
      }
      break;

    case 'quote':
      pushInline(sub.text, [...basePath, 'text']);
      pushInline(sub.attribution, [...basePath, 'attribution']);
      if (sub.source_meta?.author !== undefined) {
        pushInline(sub.source_meta.author, [...basePath, 'source_meta', 'author']);
      }
      if (sub.source_meta?.context !== undefined) {
        pushInline(sub.source_meta.context, [...basePath, 'source_meta', 'context']);
      }
      if (sub.original_text !== undefined) {
        pushInline(sub.original_text, [...basePath, 'original_text']);
      }
      if (sub.sourcing_note !== undefined) {
        pushInline(sub.sourcing_note, [...basePath, 'sourcing_note']);
      }
      if (sub.cite !== undefined && refKeys !== null && !refKeys.has(sub.cite)) {
        collector.addError(
          7,
          file,
          formatPath([...basePath, 'cite']),
          `Citação "${sub.cite}" em quote.cite não existe em references.yaml.`,
        );
      }
      break;

    case 'figure':
      if (sub.title !== undefined) {
        pushInline(sub.title, [...basePath, 'title']);
      }
      if (sub.body !== undefined) {
        pushInline(sub.body, [...basePath, 'body']);
      }
      pushInline(sub.caption, [...basePath, 'caption']);
      if (sub.credit !== undefined) {
        pushInline(sub.credit, [...basePath, 'credit']);
      }
      sub.hotspots?.forEach((hs, hIdx) => {
        pushInline(hs.label, [...basePath, 'hotspots', hIdx, 'label']);
        pushInline(hs.note, [...basePath, 'hotspots', hIdx, 'note']);
      });
      if (sub.alt.trim().length === 0) {
        collector.addError(
          10,
          file,
          formatPath([...basePath, 'alt']),
          'figure.alt não pode ser vazio.',
        );
      }
      checkPhysicalAsset(
        bookDir,
        sub.src,
        'assets/',
        FIGURE_IMAGE_EXTENSIONS,
        file,
        formatPath([...basePath, 'src']),
        collector,
      );
      if (sub.src_dark !== undefined) {
        checkPhysicalAsset(
          bookDir,
          sub.src_dark,
          'assets/',
          FIGURE_IMAGE_EXTENSIONS,
          file,
          formatPath([...basePath, 'src_dark']),
          collector,
        );
      }
      break;

    case 'chart':
      pushInline(sub.title, [...basePath, 'title']);
      pushInline(sub.caption, [...basePath, 'caption']);
      if (sub.source !== undefined) {
        pushInline(sub.source, [...basePath, 'source']);
      }
      if (sub.alt.trim().length === 0) {
        collector.addError(
          10,
          file,
          formatPath([...basePath, 'alt']),
          'chart.alt não pode ser vazio.',
        );
      }
      break;
  }
}

function inspectNumericCheck(
  numericCheck: NumericCheck,
  basePath: (string | number)[],
  pushInline: (text: string, subPath: (string | number)[], bucket?: WordBucket) => void,
): void {
  numericCheck.traps?.forEach((trap, tIdx) => {
    pushInline(trap.feedback, [...basePath, 'traps', tIdx, 'feedback'], 'practice');
  });
}

function extractProseWordsCount(raw: string): number {
  const tokens = parseInlineText(raw);
  let count = 0;
  const walk = (list: readonly InlineToken[]): void => {
    for (const tok of list) {
      if (tok.type === 'text') {
        const words = tok.value.match(/[\p{L}]{2,}/gu);
        if (words) count += words.length;
      } else if (tok.type === 'bold' || tok.type === 'italic') {
        walk(tok.children);
      } else if (tok.type === 'link') {
        walk(tok.label);
      }
    }
  };
  walk(tokens);
  return count;
}

function normalizeExactHintText(raw: string): string {
  return stripInlineMarkup(raw)
    .normalize('NFC')
    .toLowerCase()
    .replace(/[\s\u00A0]+/g, ' ')
    .replace(/[.!?…]+$/g, '')
    .trim();
}

function isSubstantiveDuplicateCandidate(raw: string, normalized: string): boolean {
  if (normalized.length === 0) return false;
  const proseWords = extractProseWordsCount(raw);
  return proseWords >= 3 || (proseWords >= 2 && normalized.length >= 15);
}

function checkExerciseHintDuplication(
  block: Extract<Block, { type: 'exercise' }>,
  basePath: (string | number)[],
  file: string,
  collector: IssueCollector,
): void {
  const solution = block.solution;
  if (!solution) return;

  const normStrategy = normalizeExactHintText(solution.strategy);
  const strategyComparable = isSubstantiveDuplicateCandidate(
    solution.strategy,
    normStrategy,
  )
    ? normStrategy
    : null;

  const stepParagraphNorms = new Set<string>();
  for (const sub of solution.steps) {
    if (sub.type === 'paragraph') {
      const norm = normalizeExactHintText(sub.text);
      if (isSubstantiveDuplicateCandidate(sub.text, norm)) {
        stepParagraphNorms.add(norm);
      }
    }
  }

  if (strategyComparable === null && stepParagraphNorms.size === 0) {
    return;
  }

  const checkSubBlocksGroup = (
    subs: readonly SubBlock[],
    groupPath: (string | number)[],
  ): void => {
    const paragraphTexts: string[] = [];
    subs.forEach((sub, sIdx) => {
      if (sub.type !== 'paragraph') return;
      paragraphTexts.push(sub.text);
      const norm = normalizeExactHintText(sub.text);
      if (!isSubstantiveDuplicateCandidate(sub.text, norm)) return;

      const fieldPath = formatPath([...groupPath, sIdx, 'text']);
      if (strategyComparable !== null && norm === strategyComparable) {
        collector.addError(
          12,
          file,
          fieldPath,
          'Dica possui texto normalizado idêntico a exercise.solution.strategy; reescreva a dica como orientação progressiva sem copiar a solução.',
        );
      } else if (stepParagraphNorms.has(norm)) {
        collector.addError(
          12,
          file,
          fieldPath,
          'Dica possui texto normalizado idêntico a um parágrafo de exercise.solution.steps; reescreva a dica sem copiar a resolução.',
        );
      }
    });

    if (paragraphTexts.length > 1) {
      const joinedRaw = paragraphTexts.join(' ');
      const joinedNorm = normalizeExactHintText(joinedRaw);
      if (isSubstantiveDuplicateCandidate(joinedRaw, joinedNorm)) {
        const groupFieldPath = formatPath(groupPath);
        if (strategyComparable !== null && joinedNorm === strategyComparable) {
          collector.addError(
            12,
            file,
            groupFieldPath,
            'Dica possui texto normalizado idêntico a exercise.solution.strategy; reescreva a dica como orientação progressiva sem copiar a solução.',
          );
        } else if (stepParagraphNorms.has(joinedNorm)) {
          collector.addError(
            12,
            file,
            groupFieldPath,
            'Dica possui texto normalizado idêntico a um parágrafo de exercise.solution.steps; reescreva a dica sem copiar a resolução.',
          );
        }
      }
    }
  };

  if (block.hint) {
    checkSubBlocksGroup(block.hint, [...basePath, 'hint']);
  }
  block.hints?.forEach((layer, lIdx) => {
    checkSubBlocksGroup(layer.blocks, [...basePath, 'hints', lIdx, 'blocks']);
  });
}

function inspectTopLevelBlock(
  block: Block,
  idx: number,
  effectiveProfile: BookProfile,
  file: string,
  bookDir: string,
  refKeys: Set<string> | null,
  knownChapterIds: Set<string> | null,
  inlineFields: InlineFieldEntry[],
  eqRefs: EqRefEntry[],
  verifiedFileCache: Map<string, string>,
  collector: IssueCollector,
): void {
  const basePath: (string | number)[] = ['blocks', idx];
  const pushInline = (
    text: string,
    subPath: (string | number)[],
    bucket: WordBucket = 'visible',
  ) => {
    inlineFields.push({ text, path: formatPath(subPath), bucket });
  };

  switch (block.type) {
    case 'paragraph':
    case 'list':
    case 'formula':
    case 'codewalk':
    case 'table':
    case 'diagram':
    case 'quote':
    case 'figure':
    case 'chart':
      inspectSubBlock(
        block,
        basePath,
        file,
        bookDir,
        refKeys,
        inlineFields,
        eqRefs,
        collector,
        'visible',
      );
      break;

    case 'chapter_contract':
      if (block.context !== undefined) {
        pushInline(block.context, [...basePath, 'context']);
      }
      block.prerequisites.forEach((p, i) =>
        pushInline(p, [...basePath, 'prerequisites', i]),
      );
      block.objectives.forEach((o, i) =>
        pushInline(o, [...basePath, 'objectives', i]),
      );
      block.key_terms?.forEach((kt, i) => {
        pushInline(kt.term, [...basePath, 'key_terms', i, 'term']);
        pushInline(kt.role, [...basePath, 'key_terms', i, 'role']);
      });
      break;

    case 'heading':
      pushInline(block.text, [...basePath, 'text']);
      break;

    case 'divider':
      break;

    case 'callout': {
      pushInline(block.title, [...basePath, 'title']);
      block.blocks.forEach((sub, sIdx) =>
        inspectSubBlock(
          sub,
          [...basePath, 'blocks', sIdx],
          file,
          bookDir,
          refKeys,
          inlineFields,
          eqRefs,
          collector,
          'visible',
        ),
      );
      if (block.proof?.idea !== undefined) {
        pushInline(block.proof.idea, [...basePath, 'proof', 'idea'], 'visible');
      }
      const isProofCollapsed =
        block.proof !== undefined
          ? (block.proof.collapsible ?? effectiveProfile !== 'academico')
          : false;
      const proofBlocksBucket: WordBucket = isProofCollapsed
        ? 'practice'
        : 'visible';
      block.proof?.blocks.forEach((sub, sIdx) =>
        inspectSubBlock(
          sub,
          [...basePath, 'proof', 'blocks', sIdx],
          file,
          bookDir,
          refKeys,
          inlineFields,
          eqRefs,
          collector,
          proofBlocksBucket,
        ),
      );
      break;
    }

    case 'worked_example':
      pushInline(block.title, [...basePath, 'title']);
      pushInline(block.setup, [...basePath, 'setup']);
      block.steps.forEach((step, sIdx) => {
        pushInline(step.text, [...basePath, 'steps', sIdx, 'text']);
        if (step.prompt !== undefined) {
          pushInline(step.prompt, [...basePath, 'steps', sIdx, 'prompt']);
        }
        if (step.formula !== undefined) {
          validateKatexExpression(
            step.formula,
            true,
            file,
            formatPath([...basePath, 'steps', sIdx, 'formula']),
            collector,
          );
        }
        step.blocks?.forEach((sub, subIdx) =>
          inspectSubBlock(
            sub,
            [...basePath, 'steps', sIdx, 'blocks', subIdx],
            file,
            bookDir,
            refKeys,
            inlineFields,
            eqRefs,
            collector,
            'visible',
          ),
        );
      });
      if (block.takeaway !== undefined) {
        pushInline(block.takeaway, [...basePath, 'takeaway']);
      }
      if (block.verified_by !== undefined) {
        validateVerifiedBy(
          block.verified_by,
          bookDir,
          file,
          formatPath([...basePath, 'verified_by']),
          verifiedFileCache,
          collector,
        );
      }
      break;

    case 'checkpoint':
      pushInline(block.title, [...basePath, 'title']);
      pushInline(block.prompt, [...basePath, 'prompt']);
      block.answer.forEach((sub, sIdx) =>
        inspectSubBlock(
          sub,
          [...basePath, 'answer', sIdx],
          file,
          bookDir,
          refKeys,
          inlineFields,
          eqRefs,
          collector,
          'practice',
        ),
      );
      if (block.numeric_check) {
        inspectNumericCheck(
          block.numeric_check,
          [...basePath, 'numeric_check'],
          pushInline,
        );
      }
      if (block.verified_by !== undefined) {
        validateVerifiedBy(
          block.verified_by,
          bookDir,
          file,
          formatPath([...basePath, 'verified_by']),
          verifiedFileCache,
          collector,
          block.numeric_check !== undefined,
        );
      }
      break;

    case 'interactive_lab':
      pushInline(block.title, [...basePath, 'title']);
      pushInline(block.predict_prompt, [...basePath, 'predict_prompt']);
      if (block.instructions !== undefined) {
        pushInline(block.instructions, [...basePath, 'instructions']);
      }
      if (block.fallback_summary.trim().length === 0) {
        collector.addError(
          10,
          file,
          formatPath([...basePath, 'fallback_summary']),
          'interactive_lab.fallback_summary não pode ser vazio.',
        );
      }
      checkWidgetRegistration(
        block.widget,
        'interactive_lab',
        block.props,
        file,
        formatPath([...basePath, 'widget']),
        formatPath([...basePath, 'props']),
        collector,
      );
      break;

    case 'animation':
      pushInline(block.title, [...basePath, 'title']);
      pushInline(block.caption, [...basePath, 'caption']);
      block.steps?.forEach((step, sIdx) => {
        pushInline(step.note, [...basePath, 'steps', sIdx, 'note']);
      });
      if (block.alt.trim().length === 0) {
        collector.addError(
          10,
          file,
          formatPath([...basePath, 'alt']),
          'animation.alt não pode ser vazio.',
        );
      }

      if (block.engine === 'manim_video') {
        checkPhysicalAsset(
          bookDir,
          block.src,
          'assets/animations/',
          VIDEO_EXTENSIONS,
          file,
          formatPath([...basePath, 'src']),
          collector,
        );
        if (block.src_dark !== undefined) {
          checkPhysicalAsset(
            bookDir,
            block.src_dark,
            'assets/animations/',
            VIDEO_EXTENSIONS,
            file,
            formatPath([...basePath, 'src_dark']),
            collector,
          );
        }
        checkPhysicalAsset(
          bookDir,
          block.poster,
          'assets/animations/',
          IMAGE_EXTENSIONS,
          file,
          formatPath([...basePath, 'poster']),
          collector,
        );
        if (block.poster_dark !== undefined) {
          checkPhysicalAsset(
            bookDir,
            block.poster_dark,
            'assets/animations/',
            IMAGE_EXTENSIONS,
            file,
            formatPath([...basePath, 'poster_dark']),
            collector,
          );
        }
      } else {
        checkWidgetRegistration(
          block.component,
          'animation',
          block.props,
          file,
          formatPath([...basePath, 'component']),
          formatPath([...basePath, 'props']),
          collector,
        );
        if (block.poster !== undefined) {
          checkPhysicalAsset(
            bookDir,
            block.poster,
            'assets/animations/',
            IMAGE_EXTENSIONS,
            file,
            formatPath([...basePath, 'poster']),
            collector,
          );
        }
        if (block.poster_dark !== undefined) {
          checkPhysicalAsset(
            bookDir,
            block.poster_dark,
            'assets/animations/',
            IMAGE_EXTENSIONS,
            file,
            formatPath([...basePath, 'poster_dark']),
            collector,
          );
        }
      }
      break;

    case 'exercise':
      pushInline(block.title, [...basePath, 'title'], 'practice');
      block.prompt.forEach((sub, sIdx) =>
        inspectSubBlock(
          sub,
          [...basePath, 'prompt', sIdx],
          file,
          bookDir,
          refKeys,
          inlineFields,
          eqRefs,
          collector,
          'practice',
        ),
      );
      block.hint?.forEach((sub, sIdx) =>
        inspectSubBlock(
          sub,
          [...basePath, 'hint', sIdx],
          file,
          bookDir,
          refKeys,
          inlineFields,
          eqRefs,
          collector,
          'practice',
        ),
      );
      block.hints?.forEach((layer, lIdx) =>
        layer.blocks.forEach((sub, sIdx) =>
          inspectSubBlock(
            sub,
            [...basePath, 'hints', lIdx, 'blocks', sIdx],
            file,
            bookDir,
            refKeys,
            inlineFields,
            eqRefs,
            collector,
            'practice',
          ),
        ),
      );
      if (block.source_chapters && knownChapterIds !== null) {
        block.source_chapters.forEach((chapId, cIdx) => {
          if (!knownChapterIds.has(chapId)) {
            collector.addError(
              2,
              file,
              formatPath([...basePath, 'source_chapters', cIdx]),
              `Capítulo "${chapId}" em exercise.source_chapters não corresponde a nenhum capítulo declarado em chapters/ deste livro.`,
            );
          }
        });
      }
      if (block.numeric_check) {
        inspectNumericCheck(
          block.numeric_check,
          [...basePath, 'numeric_check'],
          pushInline,
        );
      }
      if (block.solution) {
        if (block.solution.verdict !== undefined) {
          pushInline(
            block.solution.verdict,
            [...basePath, 'solution', 'verdict'],
            'practice',
          );
        }
        pushInline(
          block.solution.strategy,
          [...basePath, 'solution', 'strategy'],
          'practice',
        );
        block.solution.steps.forEach((sub, sIdx) =>
          inspectSubBlock(
            sub,
            [...basePath, 'solution', 'steps', sIdx],
            file,
            bookDir,
            refKeys,
            inlineFields,
            eqRefs,
            collector,
            'practice',
          ),
        );
        block.solution.audit_points?.forEach((pt, pIdx) => {
          pushInline(
            pt,
            [...basePath, 'solution', 'audit_points', pIdx],
            'practice',
          );
        });
        if (block.solution.common_pitfall !== undefined) {
          pushInline(
            block.solution.common_pitfall,
            [...basePath, 'solution', 'common_pitfall'],
            'practice',
          );
        }
        if (block.solution.alternative_approach !== undefined) {
          pushInline(
            block.solution.alternative_approach.title,
            [...basePath, 'solution', 'alternative_approach', 'title'],
            'practice',
          );
          block.solution.alternative_approach.steps.forEach((sub, sIdx) =>
            inspectSubBlock(
              sub,
              [...basePath, 'solution', 'alternative_approach', 'steps', sIdx],
              file,
              bookDir,
              refKeys,
              inlineFields,
              eqRefs,
              collector,
              'practice',
            ),
          );
        }
        if (block.solution.sanity_check !== undefined) {
          pushInline(
            block.solution.sanity_check,
            [...basePath, 'solution', 'sanity_check'],
            'practice',
          );
        }
        if (block.solution.insight !== undefined) {
          pushInline(
            block.solution.insight,
            [...basePath, 'solution', 'insight'],
            'practice',
          );
        }
        if (block.solution.verified_by !== undefined) {
          validateVerifiedBy(
            block.solution.verified_by,
            bookDir,
            file,
            formatPath([...basePath, 'solution', 'verified_by']),
            verifiedFileCache,
            collector,
            block.numeric_check !== undefined,
          );
        }

        // Regra 12: Hard Gate determinístico anti-duplicação de dica vs. solução
        checkExerciseHintDuplication(block, basePath, file, collector);

        // Regra 12: sanity_check e insight obrigatórios em pratico/academico exceto guiding, warmup ou difficulty 1
        const isExemptFromSanityInsight =
          block.level === 'guiding' ||
          block.level === 'warmup' ||
          block.difficulty === 1;
        if (
          (effectiveProfile === 'pratico' || effectiveProfile === 'academico') &&
          !isExemptFromSanityInsight
        ) {
          const targetDesc = block.level
            ? ` para level "${block.level}"`
            : block.difficulty !== undefined
              ? ` para difficulty ${block.difficulty}`
              : block.archetype
                ? ` para archetype "${block.archetype}"`
                : '';
          if (!block.solution.sanity_check) {
            collector.addError(
              12,
              file,
              formatPath([...basePath, 'solution', 'sanity_check']),
              `exercise.solution.sanity_check é obrigatório no perfil efetivo "${effectiveProfile}"${targetDesc}.`,
            );
          }
          if (!block.solution.insight) {
            collector.addError(
              12,
              file,
              formatPath([...basePath, 'solution', 'insight']),
              `exercise.solution.insight é obrigatório no perfil efetivo "${effectiveProfile}"${targetDesc}.`,
            );
          }
        }
      }
      break;

    case 'references':
      block.items?.forEach((item, iIdx) => {
        if (refKeys !== null && !refKeys.has(item.cite)) {
          collector.addError(
            7,
            file,
            formatPath([...basePath, 'items', iIdx, 'cite']),
            `Citação "${item.cite}" em references.items[${iIdx}].cite não existe em references.yaml.`,
          );
        }
        if (item.context !== undefined) {
          pushInline(item.context, [...basePath, 'items', iIdx, 'context']);
        }
      });
      break;

    case 'gallery':
      if (block.title !== undefined) {
        pushInline(block.title, [...basePath, 'title']);
      }
      if (block.caption !== undefined) {
        pushInline(block.caption, [...basePath, 'caption']);
      }
      block.items.forEach((item, iIdx) => {
        if (item.label !== undefined) {
          pushInline(item.label, [...basePath, 'items', iIdx, 'label']);
        }
        pushInline(item.caption, [...basePath, 'items', iIdx, 'caption']);
        if (item.credit !== undefined) {
          pushInline(item.credit, [...basePath, 'items', iIdx, 'credit']);
        }
        if (item.alt.trim().length === 0) {
          collector.addError(
            10,
            file,
            formatPath([...basePath, 'items', iIdx, 'alt']),
            `gallery.items[${iIdx}].alt não pode ser vazio.`,
          );
        }
        checkPhysicalAsset(
          bookDir,
          item.src,
          'assets/',
          FIGURE_IMAGE_EXTENSIONS,
          file,
          formatPath([...basePath, 'items', iIdx, 'src']),
          collector,
        );
        if (item.src_dark !== undefined) {
          checkPhysicalAsset(
            bookDir,
            item.src_dark,
            'assets/',
            FIGURE_IMAGE_EXTENSIONS,
            file,
            formatPath([...basePath, 'items', iIdx, 'src_dark']),
            collector,
          );
        }
      });
      break;

    case 'timeline':
      if (block.title !== undefined) {
        pushInline(block.title, [...basePath, 'title']);
      }
      if (block.caption !== undefined) {
        pushInline(block.caption, [...basePath, 'caption']);
      }
      block.events.forEach((ev, eIdx) => {
        pushInline(ev.title, [...basePath, 'events', eIdx, 'title']);
        pushInline(ev.summary, [...basePath, 'events', eIdx, 'summary']);
        if (ev.details !== undefined) {
          pushInline(ev.details, [...basePath, 'events', eIdx, 'details']);
        }
        if (ev.cite !== undefined && refKeys !== null && !refKeys.has(ev.cite)) {
          collector.addError(
            7,
            file,
            formatPath([...basePath, 'events', eIdx, 'cite']),
            `Citação "${ev.cite}" em timeline.events[${eIdx}].cite não existe em references.yaml.`,
          );
        }
      });
      break;
  }
}

function listYamlBasenames(dirPath: string): string[] {
  if (!fs.existsSync(dirPath) || !fs.statSync(dirPath).isDirectory()) {
    return [];
  }
  return fs
    .readdirSync(dirPath)
    .filter((name) => name.endsWith('.yaml') || name.endsWith('.yml'))
    .sort()
    .map((name) => name.replace(/\.ya?ml$/i, ''));
}

function checkCatalogConsistency(
  book: BookMeta,
  catalogPath: string,
  collector: IssueCollector,
): void {
  if (book.slug.startsWith('_')) {
    return;
  }
  if (!fs.existsSync(catalogPath)) {
    collector.addWarning(
      2,
      'CATALOG.md',
      '(arquivo)',
      `CATALOG.md não encontrado em "${catalogPath}" para conferência de consistência.`,
    );
    return;
  }

  const content = fs.readFileSync(catalogPath, 'utf8');
  const lines = content.split(/\r?\n/);
  const matchingRowIdx = lines.findIndex(
    (line) =>
      line.trim().startsWith('|') &&
      (line.includes(`\`${book.slug}\``) ||
        line.includes(`books/${book.slug}/book.yaml`)),
  );

  if (matchingRowIdx === -1) {
    collector.addWarning(
      2,
      'CATALOG.md',
      book.slug,
      `Livro "${book.slug}" não encontrado na tabela de CATALOG.md.`,
    );
    return;
  }

  const parseTableRow = (row: string): string[] =>
    row
      .trim()
      .split('|')
      .slice(1, -1)
      .map((c) => c.trim());

  const normalizeHeader = (header: string): string =>
    header
      .replace(/[*_`]/g, '')
      .normalize('NFD')
      .replace(/[\u0300-\u036f]/g, '')
      .trim()
      .toLowerCase();

  // Localiza dinamicamente o cabeçalho da tabela Markdown que contém a linha do livro
  let tableStartIdx = matchingRowIdx;
  while (tableStartIdx > 0 && lines[tableStartIdx - 1]?.trim().startsWith('|')) {
    tableStartIdx -= 1;
  }
  const headerCells = parseTableRow(lines[tableStartIdx] ?? '');
  const cells = parseTableRow(lines[matchingRowIdx] ?? '');

  const statusColIdx = headerCells.findIndex(
    (h) => normalizeHeader(h) === 'status',
  );
  if (statusColIdx === -1) {
    collector.addWarning(
      2,
      'CATALOG.md',
      `${book.slug}.status`,
      'Coluna "Status" não encontrada no cabeçalho da tabela de CATALOG.md.',
    );
  } else {
    const statusCell = cells[statusColIdx] ?? '';
    if (!statusCell.includes(book.status)) {
      collector.addWarning(
        2,
        'CATALOG.md',
        `${book.slug}.status`,
        `Status divergente entre book.yaml ("${book.status}") e CATALOG.md ("${statusCell || 'vazio'}").`,
      );
    }
  }

  const versionColIdx = headerCells.findIndex((h) => {
    const norm = normalizeHeader(h);
    return norm === 'versao' || norm === 'version';
  });
  if (versionColIdx !== -1) {
    const versionCell = cells[versionColIdx] ?? '';
    if (!versionCell.includes(book.version)) {
      collector.addWarning(
        2,
        'CATALOG.md',
        `${book.slug}.version`,
        `Versão divergente entre book.yaml ("${book.version}") e CATALOG.md ("${versionCell || 'vazio'}").`,
      );
    }
  }
}

// ============================================================================
// Função Programática Principal: validateBook
// ============================================================================

export function validateBook(
  bookDir: string,
  opts: ValidateBookOptions = {},
): ValidationResult {
  const resolvedBookDir = path.resolve(bookDir);
  const folderSlug = path.basename(resolvedBookDir);
  const collector = createIssueCollector();

  const stats: ValidationStats = {
    slug: folderSlug,
    chapters: 0,
    appendices: 0,
    practice: 0,
    totalBlocks: 0,
    totalWords: 0,
    visibleWords: 0,
    practiceWords: 0,
    readingTimeByDoc: {},
  };

  if (!fs.existsSync(resolvedBookDir) || !fs.statSync(resolvedBookDir).isDirectory()) {
    collector.addError(
      1,
      folderSlug,
      '(diretório)',
      `Diretório do livro não encontrado: "${resolvedBookDir}".`,
    );
    return {
      ok: false,
      slug: folderSlug,
      bookDir: resolvedBookDir,
      errors: collector.errors,
      warnings: collector.warnings,
      stats,
    };
  }

  // 1. Parse + Zod strict de book.yaml
  let bookMeta: BookMeta | null = null;
  const bookYamlParsed = readAndParseYaml(
    path.join(resolvedBookDir, 'book.yaml'),
    'book.yaml',
    collector,
  );
  if (bookYamlParsed.ok) {
    const parsed = parseBookMeta(bookYamlParsed.data);
    if (!parsed.success) {
      reportZodError(parsed.error, 'book.yaml', collector);
    } else {
      const meta = parsed.data;
      bookMeta = meta;
      stats.slug = meta.slug;
      if (meta.slug !== folderSlug) {
        collector.addError(
          2,
          'book.yaml',
          'slug',
          `book.yaml slug ("${meta.slug}") deve coincidir exatamente com o nome da pasta ("${folderSlug}").`,
        );
      }

      // Regra 8: validar cover_svg e/ou cover_image fisicamente
      if (meta.theme.cover_svg) {
        checkPhysicalAsset(
          resolvedBookDir,
          meta.theme.cover_svg,
          'assets/',
          ['.svg'],
          'book.yaml',
          'theme.cover_svg',
          collector,
        );
      }
      if (meta.theme.cover_image) {
        checkPhysicalAsset(
          resolvedBookDir,
          meta.theme.cover_image,
          'assets/',
          ['.png', '.webp', '.jpg', '.jpeg'],
          'book.yaml',
          'theme.cover_image',
          collector,
        );
      }

      // Regra 2 (opcional): validar referência de coletânea em books/collections.yaml
      if (meta.collection) {
        const collectionsPath = path.join(
          path.dirname(resolvedBookDir),
          'collections.yaml',
        );
        if (!fs.existsSync(collectionsPath)) {
          collector.addError(
            2,
            'book.yaml',
            'collection',
            `Coletânea "${meta.collection}" referenciada, mas books/collections.yaml não existe.`,
          );
        } else {
          const parsedCols = readAndParseYaml(
            collectionsPath,
            '../collections.yaml',
            collector,
          );
          if (parsedCols.ok) {
            const validatedCols = CollectionsFileSchema.safeParse(
              parsedCols.data,
            );
            if (!validatedCols.success) {
              reportZodError(
                validatedCols.error,
                '../collections.yaml',
                collector,
              );
            } else {
              const colExists = validatedCols.data.collections.some(
                (c) => c.slug === meta.collection,
              );
              if (!colExists) {
                collector.addError(
                  2,
                  'book.yaml',
                  'collection',
                  `Coletânea "${meta.collection}" não encontrada em books/collections.yaml.`,
                );
              }
            }
          }
        }
      }
    }
  }

  // 2. Parse + Zod strict de references.yaml
  let refsFile: ReferencesFile | null = null;
  let refKeys: Set<string> | null = null;
  const refsYamlParsed = readAndParseYaml(
    path.join(resolvedBookDir, 'references.yaml'),
    'references.yaml',
    collector,
  );
  if (refsYamlParsed.ok) {
    const parsed = ReferencesFileSchema.safeParse(refsYamlParsed.data);
    if (!parsed.success) {
      reportZodError(parsed.error, 'references.yaml', collector);
    } else {
      refsFile = parsed.data;
      refKeys = new Set(refsFile.references.map((r) => r.id));
    }
  }

  // 3. Regra 2: Integridade referencial de book.yaml (partes, capítulos, apêndices, prática, problem_sets, órfãos)
  const chapterIdsToLoad: string[] = [];
  const appendixIdsToLoad: string[] = [];
  const practiceIdsToLoad: string[] = [];
  const seenChapterIds = new Set<string>();
  const seenAppendixIds = new Set<string>();
  const seenPartPracticeIds = new Set<string>();
  const seenProblemSetIds = new Set<string>();
  const seenPracticeIds = new Set<string>();
  const seenPartIds = new Set<string>();

  if (bookMeta) {
    bookMeta.parts.forEach((part, pIdx) => {
      if (seenPartIds.has(part.id)) {
        collector.addError(
          2,
          'book.yaml',
          `parts[${pIdx}].id`,
          `ID de parte duplicado em book.yaml: "${part.id}".`,
        );
      }
      seenPartIds.add(part.id);

      part.chapters.forEach((chapId, cIdx) => {
        if (RESERVED_DOC_IDS.has(chapId)) {
          collector.addError(
            4,
            'book.yaml',
            `parts[${pIdx}].chapters[${cIdx}]`,
            `ID reservado pela plataforma: "${chapId}" não pode ser usado como identificador de capítulo.`,
          );
        }
        if (seenChapterIds.has(chapId)) {
          collector.addError(
            2,
            'book.yaml',
            `parts[${pIdx}].chapters[${cIdx}]`,
            `Capítulo "${chapId}" aparece duplicado em book.yaml.`,
          );
          return;
        }
        seenChapterIds.add(chapId);
        chapterIdsToLoad.push(chapId);
      });

      if (part.practice !== undefined) {
        if (RESERVED_DOC_IDS.has(part.practice)) {
          collector.addError(
            4,
            'book.yaml',
            `parts[${pIdx}].practice`,
            `ID reservado pela plataforma: "${part.practice}" não pode ser usado como identificador de caderno de prática.`,
          );
        }
        if (seenPartPracticeIds.has(part.practice)) {
          collector.addError(
            2,
            'book.yaml',
            `parts[${pIdx}].practice`,
            `Caderno de prática "${part.practice}" aparece duplicado entre partes em book.yaml.`,
          );
        } else {
          seenPartPracticeIds.add(part.practice);
          seenPracticeIds.add(part.practice);
          practiceIdsToLoad.push(part.practice);
        }
      }
    });

    (bookMeta.problem_sets ?? []).forEach((psId, psIdx) => {
      if (RESERVED_DOC_IDS.has(psId)) {
        collector.addError(
          4,
          'book.yaml',
          `problem_sets[${psIdx}]`,
          `ID reservado pela plataforma: "${psId}" não pode ser usado como identificador de lista de problemas.`,
        );
      }
      if (seenProblemSetIds.has(psId)) {
        collector.addError(
          2,
          'book.yaml',
          `problem_sets[${psIdx}]`,
          `Lista de problemas "${psId}" aparece duplicada em book.yaml problem_sets[].`,
        );
        return;
      }
      seenProblemSetIds.add(psId);
      if (seenPartPracticeIds.has(psId)) {
        collector.addError(
          2,
          'book.yaml',
          `problem_sets[${psIdx}]`,
          `Lista de problemas "${psId}" em book.yaml problem_sets[] sobrepõe-se a parts[].practice.`,
        );
        return;
      }
      seenPracticeIds.add(psId);
      practiceIdsToLoad.push(psId);
    });

    (bookMeta.appendices ?? []).forEach((appId, aIdx) => {
      if (RESERVED_DOC_IDS.has(appId)) {
        collector.addError(
          4,
          'book.yaml',
          `appendices[${aIdx}]`,
          `ID reservado pela plataforma: "${appId}" não pode ser usado como identificador de apêndice.`,
        );
      }
      if (seenAppendixIds.has(appId)) {
        collector.addError(
          2,
          'book.yaml',
          `appendices[${aIdx}]`,
          `Apêndice "${appId}" aparece duplicado em book.yaml.`,
        );
        return;
      }
      seenAppendixIds.add(appId);
      appendixIdsToLoad.push(appId);
    });

    // Regra 4: não permitir colisão de ID entre chapters/, appendices/ e practice/ (parts[].practice + problem_sets[])
    for (const appId of seenAppendixIds) {
      if (seenChapterIds.has(appId)) {
        collector.addError(
          4,
          'book.yaml',
          'appendices',
          `Colisão de ID entre apêndice e capítulo em book.yaml: "${appId}".`,
        );
      }
    }
    bookMeta.parts.forEach((part, pIdx) => {
      if (
        part.practice !== undefined &&
        (seenChapterIds.has(part.practice) || seenAppendixIds.has(part.practice))
      ) {
        collector.addError(
          4,
          'book.yaml',
          `parts[${pIdx}].practice`,
          `Colisão de ID: caderno de prática "${part.practice}" já está em uso por um capítulo ou apêndice.`,
        );
      }
    });
    (bookMeta.problem_sets ?? []).forEach((psId, psIdx) => {
      if (seenChapterIds.has(psId) || seenAppendixIds.has(psId)) {
        collector.addError(
          4,
          'book.yaml',
          `problem_sets[${psIdx}]`,
          `Colisão de ID: lista de problemas "${psId}" já está em uso por um capítulo ou apêndice.`,
        );
      }
    });

    // Órfãos em chapters/
    const physicalChapters = listYamlBasenames(
      path.join(resolvedBookDir, 'chapters'),
    );
    for (const fileId of physicalChapters) {
      if (!seenChapterIds.has(fileId)) {
        collector.addError(
          2,
          `chapters/${fileId}.yaml`,
          '(arquivo)',
          `Capítulo órfão encontrado em chapters/${fileId}.yaml (não referenciado em book.yaml parts[].chapters).`,
        );
      }
    }

    // Órfãos em appendices/
    const physicalAppendices = listYamlBasenames(
      path.join(resolvedBookDir, 'appendices'),
    );
    for (const fileId of physicalAppendices) {
      if (!seenAppendixIds.has(fileId)) {
        collector.addError(
          2,
          `appendices/${fileId}.yaml`,
          '(arquivo)',
          `Apêndice órfão encontrado em appendices/${fileId}.yaml (não referenciado em book.yaml appendices[]).`,
        );
      }
    }

    // Órfãos em practice/
    const physicalPractice = listYamlBasenames(
      path.join(resolvedBookDir, 'practice'),
    );
    for (const fileId of physicalPractice) {
      if (!seenPracticeIds.has(fileId)) {
        collector.addError(
          2,
          `practice/${fileId}.yaml`,
          '(arquivo)',
          `Caderno de prática órfão encontrado em practice/${fileId}.yaml (não referenciado em book.yaml parts[].practice ou problem_sets[]).`,
        );
      }
    }

    // Conferência de CATALOG.md (opcional)
    if (opts.checkCatalog) {
      const repoRoot = opts.repoRoot ?? DEFAULT_REPO_ROOT;
      const catalogPath = opts.catalogPath ?? path.join(repoRoot, 'CATALOG.md');
      checkCatalogConsistency(bookMeta, catalogPath, collector);
    }
  }

  // 4. Carregar e validar cada capítulo, apêndice e caderno de prática
  const loadedDocs: LoadedDoc[] = [];
  const docBlockIndex = new Map<string, Set<string>>();
  const seenDocIds = new Set<string>();
  const verifiedFileCache = new Map<string, string>();
  const knownChapterIds = bookMeta ? seenChapterIds : null;

  const loadDocument = (
    expectedId: string,
    expectedKind: ChapterKind,
    folder: 'chapters' | 'appendices' | 'practice',
  ): void => {
    const relFile = `${folder}/${expectedId}.yaml`;
    const absPath = path.join(resolvedBookDir, relFile);
    const parsedYaml = readAndParseYaml(absPath, relFile, collector);
    if (!parsedYaml.ok) return;

    const parsedDoc = ChapterDocumentSchema.safeParse(parsedYaml.data);
    if (!parsedDoc.success) {
      reportZodError(parsedDoc.error, relFile, collector);
      return;
    }

    const doc = parsedDoc.data;

    if (doc.id !== expectedId) {
      collector.addError(
        2,
        relFile,
        'id',
        `O campo id ("${doc.id}") não coincide com o nome do arquivo ("${expectedId}").`,
      );
    }

    if (doc.kind !== expectedKind) {
      collector.addError(
        2,
        relFile,
        'kind',
        `Documento em "${folder}/" deve ter kind "${expectedKind}" (recebido "${doc.kind}").`,
      );
    }

    // Regra 4: IDs reservados pela plataforma e unicidade global no livro
    if (RESERVED_DOC_IDS.has(doc.id)) {
      collector.addError(
        4,
        relFile,
        'id',
        `ID reservado pela plataforma: "${doc.id}" não pode ser usado como identificador de documento.`,
      );
    }
    if (seenDocIds.has(doc.id)) {
      collector.addError(
        4,
        relFile,
        'id',
        `docId "${doc.id}" duplicado no livro.`,
      );
    }
    seenDocIds.add(doc.id);

    // Regra 2: covers_chapters deve referenciar capítulos reais do livro
    if (doc.covers_chapters && knownChapterIds !== null) {
      doc.covers_chapters.forEach((chapId, cIdx) => {
        if (!knownChapterIds.has(chapId)) {
          collector.addError(
            2,
            relFile,
            `covers_chapters[${cIdx}]`,
            `Capítulo "${chapId}" em covers_chapters não corresponde a nenhum capítulo declarado em chapters/ deste livro.`,
          );
        }
      });
    }

    // Regra 2: livro revisado/publicado exige todos os capítulos/apêndices em status revisado
    if (
      bookMeta &&
      (bookMeta.status === 'revisado' || bookMeta.status === 'publicado') &&
      doc.status !== 'revisado'
    ) {
      collector.addError(
        2,
        relFile,
        'status',
        `Livro com status "${bookMeta.status}" exige todos os documentos em status "revisado" (encontrado "${doc.status}").`,
      );
    }

    // Regra 3: no máximo 1 chapter_contract; em kind: 'chapter', pode vir após gancho de abertura desde que antes do primeiro heading
    const contractIndices: number[] = [];
    doc.blocks.forEach((blk, bIdx) => {
      if (blk.type === 'chapter_contract') {
        contractIndices.push(bIdx);
      }
    });
    if (contractIndices.length > 1) {
      for (const extraIdx of contractIndices.slice(1)) {
        collector.addError(
          3,
          relFile,
          `blocks[${extraIdx}]`,
          'Permitido no máximo 1 bloco chapter_contract por documento.',
        );
      }
    }
    if (doc.kind === 'chapter' && contractIndices.length > 0) {
      const firstContractIdx = contractIndices[0]!;
      const firstHeadingIdx = doc.blocks.findIndex(
        (blk) => blk.type === 'heading',
      );
      if (firstHeadingIdx !== -1 && firstContractIdx > firstHeadingIdx) {
        collector.addError(
          3,
          relFile,
          `blocks[${firstContractIdx}]`,
          'O bloco chapter_contract deve aparecer antes do primeiro heading do capítulo.',
        );
      }
    }

    const blockIds = collectBlockIdsFromDoc(doc);
    const inlineFields: InlineFieldEntry[] = [
      { text: doc.title, path: 'title', bucket: 'visible' },
      { text: doc.summary, path: 'summary', bucket: 'visible' },
    ];
    const eqRefs: EqRefEntry[] = [];

    const effectiveProfile: BookProfile =
      doc.profile_override ?? bookMeta?.profile ?? 'introdutorio';

    doc.blocks.forEach((block, bIdx) => {
      inspectTopLevelBlock(
        block,
        bIdx,
        effectiveProfile,
        relFile,
        resolvedBookDir,
        refKeys,
        knownChapterIds,
        inlineFields,
        eqRefs,
        verifiedFileCache,
        collector,
      );
    });

    // Regra 6 (KaTeX inline) e Regra 7 (Citações inline) em todos os InlineText do documento
    let docVisibleWords = 0;
    let docPracticeWords = 0;
    for (const entry of inlineFields) {
      const words = countWords(entry.text);
      if (entry.bucket === 'practice') {
        docPracticeWords += words;
      } else {
        docVisibleWords += words;
      }

      for (const latex of extractInlineMath(entry.text)) {
        validateKatexExpression(latex, false, relFile, entry.path, collector);
      }

      if (refKeys !== null) {
        for (const citeKey of extractCitations(entry.text)) {
          if (!refKeys.has(citeKey)) {
            collector.addError(
              7,
              relFile,
              entry.path,
              `Citação "[@${citeKey}]" não existe em references.yaml.`,
            );
          }
        }
      }
    }

    const docWords = docVisibleWords + docPracticeWords;

    // Regra 11: estimativa de reading_time_min usando visibleWords (palavras visíveis / 200)
    const rawVisibleMinutes = Math.max(1, docVisibleWords / 200);
    const rawTotalMinutes = Math.max(1, docWords / 200);
    const estimatedMin = Math.max(1, Math.round(docVisibleWords / 200));

    const declaredMin =
      doc.kind === 'practice'
        ? (doc.practice_time_min ?? doc.reading_time_min)
        : doc.reading_time_min;

    stats.readingTimeByDoc[doc.id] = {
      words: docWords,
      visibleWords: docVisibleWords,
      practiceWords: docPracticeWords,
      estimatedMin,
      ...(declaredMin !== undefined ? { declaredMin } : {}),
    };
    stats.totalWords += docWords;
    stats.visibleWords += docVisibleWords;
    stats.practiceWords += docPracticeWords;
    stats.totalBlocks += doc.blocks.length;
    if (expectedKind === 'chapter') {
      stats.chapters += 1;
    } else if (expectedKind === 'appendix') {
      stats.appendices += 1;
    } else {
      stats.practice += 1;
    }

    if (doc.kind === 'practice') {
      if (doc.practice_time_min === undefined) {
        collector.addWarning(
          11,
          relFile,
          'practice_time_min',
          'Caderno de prática sem practice_time_min declarado (recomenda-se informar o tempo estimado de prática em minutos).',
        );
      }
    } else if (doc.reading_time_min !== undefined) {
      const divVisible =
        Math.abs(doc.reading_time_min - rawVisibleMinutes) / rawVisibleMinutes;
      const divTotal =
        Math.abs(doc.reading_time_min - rawTotalMinutes) / rawTotalMinutes;
      if (divVisible > 0.35 && divTotal > 0.35) {
        collector.addWarning(
          11,
          relFile,
          'reading_time_min',
          `reading_time_min informado (${doc.reading_time_min} min) diverge mais de 35% da estimativa (${estimatedMin} min, ${docVisibleWords} palavras visíveis / ${docWords} totais).`,
        );
      }
    }

    if (doc.kind === 'chapter' && estimatedMin > 18) {
      collector.addWarning(
        11,
        relFile,
        'reading_time_min',
        `Capítulo atômico estimado em ${estimatedMin} min (${docVisibleWords} palavras visíveis), acima do teto recomendado de 18 min.`,
      );
    }

    docBlockIndex.set(doc.id, blockIds);
    loadedDocs.push({
      docId: doc.id,
      file: relFile,
      doc,
      blockIds,
      inlineFields,
      eqRefs,
    });
  };

  for (const chapId of chapterIdsToLoad) {
    loadDocument(chapId, 'chapter', 'chapters');
  }
  for (const appId of appendixIdsToLoad) {
    loadDocument(appId, 'appendix', 'appendices');
  }
  for (const practiceId of practiceIdsToLoad) {
    loadDocument(practiceId, 'practice', 'practice');
  }

  // 5. Segunda passagem (cross-document): links internos, eq_ref, e InlineText de book.yaml
  if (bookMeta) {
    bookMeta.prerequisites.forEach((prereq, idx) => {
      const fieldPath = `prerequisites[${idx}]`;
      for (const latex of extractInlineMath(prereq)) {
        validateKatexExpression(latex, false, 'book.yaml', fieldPath, collector);
      }
      if (refKeys !== null) {
        for (const citeKey of extractCitations(prereq)) {
          if (!refKeys.has(citeKey)) {
            collector.addError(
              7,
              'book.yaml',
              fieldPath,
              `Citação "[@${citeKey}]" em book.yaml não existe em references.yaml.`,
            );
          }
        }
      }
      for (const href of extractLinks(prereq)) {
        validateInternalHref(
          href,
          null,
          docBlockIndex,
          'book.yaml',
          fieldPath,
          collector,
        );
      }
    });
  }

  for (const loaded of loadedDocs) {
    for (const entry of loaded.inlineFields) {
      for (const href of extractLinks(entry.text)) {
        validateInternalHref(
          href,
          loaded.docId,
          docBlockIndex,
          loaded.file,
          entry.path,
          collector,
        );
      }
    }

    for (const ref of loaded.eqRefs) {
      validateInternalHref(
        ref.eqRef,
        loaded.docId,
        docBlockIndex,
        loaded.file,
        ref.path,
        collector,
      );
    }
  }

  return {
    ok: collector.errors.length === 0,
    slug: stats.slug,
    bookDir: resolvedBookDir,
    errors: collector.errors,
    warnings: collector.warnings,
    stats,
  };
}

// ============================================================================
// Interface CLI
// ============================================================================

function discoverAllBookDirs(booksRoot: string): string[] {
  if (!fs.existsSync(booksRoot) || !fs.statSync(booksRoot).isDirectory()) {
    return [];
  }
  return fs
    .readdirSync(booksRoot)
    .sort()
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

function printResult(result: ValidationResult): void {
  for (const err of result.errors) {
    console.error(`[ERRO] ${err.file} > ${err.path}: ${err.message}`);
  }
  for (const warn of result.warnings) {
    console.warn(`[AVISO] ${warn.file} > ${warn.path}: ${warn.message}`);
  }

  if (result.ok) {
    const practiceSegment =
      result.stats.practice > 0 ? `, ${result.stats.practice} prát.` : '';
    console.log(
      `[OK] ${result.slug}: ${result.stats.chapters} cap., ${result.stats.appendices} ap.${practiceSegment}, ${result.stats.totalBlocks} blocos, ${result.stats.totalWords} palavras (${result.stats.visibleWords} visíveis, ${result.stats.practiceWords} prática), ${result.warnings.length} aviso(s).`,
    );
  } else {
    console.error(
      `[FALHA] ${result.slug}: ${result.errors.length} erro(s), ${result.warnings.length} aviso(s).`,
    );
  }
}

function runCli(argv: string[]): number {
  const booksRoot = path.join(DEFAULT_REPO_ROOT, 'books');
  let runAll = false;
  let checkCatalog = true;
  const targets: string[] = [];

  for (const arg of argv) {
    if (arg === '--all') {
      runAll = true;
    } else if (arg === '--no-catalog') {
      checkCatalog = false;
    } else if (arg === '--help' || arg === '-h') {
      console.log(
        'Uso: validate-book [--all | <slug> ...] [--no-catalog]\n' +
          'Exemplo: tsx ../scripts/validate-book.ts _platform-demo',
      );
      return 0;
    } else if (arg.startsWith('-')) {
      console.error(`[ERRO] CLI > argumento: opção desconhecida "${arg}".`);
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
      console.log('[OK] Nenhum livro encontrado em books/ para validar.');
      return 0;
    }
    console.error(
      '[ERRO] CLI > argumentos: informe --all ou ao menos um <slug> de livro.',
    );
    return 1;
  }

  let hasErrors = false;
  for (const dir of bookDirs) {
    const result = validateBook(dir, {
      checkCatalog,
      repoRoot: DEFAULT_REPO_ROOT,
    });
    printResult(result);
    if (!result.ok) {
      hasErrors = true;
    }
  }

  return hasErrors ? 1 : 0;
}

const isMain =
  typeof process !== 'undefined' &&
  process.argv[1] !== undefined &&
  path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);

if (isMain) {
  process.exit(runCli(process.argv.slice(2)));
}

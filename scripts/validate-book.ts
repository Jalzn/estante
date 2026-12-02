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
  stripInlineMarkup,
  type Block,
  type BookMeta,
  type BookProfile,
  type ChapterDocument,
  type ParagraphBlock,
  type ReferencesFile,
  type SubBlock,
} from '../app/src/schema/index';
import { getWidget, validateWidgetProps } from '../app/src/widgets/registry';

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
  estimatedMin: number;
  declaredMin?: number;
}

export interface ValidationStats {
  slug: string;
  chapters: number;
  appendices: number;
  totalBlocks: number;
  totalWords: number;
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
    msg.includes('chart.annotations[')
  ) {
    return 11;
  }
  if (
    msg.includes('exercise.') ||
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
      pathStr.includes('solution.steps') ||
      pathStr.includes('proof.blocks'))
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

interface InlineFieldEntry {
  text: string;
  path: string;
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
    } else if (block.type === 'checkpoint') {
      collectBlockIdsFromSubBlocks(block.answer, ids);
    } else if (block.type === 'exercise') {
      collectBlockIdsFromSubBlocks(block.prompt, ids);
      if (block.hint) {
        collectBlockIdsFromSubBlocks(block.hint, ids);
      }
      if (block.solution) {
        collectBlockIdsFromSubBlocks(block.solution.steps, ids);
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
): void {
  const pushInline = (text: string, subPath: (string | number)[]) => {
    inlineFields.push({ text, path: formatPath(subPath) });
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
      if (sub.cite !== undefined && refKeys !== null && !refKeys.has(sub.cite)) {
        collector.addError(
          7,
          file,
          formatPath([...basePath, 'cite']),
          `Citação "${sub.cite}" em quote.cite não existe em references.yaml.`,
        );
      }
      break;
  }
}

function inspectTopLevelBlock(
  block: Block,
  idx: number,
  effectiveProfile: BookProfile,
  file: string,
  bookDir: string,
  refKeys: Set<string> | null,
  inlineFields: InlineFieldEntry[],
  eqRefs: EqRefEntry[],
  collector: IssueCollector,
): void {
  const basePath: (string | number)[] = ['blocks', idx];
  const pushInline = (text: string, subPath: (string | number)[]) => {
    inlineFields.push({ text, path: formatPath(subPath) });
  };

  switch (block.type) {
    case 'paragraph':
    case 'list':
    case 'formula':
    case 'codewalk':
    case 'table':
    case 'diagram':
    case 'quote':
      inspectSubBlock(
        block,
        basePath,
        file,
        bookDir,
        refKeys,
        inlineFields,
        eqRefs,
        collector,
      );
      break;

    case 'chapter_contract':
      pushInline(block.context, [...basePath, 'context']);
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

      // Regra 11: key_terms obrigatório em pratico e academico
      if (
        (effectiveProfile === 'pratico' || effectiveProfile === 'academico') &&
        (!block.key_terms || block.key_terms.length === 0)
      ) {
        collector.addError(
          11,
          file,
          formatPath([...basePath, 'key_terms']),
          `chapter_contract.key_terms é obrigatório no perfil efetivo "${effectiveProfile}".`,
        );
      }
      break;

    case 'heading':
      pushInline(block.text, [...basePath, 'text']);
      break;

    case 'divider':
      break;

    case 'callout':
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
        ),
      );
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
        ),
      );
      break;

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
      });
      if (block.takeaway !== undefined) {
        pushInline(block.takeaway, [...basePath, 'takeaway']);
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
        ),
      );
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
      pushInline(block.title, [...basePath, 'title']);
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
        ),
      );
      if (block.solution) {
        pushInline(block.solution.strategy, [...basePath, 'solution', 'strategy']);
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
          ),
        );
        if (block.solution.sanity_check !== undefined) {
          pushInline(block.solution.sanity_check, [
            ...basePath,
            'solution',
            'sanity_check',
          ]);
        }
        if (block.solution.insight !== undefined) {
          pushInline(block.solution.insight, [...basePath, 'solution', 'insight']);
        }

        // Regra 12: sanity_check e insight obrigatórios em pratico/academico exceto warmup
        if (
          (effectiveProfile === 'pratico' || effectiveProfile === 'academico') &&
          block.level !== 'warmup' &&
          block.level !== 'guiding'
        ) {
          if (!block.solution.sanity_check) {
            collector.addError(
              12,
              file,
              formatPath([...basePath, 'solution', 'sanity_check']),
              `exercise.solution.sanity_check é obrigatório no perfil efetivo "${effectiveProfile}" para level "${block.level}".`,
            );
          }
          if (!block.solution.insight) {
            collector.addError(
              12,
              file,
              formatPath([...basePath, 'solution', 'insight']),
              `exercise.solution.insight é obrigatório no perfil efetivo "${effectiveProfile}" para level "${block.level}".`,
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

    case 'figure':
      if (block.title !== undefined) {
        pushInline(block.title, [...basePath, 'title']);
      }
      if (block.body !== undefined) {
        pushInline(block.body, [...basePath, 'body']);
      }
      pushInline(block.caption, [...basePath, 'caption']);
      if (block.credit !== undefined) {
        pushInline(block.credit, [...basePath, 'credit']);
      }
      block.hotspots?.forEach((hs, hIdx) => {
        pushInline(hs.label, [...basePath, 'hotspots', hIdx, 'label']);
        pushInline(hs.note, [...basePath, 'hotspots', hIdx, 'note']);
      });
      if (block.alt.trim().length === 0) {
        collector.addError(
          10,
          file,
          formatPath([...basePath, 'alt']),
          'figure.alt não pode ser vazio.',
        );
      }
      checkPhysicalAsset(
        bookDir,
        block.src,
        'assets/',
        FIGURE_IMAGE_EXTENSIONS,
        file,
        formatPath([...basePath, 'src']),
        collector,
      );
      if (block.src_dark !== undefined) {
        checkPhysicalAsset(
          bookDir,
          block.src_dark,
          'assets/',
          FIGURE_IMAGE_EXTENSIONS,
          file,
          formatPath([...basePath, 'src_dark']),
          collector,
        );
      }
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

    case 'chart':
      pushInline(block.title, [...basePath, 'title']);
      pushInline(block.caption, [...basePath, 'caption']);
      if (block.source !== undefined) {
        pushInline(block.source, [...basePath, 'source']);
      }
      if (block.alt.trim().length === 0) {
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
  const matchingRow = lines.find(
    (line) =>
      line.trim().startsWith('|') &&
      (line.includes(`\`${book.slug}\``) ||
        line.includes(`books/${book.slug}/book.yaml`)),
  );

  if (!matchingRow) {
    collector.addWarning(
      2,
      'CATALOG.md',
      book.slug,
      `Livro "${book.slug}" não encontrado na tabela de CATALOG.md.`,
    );
    return;
  }

  const cells = matchingRow
    .split('|')
    .slice(1, -1)
    .map((c) => c.trim());
  const statusCell = cells[7] ?? '';
  if (!statusCell.includes(book.status)) {
    collector.addWarning(
      2,
      'CATALOG.md',
      `${book.slug}.status`,
      `Status divergente entre book.yaml ("${book.status}") e CATALOG.md ("${statusCell || 'vazio'}").`,
    );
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
    totalBlocks: 0,
    totalWords: 0,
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

  // 3. Regra 2: Integridade referencial de book.yaml (partes, capítulos, apêndices, órfãos)
  const chapterIdsToLoad: string[] = [];
  const appendixIdsToLoad: string[] = [];
  const seenChapterIds = new Set<string>();
  const seenAppendixIds = new Set<string>();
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
    });

    (bookMeta.appendices ?? []).forEach((appId, aIdx) => {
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

    // Conferência de CATALOG.md (opcional)
    if (opts.checkCatalog) {
      const repoRoot = opts.repoRoot ?? DEFAULT_REPO_ROOT;
      const catalogPath = opts.catalogPath ?? path.join(repoRoot, 'CATALOG.md');
      checkCatalogConsistency(bookMeta, catalogPath, collector);
    }
  }

  // 4. Carregar e validar cada capítulo e apêndice
  const loadedDocs: LoadedDoc[] = [];
  const docBlockIndex = new Map<string, Set<string>>();
  const seenDocIds = new Set<string>();

  const loadDocument = (
    expectedId: string,
    expectedKind: 'chapter' | 'appendix',
    folder: 'chapters' | 'appendices',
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

    // Regra 4: docId único em todo o livro (inclusive entre capítulos e apêndices)
    if (seenDocIds.has(doc.id)) {
      collector.addError(
        4,
        relFile,
        'id',
        `docId "${doc.id}" duplicado no livro.`,
      );
    }
    seenDocIds.add(doc.id);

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

    // Regra 3: garantir no máximo 1 chapter_contract (se presente, deve ser o 1.º bloco)
    doc.blocks.forEach((blk, bIdx) => {
      if (blk.type === 'chapter_contract' && bIdx > 0) {
        collector.addError(
          3,
          relFile,
          `blocks[${bIdx}]`,
          'O bloco chapter_contract só é permitido como 1.º bloco do documento.',
        );
      }
    });

    const blockIds = collectBlockIdsFromDoc(doc);
    const inlineFields: InlineFieldEntry[] = [
      { text: doc.title, path: 'title' },
      { text: doc.summary, path: 'summary' },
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
        inlineFields,
        eqRefs,
        collector,
      );
    });

    // Regra 6 (KaTeX inline) e Regra 7 (Citações inline) em todos os InlineText do documento
    let docWords = 0;
    for (const entry of inlineFields) {
      docWords += countWords(entry.text);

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

    // Regra 11: estimativa de reading_time_min (palavras / 200) e aviso > 30%
    const rawMinutes = Math.max(1, docWords / 200);
    const estimatedMin = Math.max(1, Math.round(docWords / 200));

    stats.readingTimeByDoc[doc.id] = {
      words: docWords,
      estimatedMin,
      ...(doc.reading_time_min !== undefined
        ? { declaredMin: doc.reading_time_min }
        : {}),
    };
    stats.totalWords += docWords;
    stats.totalBlocks += doc.blocks.length;
    if (expectedKind === 'chapter') {
      stats.chapters += 1;
    } else {
      stats.appendices += 1;
    }

    if (doc.reading_time_min !== undefined) {
      const divergence = Math.abs(doc.reading_time_min - rawMinutes) / rawMinutes;
      if (divergence > 0.3) {
        collector.addWarning(
          11,
          relFile,
          'reading_time_min',
          `reading_time_min informado (${doc.reading_time_min} min) diverge mais de 30% da estimativa (${estimatedMin} min, ${docWords} palavras).`,
        );
      }
    }

    if (doc.kind === 'chapter' && estimatedMin > 18) {
      collector.addWarning(
        11,
        relFile,
        'reading_time_min',
        `Capítulo atômico estimado em ${estimatedMin} min (${docWords} palavras), acima do teto recomendado de 18 min.`,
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
    console.log(
      `[OK] ${result.slug}: ${result.stats.chapters} cap., ${result.stats.appendices} ap., ${result.stats.totalBlocks} blocos, ${result.stats.totalWords} palavras, ${result.warnings.length} aviso(s).`,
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

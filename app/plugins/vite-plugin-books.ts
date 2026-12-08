import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import type { IncomingMessage, ServerResponse } from 'node:http';
import type { Plugin, ResolvedConfig, ViteDevServer } from 'vite';
import YAML from 'yaml';
import {
  BookMetaSchema,
  ChapterDocumentSchema,
  CollectionsFileSchema,
  ReferencesFileSchema,
  type Block,
  type BookMeta,
  type BookProfile,
  type ChapterDocument,
  type ChapterKind,
  type ChapterStatus,
  type CollectionItem,
  type EpistemicMode,
  type ExerciseArchetype,
  type ExerciseDifficulty,
  type ExerciseLevel,
  type ReferenceItem,
  type SubBlock,
} from '../src/schema/blocks';
import { stripInlineMarkup } from '../src/schema/inline';

export interface DocHeading {
  id: string;
  level: 2 | 3;
  text: string;
  rawText: string;
}

export interface SearchEntry {
  bookSlug: string;
  docId: string;
  docTitle: string;
  docNumber: string;
  docKind: ChapterKind;
  sectionId?: string;
  heading?: string;
  snippet: string;
  text: string;
}

export interface LoadedDocument {
  id: string;
  kind: ChapterKind;
  number: string;
  title: string;
  plainTitle: string;
  summary: string;
  plainSummary: string;
  status: ChapterStatus;
  readingTimeMin: number;
  practiceTimeMin?: number;
  coversChapters?: string[];
  profileOverride?: BookProfile | null;
  epistemicModeOverride?: EpistemicMode | null;
  blocks: Block[];
  headings: DocHeading[];
}

export interface PracticeDocMeta {
  id: string;
  number: string;
  title: string;
  plainTitle: string;
  summary: string;
  scope: 'part' | 'book';
  practiceTimeMin?: number;
  coversChapters: string[];
  exerciseCount: number;
  partId?: string;
}

export interface PracticeProblemIndexItem {
  id: string;
  docId: string;
  docNumber: string;
  docTitle: string;
  docKind: 'practice';
  scope: 'part' | 'book';
  partId?: string;
  number?: number;
  title: string;
  plainTitle: string;
  archetype?: ExerciseArchetype;
  level?: ExerciseLevel;
  difficulty?: ExerciseDifficulty;
  paperTimeMin?: number;
  sourceChapters: string[];
  hasNumericOracle: boolean;
}

export interface LoadedBookPractice {
  slug: string;
  practices: Record<string, LoadedDocument>;
}

export interface DocSummary {
  id: string;
  kind: ChapterKind;
  number: string;
  title: string;
  plainTitle: string;
}

export interface BookSummary {
  slug: string;
  meta: BookMeta;
  coverSvgContent: string;
  docOrder: DocSummary[];
  practiceIds: string[];
}

export interface LoadedBook {
  slug: string;
  meta: BookMeta;
  coverSvgContent: string;
  references: Record<string, ReferenceItem>;
  chapters: Record<string, LoadedDocument>;
  appendices: Record<string, LoadedDocument>;
  practiceMeta: Record<string, PracticeDocMeta>;
  practiceProblemIndex: PracticeProblemIndexItem[];
  searchEntries: SearchEntry[];
}

export interface EstanteCatalog {
  books: BookSummary[];
  collections: CollectionItem[];
}

export interface EstanteData {
  books: LoadedBook[];
  collections: CollectionItem[];
}

const CATALOG_VIRTUAL_ID = 'virtual:estante-catalog';
const RESOLVED_CATALOG_VIRTUAL_ID = `\0${CATALOG_VIRTUAL_ID}`;
const BOOK_VIRTUAL_PREFIX = 'virtual:estante-book:';
const RESOLVED_BOOK_VIRTUAL_PREFIX = `\0${BOOK_VIRTUAL_PREFIX}`;
const PRACTICE_VIRTUAL_PREFIX = 'virtual:estante-practice:';
const RESOLVED_PRACTICE_VIRTUAL_PREFIX = `\0${PRACTICE_VIRTUAL_PREFIX}`;
const ASSETS_URL_PREFIX = '/books-assets/';

const MIME_TYPES: Record<string, string> = {
  '.svg': 'image/svg+xml; charset=utf-8',
  '.png': 'image/png',
  '.webp': 'image/webp',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.gif': 'image/gif',
  '.mp4': 'video/mp4',
  '.webm': 'video/webm',
  '.vtt': 'text/vtt; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
};

function sanitizeSvg(rawSvg: string): string {
  return rawSvg
    .replace(/<\?xml[\s\S]*?\?>/gi, '')
    .replace(/<!DOCTYPE[\s\S]*?>/gi, '')
    .replace(/<script\b[\s\S]*?<\/script>/gi, '')
    .replace(/\son[a-z]+\s*=\s*(?:"[^"]*"|'[^']*'|[^\s>]+)/gi, '')
    .replace(/javascript:/gi, '')
    .trim();
}

interface CollectTextOptions {
  excludeSolutions?: boolean;
}

function collectSubBlockTexts(
  subBlocks: readonly SubBlock[] | undefined,
  proseOut: string[],
  codeLinesCounter: { count: number },
  options?: CollectTextOptions,
): void {
  if (!subBlocks) return;
  for (const sub of subBlocks) {
    collectBlockTexts(sub, proseOut, codeLinesCounter, options);
  }
}

function collectBlockTexts(
  block: Block | SubBlock,
  proseOut: string[],
  codeLinesCounter: { count: number },
  options?: CollectTextOptions,
): void {
  switch (block.type) {
    case 'chapter_contract':
      if (block.context) proseOut.push(stripInlineMarkup(block.context));
      for (const prereq of block.prerequisites) {
        proseOut.push(stripInlineMarkup(prereq));
      }
      for (const obj of block.objectives) {
        proseOut.push(stripInlineMarkup(obj));
      }
      if (block.key_terms) {
        for (const item of block.key_terms) {
          proseOut.push(stripInlineMarkup(item.term));
          proseOut.push(stripInlineMarkup(item.role));
        }
      }
      break;

    case 'heading':
      proseOut.push(stripInlineMarkup(block.text));
      break;

    case 'paragraph':
      proseOut.push(stripInlineMarkup(block.text));
      break;

    case 'list':
      for (const item of block.items) {
        if (item.title) proseOut.push(stripInlineMarkup(item.title));
        proseOut.push(stripInlineMarkup(item.text));
      }
      break;

    case 'divider':
      if (block.label) proseOut.push(block.label);
      break;

    case 'callout':
      proseOut.push(stripInlineMarkup(block.title));
      collectSubBlockTexts(block.blocks, proseOut, codeLinesCounter);
      if (block.proof) {
        if (block.proof.idea) {
          proseOut.push(stripInlineMarkup(block.proof.idea));
        }
        collectSubBlockTexts(block.proof.blocks, proseOut, codeLinesCounter);
      }
      break;

    case 'quote':
      proseOut.push(stripInlineMarkup(block.text));
      proseOut.push(stripInlineMarkup(block.attribution));
      if (block.source_meta) {
        if (block.source_meta.author) {
          proseOut.push(stripInlineMarkup(block.source_meta.author));
        }
        if (block.source_meta.date) proseOut.push(block.source_meta.date);
        if (block.source_meta.place) proseOut.push(block.source_meta.place);
        if (block.source_meta.genre) proseOut.push(block.source_meta.genre);
        if (block.source_meta.context) {
          proseOut.push(stripInlineMarkup(block.source_meta.context));
        }
      }
      if (block.original_text) {
        proseOut.push(stripInlineMarkup(block.original_text));
      }
      if (block.sourcing_note) {
        proseOut.push(stripInlineMarkup(block.sourcing_note));
      }
      break;

    case 'formula':
      if (block.intuition) {
        proseOut.push(stripInlineMarkup(block.intuition));
      }
      if (block.annotations) {
        for (const ann of block.annotations) {
          proseOut.push(stripInlineMarkup(ann.meaning));
        }
      }
      break;

    case 'table':
      proseOut.push(stripInlineMarkup(block.caption));
      for (const col of block.columns) {
        proseOut.push(stripInlineMarkup(col));
      }
      for (const row of block.rows) {
        for (const cell of row) {
          if (cell.length > 0) proseOut.push(stripInlineMarkup(cell));
        }
      }
      if (block.source) proseOut.push(stripInlineMarkup(block.source));
      break;

    case 'worked_example':
      proseOut.push(stripInlineMarkup(block.title));
      proseOut.push(stripInlineMarkup(block.setup));
      for (const step of block.steps) {
        proseOut.push(step.label);
        if (step.subgoal) proseOut.push(step.subgoal);
        proseOut.push(stripInlineMarkup(step.text));
        if (step.blocks) {
          collectSubBlockTexts(step.blocks, proseOut, codeLinesCounter);
        }
        if (step.prompt) proseOut.push(stripInlineMarkup(step.prompt));
      }
      if (block.takeaway) proseOut.push(stripInlineMarkup(block.takeaway));
      break;

    case 'checkpoint':
      proseOut.push(stripInlineMarkup(block.title));
      proseOut.push(stripInlineMarkup(block.prompt));
      if (!options?.excludeSolutions) {
        collectSubBlockTexts(block.answer, proseOut, codeLinesCounter, options);
      }
      break;

    case 'codewalk':
      proseOut.push(stripInlineMarkup(block.title));
      codeLinesCounter.count += block.code.split(/\r?\n/).length;
      if (block.annotations) {
        for (const ann of block.annotations) {
          proseOut.push(stripInlineMarkup(ann.note));
        }
      }
      break;

    case 'diagram':
      proseOut.push(stripInlineMarkup(block.title));
      proseOut.push(stripInlineMarkup(block.caption));
      proseOut.push(block.alt);
      if (block.credit) proseOut.push(stripInlineMarkup(block.credit));
      break;

    case 'interactive_lab':
      proseOut.push(stripInlineMarkup(block.title));
      proseOut.push(stripInlineMarkup(block.predict_prompt));
      if (block.instructions) proseOut.push(stripInlineMarkup(block.instructions));
      proseOut.push(block.fallback_summary);
      break;

    case 'animation':
      proseOut.push(stripInlineMarkup(block.title));
      proseOut.push(stripInlineMarkup(block.caption));
      proseOut.push(block.alt);
      if (block.steps) {
        for (const step of block.steps) {
          proseOut.push(step.label);
          proseOut.push(stripInlineMarkup(step.note));
        }
      }
      break;

    case 'exercise':
      proseOut.push(stripInlineMarkup(block.title));
      collectSubBlockTexts(block.prompt, proseOut, codeLinesCounter, options);
      if (!options?.excludeSolutions) {
        collectSubBlockTexts(block.hint, proseOut, codeLinesCounter, options);
        if (block.hints) {
          for (const hintTier of block.hints) {
            collectSubBlockTexts(
              hintTier.blocks,
              proseOut,
              codeLinesCounter,
              options,
            );
          }
        }
        if (block.solution) {
          if (block.solution.verdict) {
            proseOut.push(stripInlineMarkup(block.solution.verdict));
          }
          proseOut.push(stripInlineMarkup(block.solution.strategy));
          collectSubBlockTexts(
            block.solution.steps,
            proseOut,
            codeLinesCounter,
            options,
          );
          if (block.solution.audit_points) {
            for (const point of block.solution.audit_points) {
              proseOut.push(stripInlineMarkup(point));
            }
          }
          if (block.solution.common_pitfall) {
            proseOut.push(stripInlineMarkup(block.solution.common_pitfall));
          }
          if (block.solution.alternative_approach) {
            proseOut.push(
              stripInlineMarkup(block.solution.alternative_approach.title),
            );
            collectSubBlockTexts(
              block.solution.alternative_approach.steps,
              proseOut,
              codeLinesCounter,
              options,
            );
          }
          if (block.solution.sanity_check) {
            proseOut.push(stripInlineMarkup(block.solution.sanity_check));
          }
          if (block.solution.insight) {
            proseOut.push(stripInlineMarkup(block.solution.insight));
          }
        }
      }
      break;

    case 'references':
      if (block.title) proseOut.push(block.title);
      if (block.items) {
        for (const item of block.items) {
          if (item.context) proseOut.push(stripInlineMarkup(item.context));
        }
      }
      break;

    case 'figure':
      if (block.title) proseOut.push(stripInlineMarkup(block.title));
      proseOut.push(stripInlineMarkup(block.caption));
      proseOut.push(block.alt);
      if (block.body) proseOut.push(stripInlineMarkup(block.body));
      if (block.credit) proseOut.push(stripInlineMarkup(block.credit));
      if (block.hotspots) {
        for (const hotspot of block.hotspots) {
          proseOut.push(stripInlineMarkup(hotspot.label));
          proseOut.push(stripInlineMarkup(hotspot.note));
        }
      }
      break;

    case 'chart':
      proseOut.push(stripInlineMarkup(block.title));
      if (block.x_label) proseOut.push(block.x_label);
      if (block.y_label) proseOut.push(block.y_label);
      proseOut.push(stripInlineMarkup(block.caption));
      proseOut.push(block.alt);
      if (block.source) proseOut.push(stripInlineMarkup(block.source));
      for (const series of block.series) {
        proseOut.push(series.name);
      }
      if (block.annotations) {
        for (const ann of block.annotations) {
          proseOut.push(ann.label);
        }
      }
      break;

    default: {
      // Fallback seguro para novos tipos de bloco (ex.: figure, gallery, timeline, chart)
      const extra = block as unknown as Record<string, unknown>;
      for (const field of [
        'title',
        'subtitle',
        'caption',
        'alt',
        'credit',
        'source',
        'summary',
        'description',
        'note',
        'text',
      ]) {
        const value = extra[field];
        if (typeof value === 'string' && value.trim().length > 0) {
          proseOut.push(stripInlineMarkup(value));
        }
      }
      for (const listField of ['items', 'events', 'entries', 'series']) {
        const list = extra[listField];
        if (!Array.isArray(list)) continue;
        for (const item of list) {
          if (!item || typeof item !== 'object') continue;
          const record = item as Record<string, unknown>;
          for (const itemField of [
            'title',
            'label',
            'date',
            'period',
            'caption',
            'alt',
            'credit',
            'description',
            'summary',
            'note',
            'text',
          ]) {
            const val = record[itemField];
            if (typeof val === 'string' && val.trim().length > 0) {
              proseOut.push(stripInlineMarkup(val));
            }
          }
        }
      }
      break;
    }
  }
}

function countWords(text: string): number {
  const trimmed = text.trim();
  if (!trimmed) return 0;
  return trimmed.split(/\s+/).length;
}

function estimateReadingTimeMin(doc: ChapterDocument): number {
  if (typeof doc.reading_time_min === 'number' && doc.reading_time_min > 0) {
    return doc.reading_time_min;
  }

  const proseParts: string[] = [
    stripInlineMarkup(doc.title),
    stripInlineMarkup(doc.summary),
  ];
  const codeLinesCounter = { count: 0 };

  for (const block of doc.blocks) {
    collectBlockTexts(block, proseParts, codeLinesCounter);
  }

  const proseWords = proseParts.reduce((acc, part) => acc + countWords(part), 0);
  const codeEquivalentWords = codeLinesCounter.count * 4;
  return Math.max(1, Math.round((proseWords + codeEquivalentWords) / 200));
}

function makeSnippet(text: string, maxLength = 190): string {
  const compact = text.replace(/\s+/g, ' ').trim();
  if (compact.length <= maxLength) return compact;
  const cut = compact.slice(0, maxLength);
  const lastSpace = cut.lastIndexOf(' ');
  return `${(lastSpace > 80 ? cut.slice(0, lastSpace) : cut).trim()}…`;
}

function buildSearchEntriesForDocument(
  bookSlug: string,
  doc: LoadedDocument,
): SearchEntry[] {
  const entries: SearchEntry[] = [];
  let currentSectionId: string | undefined;
  let currentHeading: string | undefined;
  let currentChunks: string[] = [doc.plainSummary];
  const dummyCodeCounter = { count: 0 };

  const flush = () => {
    const joined = currentChunks
      .map((chunk) => chunk.replace(/\s+/g, ' ').trim())
      .filter(Boolean)
      .join(' ');

    if (!joined && !currentHeading) return;

    const fullText = [currentHeading, joined].filter(Boolean).join(' — ');
    entries.push({
      bookSlug,
      docId: doc.id,
      docTitle: doc.plainTitle,
      docNumber: doc.number,
      docKind: doc.kind,
      sectionId: currentSectionId,
      heading: currentHeading,
      snippet: makeSnippet(joined || doc.plainSummary),
      text: fullText,
    });
  };

  for (const block of doc.blocks) {
    if (block.type === 'heading') {
      flush();
      currentSectionId = block.id;
      currentHeading = stripInlineMarkup(block.text);
      currentChunks = [];
      continue;
    }
    collectBlockTexts(block, currentChunks, dummyCodeCounter, {
      excludeSolutions: true,
    });
  }

  flush();
  return entries;
}

function parseYamlFile<T>(filePath: string): T {
  const raw = fs.readFileSync(filePath, 'utf-8');
  return YAML.parse(raw) as T;
}

function loadDocumentsFromDir(
  dirPath: string,
  bookSlug: string,
): Record<string, LoadedDocument> {
  const docs: Record<string, LoadedDocument> = {};
  if (!fs.existsSync(dirPath)) return docs;

  const entries = fs
    .readdirSync(dirPath, { withFileTypes: true })
    .filter((entry) => entry.isFile() && /\.ya?ml$/i.test(entry.name))
    .sort((a, b) => a.name.localeCompare(b.name));

  for (const entry of entries) {
    const filePath = path.join(dirPath, entry.name);
    let rawDoc: ChapterDocument;
    try {
      rawDoc = parseYamlFile<ChapterDocument>(filePath);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      console.warn(
        `[vite-plugin-books] Erro de sintaxe YAML ignorado em books/${bookSlug}/${path.basename(dirPath)}/${entry.name}: ${msg}`,
      );
      continue;
    }
    const parsed = ChapterDocumentSchema.safeParse(rawDoc);

    if (!parsed.success) {
      const firstIssue = parsed.error.issues[0];
      console.warn(
        `[vite-plugin-books] Aviso de schema em books/${bookSlug}/${path.basename(dirPath)}/${entry.name}: ${firstIssue?.path.join('.') ?? ''} ${firstIssue?.message ?? ''}`,
      );
    }

    const doc = parsed.success ? parsed.data : rawDoc;
    if (!doc || typeof doc.id !== 'string' || !Array.isArray(doc.blocks)) {
      continue;
    }

    const headings: DocHeading[] = [];
    for (const block of doc.blocks) {
      if (block.type === 'heading') {
        headings.push({
          id: block.id,
          level: block.level,
          text: stripInlineMarkup(block.text),
          rawText: block.text,
        });
      }
    }

    docs[doc.id] = {
      id: doc.id,
      kind: doc.kind,
      number: doc.number,
      title: doc.title,
      plainTitle: stripInlineMarkup(doc.title),
      summary: doc.summary,
      plainSummary: stripInlineMarkup(doc.summary),
      status: doc.status,
      readingTimeMin: estimateReadingTimeMin(doc),
      practiceTimeMin: doc.practice_time_min,
      coversChapters: doc.covers_chapters,
      profileOverride: doc.profile_override,
      epistemicModeOverride: doc.epistemic_mode_override,
      blocks: doc.blocks,
      headings,
    };
  }

  return docs;
}

function loadCollections(booksDir: string): CollectionItem[] {
  const collectionsPath = path.join(booksDir, 'collections.yaml');
  if (!fs.existsSync(collectionsPath)) return [];

  try {
    const raw = parseYamlFile<{ collections?: CollectionItem[] }>(collectionsPath);
    const parsed = CollectionsFileSchema.safeParse(raw);
    if (!parsed.success) {
      const firstIssue = parsed.error.issues[0];
      console.warn(
        `[vite-plugin-books] Aviso de schema em books/collections.yaml: ${firstIssue?.path.join('.') ?? ''} ${firstIssue?.message ?? ''}`,
      );
      return Array.isArray(raw?.collections) ? raw.collections : [];
    }
    return [...parsed.data.collections].sort((a, b) => {
      const ordA = a.order ?? Number.MAX_SAFE_INTEGER;
      const ordB = b.order ?? Number.MAX_SAFE_INTEGER;
      if (ordA !== ordB) return ordA - ordB;
      return a.title.localeCompare(b.title, 'pt-BR');
    });
  } catch (err) {
    console.warn('[vite-plugin-books] Erro ao ler books/collections.yaml:', err);
    return [];
  }
}

interface BookDirEntry {
  dirName: string;
  bookDir: string;
  bookYamlPath: string;
}

function listBookDirectories(booksDir: string): BookDirEntry[] {
  if (!fs.existsSync(booksDir)) return [];

  return fs
    .readdirSync(booksDir, { withFileTypes: true })
    .filter((entry) => entry.isDirectory())
    .sort((a, b) => a.name.localeCompare(b.name))
    .map((dir) => {
      const bookDir = path.join(booksDir, dir.name);
      return {
        dirName: dir.name,
        bookDir,
        bookYamlPath: path.join(bookDir, 'book.yaml'),
      };
    })
    .filter((entry) => fs.existsSync(entry.bookYamlPath));
}

function loadBookMeta(
  bookDir: string,
  dirName: string,
  warnOnSchema = true,
): { slug: string; meta: BookMeta } | null {
  const bookYamlPath = path.join(bookDir, 'book.yaml');
  if (!fs.existsSync(bookYamlPath)) return null;

  let rawMeta: BookMeta;
  try {
    rawMeta = parseYamlFile<BookMeta>(bookYamlPath);
  } catch (err) {
    if (warnOnSchema) {
      const msg = err instanceof Error ? err.message : String(err);
      console.warn(
        `[vite-plugin-books] Erro de sintaxe YAML ignorado em books/${dirName}/book.yaml: ${msg}`,
      );
    }
    return null;
  }

  const parsedMeta = BookMetaSchema.safeParse(rawMeta);
  if (!parsedMeta.success && warnOnSchema) {
    const isInternalDemoSlugOnly =
      dirName.startsWith('_') &&
      parsedMeta.error.issues.every(
        (issue) => issue.path.length === 1 && issue.path[0] === 'slug',
      );
    if (!isInternalDemoSlugOnly) {
      const firstIssue = parsedMeta.error.issues[0];
      console.warn(
        `[vite-plugin-books] Aviso de schema em books/${dirName}/book.yaml: ${firstIssue?.path.join('.') ?? ''} ${firstIssue?.message ?? ''}`,
      );
    }
  }

  const meta = parsedMeta.success ? parsedMeta.data : rawMeta;
  const slug = meta.slug || dirName;
  return { slug, meta };
}

function loadCoverSvg(bookDir: string, meta: BookMeta): string {
  if (!meta.theme?.cover_svg) return '';
  const coverPath = path.resolve(bookDir, meta.theme.cover_svg);
  const resolvedBookDir = path.resolve(bookDir) + path.sep;
  if (coverPath.startsWith(resolvedBookDir) && fs.existsSync(coverPath)) {
    return sanitizeSvg(fs.readFileSync(coverPath, 'utf-8'));
  }
  return '';
}

function loadDocSummariesFromDir(
  dirPath: string,
  bookSlug: string,
): Record<string, DocSummary> {
  const docs: Record<string, DocSummary> = {};
  if (!fs.existsSync(dirPath)) return docs;

  const entries = fs
    .readdirSync(dirPath, { withFileTypes: true })
    .filter((entry) => entry.isFile() && /\.ya?ml$/i.test(entry.name))
    .sort((a, b) => a.name.localeCompare(b.name));

  for (const entry of entries) {
    const filePath = path.join(dirPath, entry.name);
    let rawDoc: Partial<ChapterDocument>;
    try {
      rawDoc = parseYamlFile<Partial<ChapterDocument>>(filePath);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      console.warn(
        `[vite-plugin-books] Erro de sintaxe YAML ignorado em books/${bookSlug}/${path.basename(dirPath)}/${entry.name}: ${msg}`,
      );
      continue;
    }

    if (
      !rawDoc ||
      typeof rawDoc.id !== 'string' ||
      !Array.isArray(rawDoc.blocks)
    ) {
      continue;
    }

    const kind: ChapterKind =
      rawDoc.kind === 'appendix'
        ? 'appendix'
        : rawDoc.kind === 'practice'
          ? 'practice'
          : 'chapter';
    const number = typeof rawDoc.number === 'string' ? rawDoc.number : '';
    const title = typeof rawDoc.title === 'string' ? rawDoc.title : rawDoc.id;

    docs[rawDoc.id] = {
      id: rawDoc.id,
      kind,
      number,
      title,
      plainTitle: stripInlineMarkup(title),
    };
  }

  return docs;
}

function loadPracticeMetaFromDir(
  dirPath: string,
  bookSlug: string,
  meta: BookMeta,
): {
  practiceMeta: Record<string, PracticeDocMeta>;
  practiceProblemIndex: PracticeProblemIndexItem[];
} {
  const practiceMeta: Record<string, PracticeDocMeta> = {};
  const problemItemsByDoc: Record<string, PracticeProblemIndexItem[]> = {};
  if (!fs.existsSync(dirPath)) {
    return { practiceMeta, practiceProblemIndex: [] };
  }

  const entries = fs
    .readdirSync(dirPath, { withFileTypes: true })
    .filter((entry) => entry.isFile() && /\.ya?ml$/i.test(entry.name))
    .sort((a, b) => a.name.localeCompare(b.name));

  for (const entry of entries) {
    const filePath = path.join(dirPath, entry.name);
    let rawDoc: Partial<ChapterDocument>;
    try {
      rawDoc = parseYamlFile<Partial<ChapterDocument>>(filePath);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      console.warn(
        `[vite-plugin-books] Erro de sintaxe YAML ignorado em books/${bookSlug}/${path.basename(dirPath)}/${entry.name}: ${msg}`,
      );
      continue;
    }

    if (
      !rawDoc ||
      typeof rawDoc.id !== 'string' ||
      !Array.isArray(rawDoc.blocks)
    ) {
      continue;
    }

    const docId = rawDoc.id;
    const number = typeof rawDoc.number === 'string' ? rawDoc.number : '';
    const title = typeof rawDoc.title === 'string' ? rawDoc.title : docId;
    const plainTitle = stripInlineMarkup(title);
    const summary = typeof rawDoc.summary === 'string' ? rawDoc.summary : '';
    const coversChapters = Array.isArray(rawDoc.covers_chapters)
      ? rawDoc.covers_chapters.filter(
          (ch): ch is string => typeof ch === 'string',
        )
      : [];
    const partId = meta.parts?.find((p) => p.practice === docId)?.id;
    const scope: 'part' | 'book' = partId ? 'part' : 'book';

    const docProblems: PracticeProblemIndexItem[] = [];
    for (const rawBlock of rawDoc.blocks) {
      if (
        rawBlock === null ||
        typeof rawBlock !== 'object' ||
        (rawBlock as { type?: unknown }).type !== 'exercise'
      ) {
        continue;
      }
      const ex = rawBlock as Partial<Extract<Block, { type: 'exercise' }>>;
      if (typeof ex.id !== 'string') continue;
      const exTitle = typeof ex.title === 'string' ? ex.title : ex.id;
      const exSourceChapters = Array.isArray(ex.source_chapters)
        ? ex.source_chapters.filter((ch): ch is string => typeof ch === 'string')
        : [];
      docProblems.push({
        id: ex.id,
        docId,
        docNumber: number,
        docTitle: plainTitle,
        docKind: 'practice',
        scope,
        ...(partId ? { partId } : {}),
        ...(typeof ex.number === 'number' ? { number: ex.number } : {}),
        title: exTitle,
        plainTitle: stripInlineMarkup(exTitle),
        ...(ex.archetype ? { archetype: ex.archetype } : {}),
        ...(ex.level ? { level: ex.level } : {}),
        ...(ex.difficulty !== undefined ? { difficulty: ex.difficulty } : {}),
        ...(typeof ex.paper_time_min === 'number'
          ? { paperTimeMin: ex.paper_time_min }
          : {}),
        sourceChapters:
          exSourceChapters.length > 0 ? exSourceChapters : coversChapters,
        hasNumericOracle: Boolean(ex.numeric_check),
      });
    }

    practiceMeta[docId] = {
      id: docId,
      number,
      title,
      plainTitle,
      summary,
      scope,
      practiceTimeMin:
        typeof rawDoc.practice_time_min === 'number'
          ? rawDoc.practice_time_min
          : undefined,
      coversChapters,
      exerciseCount: docProblems.length,
      partId,
    };
    problemItemsByDoc[docId] = docProblems;
  }

  const practiceProblemIndex: PracticeProblemIndexItem[] = [];
  const seenDocs = new Set<string>();

  for (const part of meta.parts ?? []) {
    if (part.practice && problemItemsByDoc[part.practice] && !seenDocs.has(part.practice)) {
      seenDocs.add(part.practice);
      practiceProblemIndex.push(...problemItemsByDoc[part.practice]!);
    }
  }
  for (const setId of meta.problem_sets ?? []) {
    if (problemItemsByDoc[setId] && !seenDocs.has(setId)) {
      seenDocs.add(setId);
      practiceProblemIndex.push(...problemItemsByDoc[setId]!);
    }
  }

  return { practiceMeta, practiceProblemIndex };
}

function buildOrderedDocSummaries(
  meta: BookMeta,
  chapters: Record<string, DocSummary>,
  appendices: Record<string, DocSummary>,
): DocSummary[] {
  const ordered: DocSummary[] = [];
  const seen = new Set<string>();

  for (const part of meta.parts ?? []) {
    for (const chId of part.chapters) {
      const doc = chapters[chId];
      if (doc && !seen.has(doc.id)) {
        seen.add(doc.id);
        ordered.push(doc);
      }
    }
  }

  for (const appId of meta.appendices ?? []) {
    const doc = appendices[appId];
    if (doc && !seen.has(doc.id)) {
      seen.add(doc.id);
      ordered.push(doc);
    }
  }

  return ordered;
}

function buildOrderedPracticeIds(
  meta: BookMeta,
  practices: Record<string, DocSummary>,
): string[] {
  const practiceIds: string[] = [];
  const seen = new Set<string>();

  for (const part of meta.parts ?? []) {
    if (part.practice && practices[part.practice] && !seen.has(part.practice)) {
      seen.add(part.practice);
      practiceIds.push(part.practice);
    }
  }

  for (const setId of meta.problem_sets ?? []) {
    if (practices[setId] && !seen.has(setId)) {
      seen.add(setId);
      practiceIds.push(setId);
    }
  }

  return practiceIds;
}

function loadCatalog(booksDir: string): {
  catalog: EstanteCatalog;
  practiceSlugs: string[];
} {
  if (!fs.existsSync(booksDir)) {
    return { catalog: { books: [], collections: [] }, practiceSlugs: [] };
  }

  const collections = loadCollections(booksDir);
  const books: BookSummary[] = [];
  const practiceSlugs: string[] = [];

  for (const dir of listBookDirectories(booksDir)) {
    const metaInfo = loadBookMeta(dir.bookDir, dir.dirName, true);
    if (!metaInfo) continue;

    const { slug, meta } = metaInfo;
    const coverSvgContent = loadCoverSvg(dir.bookDir, meta);
    const chapters = loadDocSummariesFromDir(
      path.join(dir.bookDir, 'chapters'),
      slug,
    );
    const practices = loadDocSummariesFromDir(
      path.join(dir.bookDir, 'practice'),
      slug,
    );
    const appendices = loadDocSummariesFromDir(
      path.join(dir.bookDir, 'appendices'),
      slug,
    );
    const docOrder = buildOrderedDocSummaries(meta, chapters, appendices);
    const practiceIds = buildOrderedPracticeIds(meta, practices);

    if (Object.keys(practices).length > 0) {
      practiceSlugs.push(slug);
    }

    books.push({
      slug,
      meta,
      coverSvgContent,
      docOrder,
      practiceIds,
    });
  }

  books.sort((a, b) =>
    a.meta.volume.localeCompare(b.meta.volume, 'pt-BR', { numeric: true }),
  );

  return { catalog: { books, collections }, practiceSlugs };
}

function loadSingleBook(bookDir: string, dirName: string): LoadedBook | null {
  const metaInfo = loadBookMeta(bookDir, dirName, true);
  if (!metaInfo) return null;

  const { slug, meta } = metaInfo;

  // Load references.yaml
  const references: Record<string, ReferenceItem> = {};
  const refsPath = path.join(bookDir, 'references.yaml');
  if (fs.existsSync(refsPath)) {
    const rawRefs = parseYamlFile<{ references?: ReferenceItem[] }>(refsPath);
    const parsedRefs = ReferencesFileSchema.safeParse(rawRefs);
    if (!parsedRefs.success) {
      const firstIssue = parsedRefs.error.issues[0];
      console.warn(
        `[vite-plugin-books] Aviso de schema em books/${dirName}/references.yaml: ${firstIssue?.path.join('.') ?? ''} ${firstIssue?.message ?? ''}`,
      );
    }
    const list = parsedRefs.success
      ? parsedRefs.data.references
      : (rawRefs?.references ?? []);
    for (const item of list) {
      references[item.id] = item;
    }
  }

  const coverSvgContent = loadCoverSvg(bookDir, meta);
  const chapters = loadDocumentsFromDir(path.join(bookDir, 'chapters'), slug);
  const appendices = loadDocumentsFromDir(path.join(bookDir, 'appendices'), slug);
  const { practiceMeta, practiceProblemIndex } = loadPracticeMetaFromDir(
    path.join(bookDir, 'practice'),
    slug,
    meta,
  );

  // Build ordered search entries following parts -> chapters -> appendices
  const searchEntries: SearchEntry[] = [];
  const indexedDocs = new Set<string>();

  for (const part of meta.parts ?? []) {
    for (const chId of part.chapters) {
      const doc = chapters[chId];
      if (doc && !indexedDocs.has(doc.id)) {
        indexedDocs.add(doc.id);
        searchEntries.push(...buildSearchEntriesForDocument(slug, doc));
      }
    }
  }

  for (const appId of meta.appendices ?? []) {
    const doc = appendices[appId];
    if (doc && !indexedDocs.has(doc.id)) {
      indexedDocs.add(doc.id);
      searchEntries.push(...buildSearchEntriesForDocument(slug, doc));
    }
  }

  return {
    slug,
    meta,
    coverSvgContent,
    references,
    chapters,
    appendices,
    practiceMeta,
    practiceProblemIndex,
    searchEntries,
  };
}

function findBookDirBySlug(
  booksDir: string,
  targetSlug: string,
): { bookDir: string; dirName: string; slug: string } | null {
  if (!fs.existsSync(booksDir)) return null;

  // Caminho rápido: diretório com o mesmo nome do slug
  const directDir = path.join(booksDir, targetSlug);
  if (fs.existsSync(path.join(directDir, 'book.yaml'))) {
    const directMeta = loadBookMeta(directDir, targetSlug, false);
    if (directMeta && directMeta.slug === targetSlug) {
      return { bookDir: directDir, dirName: targetSlug, slug: directMeta.slug };
    }
  }

  // Fallback: varredura quando slug no book.yaml difere do nome da pasta
  for (const dir of listBookDirectories(booksDir)) {
    const metaInfo = loadBookMeta(dir.bookDir, dir.dirName, false);
    if (metaInfo && metaInfo.slug === targetSlug) {
      return { bookDir: dir.bookDir, dirName: dir.dirName, slug: metaInfo.slug };
    }
  }

  return null;
}

function loadBookBySlugFromDisk(
  booksDir: string,
  targetSlug: string,
): LoadedBook | null {
  const found = findBookDirBySlug(booksDir, targetSlug);
  if (!found) return null;
  return loadSingleBook(found.bookDir, found.dirName);
}

function loadBookPracticeBySlugFromDisk(
  booksDir: string,
  targetSlug: string,
): LoadedBookPractice | null {
  const found = findBookDirBySlug(booksDir, targetSlug);
  if (!found) return null;
  const practices = loadDocumentsFromDir(
    path.join(found.bookDir, 'practice'),
    found.slug,
  );
  return {
    slug: found.slug,
    practices,
  };
}

function serveBookAsset(
  booksDir: string,
  req: IncomingMessage,
  res: ServerResponse,
  next: () => void,
): void {
  const rawUrl = req.url ?? '';
  const pathname = rawUrl.split('?')[0] ?? '';

  let decodedRelPath: string;
  try {
    decodedRelPath = decodeURIComponent(pathname.replace(/^\/+/, ''));
  } catch {
    res.statusCode = 400;
    res.end('Bad Request');
    return;
  }

  if (!decodedRelPath) {
    next();
    return;
  }

  const resolvedBooksDir = path.resolve(booksDir);
  const fullPath = path.resolve(resolvedBooksDir, decodedRelPath);

  if (!fullPath.startsWith(resolvedBooksDir + path.sep)) {
    res.statusCode = 403;
    res.end('Forbidden');
    return;
  }

  let stat: fs.Stats;
  try {
    stat = fs.statSync(fullPath);
  } catch {
    next();
    return;
  }

  if (!stat.isFile()) {
    next();
    return;
  }

  const ext = path.extname(fullPath).toLowerCase();
  const contentType = MIME_TYPES[ext] ?? 'application/octet-stream';
  res.setHeader('Content-Type', contentType);
  res.setHeader('Accept-Ranges', 'bytes');
  res.setHeader('Cache-Control', 'no-cache');

  const rangeHeader = req.headers.range;
  if (rangeHeader && /^bytes=\d*-\d*$/.test(rangeHeader)) {
    const [startStr, endStr] = rangeHeader.replace('bytes=', '').split('-');
    const start = startStr ? parseInt(startStr, 10) : 0;
    const end = endStr ? parseInt(endStr, 10) : stat.size - 1;

    if (
      Number.isNaN(start) ||
      Number.isNaN(end) ||
      start < 0 ||
      end >= stat.size ||
      start > end
    ) {
      res.statusCode = 416;
      res.setHeader('Content-Range', `bytes */${stat.size}`);
      res.end();
      return;
    }

    res.statusCode = 206;
    res.setHeader('Content-Range', `bytes ${start}-${end}/${stat.size}`);
    res.setHeader('Content-Length', String(end - start + 1));
    fs.createReadStream(fullPath, { start, end }).pipe(res);
    return;
  }

  res.statusCode = 200;
  res.setHeader('Content-Length', String(stat.size));
  fs.createReadStream(fullPath).pipe(res);
}

export function booksPlugin(): Plugin {
  const pluginDir = path.dirname(fileURLToPath(import.meta.url));
  let rootDir = path.resolve(pluginDir, '..');
  let booksDir = path.resolve(rootDir, '../books');
  let outDir = path.resolve(rootDir, 'dist');

  return {
    name: 'vite-plugin-books',

    configResolved(config: ResolvedConfig) {
      rootDir = config.root;
      booksDir = path.resolve(rootDir, '../books');
      outDir = path.resolve(rootDir, config.build.outDir);
    },

    resolveId(id: string) {
      if (id === CATALOG_VIRTUAL_ID) {
        return RESOLVED_CATALOG_VIRTUAL_ID;
      }
      if (id.startsWith(BOOK_VIRTUAL_PREFIX)) {
        return `\0${id}`;
      }
      if (id.startsWith(PRACTICE_VIRTUAL_PREFIX)) {
        return `\0${id}`;
      }
      return undefined;
    },

    load(id: string) {
      if (id === RESOLVED_CATALOG_VIRTUAL_ID) {
        const { catalog, practiceSlugs } = loadCatalog(booksDir);
        const loaderEntries = catalog.books
          .map(
            (book) =>
              `  ${JSON.stringify(book.slug)}: () => import(${JSON.stringify(`${BOOK_VIRTUAL_PREFIX}${book.slug}`)}),`,
          )
          .join('\n');
        const practiceLoaderEntries = practiceSlugs
          .map(
            (slug) =>
              `  ${JSON.stringify(slug)}: () => import(${JSON.stringify(`${PRACTICE_VIRTUAL_PREFIX}${slug}`)}),`,
          )
          .join('\n');
        return [
          `export const books = ${JSON.stringify(catalog.books)};`,
          `export const collections = ${JSON.stringify(catalog.collections)};`,
          `export const bookLoaders = {\n${loaderEntries}\n};`,
          `export const practiceLoaders = {\n${practiceLoaderEntries}\n};`,
          `export default { books, collections, bookLoaders, practiceLoaders };`,
          '',
        ].join('\n');
      }

      if (id.startsWith(RESOLVED_BOOK_VIRTUAL_PREFIX)) {
        const slug = id.slice(RESOLVED_BOOK_VIRTUAL_PREFIX.length);
        const book = loadBookBySlugFromDisk(booksDir, slug);
        return `export default ${book ? JSON.stringify(book) : 'undefined'};\n`;
      }

      if (id.startsWith(RESOLVED_PRACTICE_VIRTUAL_PREFIX)) {
        const slug = id.slice(RESOLVED_PRACTICE_VIRTUAL_PREFIX.length);
        const practice = loadBookPracticeBySlugFromDisk(booksDir, slug);
        return `export default ${practice ? JSON.stringify(practice) : 'undefined'};\n`;
      }

      return undefined;
    },

    configureServer(server: ViteDevServer) {
      if (fs.existsSync(booksDir)) {
        server.watcher.add(booksDir);
      }

      const resolvedBooksDir = path.resolve(booksDir);
      const handleBookFileChange = (_event: string, filePath: string) => {
        const resolvedFile = path.resolve(filePath);
        if (!resolvedFile.startsWith(resolvedBooksDir + path.sep)) return;
        if (!/\.(ya?ml|svg|png|webp|jpe?g)$/i.test(resolvedFile)) return;

        const catalogMod = server.moduleGraph.getModuleById(
          RESOLVED_CATALOG_VIRTUAL_ID,
        );
        if (catalogMod) {
          server.moduleGraph.invalidateModule(catalogMod);
        }

        const relPath = path.relative(resolvedBooksDir, resolvedFile);
        const [topSegment] = relPath.split(path.sep);
        if (topSegment && !topSegment.includes('.')) {
          const slugsToInvalidate = new Set<string>([topSegment]);
          const bookDir = path.join(resolvedBooksDir, topSegment);
          const metaInfo = loadBookMeta(bookDir, topSegment, false);
          if (metaInfo?.slug) {
            slugsToInvalidate.add(metaInfo.slug);
          }

          let invalidatedAnyBook = false;
          for (const slug of slugsToInvalidate) {
            const bookMod = server.moduleGraph.getModuleById(
              `${RESOLVED_BOOK_VIRTUAL_PREFIX}${slug}`,
            );
            if (bookMod) {
              server.moduleGraph.invalidateModule(bookMod);
              invalidatedAnyBook = true;
            }
            const practiceMod = server.moduleGraph.getModuleById(
              `${RESOLVED_PRACTICE_VIRTUAL_PREFIX}${slug}`,
            );
            if (practiceMod) {
              server.moduleGraph.invalidateModule(practiceMod);
              invalidatedAnyBook = true;
            }
          }

          // Se book.yaml foi renomeado/removido e nenhum slug bateu, invalida livros e práticas carregados
          if (!invalidatedAnyBook && path.basename(resolvedFile) === 'book.yaml') {
            for (const [modId, mod] of server.moduleGraph.idToModuleMap) {
              if (
                modId.startsWith(RESOLVED_BOOK_VIRTUAL_PREFIX) ||
                modId.startsWith(RESOLVED_PRACTICE_VIRTUAL_PREFIX)
              ) {
                server.moduleGraph.invalidateModule(mod);
              }
            }
          }
        }

        server.ws.send({ type: 'full-reload' });
      };

      server.watcher.on('all', handleBookFileChange);

      server.middlewares.use(ASSETS_URL_PREFIX.slice(0, -1), (req, res, next) => {
        serveBookAsset(booksDir, req, res, next);
      });
    },

    writeBundle(options) {
      const targetOutDir = options.dir ? path.resolve(options.dir) : outDir;
      if (!fs.existsSync(booksDir)) return;

      const dirs = fs
        .readdirSync(booksDir, { withFileTypes: true })
        .filter((entry) => entry.isDirectory());

      for (const dir of dirs) {
        const bookDir = path.join(booksDir, dir.name);
        const bookYamlPath = path.join(bookDir, 'book.yaml');
        if (!fs.existsSync(bookYamlPath)) continue;

        let slug = dir.name;
        try {
          const parsed = parseYamlFile<{ slug?: string }>(bookYamlPath);
          if (parsed && typeof parsed.slug === 'string' && parsed.slug.trim()) {
            slug = parsed.slug.trim();
          }
        } catch {
          // Fallback para o nome da pasta
        }

        const srcAssets = path.join(bookDir, 'assets');
        if (!fs.existsSync(srcAssets)) continue;

        const destAssets = path.join(targetOutDir, 'books-assets', slug, 'assets');
        fs.mkdirSync(path.dirname(destAssets), { recursive: true });
        fs.cpSync(srcAssets, destAssets, { recursive: true });
      }
    },
  };
}

export default booksPlugin;

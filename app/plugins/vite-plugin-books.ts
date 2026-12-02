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
  profileOverride?: BookProfile | null;
  blocks: Block[];
  headings: DocHeading[];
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
}

export interface LoadedBook {
  slug: string;
  meta: BookMeta;
  coverSvgContent: string;
  references: Record<string, ReferenceItem>;
  chapters: Record<string, LoadedDocument>;
  appendices: Record<string, LoadedDocument>;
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

function collectSubBlockTexts(
  subBlocks: readonly SubBlock[] | undefined,
  proseOut: string[],
  codeLinesCounter: { count: number },
): void {
  if (!subBlocks) return;
  for (const sub of subBlocks) {
    collectBlockTexts(sub, proseOut, codeLinesCounter);
  }
}

function collectBlockTexts(
  block: Block | SubBlock,
  proseOut: string[],
  codeLinesCounter: { count: number },
): void {
  switch (block.type) {
    case 'chapter_contract':
      proseOut.push(stripInlineMarkup(block.context));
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
        collectSubBlockTexts(block.proof.blocks, proseOut, codeLinesCounter);
      }
      break;

    case 'quote':
      proseOut.push(stripInlineMarkup(block.text));
      proseOut.push(stripInlineMarkup(block.attribution));
      break;

    case 'formula':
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
      break;

    case 'worked_example':
      proseOut.push(stripInlineMarkup(block.title));
      proseOut.push(stripInlineMarkup(block.setup));
      for (const step of block.steps) {
        proseOut.push(step.label);
        proseOut.push(stripInlineMarkup(step.text));
        if (step.prompt) proseOut.push(stripInlineMarkup(step.prompt));
      }
      if (block.takeaway) proseOut.push(stripInlineMarkup(block.takeaway));
      break;

    case 'checkpoint':
      proseOut.push(stripInlineMarkup(block.title));
      proseOut.push(stripInlineMarkup(block.prompt));
      collectSubBlockTexts(block.answer, proseOut, codeLinesCounter);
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
      collectSubBlockTexts(block.prompt, proseOut, codeLinesCounter);
      collectSubBlockTexts(block.hint, proseOut, codeLinesCounter);
      if (block.solution) {
        proseOut.push(stripInlineMarkup(block.solution.strategy));
        collectSubBlockTexts(block.solution.steps, proseOut, codeLinesCounter);
        if (block.solution.sanity_check) {
          proseOut.push(stripInlineMarkup(block.solution.sanity_check));
        }
        if (block.solution.insight) {
          proseOut.push(stripInlineMarkup(block.solution.insight));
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
    collectBlockTexts(block, currentChunks, dummyCodeCounter);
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
      profileOverride: doc.profile_override,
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
      rawDoc.kind === 'appendix' ? 'appendix' : 'chapter';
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

function loadCatalog(booksDir: string): EstanteCatalog {
  if (!fs.existsSync(booksDir)) {
    return { books: [], collections: [] };
  }

  const collections = loadCollections(booksDir);
  const books: BookSummary[] = [];

  for (const dir of listBookDirectories(booksDir)) {
    const metaInfo = loadBookMeta(dir.bookDir, dir.dirName, true);
    if (!metaInfo) continue;

    const { slug, meta } = metaInfo;
    const coverSvgContent = loadCoverSvg(dir.bookDir, meta);
    const chapters = loadDocSummariesFromDir(
      path.join(dir.bookDir, 'chapters'),
      slug,
    );
    const appendices = loadDocSummariesFromDir(
      path.join(dir.bookDir, 'appendices'),
      slug,
    );
    const docOrder = buildOrderedDocSummaries(meta, chapters, appendices);

    books.push({
      slug,
      meta,
      coverSvgContent,
      docOrder,
    });
  }

  books.sort((a, b) =>
    a.meta.volume.localeCompare(b.meta.volume, 'pt-BR', { numeric: true }),
  );

  return { books, collections };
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
    searchEntries,
  };
}

function loadBookBySlugFromDisk(
  booksDir: string,
  targetSlug: string,
): LoadedBook | null {
  if (!fs.existsSync(booksDir)) return null;

  // Caminho rápido: diretório com o mesmo nome do slug
  const directDir = path.join(booksDir, targetSlug);
  if (fs.existsSync(path.join(directDir, 'book.yaml'))) {
    const directMeta = loadBookMeta(directDir, targetSlug, false);
    if (directMeta && directMeta.slug === targetSlug) {
      return loadSingleBook(directDir, targetSlug);
    }
  }

  // Fallback: varredura quando slug no book.yaml difere do nome da pasta
  for (const dir of listBookDirectories(booksDir)) {
    const metaInfo = loadBookMeta(dir.bookDir, dir.dirName, false);
    if (metaInfo && metaInfo.slug === targetSlug) {
      return loadSingleBook(dir.bookDir, dir.dirName);
    }
  }

  return null;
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
      return undefined;
    },

    load(id: string) {
      if (id === RESOLVED_CATALOG_VIRTUAL_ID) {
        const catalog = loadCatalog(booksDir);
        const loaderEntries = catalog.books
          .map(
            (book) =>
              `  ${JSON.stringify(book.slug)}: () => import(${JSON.stringify(`${BOOK_VIRTUAL_PREFIX}${book.slug}`)}),`,
          )
          .join('\n');
        return [
          `export const books = ${JSON.stringify(catalog.books)};`,
          `export const collections = ${JSON.stringify(catalog.collections)};`,
          `export const bookLoaders = {\n${loaderEntries}\n};`,
          `export default { books, collections, bookLoaders };`,
          '',
        ].join('\n');
      }

      if (id.startsWith(RESOLVED_BOOK_VIRTUAL_PREFIX)) {
        const slug = id.slice(RESOLVED_BOOK_VIRTUAL_PREFIX.length);
        const book = loadBookBySlugFromDisk(booksDir, slug);
        return `export default ${book ? JSON.stringify(book) : 'undefined'};\n`;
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
          }

          // Se book.yaml foi renomeado/removido e nenhum slug bateu, invalida livros carregados
          if (!invalidatedAnyBook && path.basename(resolvedFile) === 'book.yaml') {
            for (const [modId, mod] of server.moduleGraph.idToModuleMap) {
              if (modId.startsWith(RESOLVED_BOOK_VIRTUAL_PREFIX)) {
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

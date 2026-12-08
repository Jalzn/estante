import katex from 'katex';
import {
  createElement,
  Fragment,
  useEffect,
  useState,
  type ReactNode,
} from 'react';
import {
  bookLoaders,
  books as allBookSummaries,
  collections as allLoadedCollections,
  practiceLoaders,
} from 'virtual:estante-catalog';
import type {
  BookSummary,
  DocHeading,
  DocSummary,
  LoadedBook,
  LoadedBookPractice,
  LoadedDocument,
  PracticeDocMeta,
  PracticeProblemIndexItem,
  SearchEntry,
} from '../../plugins/vite-plugin-books';
import type {
  Block,
  BookPart,
  BookProfile,
  BookStatus,
  CollectionItem,
  SubBlock,
} from '../schema/blocks';
import { parseInlineText, type InlineToken } from '../schema/inline';

export type {
  BookSummary,
  CollectionItem,
  DocHeading,
  DocSummary,
  LoadedBook,
  LoadedBookPractice,
  LoadedDocument,
  PracticeDocMeta,
  PracticeProblemIndexItem,
  SearchEntry,
};

const CALLOUT_VARIANT_PREFIX: Partial<Record<string, string>> = {
  definition: 'Definição',
  theorem: 'Teorema',
  proposition: 'Proposição',
};

const bookCache = new Map<string, LoadedBook>();
const inFlightBookLoads = new Map<string, Promise<LoadedBook | undefined>>();
const practiceCache = new Map<string, LoadedBookPractice>();
const inFlightPracticeLoads = new Map<
  string,
  Promise<LoadedBookPractice | undefined>
>();

export function getAllBooks(includePreview?: boolean): BookSummary[] {
  const showPreview = includePreview ?? Boolean(import.meta.env.DEV);
  return allBookSummaries.filter((book) => {
    if (book.meta.status === 'publicado') return true;
    if (!showPreview) return false;
    return book.meta.status === 'revisado' || book.meta.status === 'em_producao';
  });
}

export function getBookSummaryBySlug(slug: string): BookSummary | undefined {
  return allBookSummaries.find((book) => book.slug === slug);
}

export function loadBookBySlug(slug: string): Promise<LoadedBook | undefined> {
  if (!slug) return Promise.resolve(undefined);

  const cached = bookCache.get(slug);
  if (cached) {
    return Promise.resolve(cached);
  }

  const inFlight = inFlightBookLoads.get(slug);
  if (inFlight) {
    return inFlight;
  }

  const loader = bookLoaders[slug];
  if (!loader) {
    return Promise.resolve(undefined);
  }

  const promise = loader()
    .then((mod) => {
      const loaded = mod?.default;
      if (loaded) {
        bookCache.set(slug, loaded);
      }
      return loaded;
    })
    .finally(() => {
      inFlightBookLoads.delete(slug);
    });

  inFlightBookLoads.set(slug, promise);
  return promise;
}

export function prefetchBook(slug: string): void {
  if (!slug || bookCache.has(slug) || inFlightBookLoads.has(slug)) {
    return;
  }
  if (!bookLoaders[slug]) {
    return;
  }
  void loadBookBySlug(slug).catch(() => {
    // Pré-carregamento silencioso: falhas serão tratadas se o usuário abrir o volume.
  });
}

export interface UseBookResult {
  book: LoadedBook | undefined;
  loading: boolean;
  error: string | null;
}

export function useBook(slug: string): UseBookResult {
  const cached = slug ? bookCache.get(slug) : undefined;
  const hasLoader = Boolean(slug && bookLoaders[slug]);

  const [state, setState] = useState<{
    slug: string;
    book: LoadedBook | undefined;
    error: string | null;
  }>(() => ({
    slug,
    book: cached,
    error: null,
  }));

  useEffect(() => {
    if (!slug) return;
    if (bookCache.has(slug) || !bookLoaders[slug]) return;

    let cancelled = false;
    loadBookBySlug(slug)
      .then((loaded) => {
        if (cancelled) return;
        setState({ slug, book: loaded, error: null });
      })
      .catch((err: unknown) => {
        if (cancelled) return;
        const message =
          err instanceof Error
            ? err.message
            : 'Não foi possível carregar o volume.';
        setState({ slug, book: undefined, error: message });
      });

    return () => {
      cancelled = true;
    };
  }, [slug]);

  if (cached) {
    return { book: cached, loading: false, error: null };
  }

  if (!hasLoader) {
    return { book: undefined, loading: false, error: null };
  }

  if (state.slug === slug) {
    if (state.error) {
      return { book: undefined, loading: false, error: state.error };
    }
    if (state.book) {
      return { book: state.book, loading: false, error: null };
    }
  }

  return { book: undefined, loading: true, error: null };
}

export function loadBookPractice(
  slug: string,
): Promise<LoadedBookPractice | undefined> {
  if (!slug) return Promise.resolve(undefined);

  const cached = practiceCache.get(slug);
  if (cached) {
    return Promise.resolve(cached);
  }

  const inFlight = inFlightPracticeLoads.get(slug);
  if (inFlight) {
    return inFlight;
  }

  const loader = practiceLoaders[slug];
  if (!loader) {
    return Promise.resolve(undefined);
  }

  const promise = loader()
    .then((mod) => {
      const loaded = mod?.default;
      if (loaded) {
        practiceCache.set(slug, loaded);
      }
      return loaded;
    })
    .finally(() => {
      inFlightPracticeLoads.delete(slug);
    });

  inFlightPracticeLoads.set(slug, promise);
  return promise;
}

export function prefetchBookPractice(slug: string): void {
  if (!slug || practiceCache.has(slug) || inFlightPracticeLoads.has(slug)) {
    return;
  }
  if (!practiceLoaders[slug]) {
    return;
  }
  void loadBookPractice(slug).catch(() => {
    // Pré-carregamento silencioso: falhas serão tratadas se o usuário abrir a prática.
  });
}

export interface UseBookPracticeResult {
  practice: LoadedBookPractice | undefined;
  loading: boolean;
  error: string | null;
}

export function useBookPractice(slug: string): UseBookPracticeResult {
  const cached = slug ? practiceCache.get(slug) : undefined;
  const hasLoader = Boolean(slug && practiceLoaders[slug]);

  const [state, setState] = useState<{
    slug: string;
    practice: LoadedBookPractice | undefined;
    error: string | null;
  }>(() => ({
    slug,
    practice: cached,
    error: null,
  }));

  useEffect(() => {
    if (!slug) return;
    if (practiceCache.has(slug) || !practiceLoaders[slug]) return;

    let cancelled = false;
    loadBookPractice(slug)
      .then((loaded) => {
        if (cancelled) return;
        setState({ slug, practice: loaded, error: null });
      })
      .catch((err: unknown) => {
        if (cancelled) return;
        const message =
          err instanceof Error
            ? err.message
            : 'Não foi possível carregar os cadernos de prática.';
        setState({ slug, practice: undefined, error: message });
      });

    return () => {
      cancelled = true;
    };
  }, [slug]);

  if (cached) {
    return { practice: cached, loading: false, error: null };
  }

  if (!hasLoader) {
    return { practice: undefined, loading: false, error: null };
  }

  if (state.slug === slug) {
    if (state.error) {
      return { practice: undefined, loading: false, error: state.error };
    }
    if (state.practice) {
      return { practice: state.practice, loading: false, error: null };
    }
  }

  return { practice: undefined, loading: true, error: null };
}

export function getAllCollections(): CollectionItem[] {
  return allLoadedCollections;
}

export function getCollectionBySlug(slug: string): CollectionItem | undefined {
  return allLoadedCollections.find((col) => col.slug === slug);
}

export function getCollectionForBook(
  book: Pick<BookSummary, 'slug' | 'meta'>,
): CollectionItem | undefined {
  if (!book.meta.collection) return undefined;
  return getCollectionBySlug(book.meta.collection);
}

export function getBooksInCollection(collectionSlug: string): BookSummary[];
export function getBooksInCollection<
  T extends Pick<BookSummary, 'slug' | 'meta'>,
>(collectionSlug: string, books: readonly T[]): T[];
export function getBooksInCollection<
  T extends Pick<BookSummary, 'slug' | 'meta'>,
>(
  collectionSlug: string,
  books: readonly T[] = getAllBooks() as unknown as readonly T[],
): T[] {
  return books
    .filter((book) => book.meta.collection === collectionSlug)
    .sort((a, b) => {
      const ordA = a.meta.collection_order ?? Number.MAX_SAFE_INTEGER;
      const ordB = b.meta.collection_order ?? Number.MAX_SAFE_INTEGER;
      if (ordA !== ordB) return ordA - ordB;
      return a.meta.volume.localeCompare(b.meta.volume, 'pt-BR', {
        numeric: true,
      });
    });
}

export function getStandaloneBooks(): BookSummary[];
export function getStandaloneBooks<
  T extends Pick<BookSummary, 'slug' | 'meta'>,
>(books: readonly T[]): T[];
export function getStandaloneBooks<
  T extends Pick<BookSummary, 'slug' | 'meta'>,
>(books: readonly T[] = getAllBooks() as unknown as readonly T[]): T[] {
  const validSlugs = new Set(allLoadedCollections.map((c) => c.slug));
  return books.filter(
    (book) => !book.meta.collection || !validSlugs.has(book.meta.collection),
  );
}

export function getDocOrder(book: LoadedBook | BookSummary): DocSummary[] {
  if ('docOrder' in book) {
    return book.docOrder;
  }

  const ordered: DocSummary[] = [];
  const seen = new Set<string>();

  for (const part of book.meta.parts) {
    for (const chapterId of part.chapters) {
      const doc = book.chapters[chapterId];
      if (doc && !seen.has(doc.id)) {
        seen.add(doc.id);
        ordered.push(doc);
      }
    }
  }

  for (const appendixId of book.meta.appendices ?? []) {
    const doc = book.appendices[appendixId];
    if (doc && !seen.has(doc.id)) {
      seen.add(doc.id);
      ordered.push(doc);
    }
  }

  return ordered;
}

export function getPracticeOrder(book: LoadedBook): PracticeDocMeta[] {
  const ordered: PracticeDocMeta[] = [];
  const seen = new Set<string>();

  for (const part of book.meta.parts) {
    if (part.practice) {
      const practiceMeta = book.practiceMeta?.[part.practice];
      if (practiceMeta && !seen.has(practiceMeta.id)) {
        seen.add(practiceMeta.id);
        ordered.push(practiceMeta);
      }
    }
  }

  for (const setId of book.meta.problem_sets ?? []) {
    const practiceMeta = book.practiceMeta?.[setId];
    if (practiceMeta && !seen.has(practiceMeta.id)) {
      seen.add(practiceMeta.id);
      ordered.push(practiceMeta);
    }
  }

  return ordered;
}

export function getBookDoc(
  book: LoadedBook,
  docId: string,
): LoadedDocument | undefined {
  return book.chapters[docId] ?? book.appendices[docId];
}

export function getBookDocWithPractice(
  book: LoadedBook,
  practiceBundle: LoadedBookPractice | undefined,
  docId: string,
): LoadedDocument | undefined {
  return (
    book.chapters[docId] ??
    book.appendices[docId] ??
    practiceBundle?.practices[docId]
  );
}

export function getPartForDoc(
  book: Pick<BookSummary, 'meta'>,
  docId: string,
): BookPart | undefined {
  return book.meta.parts.find(
    (part) => part.chapters.includes(docId) || part.practice === docId,
  );
}

function getNumericPrefix(docNumber: string): string {
  const trimmed = docNumber.trim();
  if (/^\d+$/.test(trimmed)) {
    return String(parseInt(trimmed, 10));
  }
  return trimmed;
}

export interface ComputedDocLabels {
  calloutLabels: Record<string, string>;
  formulaLabels: Record<string, string>;
}

export function computeCalloutAndFormulaLabels(
  doc: Pick<LoadedDocument, 'number' | 'blocks'>,
): ComputedDocLabels {
  const chapterPrefix = getNumericPrefix(doc.number);
  const calloutLabels: Record<string, string> = {};
  const formulaLabels: Record<string, string> = {};

  const variantCounters: Record<'definition' | 'theorem' | 'proposition', number> = {
    definition: 0,
    theorem: 0,
    proposition: 0,
  };
  let formulaCounter = 0;

  const inspectFormula = (
    block: Extract<Block | SubBlock, { type: 'formula' }>,
  ): void => {
    const isNumbered =
      block.numbered !== undefined ? block.numbered : Boolean(block.id);
    if (!isNumbered) return;

    formulaCounter += 1;
    const label = block.label?.trim() || `(${chapterPrefix}.${formulaCounter})`;
    if (block.id) {
      formulaLabels[block.id] = label;
    }
  };

  const inspectSubBlocks = (subBlocks: readonly SubBlock[] | undefined): void => {
    if (!subBlocks) return;
    for (const sub of subBlocks) {
      if (sub.type === 'formula') {
        inspectFormula(sub);
      }
    }
  };

  for (const block of doc.blocks) {
    if (block.type === 'callout') {
      if (
        block.variant === 'definition' ||
        block.variant === 'theorem' ||
        block.variant === 'proposition'
      ) {
        variantCounters[block.variant] += 1;
        const prefix = CALLOUT_VARIANT_PREFIX[block.variant];
        if (block.id && prefix) {
          calloutLabels[block.id] =
            `${prefix} ${chapterPrefix}.${variantCounters[block.variant]}`;
        }
      }
      inspectSubBlocks(block.blocks);
      if (block.proof) {
        inspectSubBlocks(block.proof.blocks);
      }
    } else if (block.type === 'formula') {
      inspectFormula(block);
    } else if (block.type === 'worked_example') {
      for (const step of block.steps) {
        inspectSubBlocks(step.blocks);
      }
    } else if (block.type === 'checkpoint') {
      inspectSubBlocks(block.answer);
    } else if (block.type === 'exercise') {
      inspectSubBlocks(block.prompt);
      inspectSubBlocks(block.hint);
      if (block.hints) {
        for (const hintTier of block.hints) {
          inspectSubBlocks(hintTier.blocks);
        }
      }
      if (block.solution) {
        inspectSubBlocks(block.solution.steps);
        if (block.solution.alternative_approach) {
          inspectSubBlocks(block.solution.alternative_approach.steps);
        }
      }
    }
  }

  return { calloutLabels, formulaLabels };
}

export function resolveAssetUrl(slug: string, relPath: string): string {
  if (/^(?:https?:|data:|blob:)/i.test(relPath)) {
    return relPath;
  }
  const cleanRel = relPath.replace(/^\.?\//, '');
  const base = (import.meta.env.BASE_URL || '/').replace(/\/+$/, '');
  return `${base}/books-assets/${encodeURIComponent(slug)}/${cleanRel}`;
}

export function resolveInternalLink(
  slug: string,
  currentDocId: string,
  href: string,
): string {
  const trimmed = href.trim();
  if (/^(?:https?:|mailto:|tel:)/i.test(trimmed)) {
    return trimmed;
  }
  if (trimmed.startsWith('/')) {
    return trimmed;
  }
  if (trimmed.startsWith('#')) {
    return `/livros/${slug}/${currentDocId}${trimmed}`;
  }
  const hashIdx = trimmed.indexOf('#');
  if (hashIdx !== -1) {
    const targetDoc = trimmed.slice(0, hashIdx);
    const anchor = trimmed.slice(hashIdx + 1);
    const resolvedDoc = targetDoc || currentDocId;
    return `/livros/${slug}/${resolvedDoc}#${anchor}`;
  }
  return `/livros/${slug}/${trimmed}`;
}

export function getProfileLabel(profile: BookProfile): string {
  switch (profile) {
    case 'introdutorio':
      return 'Introdutório';
    case 'pratico':
      return 'Prático';
    case 'academico':
      return 'Acadêmico';
  }
}

export function getStatusLabel(status: BookStatus): string {
  switch (status) {
    case 'publicado':
      return 'Publicado';
    case 'revisado':
      return 'Prévia · Revisado';
    case 'em_producao':
      return 'Prévia · Em produção';
    case 'planejado':
      return 'Planejado';
  }
}

export function formatBookCounts(
  book: Pick<BookSummary, 'slug' | 'meta'>,
): string {
  const chapterCount = book.meta.parts.reduce(
    (sum, part) => sum + part.chapters.length,
    0,
  );
  const practiceIds = new Set<string>();
  for (const part of book.meta.parts) {
    if (part.practice) {
      practiceIds.add(part.practice);
    }
  }
  for (const setId of book.meta.problem_sets ?? []) {
    practiceIds.add(setId);
  }
  const practiceCount = practiceIds.size;
  const appendixCount = book.meta.appendices?.length ?? 0;

  const segments: string[] = [
    chapterCount === 1 ? '1 capítulo' : `${chapterCount} capítulos`,
  ];
  if (practiceCount > 0) {
    segments.push(
      practiceCount === 1 ? '1 prática' : `${practiceCount} práticas`,
    );
  }
  if (appendixCount > 0) {
    segments.push(
      appendixCount === 1 ? '1 apêndice' : `${appendixCount} apêndices`,
    );
  }
  return segments.join(' · ');
}

function renderTokensSimple(
  tokens: readonly InlineToken[],
  keyPrefix: string,
): ReactNode[] {
  return tokens.map((token, idx) => {
    const key = `${keyPrefix}-${idx}`;
    switch (token.type) {
      case 'text':
        return createElement(Fragment, { key }, token.value);
      case 'code':
        return createElement('code', { key, className: 'inline-code' }, token.value);
      case 'math': {
        const html = katex.renderToString(token.latex, {
          throwOnError: false,
          strict: 'ignore',
        });
        return createElement('span', {
          key,
          className: 'katex-inline',
          dangerouslySetInnerHTML: { __html: html },
        });
      }
      case 'bold':
        return createElement(
          'strong',
          { key },
          ...renderTokensSimple(token.children, `${key}-b`),
        );
      case 'italic':
        return createElement(
          'em',
          { key },
          ...renderTokensSimple(token.children, `${key}-i`),
        );
      case 'link':
        return createElement(
          Fragment,
          { key },
          ...renderTokensSimple(token.label, `${key}-l`),
        );
      case 'cite':
        return null;
    }
  });
}

/**
 * Renderiza `InlineText` sem links aninhados (ideal para títulos, resumos,
 * pré-requisitos e itens de sumário que já vivem dentro de `<Link>` ou `<h1..3>`).
 */
export function renderInlineSimple(input: string): ReactNode[] {
  return renderTokensSimple(parseInlineText(input), 'in');
}

import { useCallback, useEffect, useMemo, useState } from 'react';

export const BOOKMARKS_STORE_VERSION = 1 as const;
export const MAX_BOOKMARK_NOTE_CHARS = 280;
export const BOOKMARKS_CHANGE_EVENT = 'estante-bookmarks-change';

export interface ProblemBookmark {
  itemId: string;
  docId: string;
  savedAt: number;
  note?: string;
}

export interface BookBookmarksStore {
  version: 1;
  slug: string;
  items: Record<string, ProblemBookmark>;
}

export interface ToggleProblemBookmarkInput {
  itemId: string;
  docId: string;
  note?: string;
}

export type ImportBookmarksResult =
  | { ok: true; importedCount: number }
  | { ok: false; error: string };

export interface UseBookBookmarksReturn {
  store: BookBookmarksStore;
  items: ProblemBookmark[];
  count: number;
  isBookmarked: (itemId: string) => boolean;
  toggle: (input: ToggleProblemBookmarkInput) => boolean;
  setNote: (itemId: string, docId: string, note: string) => void;
  remove: (itemId: string) => void;
  exportJson: () => string;
  importJson: (rawJson: string) => ImportBookmarksResult;
}

type Listener = () => void;
const bookmarkListeners = new Map<string, Set<Listener>>();

export function getBookmarksStorageKey(slug: string): string {
  return `estante-bookmarks:${slug}`;
}

export function createEmptyBookBookmarksStore(
  slug: string,
): BookBookmarksStore {
  return {
    version: BOOKMARKS_STORE_VERSION,
    slug,
    items: {},
  };
}

function getStorage(): Storage | null {
  try {
    if (typeof window !== 'undefined' && window.localStorage) {
      return window.localStorage;
    }
  } catch {
    return null;
  }
  try {
    const candidate = (globalThis as { localStorage?: Storage }).localStorage;
    if (candidate) {
      return candidate;
    }
  } catch {
    return null;
  }
  return null;
}

function hasOwn(obj: object, key: string): boolean {
  return Object.prototype.hasOwnProperty.call(obj, key);
}

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function normalizeNote(note: string | undefined): string | undefined {
  if (note === undefined) return undefined;
  const normalized = note.trim().slice(0, MAX_BOOKMARK_NOTE_CHARS);
  return normalized.length > 0 ? normalized : undefined;
}

function notifyBookmarkListeners(slug: string): void {
  const listeners = bookmarkListeners.get(slug);
  if (listeners) {
    for (const listener of listeners) {
      listener();
    }
  }
  if (
    typeof window !== 'undefined' &&
    typeof window.dispatchEvent === 'function' &&
    typeof CustomEvent !== 'undefined'
  ) {
    try {
      window.dispatchEvent(
        new CustomEvent(BOOKMARKS_CHANGE_EVENT, { detail: { slug } }),
      );
    } catch {
      // ignora em ambientes sem suporte completo a CustomEvent
    }
  }
}

export function subscribeBookBookmarks(
  slug: string,
  listener: Listener,
): () => void {
  let listeners = bookmarkListeners.get(slug);
  if (!listeners) {
    listeners = new Set<Listener>();
    bookmarkListeners.set(slug, listeners);
  }
  listeners.add(listener);

  return () => {
    listeners?.delete(listener);
    if (listeners && listeners.size === 0) {
      bookmarkListeners.delete(slug);
    }
  };
}

function validateProblemBookmark(
  raw: unknown,
  expectedKey: string,
): ProblemBookmark | null {
  if (!isPlainObject(raw)) return null;
  if (typeof raw.itemId !== 'string' || raw.itemId.trim().length === 0) {
    return null;
  }
  if (raw.itemId !== expectedKey) return null;
  if (typeof raw.docId !== 'string' || raw.docId.trim().length === 0) {
    return null;
  }
  if (
    typeof raw.savedAt !== 'number' ||
    !Number.isFinite(raw.savedAt) ||
    raw.savedAt < 0
  ) {
    return null;
  }
  if (raw.note !== undefined && typeof raw.note !== 'string') {
    return null;
  }

  const bookmark: ProblemBookmark = {
    itemId: raw.itemId,
    docId: raw.docId,
    savedAt: raw.savedAt,
  };
  const normalizedNote = normalizeNote(raw.note);
  if (normalizedNote !== undefined) {
    bookmark.note = normalizedNote;
  }
  return bookmark;
}

function validateBookBookmarksStore(
  raw: unknown,
  expectedSlug: string,
): { ok: true; store: BookBookmarksStore } | { ok: false; error: string } {
  if (!isPlainObject(raw)) {
    return {
      ok: false,
      error: 'Formato inválido: o arquivo de marcações deve ser um objeto JSON.',
    };
  }
  if (raw.version !== BOOKMARKS_STORE_VERSION) {
    return {
      ok: false,
      error: `Versão de marcações não suportada: ${String(raw.version)}.`,
    };
  }
  if (typeof raw.slug !== 'string' || raw.slug.trim().length === 0) {
    return {
      ok: false,
      error: 'Campo "slug" ausente ou inválido nas marcações.',
    };
  }
  if (raw.slug !== expectedSlug) {
    return {
      ok: false,
      error: `Marcações pertencem ao livro "${raw.slug}", mas o livro atual é "${expectedSlug}".`,
    };
  }
  if (!isPlainObject(raw.items)) {
    return {
      ok: false,
      error: 'Campo "items" ausente ou inválido nas marcações.',
    };
  }

  const items: Record<string, ProblemBookmark> = {};
  for (const [key, value] of Object.entries(raw.items)) {
    const validated = validateProblemBookmark(value, key);
    if (!validated) {
      return {
        ok: false,
        error: `Marcação inválida para o item "${key}".`,
      };
    }
    items[key] = validated;
  }

  return {
    ok: true,
    store: {
      version: BOOKMARKS_STORE_VERSION,
      slug: expectedSlug,
      items,
    },
  };
}

function persistBookBookmarks(store: BookBookmarksStore): void {
  const storage = getStorage();
  if (!storage) return;
  try {
    storage.setItem(getBookmarksStorageKey(store.slug), JSON.stringify(store));
  } catch {
    // ignora erro de quota/privacidade
  }
}

export function getBookBookmarks(slug: string): BookBookmarksStore {
  const storage = getStorage();
  if (!storage) return createEmptyBookBookmarksStore(slug);

  let rawText: string | null = null;
  try {
    rawText = storage.getItem(getBookmarksStorageKey(slug));
  } catch {
    return createEmptyBookBookmarksStore(slug);
  }
  if (!rawText) return createEmptyBookBookmarksStore(slug);

  let parsed: unknown;
  try {
    parsed = JSON.parse(rawText);
  } catch {
    return createEmptyBookBookmarksStore(slug);
  }

  if (
    !isPlainObject(parsed) ||
    parsed.version !== BOOKMARKS_STORE_VERSION ||
    !isPlainObject(parsed.items)
  ) {
    return createEmptyBookBookmarksStore(slug);
  }

  const items: Record<string, ProblemBookmark> = {};
  for (const [key, value] of Object.entries(parsed.items)) {
    const valid = validateProblemBookmark(value, key);
    if (valid) {
      items[key] = valid;
    }
  }

  return {
    version: BOOKMARKS_STORE_VERSION,
    slug,
    items,
  };
}

export function isProblemBookmarked(slug: string, itemId: string): boolean {
  const store = getBookBookmarks(slug);
  return hasOwn(store.items, itemId);
}

export function toggleProblemBookmark(
  slug: string,
  input: ToggleProblemBookmarkInput,
): boolean {
  const store = getBookBookmarks(slug);
  const nextItems: Record<string, ProblemBookmark> = { ...store.items };

  if (hasOwn(nextItems, input.itemId)) {
    delete nextItems[input.itemId];
    persistBookBookmarks({ ...store, items: nextItems });
    notifyBookmarkListeners(slug);
    return false;
  }

  const bookmark: ProblemBookmark = {
    itemId: input.itemId,
    docId: input.docId,
    savedAt: Date.now(),
  };
  const normalizedNote = normalizeNote(input.note);
  if (normalizedNote !== undefined) {
    bookmark.note = normalizedNote;
  }

  nextItems[input.itemId] = bookmark;
  persistBookBookmarks({ ...store, items: nextItems });
  notifyBookmarkListeners(slug);
  return true;
}

export function setProblemBookmarkNote(
  slug: string,
  itemId: string,
  docId: string,
  note: string,
): void {
  const store = getBookBookmarks(slug);
  const existing = hasOwn(store.items, itemId)
    ? store.items[itemId]
    : undefined;
  const normalizedNote = normalizeNote(note);

  const nextBookmark: ProblemBookmark = {
    itemId,
    docId: docId || existing?.docId || '',
    savedAt: existing ? existing.savedAt : Date.now(),
  };
  if (normalizedNote !== undefined) {
    nextBookmark.note = normalizedNote;
  }

  const nextItems: Record<string, ProblemBookmark> = {
    ...store.items,
    [itemId]: nextBookmark,
  };
  persistBookBookmarks({ ...store, items: nextItems });
  notifyBookmarkListeners(slug);
}

export function removeProblemBookmark(slug: string, itemId: string): void {
  const store = getBookBookmarks(slug);
  if (!hasOwn(store.items, itemId)) return;

  const nextItems: Record<string, ProblemBookmark> = { ...store.items };
  delete nextItems[itemId];
  persistBookBookmarks({ ...store, items: nextItems });
  notifyBookmarkListeners(slug);
}

export function exportBookmarksJson(slug: string): string {
  const store = getBookBookmarks(slug);
  return JSON.stringify(store, null, 2);
}

export function importBookmarksJson(
  slug: string,
  rawJson: string,
): ImportBookmarksResult {
  let parsed: unknown;
  try {
    parsed = JSON.parse(rawJson);
  } catch {
    return { ok: false, error: 'JSON inválido ou malformado.' };
  }

  const validated = validateBookBookmarksStore(parsed, slug);
  if (!validated.ok) {
    return validated;
  }

  const current = getBookBookmarks(slug);
  const mergedItems: Record<string, ProblemBookmark> = { ...current.items };
  const incomingEntries = Object.entries(validated.store.items);

  for (const [itemId, incoming] of incomingEntries) {
    const existing = hasOwn(mergedItems, itemId)
      ? mergedItems[itemId]
      : undefined;
    if (!existing || incoming.savedAt >= existing.savedAt) {
      mergedItems[itemId] = incoming;
    }
  }

  persistBookBookmarks({
    version: BOOKMARKS_STORE_VERSION,
    slug,
    items: mergedItems,
  });
  notifyBookmarkListeners(slug);

  return {
    ok: true,
    importedCount: incomingEntries.length,
  };
}

export function useBookBookmarks(slug: string): UseBookBookmarksReturn {
  const [store, setStore] = useState<BookBookmarksStore>(() =>
    getBookBookmarks(slug),
  );

  useEffect(() => {
    setStore(getBookBookmarks(slug));
    const sync = () => setStore(getBookBookmarks(slug));
    const unsubscribe = subscribeBookBookmarks(slug, sync);

    const onStorage = (event: StorageEvent) => {
      if (event.key === null || event.key === getBookmarksStorageKey(slug)) {
        sync();
      }
    };

    if (typeof window !== 'undefined') {
      window.addEventListener('storage', onStorage);
    }

    return () => {
      unsubscribe();
      if (typeof window !== 'undefined') {
        window.removeEventListener('storage', onStorage);
      }
    };
  }, [slug]);

  const items = useMemo(
    () =>
      Object.values(store.items).sort((a, b) =>
        b.savedAt !== a.savedAt
          ? b.savedAt - a.savedAt
          : a.itemId.localeCompare(b.itemId),
      ),
    [store],
  );

  const count = items.length;

  const isBookmarked = useCallback(
    (itemId: string) => hasOwn(store.items, itemId),
    [store],
  );

  const toggle = useCallback(
    (input: ToggleProblemBookmarkInput) => toggleProblemBookmark(slug, input),
    [slug],
  );

  const setNote = useCallback(
    (itemId: string, docId: string, note: string) =>
      setProblemBookmarkNote(slug, itemId, docId, note),
    [slug],
  );

  const remove = useCallback(
    (itemId: string) => removeProblemBookmark(slug, itemId),
    [slug],
  );

  const exportJson = useCallback(() => exportBookmarksJson(slug), [slug]);

  const importJson = useCallback(
    (rawJson: string) => importBookmarksJson(slug, rawJson),
    [slug],
  );

  return {
    store,
    items,
    count,
    isBookmarked,
    toggle,
    setNote,
    remove,
    exportJson,
    importJson,
  };
}

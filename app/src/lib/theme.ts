import { useCallback, useEffect, useState } from 'react';
import type { ChapterKind } from '../schema';

export type ReaderTheme = 'light' | 'sepia' | 'dark';
export type ReaderFontSize = '16' | '18' | '20' | '22' | '24' | '26';
export type ReaderWidth = 'narrow' | 'default' | 'wide';
export type ReaderFontFamily = 'serif' | 'sans';

export const THEME_STORAGE_KEY = 'estante-theme';
export const FONT_SIZE_STORAGE_KEY = 'estante-font-size';
export const WIDTH_STORAGE_KEY = 'estante-width';
export const FONT_FAMILY_STORAGE_KEY = 'estante-font-family';
export const PROOFS_OPEN_STORAGE_KEY = 'estante-proofs-open';

const THEME_META_COLOR: Record<ReaderTheme, string> = {
  light: '#f8f7f3',
  sepia: '#f2e7d3',
  dark: '#161717',
};

const WIDTH_TOKENS: Record<
  ReaderWidth,
  { measure: string; wide: string; formula: string }
> = {
  narrow: { measure: '60ch', wide: '820px', formula: '720px' },
  default: { measure: '68ch', wide: '920px', formula: '780px' },
  wide: { measure: '84ch', wide: '1120px', formula: '960px' },
};

const VALID_THEMES: readonly ReaderTheme[] = ['light', 'sepia', 'dark'];
export const VALID_FONT_SIZES: readonly ReaderFontSize[] = [
  '16',
  '18',
  '20',
  '22',
  '24',
  '26',
];
const VALID_WIDTHS: readonly ReaderWidth[] = ['narrow', 'default', 'wide'];
const VALID_FONT_FAMILIES: readonly ReaderFontFamily[] = ['serif', 'sans'];

type Listener = () => void;
const themeListeners = new Set<Listener>();
const fontSizeListeners = new Set<Listener>();
const widthListeners = new Set<Listener>();
const fontFamilyListeners = new Set<Listener>();
const proofsOpenListeners = new Set<Listener>();
const progressListeners = new Map<string, Set<Listener>>();

function isValidTheme(value: string | null): value is ReaderTheme {
  return value !== null && (VALID_THEMES as readonly string[]).includes(value);
}

function isValidFontSize(value: string | null): value is ReaderFontSize {
  return (
    value !== null && (VALID_FONT_SIZES as readonly string[]).includes(value)
  );
}

function isValidWidth(value: string | null): value is ReaderWidth {
  return value !== null && (VALID_WIDTHS as readonly string[]).includes(value);
}

function isValidFontFamily(value: string | null): value is ReaderFontFamily {
  return (
    value !== null &&
    (VALID_FONT_FAMILIES as readonly string[]).includes(value)
  );
}

export function getStoredTheme(): ReaderTheme {
  if (typeof window === 'undefined') return 'light';
  try {
    const param = new URLSearchParams(window.location.search).get('theme');
    if (isValidTheme(param)) return param;
  } catch {
    // URLSearchParams indisponível
  }
  try {
    const stored = window.localStorage.getItem(THEME_STORAGE_KEY);
    if (isValidTheme(stored)) return stored;
  } catch {
    // localStorage indisponível
  }
  const domTheme = document.documentElement.dataset.theme ?? null;
  if (isValidTheme(domTheme)) return domTheme;
  return 'light';
}

export function applyTheme(theme: ReaderTheme): void {
  if (typeof document !== 'undefined') {
    document.documentElement.dataset.theme = theme;
    const metaTheme = document.querySelector<HTMLMetaElement>(
      'meta[name="theme-color"]',
    );
    if (metaTheme) {
      metaTheme.content = THEME_META_COLOR[theme];
    }
  }
  if (typeof window !== 'undefined') {
    try {
      window.localStorage.setItem(THEME_STORAGE_KEY, theme);
    } catch {
      // ignora erro de quota/privacidade
    }
  }
  for (const listener of themeListeners) {
    listener();
  }
}

export function getNextTheme(current: ReaderTheme): ReaderTheme {
  const index = VALID_THEMES.indexOf(current);
  return VALID_THEMES[(index + 1) % VALID_THEMES.length] ?? 'light';
}

export function getThemeLabel(theme: ReaderTheme): string {
  switch (theme) {
    case 'light':
      return 'Claro';
    case 'sepia':
      return 'Sépia';
    case 'dark':
      return 'Escuro';
  }
}

export function getStoredFontSize(): ReaderFontSize {
  if (typeof window === 'undefined') return '20';
  try {
    const stored = window.localStorage.getItem(FONT_SIZE_STORAGE_KEY);
    if (isValidFontSize(stored)) return stored;
  } catch {
    // localStorage indisponível
  }
  return '20';
}

export function applyFontSize(size: ReaderFontSize): void {
  if (typeof document !== 'undefined') {
    document.documentElement.style.setProperty('--reading-size', `${size}px`);
  }
  if (typeof window !== 'undefined') {
    try {
      window.localStorage.setItem(FONT_SIZE_STORAGE_KEY, size);
    } catch {
      // ignora erro de quota/privacidade
    }
  }
  for (const listener of fontSizeListeners) {
    listener();
  }
}

export function getStoredWidth(): ReaderWidth {
  if (typeof window === 'undefined') return 'default';
  try {
    const stored = window.localStorage.getItem(WIDTH_STORAGE_KEY);
    if (isValidWidth(stored)) return stored;
  } catch {
    // localStorage indisponível
  }
  return 'default';
}

export function applyWidth(width: ReaderWidth): void {
  const tokens = WIDTH_TOKENS[width];
  if (typeof document !== 'undefined') {
    document.documentElement.style.setProperty(
      '--reading-measure',
      tokens.measure,
    );
    document.documentElement.style.setProperty('--reading-wide', tokens.wide);
    document.documentElement.style.setProperty(
      '--reading-formula-width',
      tokens.formula,
    );
  }
  if (typeof window !== 'undefined') {
    try {
      window.localStorage.setItem(WIDTH_STORAGE_KEY, width);
    } catch {
      // ignora erro de quota/privacidade
    }
  }
  for (const listener of widthListeners) {
    listener();
  }
}

export function getStoredFontFamily(): ReaderFontFamily {
  if (typeof window === 'undefined') return 'serif';
  try {
    const stored = window.localStorage.getItem(FONT_FAMILY_STORAGE_KEY);
    if (isValidFontFamily(stored)) return stored;
  } catch {
    // localStorage indisponível
  }
  return 'serif';
}

export function applyFontFamily(family: ReaderFontFamily): void {
  if (typeof document !== 'undefined') {
    document.documentElement.style.setProperty(
      '--reading-font',
      family === 'sans' ? 'var(--font-sans)' : 'var(--font-serif)',
    );
  }
  if (typeof window !== 'undefined') {
    try {
      window.localStorage.setItem(FONT_FAMILY_STORAGE_KEY, family);
    } catch {
      // ignora erro de quota/privacidade
    }
  }
  for (const listener of fontFamilyListeners) {
    listener();
  }
}

export function getStoredProofsDefaultOpen(): boolean {
  if (typeof window === 'undefined') return false;
  try {
    return window.localStorage.getItem(PROOFS_OPEN_STORAGE_KEY) === 'true';
  } catch {
    // localStorage indisponível
  }
  return false;
}

export function setProofsDefaultOpen(open: boolean): void {
  if (typeof window !== 'undefined') {
    try {
      window.localStorage.setItem(
        PROOFS_OPEN_STORAGE_KEY,
        open ? 'true' : 'false',
      );
    } catch {
      // ignora erro de quota/privacidade
    }
  }
  for (const listener of proofsOpenListeners) {
    listener();
  }
}

export function resetReadingPreferences(): void {
  applyFontSize('20');
  applyWidth('default');
  applyFontFamily('serif');
  setProofsDefaultOpen(false);
}

export function useTheme() {
  const [theme, setThemeState] = useState<ReaderTheme>(() => getStoredTheme());

  useEffect(() => {
    const sync = () => setThemeState(getStoredTheme());
    themeListeners.add(sync);

    const onStorage = (event: StorageEvent) => {
      if (event.key === THEME_STORAGE_KEY) {
        const next = getStoredTheme();
        if (typeof document !== 'undefined') {
          document.documentElement.dataset.theme = next;
        }
        setThemeState(next);
      }
    };
    window.addEventListener('storage', onStorage);

    return () => {
      themeListeners.delete(sync);
      window.removeEventListener('storage', onStorage);
    };
  }, []);

  const setTheme = useCallback((next: ReaderTheme) => {
    applyTheme(next);
  }, []);

  const cycleTheme = useCallback(() => {
    applyTheme(getNextTheme(getStoredTheme()));
  }, []);

  return { theme, setTheme, cycleTheme };
}

export function useFontSize() {
  const [fontSize, setFontSizeState] = useState<ReaderFontSize>(() =>
    getStoredFontSize(),
  );

  useEffect(() => {
    const sync = () => setFontSizeState(getStoredFontSize());
    fontSizeListeners.add(sync);

    const onStorage = (event: StorageEvent) => {
      if (event.key === FONT_SIZE_STORAGE_KEY) {
        const next = getStoredFontSize();
        if (typeof document !== 'undefined') {
          document.documentElement.style.setProperty(
            '--reading-size',
            `${next}px`,
          );
        }
        setFontSizeState(next);
      }
    };
    window.addEventListener('storage', onStorage);

    return () => {
      fontSizeListeners.delete(sync);
      window.removeEventListener('storage', onStorage);
    };
  }, []);

  const setFontSize = useCallback((next: ReaderFontSize) => {
    applyFontSize(next);
  }, []);

  return { fontSize, setFontSize };
}

export function useReadingWidth() {
  const [width, setWidthState] = useState<ReaderWidth>(() => getStoredWidth());

  useEffect(() => {
    const sync = () => setWidthState(getStoredWidth());
    widthListeners.add(sync);

    const onStorage = (event: StorageEvent) => {
      if (event.key === WIDTH_STORAGE_KEY) {
        const next = getStoredWidth();
        const tokens = WIDTH_TOKENS[next];
        if (typeof document !== 'undefined') {
          document.documentElement.style.setProperty(
            '--reading-measure',
            tokens.measure,
          );
          document.documentElement.style.setProperty(
            '--reading-wide',
            tokens.wide,
          );
          document.documentElement.style.setProperty(
            '--reading-formula-width',
            tokens.formula,
          );
        }
        setWidthState(next);
      }
    };
    window.addEventListener('storage', onStorage);

    return () => {
      widthListeners.delete(sync);
      window.removeEventListener('storage', onStorage);
    };
  }, []);

  const setWidth = useCallback((next: ReaderWidth) => {
    applyWidth(next);
  }, []);

  return { width, setWidth };
}

export function useReadingFont() {
  const [fontFamily, setFontFamilyState] = useState<ReaderFontFamily>(() =>
    getStoredFontFamily(),
  );

  useEffect(() => {
    const sync = () => setFontFamilyState(getStoredFontFamily());
    fontFamilyListeners.add(sync);

    const onStorage = (event: StorageEvent) => {
      if (event.key === FONT_FAMILY_STORAGE_KEY) {
        const next = getStoredFontFamily();
        if (typeof document !== 'undefined') {
          document.documentElement.style.setProperty(
            '--reading-font',
            next === 'sans' ? 'var(--font-sans)' : 'var(--font-serif)',
          );
        }
        setFontFamilyState(next);
      }
    };
    window.addEventListener('storage', onStorage);

    return () => {
      fontFamilyListeners.delete(sync);
      window.removeEventListener('storage', onStorage);
    };
  }, []);

  const setFontFamily = useCallback((next: ReaderFontFamily) => {
    applyFontFamily(next);
  }, []);

  return { fontFamily, setFontFamily };
}

export function useProofsDefaultOpen() {
  const [proofsDefaultOpen, setProofsDefaultOpenState] = useState<boolean>(() =>
    getStoredProofsDefaultOpen(),
  );

  useEffect(() => {
    const sync = () => setProofsDefaultOpenState(getStoredProofsDefaultOpen());
    proofsOpenListeners.add(sync);

    const onStorage = (event: StorageEvent) => {
      if (event.key === PROOFS_OPEN_STORAGE_KEY) {
        setProofsDefaultOpenState(getStoredProofsDefaultOpen());
      }
    };
    window.addEventListener('storage', onStorage);

    return () => {
      proofsOpenListeners.delete(sync);
      window.removeEventListener('storage', onStorage);
    };
  }, []);

  const updateProofsDefaultOpen = useCallback((open: boolean) => {
    setProofsDefaultOpen(open);
  }, []);

  return {
    proofsDefaultOpen,
    setProofsDefaultOpen: updateProofsDefaultOpen,
  };
}

function getReadStorageKey(slug: string): string {
  return `estante-read:${slug}`;
}

function notifyProgress(slug: string): void {
  const set = progressListeners.get(slug);
  if (!set) return;
  for (const listener of set) {
    listener();
  }
}

export function getReadDocs(slug: string): string[] {
  if (typeof window === 'undefined') return [];
  try {
    const raw = window.localStorage.getItem(getReadStorageKey(slug));
    if (!raw) return [];
    const parsed: unknown = JSON.parse(raw);
    if (Array.isArray(parsed)) {
      return parsed.filter((item): item is string => typeof item === 'string');
    }
  } catch {
    // JSON corrompido ou storage bloqueado
  }
  return [];
}

function saveReadDocs(slug: string, docIds: string[]): string[] {
  const unique = Array.from(new Set(docIds));
  if (typeof window !== 'undefined') {
    try {
      window.localStorage.setItem(
        getReadStorageKey(slug),
        JSON.stringify(unique),
      );
    } catch {
      // ignora erro de storage
    }
  }
  notifyProgress(slug);
  return unique;
}

export function markDocAsRead(slug: string, docId: string): string[] {
  const current = getReadDocs(slug);
  if (current.includes(docId)) return current;
  return saveReadDocs(slug, [...current, docId]);
}

export function toggleDocRead(slug: string, docId: string): string[] {
  const current = getReadDocs(slug);
  if (current.includes(docId)) {
    return saveReadDocs(
      slug,
      current.filter((id) => id !== docId),
    );
  }
  return saveReadDocs(slug, [...current, docId]);
}

export function useReadingProgress(slug: string) {
  const [readIds, setReadIds] = useState<string[]>(() => getReadDocs(slug));

  useEffect(() => {
    setReadIds(getReadDocs(slug));
    const sync = () => setReadIds(getReadDocs(slug));
    let listeners = progressListeners.get(slug);
    if (!listeners) {
      listeners = new Set<Listener>();
      progressListeners.set(slug, listeners);
    }
    listeners.add(sync);

    const onStorage = (event: StorageEvent) => {
      if (event.key === getReadStorageKey(slug)) {
        setReadIds(getReadDocs(slug));
      }
    };
    window.addEventListener('storage', onStorage);

    return () => {
      listeners?.delete(sync);
      if (listeners && listeners.size === 0) {
        progressListeners.delete(slug);
      }
      window.removeEventListener('storage', onStorage);
    };
  }, [slug]);

  const isRead = useCallback(
    (docId: string) => readIds.includes(docId),
    [readIds],
  );

  const markRead = useCallback(
    (docId: string) => {
      markDocAsRead(slug, docId);
    },
    [slug],
  );

  const toggleRead = useCallback(
    (docId: string) => {
      toggleDocRead(slug, docId);
    },
    [slug],
  );

  return { readIds, isRead, markRead, toggleRead };
}

export interface LastReadPosition {
  docId: string;
  scrollPct: number;
  updatedAt: number;
}

const lastReadListeners = new Map<string, Set<Listener>>();

function getLastReadStorageKey(slug: string): string {
  return `estante-last:${slug}`;
}

function notifyLastRead(slug: string): void {
  const set = lastReadListeners.get(slug);
  if (!set) return;
  for (const listener of set) {
    listener();
  }
}

export function getLastRead(slug: string): LastReadPosition | null {
  if (typeof window === 'undefined') return null;
  try {
    const raw = window.localStorage.getItem(getLastReadStorageKey(slug));
    if (!raw) return null;
    const parsed: unknown = JSON.parse(raw);
    if (
      parsed &&
      typeof parsed === 'object' &&
      'docId' in parsed &&
      typeof (parsed as { docId?: unknown }).docId === 'string' &&
      'scrollPct' in parsed &&
      typeof (parsed as { scrollPct?: unknown }).scrollPct === 'number'
    ) {
      const p = parsed as {
        docId: string;
        scrollPct: number;
        updatedAt?: number;
      };
      return {
        docId: p.docId,
        scrollPct: Math.max(0, Math.min(100, Math.round(p.scrollPct))),
        updatedAt: typeof p.updatedAt === 'number' ? p.updatedAt : Date.now(),
      };
    }
  } catch {
    // JSON corrompido ou storage bloqueado
  }
  return null;
}

export function saveLastRead(
  slug: string,
  docId: string,
  scrollPct: number,
): void {
  const clamped = Math.max(0, Math.min(100, Math.round(scrollPct)));
  const entry: LastReadPosition = {
    docId,
    scrollPct: clamped,
    updatedAt: Date.now(),
  };
  if (typeof window !== 'undefined') {
    try {
      window.localStorage.setItem(
        getLastReadStorageKey(slug),
        JSON.stringify(entry),
      );
    } catch {
      // ignora erro de storage
    }
  }
  notifyLastRead(slug);
}

export function useLastRead(slug: string): LastReadPosition | null {
  const [lastRead, setLastRead] = useState<LastReadPosition | null>(() =>
    getLastRead(slug),
  );

  useEffect(() => {
    setLastRead(getLastRead(slug));
    const sync = () => setLastRead(getLastRead(slug));
    let listeners = lastReadListeners.get(slug);
    if (!listeners) {
      listeners = new Set<Listener>();
      lastReadListeners.set(slug, listeners);
    }
    listeners.add(sync);

    const onStorage = (event: StorageEvent) => {
      if (event.key === getLastReadStorageKey(slug)) {
        setLastRead(getLastRead(slug));
      }
    };
    window.addEventListener('storage', onStorage);

    return () => {
      listeners?.delete(sync);
      if (listeners && listeners.size === 0) {
        lastReadListeners.delete(slug);
      }
      window.removeEventListener('storage', onStorage);
    };
  }, [slug]);

  return lastRead;
}

export interface ActiveReadingDocRef {
  id: string;
  kind: ChapterKind;
  number: string;
  title: string;
}

export interface ActiveReadingBookInput {
  slug: string;
  docOrder: readonly ActiveReadingDocRef[];
}

export interface ActiveReadingBook<
  T extends ActiveReadingBookInput = ActiveReadingBookInput,
> {
  book: T;
  lastRead: LastReadPosition;
  doc: ActiveReadingDocRef;
  readCount: number;
  totalDocs: number;
  progressPct: number;
}

export function getActiveReadingBooks<T extends ActiveReadingBookInput>(
  books: readonly T[],
): ActiveReadingBook<T>[] {
  if (typeof window === 'undefined') return [];

  const active: ActiveReadingBook<T>[] = [];
  for (const book of books) {
    const lastRead = getLastRead(book.slug);
    if (!lastRead) continue;

    const doc = book.docOrder.find((item) => item.id === lastRead.docId);
    if (!doc) continue;

    const readSet = new Set(getReadDocs(book.slug));
    const totalDocs = book.docOrder.length;
    const readCount = book.docOrder.filter((item) =>
      readSet.has(item.id),
    ).length;
    const progressPct =
      totalDocs > 0 ? Math.round((readCount / totalDocs) * 100) : 0;

    active.push({
      book,
      lastRead,
      doc,
      readCount,
      totalDocs,
      progressPct,
    });
  }

  active.sort((a, b) => b.lastRead.updatedAt - a.lastRead.updatedAt);
  return active;
}

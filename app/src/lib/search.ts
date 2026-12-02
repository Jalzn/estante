import type { SearchEntry } from './books';

export interface SearchMatch {
  entry: SearchEntry;
  score: number;
  excerpt: string;
}

export interface HighlightSegment {
  text: string;
  match: boolean;
}

/**
 * Normaliza texto para busca instantânea em PT-BR (remove diacríticos e aplica minúsculas).
 */
export function normalizeForSearch(input: string): string {
  return input
    .normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '')
    .toLowerCase();
}

function buildCharIndexMap(original: string): {
  normalized: string;
  toOriginal: number[];
} {
  let normalized = '';
  const toOriginal: number[] = [];

  for (let i = 0; i < original.length; i += 1) {
    const ch = original[i] ?? '';
    const norm = ch
      .normalize('NFD')
      .replace(/[\u0300-\u036f]/g, '')
      .toLowerCase();
    for (let k = 0; k < norm.length; k += 1) {
      normalized += norm[k];
      toOriginal.push(i);
    }
  }

  return { normalized, toOriginal };
}

function extractFocusedExcerpt(
  text: string,
  terms: readonly string[],
  fallbackSnippet: string,
  windowSize = 180,
): string {
  const clean = text.replace(/\s+/g, ' ').trim();
  if (!clean) return fallbackSnippet;

  const { normalized, toOriginal } = buildCharIndexMap(clean);
  let firstMatchNormIdx = -1;

  for (const term of terms) {
    const idx = normalized.indexOf(term);
    if (idx !== -1 && (firstMatchNormIdx === -1 || idx < firstMatchNormIdx)) {
      firstMatchNormIdx = idx;
    }
  }

  if (firstMatchNormIdx === -1) {
    return fallbackSnippet;
  }

  const origIdx = toOriginal[firstMatchNormIdx] ?? 0;
  let start = Math.max(0, origIdx - 56);
  let end = Math.min(clean.length, start + windowSize);

  if (start > 0) {
    const nextSpace = clean.indexOf(' ', start);
    if (nextSpace !== -1 && nextSpace < origIdx) {
      start = nextSpace + 1;
    }
  }
  if (end < clean.length) {
    const prevSpace = clean.lastIndexOf(' ', end);
    if (prevSpace > origIdx + 12) {
      end = prevSpace;
    }
  }

  const prefix = start > 0 ? '…' : '';
  const suffix = end < clean.length ? '…' : '';
  return `${prefix}${clean.slice(start, end).trim()}${suffix}`;
}

export function searchBookEntries(
  entries: readonly SearchEntry[],
  query: string,
  limit = 24,
): SearchMatch[] {
  const normQuery = normalizeForSearch(query).trim();
  if (!normQuery) return [];

  const terms = normQuery.split(/\s+/).filter(Boolean);
  if (terms.length === 0) return [];

  const matches: SearchMatch[] = [];

  for (const entry of entries) {
    const normTitle = normalizeForSearch(entry.docTitle);
    const normHeading = normalizeForSearch(entry.heading ?? '');
    const normText = normalizeForSearch(entry.text);
    const haystack = `${normTitle} ${normHeading} ${normText}`;

    if (!terms.every((term) => haystack.includes(term))) {
      continue;
    }

    let score = 0;

    if (normHeading.includes(normQuery)) score += 35;
    if (normTitle.includes(normQuery)) score += 28;
    if (normText.includes(normQuery)) score += 16;

    for (const term of terms) {
      if (normHeading.includes(term)) score += 10;
      if (normTitle.includes(term)) score += 8;
      if (normText.includes(term)) score += 4;
    }

    const excerpt = extractFocusedExcerpt(entry.text, terms, entry.snippet);
    matches.push({ entry, score, excerpt });
  }

  matches.sort((a, b) => b.score - a.score);
  return matches.slice(0, limit);
}

/**
 * Segmenta uma string preservando acentos originais e destacando todas as ocorrências dos termos buscados.
 */
export function highlightText(text: string, query: string): HighlightSegment[] {
  const normQuery = normalizeForSearch(query).trim();
  if (!normQuery || !text) {
    return [{ text, match: false }];
  }

  const terms = Array.from(new Set(normQuery.split(/\s+/).filter(Boolean))).sort(
    (a, b) => b.length - a.length,
  );
  if (terms.length === 0) {
    return [{ text, match: false }];
  }

  const { normalized, toOriginal } = buildCharIndexMap(text);
  const ranges: Array<[number, number]> = [];

  for (const term of terms) {
    let from = 0;
    while (from < normalized.length) {
      const found = normalized.indexOf(term, from);
      if (found === -1) break;
      const startOrig = toOriginal[found] ?? 0;
      const endNormIdx = found + term.length - 1;
      const endOrig = (toOriginal[endNormIdx] ?? startOrig) + 1;
      ranges.push([startOrig, endOrig]);
      from = found + term.length;
    }
  }

  if (ranges.length === 0) {
    return [{ text, match: false }];
  }

  ranges.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const merged: Array<[number, number]> = [];
  for (const [start, end] of ranges) {
    const last = merged[merged.length - 1];
    if (last && start <= last[1]) {
      last[1] = Math.max(last[1], end);
    } else {
      merged.push([start, end]);
    }
  }

  const segments: HighlightSegment[] = [];
  let cursor = 0;

  for (const [start, end] of merged) {
    if (start > cursor) {
      segments.push({ text: text.slice(cursor, start), match: false });
    }
    segments.push({ text: text.slice(start, end), match: true });
    cursor = end;
  }

  if (cursor < text.length) {
    segments.push({ text: text.slice(cursor), match: false });
  }

  return segments;
}

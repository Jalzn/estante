import {
  useEffect,
  useMemo,
  useRef,
  useState,
  type CSSProperties,
  type KeyboardEvent as ReactKeyboardEvent,
  type MouseEvent as ReactMouseEvent,
} from 'react';
import { useNavigate } from 'react-router-dom';
import {
  getCollectionForBook,
  prefetchBook,
  resolveAssetUrl,
  type BookSummary,
  type CollectionItem,
} from '../../lib/books';
import { formatCompactCounts, formatShortDomain } from './BookCard3D';

export interface CommandPaletteProps {
  open: boolean;
  onClose: () => void;
  books: readonly BookSummary[];
  getShortCollectionLabel?: (collection: CollectionItem) => string;
}

function normalizeSearch(value: string): string {
  return value
    .normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '')
    .toLowerCase()
    .trim();
}

function defaultShortCollectionLabel(collection: CollectionItem): string {
  const firstSegment = collection.title.split(/[&:–—,-]/)[0]?.trim();
  return firstSegment && firstSegment.length > 0
    ? firstSegment
    : collection.title;
}

function BookCoverThumb({ book }: { book: BookSummary }) {
  const { meta } = book;
  const coverImageUrl = meta.theme.cover_image
    ? resolveAssetUrl(book.slug, meta.theme.cover_image)
    : null;

  const style = {
    '--cover-bg': meta.theme.cover_bg,
    '--cover-ink': meta.theme.cover_ink,
    '--cover-accent': meta.theme.cover_accent,
  } as CSSProperties;

  return (
    <span className="cmd-thumb" style={style} aria-hidden="true">
      {coverImageUrl ? (
        <img
          src={coverImageUrl}
          alt=""
          className="cmd-thumb-img"
          loading="eager"
          decoding="async"
        />
      ) : (
        <span className="cmd-thumb-emblem" />
      )}
    </span>
  );
}

export function CommandPalette({
  open,
  onClose,
  books,
  getShortCollectionLabel = defaultShortCollectionLabel,
}: CommandPaletteProps) {
  const navigate = useNavigate();
  const inputRef = useRef<HTMLInputElement>(null);
  const optionRefs = useRef<Array<HTMLButtonElement | null>>([]);
  const previousFocusRef = useRef<HTMLElement | null>(null);
  const keyboardNavRef = useRef(false);

  const [query, setQuery] = useState('');
  const [activeIndex, setActiveIndex] = useState(0);

  const results = useMemo(() => {
    const q = normalizeSearch(query);
    if (!q) return [...books];

    const terms = q.split(/\s+/).filter(Boolean);
    return books.filter((book) => {
      const col = getCollectionForBook(book);
      const shortCol = col ? getShortCollectionLabel(col) : '';
      const haystack = normalizeSearch(
        [
          book.meta.title,
          book.meta.subtitle,
          book.meta.description,
          book.meta.domain,
          col?.title ?? '',
          shortCol,
          ...book.meta.tags,
        ].join(' '),
      );
      return terms.every((term) => haystack.includes(term));
    });
  }, [books, query, getShortCollectionLabel]);

  useEffect(() => {
    if (!open) return;

    previousFocusRef.current = document.activeElement as HTMLElement | null;
    setQuery('');
    setActiveIndex(0);

    const prevOverflow = document.body.style.overflow;
    document.body.style.overflow = 'hidden';

    const rafId = window.requestAnimationFrame(() => {
      inputRef.current?.focus();
    });

    const onWindowKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        event.preventDefault();
        event.stopPropagation();
        onClose();
      }
    };
    window.addEventListener('keydown', onWindowKeyDown);

    return () => {
      window.cancelAnimationFrame(rafId);
      window.removeEventListener('keydown', onWindowKeyDown);
      document.body.style.overflow = prevOverflow;
      previousFocusRef.current?.focus?.();
    };
  }, [open, onClose]);

  useEffect(() => {
    setActiveIndex(0);
    optionRefs.current = [];
  }, [query]);

  useEffect(() => {
    if (!open) return;
    const selected = results[activeIndex];
    if (selected) {
      prefetchBook(selected.slug);
    }
    if (!keyboardNavRef.current) return;
    keyboardNavRef.current = false;
    optionRefs.current[activeIndex]?.scrollIntoView({ block: 'nearest' });
  }, [open, activeIndex, results]);

  if (!open) return null;

  const openBook = (book: BookSummary) => {
    onClose();
    navigate(`/livros/${book.slug}`);
  };

  const handleKeyDown = (event: ReactKeyboardEvent<HTMLDivElement>) => {
    if (event.key === 'Escape') {
      event.preventDefault();
      event.stopPropagation();
      onClose();
      return;
    }

    if (results.length === 0) return;

    if (event.key === 'ArrowDown') {
      event.preventDefault();
      keyboardNavRef.current = true;
      setActiveIndex((prev) => (prev + 1) % results.length);
    } else if (event.key === 'ArrowUp') {
      event.preventDefault();
      keyboardNavRef.current = true;
      setActiveIndex((prev) => (prev - 1 + results.length) % results.length);
    } else if (event.key === 'Enter') {
      const target = results[activeIndex];
      if (target) {
        event.preventDefault();
        openBook(target);
      }
    }
  };

  const handleBackdropClick = (event: ReactMouseEvent<HTMLDivElement>) => {
    if (event.target === event.currentTarget) {
      onClose();
    }
  };

  const activeBook = results[activeIndex];
  const activeOptionId = activeBook
    ? `cmd-option-${activeBook.slug}`
    : undefined;

  return (
    <div
      className="cmd-backdrop"
      onClick={handleBackdropClick}
      onKeyDown={handleKeyDown}
    >
      <div
        className="cmd-dialog"
        role="dialog"
        aria-modal="true"
        aria-labelledby="cmd-palette-title"
      >
        <h2 id="cmd-palette-title" className="sr-only">
          Buscar volumes na Estante
        </h2>

        <div className="cmd-input-row">
          <svg
            className="cmd-search-icon"
            width="18"
            height="18"
            viewBox="0 0 24 24"
            fill="none"
            stroke="currentColor"
            strokeWidth="1.9"
            strokeLinecap="round"
            strokeLinejoin="round"
            aria-hidden="true"
          >
            <circle cx="11" cy="11" r="7" />
            <line x1="20" y1="20" x2="16.2" y2="16.2" />
          </svg>

          <label htmlFor="cmd-palette-input" className="sr-only">
            Filtrar volumes por título, subtítulo, domínio, coletânea ou tema
          </label>
          <input
            ref={inputRef}
            id="cmd-palette-input"
            type="search"
            className="cmd-input"
            placeholder="Buscar volume por título, domínio, coletânea ou tema…"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            autoComplete="off"
            spellCheck={false}
            autoFocus
            role="combobox"
            aria-expanded="true"
            aria-controls="cmd-palette-listbox"
            aria-activedescendant={activeOptionId}
          />

          {query.length > 0 && (
            <button
              type="button"
              className="cmd-clear-btn"
              onClick={() => {
                setQuery('');
                inputRef.current?.focus();
              }}
              aria-label="Limpar busca"
            >
              ×
            </button>
          )}

          <button
            type="button"
            className="cmd-close-btn"
            onClick={onClose}
            aria-label="Fechar busca"
          >
            <kbd className="cmd-esc-kbd" aria-hidden="true">
              Esc
            </kbd>
          </button>
        </div>

        <div className="cmd-body">
          <div className="cmd-section-label tabular-nums">
            <span>
              {query.trim().length > 0
                ? 'Resultados encontrados'
                : 'Volumes disponíveis'}
            </span>
            <span>
              {results.length === 1
                ? '1 volume'
                : `${results.length} volumes`}
            </span>
          </div>

          {results.length === 0 ? (
            <p className="cmd-empty" role="status" aria-live="polite">
              Nenhum volume corresponde a “{query.trim()}”.
            </p>
          ) : (
            <ul
              id="cmd-palette-listbox"
              className="cmd-list"
              role="listbox"
              aria-label="Volumes da Estante"
            >
              {results.map((book, idx) => {
                const isSelected = idx === activeIndex;
                const collection = getCollectionForBook(book);
                const collectionLabel = collection
                  ? getShortCollectionLabel(collection)
                  : formatShortDomain(book.meta.domain);
                const counts = formatCompactCounts(book);

                const scopeStyle = {
                  '--book-accent-light': book.meta.theme.accent_light,
                  '--book-accent-dark': book.meta.theme.accent_dark,
                } as CSSProperties;

                return (
                  <li
                    key={book.slug}
                    id={`cmd-option-${book.slug}`}
                    className="cmd-item book-scope"
                    style={scopeStyle}
                    role="option"
                    aria-selected={isSelected}
                  >
                    <button
                      ref={(el) => {
                        optionRefs.current[idx] = el;
                      }}
                      type="button"
                      tabIndex={-1}
                      className={`cmd-option${isSelected ? ' is-selected' : ''}`}
                      onMouseEnter={() => {
                        setActiveIndex(idx);
                        prefetchBook(book.slug);
                      }}
                      onClick={() => openBook(book)}
                    >
                      <BookCoverThumb book={book} />

                      <span className="cmd-option-content">
                        <span className="cmd-option-top">
                          <span className="cmd-option-title">
                            {book.meta.title}
                          </span>
                        </span>
                        <span className="cmd-option-meta">
                          <span className="cmd-option-col">
                            <span
                              className="cmd-option-dot"
                              aria-hidden="true"
                            />
                            <span>{collectionLabel}</span>
                          </span>
                          {counts && (
                            <>
                              <span
                                className="cmd-option-sep"
                                aria-hidden="true"
                              >
                                ·
                              </span>
                              <span className="tabular-nums">{counts}</span>
                            </>
                          )}
                        </span>
                      </span>

                      <span
                        className="cmd-option-enter"
                        aria-hidden="true"
                      >
                        ↵
                      </span>
                    </button>
                  </li>
                );
              })}
            </ul>
          )}
        </div>

        <div className="cmd-footer" aria-hidden="true">
          <span className="cmd-hint">
            <kbd>↑</kbd>
            <kbd>↓</kbd> navegar
          </span>
          <span className="cmd-footer-sep">·</span>
          <span className="cmd-hint">
            <kbd>↵</kbd> abrir volume
          </span>
          <span className="cmd-footer-sep">·</span>
          <span className="cmd-hint">
            <kbd>Esc</kbd> fechar
          </span>
        </div>
      </div>
    </div>
  );
}

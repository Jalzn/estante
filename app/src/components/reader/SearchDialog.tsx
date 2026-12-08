import {
  useEffect,
  useMemo,
  useRef,
  useState,
  type KeyboardEvent,
  type MouseEvent,
} from 'react';
import { useNavigate } from 'react-router-dom';
import type { LoadedBook } from '../../lib/books';
import { highlightText, searchBookEntries } from '../../lib/search';

export interface SearchDialogProps {
  open: boolean;
  onClose: () => void;
  book: LoadedBook;
}

export function SearchDialog({ open, onClose, book }: SearchDialogProps) {
  const dialogRef = useRef<HTMLDialogElement>(null);
  const inputRef = useRef<HTMLInputElement>(null);
  const resultRefs = useRef<Array<HTMLButtonElement | null>>([]);
  const keyboardNavRef = useRef(false);
  const navigate = useNavigate();

  const [query, setQuery] = useState('');
  const [activeIndex, setActiveIndex] = useState(0);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;

    if (open) {
      if (!dialog.open) {
        dialog.showModal();
      }
      requestAnimationFrame(() => {
        inputRef.current?.focus();
        inputRef.current?.select();
      });
    } else if (dialog.open) {
      dialog.close();
    }
  }, [open]);

  const results = useMemo(
    () => searchBookEntries(book.searchEntries, query, 24),
    [book.searchEntries, query],
  );

  useEffect(() => {
    setActiveIndex(0);
    resultRefs.current = [];
  }, [query]);

  useEffect(() => {
    if (!keyboardNavRef.current) return;
    keyboardNavRef.current = false;
    resultRefs.current[activeIndex]?.scrollIntoView({ block: 'nearest' });
  }, [activeIndex]);

  const navigateToResult = (index: number) => {
    const item = results[index];
    if (!item) return;
    const hash = item.entry.sectionId ? `#${item.entry.sectionId}` : '';
    onClose();
    navigate(`/livros/${book.slug}/${item.entry.docId}${hash}`);
  };

  const handleKeyDown = (event: KeyboardEvent<HTMLInputElement>) => {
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
      event.preventDefault();
      navigateToResult(activeIndex);
    }
  };

  const handleBackdropClick = (event: MouseEvent<HTMLDialogElement>) => {
    if (event.target === dialogRef.current) {
      onClose();
    }
  };

  const renderHighlighted = (text: string) =>
    highlightText(text, query).map((seg, idx) =>
      seg.match ? (
        <mark key={idx} className="search-highlight">
          {seg.text}
        </mark>
      ) : (
        <span key={idx}>{seg.text}</span>
      ),
    );

  return (
    <dialog
      ref={dialogRef}
      className="reader-dialog reader-dialog--search"
      data-dialog="search"
      aria-labelledby="search-dialog-title"
      onCancel={(e) => {
        e.preventDefault();
        onClose();
      }}
      onClick={handleBackdropClick}
    >
      <h2 id="search-dialog-title" className="sr-only">
        Buscar em {book.meta.title}
      </h2>

      <div className="search-bar">
        <svg
          className="search-bar-icon"
          width="18"
          height="18"
          viewBox="0 0 24 24"
          fill="none"
          stroke="currentColor"
          strokeWidth="2"
          strokeLinecap="round"
          strokeLinejoin="round"
          aria-hidden="true"
        >
          <circle cx="11" cy="11" r="7" />
          <line x1="20" y1="20" x2="16.2" y2="16.2" />
        </svg>
        <label htmlFor="reader-search-input" className="sr-only">
          Pesquisar termos em {book.meta.title}
        </label>
        <input
          ref={inputRef}
          id="reader-search-input"
          type="search"
          className="search-bar-input"
          placeholder={`Buscar em ${book.meta.title}…`}
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          onKeyDown={handleKeyDown}
          autoComplete="off"
        />
        <button
          type="button"
          className="dialog-close"
          onClick={onClose}
          aria-label="Fechar busca"
        >
          <svg
            width="20"
            height="20"
            viewBox="0 0 24 24"
            fill="none"
            stroke="currentColor"
            strokeWidth="2"
            strokeLinecap="round"
            aria-hidden="true"
          >
            <line x1="18" y1="6" x2="6" y2="18" />
            <line x1="6" y1="6" x2="18" y2="18" />
          </svg>
        </button>
      </div>

      <div className="dialog-body search-dialog-body">
        {query.trim().length === 0 ? (
          <p className="search-empty">
            Digite para pesquisar instantaneamente em todos os capítulos e
            apêndices deste volume (sem distinção de acentos).
          </p>
        ) : results.length === 0 ? (
          <p className="search-empty" role="status">
            Nenhum trecho encontrado para “{query.trim()}”.
          </p>
        ) : (
          <ul
            className="search-results"
            role="listbox"
            aria-label="Resultados da busca"
          >
            {results.map((match, idx) => {
              const isSelected = idx === activeIndex;
              const prefixLabel =
                match.entry.docKind === 'appendix'
                  ? `Apêndice ${match.entry.docNumber}`
                  : match.entry.docKind === 'practice'
                    ? match.entry.docNumber
                    : `Cap. ${match.entry.docNumber}`;

              return (
                <li
                  key={`${match.entry.docId}-${match.entry.sectionId ?? 'root'}-${idx}`}
                  className="search-result-item"
                  role="option"
                  aria-selected={isSelected}
                >
                  <button
                    ref={(el) => {
                      resultRefs.current[idx] = el;
                    }}
                    type="button"
                    className={`search-result-btn${isSelected ? ' is-selected' : ''}`}
                    onMouseEnter={() => setActiveIndex(idx)}
                    onClick={() => navigateToResult(idx)}
                  >
                    <span className="search-result-meta">
                      {prefixLabel} · {renderHighlighted(match.entry.docTitle)}
                    </span>
                    {match.entry.heading && (
                      <span className="search-result-title">
                        {renderHighlighted(match.entry.heading)}
                      </span>
                    )}
                    <span className="search-result-snippet">
                      {renderHighlighted(match.excerpt)}
                    </span>
                  </button>
                </li>
              );
            })}
          </ul>
        )}
      </div>

      <div className="search-footer" aria-hidden="true">
        <span>
          <kbd>↑</kbd>
          <kbd>↓</kbd> navegar
        </span>
        <span className="search-footer-sep">·</span>
        <span>
          <kbd>↵</kbd> abrir
        </span>
        <span className="search-footer-sep">·</span>
        <span>
          <kbd>Esc</kbd> fechar
        </span>
      </div>
    </dialog>
  );
}

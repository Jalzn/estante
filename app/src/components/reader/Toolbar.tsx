import type { CSSProperties } from 'react';
import { Link } from 'react-router-dom';
import { renderInlineSimple, type LoadedBook, type LoadedDocument } from '../../lib/books';

export interface ToolbarProps {
  book: LoadedBook;
  doc: LoadedDocument;
  progressPercent: number;
  tocOpen: boolean;
  searchOpen: boolean;
  appearanceOpen: boolean;
  onOpenToc: () => void;
  onOpenSearch: () => void;
  onOpenAppearance: () => void;
}

export function Toolbar({
  doc,
  progressPercent,
  tocOpen,
  searchOpen,
  appearanceOpen,
  onOpenToc,
  onOpenSearch,
  onOpenAppearance,
}: ToolbarProps) {
  const clampedProgress = Math.max(0, Math.min(100, Math.round(progressPercent)));

  return (
    <header className="toolbar">
      <div className="toolbar-inner">
        <div className="toolbar-start">
          <Link
            to="/"
            className="toolbar-link"
            aria-label="Voltar para a Estante"
          >
            <svg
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
              <path d="M4 19.5v-15A2.5 2.5 0 0 1 6.5 2H20v20H6.5a2.5 2.5 0 0 1 0-5H20" />
            </svg>
            <span className="toolbar-label-desktop">Estante</span>
          </Link>

          <button
            type="button"
            className="toolbar-btn"
            onClick={onOpenToc}
            aria-expanded={tocOpen}
            aria-haspopup="dialog"
            aria-label="Abrir índice e navegação"
          >
            <svg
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
              <line x1="8" y1="6" x2="21" y2="6" />
              <line x1="8" y1="12" x2="21" y2="12" />
              <line x1="8" y1="18" x2="21" y2="18" />
              <circle cx="4" cy="6" r="1" fill="currentColor" />
              <circle cx="4" cy="12" r="1" fill="currentColor" />
              <circle cx="4" cy="18" r="1" fill="currentColor" />
            </svg>
            <span className="toolbar-label-desktop">Índice</span>
          </button>
        </div>

        <p className="toolbar-title" title={`${doc.number} · ${doc.plainTitle}`}>
          <strong>{doc.number}</strong> · {renderInlineSimple(doc.title)}
        </p>

        <div className="toolbar-end">
          <button
            type="button"
            className="toolbar-btn"
            onClick={onOpenSearch}
            aria-expanded={searchOpen}
            aria-haspopup="dialog"
            aria-label="Buscar no livro (Command ou Ctrl + K)"
          >
            <svg
              width="17"
              height="17"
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
            <span className="toolbar-label-desktop">Busca</span>
            <kbd className="toolbar-kbd" aria-hidden="true">
              ⌘K
            </kbd>
          </button>

          <button
            type="button"
            className="toolbar-btn"
            onClick={onOpenAppearance}
            aria-expanded={appearanceOpen}
            aria-haspopup="dialog"
            aria-label="Ajustar aparência e tema de leitura"
          >
            <span style={{ fontFamily: 'var(--font-display)', fontWeight: 600 }}>
              Aa
            </span>
          </button>
        </div>
      </div>

      <div className="reading-track" aria-hidden="true">
        <div
          id="reading-progress"
          className="reading-progress"
          style={{ '--progress': `${clampedProgress}%` } as CSSProperties}
        />
      </div>
    </header>
  );
}

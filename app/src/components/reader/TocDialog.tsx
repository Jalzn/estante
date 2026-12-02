import { useEffect, useRef, type MouseEvent } from 'react';
import { Link } from 'react-router-dom';
import {
  renderInlineSimple,
  type LoadedBook,
  type LoadedDocument,
} from '../../lib/books';

export interface TocDialogProps {
  open: boolean;
  onClose: () => void;
  book: LoadedBook;
  currentDoc: LoadedDocument;
  readIds: readonly string[];
}

export function TocDialog({
  open,
  onClose,
  book,
  currentDoc,
  readIds,
}: TocDialogProps) {
  const dialogRef = useRef<HTMLDialogElement>(null);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;

    if (open) {
      if (!dialog.open) {
        dialog.showModal();
      }
    } else if (dialog.open) {
      dialog.close();
    }
  }, [open]);

  const handleBackdropClick = (event: MouseEvent<HTMLDialogElement>) => {
    if (event.target === dialogRef.current) {
      onClose();
    }
  };

  const handleSectionClick = (headingId: string) => {
    onClose();
    const target = document.getElementById(headingId);
    if (target) {
      target.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }
  };

  const appendixIds = book.meta.appendices ?? [];

  return (
    <dialog
      ref={dialogRef}
      className="reader-dialog reader-dialog--toc"
      data-dialog="toc"
      aria-labelledby="toc-dialog-title"
      onCancel={(e) => {
        e.preventDefault();
        onClose();
      }}
      onClick={handleBackdropClick}
    >
      <div className="dialog-header">
        <h2 id="toc-dialog-title" className="dialog-title">
          Índice de leitura
        </h2>
        <button
          type="button"
          className="dialog-close"
          onClick={onClose}
          aria-label="Fechar índice"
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

      <div className="dialog-body">
        {currentDoc.headings.length > 0 && (
          <section aria-label="Seções desta leitura">
            <h3 className="toc-section-label">Nesta leitura</h3>
            <ul className="toc-list">
              {currentDoc.headings.map((heading) => (
                <li
                  key={heading.id}
                  className={
                    heading.level === 3 ? 'toc-item--h3' : 'toc-item--h2'
                  }
                >
                  <Link
                    to={`/livros/${book.slug}/${currentDoc.id}#${heading.id}`}
                    className={`toc-link${heading.level === 3 ? ' toc-link--sub' : ''}`}
                    onClick={() => handleSectionClick(heading.id)}
                  >
                    <span>{renderInlineSimple(heading.rawText)}</span>
                  </Link>
                </li>
              ))}
            </ul>
          </section>
        )}

        {book.meta.parts.map((part) => (
          <section key={part.id} aria-label={`${part.number}: ${part.title}`}>
            <h3 className="toc-section-label">
              {part.number} · {part.title}
            </h3>
            <ul className="toc-list">
              {part.chapters.map((chapterId) => {
                const chapter = book.chapters[chapterId];
                if (!chapter) return null;
                const isCurrent = chapter.id === currentDoc.id;
                const isRead = readIds.includes(chapter.id);

                return (
                  <li key={chapter.id}>
                    <Link
                      to={`/livros/${book.slug}/${chapter.id}`}
                      className={`toc-link${isCurrent ? ' is-active' : ''}`}
                      aria-current={isCurrent ? 'page' : undefined}
                      onClick={onClose}
                    >
                      <span className="toc-num tabular-nums">
                        {chapter.number}
                      </span>
                      <span className="toc-text">
                        {renderInlineSimple(chapter.title)}
                      </span>
                      {isRead && (
                        <span className="toc-check" aria-label="Capítulo lido">
                          ✓
                        </span>
                      )}
                    </Link>
                  </li>
                );
              })}
            </ul>
          </section>
        ))}

        {appendixIds.length > 0 && (
          <section aria-label="Apêndices">
            <h3 className="toc-section-label">Apêndices</h3>
            <ul className="toc-list">
              {appendixIds.map((appendixId) => {
                const appendix = book.appendices[appendixId];
                if (!appendix) return null;
                const isCurrent = appendix.id === currentDoc.id;
                const isRead = readIds.includes(appendix.id);

                return (
                  <li key={appendix.id}>
                    <Link
                      to={`/livros/${book.slug}/${appendix.id}`}
                      className={`toc-link${isCurrent ? ' is-active' : ''}`}
                      aria-current={isCurrent ? 'page' : undefined}
                      onClick={onClose}
                    >
                      <span className="toc-num">{appendix.number}</span>
                      <span className="toc-text">
                        {renderInlineSimple(appendix.title)}
                      </span>
                      {isRead && (
                        <span className="toc-check" aria-label="Apêndice lido">
                          ✓
                        </span>
                      )}
                    </Link>
                  </li>
                );
              })}
            </ul>
          </section>
        )}
      </div>

      <div className="toc-footer">
        <Link
          to={`/livros/${book.slug}`}
          className="toc-overview-link"
          onClick={onClose}
        >
          <span>Capa e sumário do volume</span>
          <span aria-hidden="true">→</span>
        </Link>
      </div>
    </dialog>
  );
}

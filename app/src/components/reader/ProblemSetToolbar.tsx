import { useMemo, type JSX } from 'react';
import { Link } from 'react-router-dom';
import { useBookBookmarks } from '../../lib/bookmarks';
import type { LoadedBook, LoadedDocument } from '../../lib/books';
import { getProblemsSectionTitle } from '../../lib/epistemicLabels';
import type { EpistemicMode } from '../../schema';
import { useProblemSheet } from './ProblemSheetContext';

export interface ProblemSetToolbarProps {
  book: LoadedBook;
  doc: LoadedDocument;
  epistemicMode?: EpistemicMode;
}

export function ProblemSetToolbar({
  book,
  doc,
  epistemicMode,
}: ProblemSetToolbarProps): JSX.Element {
  const {
    sheetMode,
    setSheetMode,
    hideSourceChapters,
    setHideSourceChapters,
    triggerPrint,
  } = useProblemSheet();
  const { isBookmarked } = useBookBookmarks(book.slug);

  const isCleanSheet = sheetMode === 'clean_sheet';
  const coversMultipleChapters = (doc.coversChapters?.length ?? 0) >= 2;
  const problemsTitle = getProblemsSectionTitle(
    epistemicMode ?? book.meta.epistemic_mode,
  );

  const bookmarkedInDocCount = useMemo(() => {
    let count = 0;
    for (const block of doc.blocks) {
      if (
        block.type === 'exercise' &&
        block.level !== 'guiding' &&
        isBookmarked(block.id)
      ) {
        count += 1;
      }
    }
    return count;
  }, [doc.blocks, isBookmarked]);

  return (
    <div
      className="problem-set-toolbar"
      role="region"
      aria-label="Ferramentas da lista de problemas"
    >
      <div className="problem-set-toolbar-top">
        <Link
          to={`/livros/${book.slug}/problemas`}
          className="problem-set-back-link"
        >
          <span aria-hidden="true">←</span>
          <span>{problemsTitle}</span>
        </Link>

        {bookmarkedInDocCount > 0 && (
          <Link
            to={`/livros/${book.slug}/problemas?marcados=1`}
            className="problem-set-bookmarks-badge tabular-nums"
            title="Ver problemas marcados para refazer"
          >
            <span aria-hidden="true">⚑</span>{' '}
            {bookmarkedInDocCount}{' '}
            {bookmarkedInDocCount === 1 ? 'marcado' : 'marcados'}
          </Link>
        )}
      </div>

      <div className="problem-set-toolbar-controls">
        <div className="problem-set-toggles" role="group" aria-label="Modo de exibição">
          <button
            type="button"
            className={`problem-set-toggle-btn${isCleanSheet ? ' is-active' : ''}`}
            aria-pressed={isCleanSheet}
            onClick={() =>
              setSheetMode(isCleanSheet ? 'study' : 'clean_sheet')
            }
          >
            Modo Folha Limpa
          </button>

          {coversMultipleChapters && (
            <button
              type="button"
              className={`problem-set-toggle-btn${hideSourceChapters ? ' is-active' : ''}`}
              aria-pressed={hideSourceChapters}
              onClick={() => setHideSourceChapters(!hideSourceChapters)}
            >
              Ocultar capítulos de origem
            </button>
          )}
        </div>

        <div
          className="problem-set-print-group"
          role="group"
          aria-label="Imprimir ou exportar em PDF"
        >
          <span className="problem-set-print-label">Imprimir / PDF</span>
          <button
            type="button"
            className="problem-set-print-btn"
            onClick={() => triggerPrint('prompts')}
          >
            Imprimir só enunciados
          </button>
          <button
            type="button"
            className="problem-set-print-btn"
            onClick={() => triggerPrint('prompts_hints')}
          >
            + Dicas no final
          </button>
          <button
            type="button"
            className="problem-set-print-btn"
            onClick={() => triggerPrint('full')}
          >
            + Gabarito separado
          </button>
        </div>
      </div>
    </div>
  );
}

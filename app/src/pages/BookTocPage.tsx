import { useEffect, useMemo, useState, type CSSProperties } from 'react';
import { Link, useParams } from 'react-router-dom';
import { AppearanceDialog } from '../components/reader/AppearanceDialog';
import { SearchDialog } from '../components/reader/SearchDialog';
import { BookCoverVisual } from '../components/shelf/BookCard3D';
import { useBookBookmarks } from '../lib/bookmarks';
import {
  getBookSummaryBySlug,
  getDocOrder,
  getPracticeOrder,
  getProfileLabel,
  getStatusLabel,
  prefetchBookPractice,
  renderInlineSimple,
  useBook,
} from '../lib/books';
import { getProblemsSectionTitle } from '../lib/epistemicLabels';
import { useReadingProgress } from '../lib/theme';

export function BookTocPage() {
  const { slug = '' } = useParams<{ slug: string }>();
  const summary = useMemo(() => getBookSummaryBySlug(slug), [slug]);
  const { book, loading, error } = useBook(slug);
  const { readIds, isRead } = useReadingProgress(slug);
  const { count: bookmarkCount } = useBookBookmarks(slug);

  const [searchOpen, setSearchOpen] = useState(false);
  const [appearanceOpen, setAppearanceOpen] = useState(false);

  const totalVolumeProblems = useMemo(() => {
    if (!book) return 0;
    let chapterProblems = 0;
    for (const chapter of Object.values(book.chapters)) {
      for (const block of chapter.blocks) {
        if (block.type === 'exercise' && block.level !== 'guiding') {
          chapterProblems += 1;
        }
      }
    }
    return chapterProblems + (book.practiceProblemIndex?.length ?? 0);
  }, [book]);

  const practiceOrder = useMemo(
    () => (book ? getPracticeOrder(book) : []),
    [book],
  );

  useEffect(() => {
    if (book) {
      document.title = `${book.meta.title} — Estante`;
    } else if (summary) {
      document.title = `${summary.meta.title} — Estante`;
    } else if (loading) {
      document.title = 'Carregando volume… — Estante';
    } else {
      document.title = 'Livro não encontrado — Estante';
    }
  }, [book, summary, loading]);

  useEffect(() => {
    if (!book) return;
    const handleKeyDown = (event: KeyboardEvent) => {
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === 'k') {
        event.preventDefault();
        setAppearanceOpen(false);
        setSearchOpen((prev) => !prev);
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [book]);

  if (loading) {
    const pendingScopeStyle = summary
      ? ({
          '--book-accent-light': summary.meta.theme.accent_light,
          '--book-accent-dark': summary.meta.theme.accent_dark,
        } as CSSProperties)
      : undefined;

    return (
      <div className="reader-shell book-scope" style={pendingScopeStyle}>
        <header className="toolbar toolbar--toc">
          <div className="toolbar-inner">
            <div className="toolbar-start">
              <Link
                to="/"
                className="toolbar-link"
                aria-label="Voltar para a Estante"
              >
                <span aria-hidden="true">←</span>
                <span>Estante</span>
              </Link>
            </div>
            <div aria-hidden="true" />
            <div className="toolbar-end" />
          </div>
        </header>
        <main id="conteudo-principal" className="book-toc-page">
          <section className="shelf-empty" role="status" aria-live="polite">
            <p>Carregando volume…</p>
          </section>
        </main>
      </div>
    );
  }

  if (error) {
    return (
      <div className="reader-shell">
        <header className="site-header">
          <Link to="/" className="brand">
            <span className="brand-dot" aria-hidden="true" />
            Estante.
          </Link>
        </header>
        <main className="book-toc-page">
          <section className="shelf-empty" role="alert">
            <h1>Erro ao carregar o volume</h1>
            <p>{error}</p>
            <div
              className="book-actions"
              style={{ justifyContent: 'center', marginTop: '20px' }}
            >
              <button
                type="button"
                className="read-button"
                onClick={() => window.location.reload()}
              >
                Tentar novamente
              </button>
              <Link to="/" className="contents-link">
                Voltar para a Estante
              </Link>
            </div>
          </section>
        </main>
      </div>
    );
  }

  if (!book) {
    return (
      <div className="reader-shell">
        <header className="site-header">
          <Link to="/" className="brand">
            <span className="brand-dot" aria-hidden="true" />
            Estante.
          </Link>
        </header>
        <main className="book-toc-page">
          <section className="shelf-empty">
            <h1>Volume não encontrado</h1>
            <p>
              Não encontramos nenhum livro com o identificador{' '}
              <code>{slug}</code> na Estante.
            </p>
            <Link to="/" className="read-button">
              Voltar para a Estante
            </Link>
          </section>
        </main>
      </div>
    );
  }

  const orderedDocs = getDocOrder(book);
  const totalDocs = orderedDocs.length;
  const readCount = orderedDocs.filter((doc) => isRead(doc.id)).length;
  const progressPct =
    totalDocs > 0 ? Math.round((readCount / totalDocs) * 100) : 0;
  const nextUnreadDoc =
    orderedDocs.find((doc) => !isRead(doc.id)) ?? orderedDocs[0];
  const hasStarted = readCount > 0;
  const isPreview = book.meta.status !== 'publicado';
  const appendixIds = book.meta.appendices ?? [];
  const problemSetIds = book.meta.problem_sets ?? [];
  const chapterCount = Object.keys(book.chapters).length;
  const appendixCount = Object.keys(book.appendices).length;
  const countsCompact = [
    chapterCount > 0 ? `${chapterCount} cap.` : null,
    appendixCount > 0 ? `${appendixCount} ap.` : null,
  ]
    .filter(Boolean)
    .join(' · ');

  const problemsTitle = getProblemsSectionTitle(book.meta.epistemic_mode);
  const hasPractices = practiceOrder.length > 0;

  const bookScopeStyle = {
    '--book-accent-light': book.meta.theme.accent_light,
    '--book-accent-dark': book.meta.theme.accent_dark,
  } as CSSProperties;

  return (
    <div className="reader-shell book-scope" style={bookScopeStyle}>
      <a className="skip-link" href="#conteudo-principal">
        Pular para o sumário
      </a>

      <header className="toolbar toolbar--toc">
        <div className="toolbar-inner">
          <div className="toolbar-start">
            <Link
              to="/"
              className="toolbar-link"
              aria-label="Voltar para a Estante"
            >
              <span aria-hidden="true">←</span>
              <span>Estante</span>
            </Link>
          </div>

          <div aria-hidden="true" />

          <div className="toolbar-end">
            <button
              type="button"
              className="toolbar-btn"
              onClick={() => {
                setAppearanceOpen(false);
                setSearchOpen(true);
              }}
              aria-expanded={searchOpen}
              aria-haspopup="dialog"
              aria-label="Buscar neste livro (Command ou Ctrl + K)"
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
              onClick={() => {
                setSearchOpen(false);
                setAppearanceOpen(true);
              }}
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
      </header>

      <main id="conteudo-principal" className="book-toc-page">
        <section className="book-toc-hero">
          <div className="book-toc-info">
            <div className="book-toc-meta">
              <span className="book-toc-eyebrow">
                {book.meta.domain}
                <span className="book-toc-sep" aria-hidden="true">
                  ·
                </span>
                {getProfileLabel(book.meta.profile)}
                {countsCompact && (
                  <>
                    <span className="book-toc-sep" aria-hidden="true">
                      ·
                    </span>
                    <span className="tabular-nums">{countsCompact}</span>
                  </>
                )}
                {isPreview && (
                  <>
                    <span className="book-toc-sep" aria-hidden="true">
                      ·
                    </span>
                    <span className="book-toc-status" data-status={book.meta.status}>
                      {getStatusLabel(book.meta.status)}
                    </span>
                  </>
                )}
              </span>
            </div>

            <h1>{book.meta.title}</h1>
            <p className="book-toc-subtitle">{book.meta.subtitle}</p>
            <p className="book-description">{book.meta.description}</p>

            <div className="book-actions">
              {nextUnreadDoc && (
                <Link
                  to={`/livros/${book.slug}/${nextUnreadDoc.id}`}
                  className="read-button"
                >
                  {hasStarted ? 'Continuar leitura' : 'Iniciar leitura'}{' '}
                  <span aria-hidden="true">→</span>
                </Link>
              )}
              {totalDocs > 0 && (
                <div className="book-toc-progress">
                  <span className="book-status tabular-nums">
                    {readCount} de {totalDocs}{' '}
                    {totalDocs === 1 ? 'leitura concluída' : 'leituras concluídas'}
                  </span>
                  <div
                    className="book-progress-track"
                    role="progressbar"
                    aria-valuenow={progressPct}
                    aria-valuemin={0}
                    aria-valuemax={100}
                    aria-label={`Progresso de leitura: ${readCount} de ${totalDocs}`}
                  >
                    <div
                      className="book-progress-fill"
                      style={{ width: `${progressPct}%` }}
                    />
                  </div>
                </div>
              )}
            </div>
          </div>

          <div className="book-toc-cover">
            {nextUnreadDoc ? (
              <Link
                to={`/livros/${book.slug}/${nextUnreadDoc.id}`}
                className="book-cover-link"
                aria-label={`Abrir ${book.meta.title}`}
              >
                <BookCoverVisual book={book} />
              </Link>
            ) : (
              <BookCoverVisual book={book} />
            )}
          </div>
        </section>

        {totalVolumeProblems > 0 && (
          <Link
            to={`/livros/${book.slug}/problemas`}
            className="toc-problems-card"
            onMouseEnter={() => {
              if (hasPractices) prefetchBookPractice(book.slug);
            }}
            onFocus={() => {
              if (hasPractices) prefetchBookPractice(book.slug);
            }}
          >
            <div className="toc-problems-card-info">
              <span className="toc-problems-card-eyebrow">{problemsTitle}</span>
              <div className="toc-problems-card-metrics tabular-nums">
                <span>
                  <strong>{totalVolumeProblems}</strong>{' '}
                  {totalVolumeProblems === 1 ? 'problema' : 'problemas'} no volume
                </span>
                {hasPractices && (
                  <>
                    <span className="toc-problems-card-sep" aria-hidden="true">
                      ·
                    </span>
                    <span>
                      <strong>{practiceOrder.length}</strong>{' '}
                      {practiceOrder.length === 1 ? 'lista' : 'listas'}
                    </span>
                  </>
                )}
                {bookmarkCount > 0 && (
                  <>
                    <span className="toc-problems-card-sep" aria-hidden="true">
                      ·
                    </span>
                    <span className="toc-problems-card-bookmarks">
                      <span aria-hidden="true">⚑</span> {bookmarkCount}{' '}
                      {bookmarkCount === 1
                        ? 'marcado para refazer'
                        : 'marcados para refazer'}
                    </span>
                  </>
                )}
              </div>
            </div>
            <span className="toc-problems-card-cta">
              Explorar problemas <span aria-hidden="true">→</span>
            </span>
          </Link>
        )}

        {book.meta.prerequisites.length > 0 && (
          <details
            className="book-toc-prereqs-disclosure"
            aria-label="Pré-requisitos recomendados"
          >
            <summary className="book-toc-prereqs-summary">
              <span>
                Pré-requisitos recomendados ({book.meta.prerequisites.length})
              </span>
            </summary>
            <div className="book-toc-prereqs-body">
              <ul>
                {book.meta.prerequisites.map((prereq, idx) => (
                  <li key={idx}>{renderInlineSimple(prereq)}</li>
                ))}
              </ul>
            </div>
          </details>
        )}

        {book.meta.parts.map((part) => {
          const practiceMeta = part.practice
            ? book.practiceMeta?.[part.practice]
            : undefined;
          const practiceDone = practiceMeta
            ? readIds.includes(practiceMeta.id)
            : false;

          return (
            <section key={part.id} className="part-group">
              <div className="part-header">
                <span className="part-number">{part.number}</span>
                <h2 className="part-title">{part.title}</h2>
              </div>

              <ol className="chapter-list">
                {part.chapters.map((chapterId) => {
                  const chapter = book.chapters[chapterId];
                  if (!chapter) return null;
                  const done = readIds.includes(chapter.id);

                  return (
                    <li key={chapter.id} className="chapter-list-item">
                      <Link to={`/livros/${book.slug}/${chapter.id}`}>
                        <span className="chapter-list-num">{chapter.number}</span>
                        <span className="chapter-list-title">
                          {renderInlineSimple(chapter.title)}
                        </span>
                        <span className="chapter-list-meta">
                          {chapter.readingTimeMin} min
                          {done ? ' · ✓ Lido' : ''}
                        </span>
                        <p className="chapter-list-summary">
                          {renderInlineSimple(chapter.summary)}
                        </p>
                      </Link>
                    </li>
                  );
                })}
              </ol>

              {practiceMeta && (
                <div className="toc-practice-wrap">
                  <Link
                    to={`/livros/${book.slug}/${practiceMeta.id}`}
                    className={`toc-practice-item${practiceDone ? ' toc-practice-item--done' : ''}`}
                    onMouseEnter={() => prefetchBookPractice(book.slug)}
                    onFocus={() => prefetchBookPractice(book.slug)}
                  >
                    <div className="toc-practice-top">
                      <span className="toc-practice-badge">
                        Lista de Problemas
                      </span>
                      <span className="toc-practice-num tabular-nums">
                        {practiceMeta.number}
                      </span>
                      {practiceDone && (
                        <span className="toc-practice-done">✓ Concluída</span>
                      )}
                    </div>
                    <span className="toc-practice-title">
                      {renderInlineSimple(practiceMeta.title)}
                    </span>
                    <span className="toc-practice-meta tabular-nums">
                      {practiceMeta.exerciseCount}{' '}
                      {practiceMeta.exerciseCount === 1
                        ? 'problema'
                        : 'problemas'}{' '}
                      · ~{practiceMeta.practiceTimeMin ?? 30} min no papel
                    </span>
                    {practiceMeta.summary && (
                      <p className="toc-practice-summary">
                        {renderInlineSimple(practiceMeta.summary)}
                      </p>
                    )}
                  </Link>
                </div>
              )}
            </section>
          );
        })}

        {problemSetIds.length > 0 && (
          <section className="part-group part-group--problem-sets">
            <div className="part-header">
              <span className="part-number">Síntese</span>
              <h2 className="part-title">
                Exame Integrador &amp; Listas Temáticas
              </h2>
            </div>

            <div className="toc-problem-sets-list">
              {problemSetIds.map((psId) => {
                const practiceMeta = book.practiceMeta?.[psId];
                if (!practiceMeta) return null;
                const practiceDone = readIds.includes(practiceMeta.id);

                return (
                  <div key={practiceMeta.id} className="toc-practice-wrap">
                    <Link
                      to={`/livros/${book.slug}/${practiceMeta.id}`}
                      className={`toc-practice-item toc-practice-item--book${practiceDone ? ' toc-practice-item--done' : ''}`}
                      onMouseEnter={() => prefetchBookPractice(book.slug)}
                      onFocus={() => prefetchBookPractice(book.slug)}
                    >
                      <div className="toc-practice-top">
                        <span className="toc-practice-badge">
                          Lista Integradora
                        </span>
                        <span className="toc-practice-num tabular-nums">
                          {practiceMeta.number}
                        </span>
                        {practiceDone && (
                          <span className="toc-practice-done">✓ Concluída</span>
                        )}
                      </div>
                      <span className="toc-practice-title">
                        {renderInlineSimple(practiceMeta.title)}
                      </span>
                      <span className="toc-practice-meta tabular-nums">
                        {practiceMeta.exerciseCount}{' '}
                        {practiceMeta.exerciseCount === 1
                          ? 'problema'
                          : 'problemas'}{' '}
                        · ~{practiceMeta.practiceTimeMin ?? 45} min no papel
                      </span>
                      {practiceMeta.summary && (
                        <p className="toc-practice-summary">
                          {renderInlineSimple(practiceMeta.summary)}
                        </p>
                      )}
                    </Link>
                  </div>
                );
              })}
            </div>
          </section>
        )}

        {appendixIds.length > 0 && (
          <section className="part-group">
            <div className="part-header">
              <span className="part-number">Referência</span>
              <h2 className="part-title">Apêndices</h2>
            </div>

            <ul className="chapter-list">
              {appendixIds.map((appendixId) => {
                const appendix = book.appendices[appendixId];
                if (!appendix) return null;
                const done = readIds.includes(appendix.id);

                return (
                  <li key={appendix.id} className="chapter-list-item">
                    <Link to={`/livros/${book.slug}/${appendix.id}`}>
                      <span className="chapter-list-num">{appendix.number}</span>
                      <span className="chapter-list-title">
                        {renderInlineSimple(appendix.title)}
                      </span>
                      <span className="chapter-list-meta">
                        {appendix.readingTimeMin} min
                        {done ? ' · ✓ Lido' : ''}
                      </span>
                      <p className="chapter-list-summary">
                        {renderInlineSimple(appendix.summary)}
                      </p>
                    </Link>
                  </li>
                );
              })}
            </ul>
          </section>
        )}
      </main>

      <SearchDialog
        open={searchOpen}
        onClose={() => setSearchOpen(false)}
        book={book}
      />
      <AppearanceDialog
        open={appearanceOpen}
        onClose={() => setAppearanceOpen(false)}
      />
    </div>
  );
}

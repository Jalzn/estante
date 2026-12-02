import { useEffect, useMemo, useState, type CSSProperties } from 'react';
import { Link, useParams } from 'react-router-dom';
import { AppearanceDialog } from '../components/reader/AppearanceDialog';
import { SearchDialog } from '../components/reader/SearchDialog';
import { BookCoverVisual } from '../components/shelf/BookCard3D';
import {
  getBookSummaryBySlug,
  getDocOrder,
  getProfileLabel,
  getStatusLabel,
  renderInlineSimple,
  useBook,
} from '../lib/books';
import { useReadingProgress } from '../lib/theme';

export function BookTocPage() {
  const { slug = '' } = useParams<{ slug: string }>();
  const summary = useMemo(() => getBookSummaryBySlug(slug), [slug]);
  const { book, loading, error } = useBook(slug);
  const { readIds, isRead } = useReadingProgress(slug);

  const [searchOpen, setSearchOpen] = useState(false);
  const [appearanceOpen, setAppearanceOpen] = useState(false);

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
        <header className="toolbar">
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
            {summary && (
              <p className="toolbar-title">
                <strong>Vol. {summary.meta.volume}</strong> ·{' '}
                {summary.meta.title}
              </p>
            )}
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
  const nextUnreadDoc = orderedDocs.find((doc) => !isRead(doc.id)) ?? orderedDocs[0];
  const hasStarted = readCount > 0;
  const isPreview = book.meta.status !== 'publicado';
  const appendixIds = book.meta.appendices ?? [];
  const chapterCount = Object.keys(book.chapters).length;
  const appendixCount = Object.keys(book.appendices).length;
  const countsCompact = [
    chapterCount > 0 ? `${chapterCount} cap.` : null,
    appendixCount > 0 ? `${appendixCount} ap.` : null,
  ]
    .filter(Boolean)
    .join(' · ');

  const bookScopeStyle = {
    '--book-accent-light': book.meta.theme.accent_light,
    '--book-accent-dark': book.meta.theme.accent_dark,
  } as CSSProperties;

  return (
    <div className="reader-shell book-scope" style={bookScopeStyle}>
      <a className="skip-link" href="#conteudo-principal">
        Pular para o sumário
      </a>

      <header className="toolbar">
        <div className="toolbar-inner">
          <div className="toolbar-start">
            <Link to="/" className="toolbar-link" aria-label="Voltar para a Estante">
              <span aria-hidden="true">←</span>
              <span>Estante</span>
            </Link>
          </div>

          <p className="toolbar-title">
            <strong>Vol. {book.meta.volume}</strong> · {book.meta.title}
          </p>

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
          <div>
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
              </span>
              {isPreview && (
                <span className="book-toc-status" data-status={book.meta.status}>
                  {getStatusLabel(book.meta.status)}
                </span>
              )}
            </div>

            <h1>{book.meta.title}</h1>
            <p className="book-toc-subtitle">{book.meta.subtitle}</p>
            <p className="book-description">{book.meta.description}</p>

            <div className="book-actions" style={{ marginTop: '24px' }}>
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
                <span className="book-status tabular-nums">
                  {readCount} de {totalDocs}{' '}
                  {totalDocs === 1 ? 'leitura concluída' : 'leituras concluídas'}
                </span>
              )}
            </div>
          </div>

          <div
            style={{
              display: 'flex',
              justifyContent: 'center',
              padding: '8px 12px',
            }}
          >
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

        {book.meta.prerequisites.length > 0 && (
          <section className="book-toc-prereqs" aria-label="Pré-requisitos">
            <h2>Pré-requisitos recomendados</h2>
            <ul>
              {book.meta.prerequisites.map((prereq, idx) => (
                <li key={idx}>{renderInlineSimple(prereq)}</li>
              ))}
            </ul>
          </section>
        )}

        {book.meta.parts.map((part) => (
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
          </section>
        ))}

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

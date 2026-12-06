import { useEffect, useMemo, type CSSProperties } from 'react';
import { Link, useParams } from 'react-router-dom';
import { BookShelfTile } from '../components/shelf/BookCard3D';
import {
  getAllBooks,
  getBooksInCollection,
  getCollectionBySlug,
  prefetchBook,
} from '../lib/books';
import { getReadDocs, getThemeLabel, useTheme } from '../lib/theme';

export function CollectionPage() {
  const { slug = '' } = useParams<{ slug: string }>();
  const { theme, cycleTheme } = useTheme();

  const collection = useMemo(() => getCollectionBySlug(slug), [slug]);
  const books = useMemo(() => {
    if (!collection) return [];
    return getBooksInCollection(collection.slug, getAllBooks());
  }, [collection]);

  useEffect(() => {
    document.title = collection
      ? `${collection.title} — Estante`
      : 'Coletânea não encontrada — Estante';
  }, [collection]);

  const themeButton = (
    <button
      type="button"
      className="header-theme-btn"
      onClick={cycleTheme}
      aria-label={`Alternar tema de leitura (atual: ${getThemeLabel(theme)})`}
      title="Alternar tema: Claro, Sépia ou Escuro"
    >
      <span
        className={`theme-swatch theme-swatch--sm theme-swatch--${theme}`}
        aria-hidden="true"
      />
      <span>{getThemeLabel(theme)}</span>
    </button>
  );

  if (!collection) {
    return (
      <div className="shelf-page">
        <header className="site-header site-header--cinema">
          <Link
            to="/"
            className="collection-back-link"
            aria-label="Voltar para a Estante"
          >
            <span aria-hidden="true">←</span>
            <span>Estante</span>
          </Link>
          <div className="header-actions">{themeButton}</div>
        </header>
        <main className="shelf-main">
          <section className="shelf-empty">
            <span className="eyebrow">Coletânea não encontrada</span>
            <h1 style={{ marginTop: '10px' }}>Esta coletânea não existe</h1>
            <p>
              Verifique o endereço ou retorne à Estante para explorar os volumes
              e trilhas disponíveis.
            </p>
            <Link to="/" className="read-button">
              Voltar para a Estante
            </Link>
          </section>
        </main>
      </div>
    );
  }

  const totalDocs = books.reduce((sum, b) => sum + b.docOrder.length, 0);
  const completedDocs = books.reduce((sum, b) => {
    const read = new Set(getReadDocs(b.slug));
    return sum + b.docOrder.filter((d) => read.has(d.id)).length;
  }, 0);
  const progressPct =
    totalDocs > 0 ? Math.round((completedDocs / totalDocs) * 100) : 0;

  const nextUnreadTarget = (() => {
    for (const book of books) {
      const read = new Set(getReadDocs(book.slug));
      const unreadDoc = book.docOrder.find((doc) => !read.has(doc.id));
      if (unreadDoc) {
        return { book, docId: unreadDoc.id };
      }
    }
    const fallbackBook = books[0];
    if (!fallbackBook) return undefined;
    return { book: fallbackBook, docId: fallbackBook.docOrder[0]?.id };
  })();

  const startUrl = nextUnreadTarget
    ? nextUnreadTarget.docId
      ? `/livros/${nextUnreadTarget.book.slug}/${nextUnreadTarget.docId}`
      : `/livros/${nextUnreadTarget.book.slug}`
    : '/';

  const hasSuggestedTrail =
    books.length >= 2 &&
    books.some(
      (book) =>
        book.meta.collection_order !== undefined ||
        (book.meta.related_books?.length ?? 0) > 0,
    );

  const countLabel =
    books.length === 1 ? '1 volume' : `${books.length} volumes`;

  const scopeStyle = {
    ...(collection.accent_light
      ? { '--book-accent-light': collection.accent_light }
      : {}),
    ...(collection.accent_dark
      ? { '--book-accent-dark': collection.accent_dark }
      : {}),
  } as CSSProperties;

  return (
    <div className="shelf-page book-scope" style={scopeStyle}>
      <a className="skip-link" href="#conteudo-principal">
        Pular para o conteúdo
      </a>

      <header className="site-header site-header--cinema">
        <Link
          to="/"
          className="collection-back-link"
          aria-label="Voltar para a Estante"
        >
          <span aria-hidden="true">←</span>
          <span>Estante</span>
        </Link>

        <div className="header-actions">{themeButton}</div>
      </header>

      <main id="conteudo-principal" className="shelf-main collection-main">
        <section className="collection-hero">
          <p className="collection-hero-eyebrow tabular-nums">
            <span>Coletânea</span>
            <span className="collection-hero-sep" aria-hidden="true">
              ·
            </span>
            <span>{countLabel}</span>
          </p>

          <h1>{collection.title}</h1>

          {collection.subtitle && (
            <p className="collection-hero-subtitle">{collection.subtitle}</p>
          )}

          <p className="collection-hero-desc">{collection.description}</p>

          {completedDocs > 0 && totalDocs > 0 && (
            <div className="collection-hero-progress">
              <div
                className="catalog-progress-track"
                role="progressbar"
                aria-label={`Progresso de leitura na coletânea ${collection.title}: ${progressPct}%`}
                aria-valuenow={progressPct}
                aria-valuemin={0}
                aria-valuemax={100}
              >
                <div
                  className="catalog-progress-fill"
                  style={{ width: `${progressPct}%` }}
                />
              </div>
              <span className="catalog-progress-label tabular-nums">
                {completedDocs} de {totalDocs}{' '}
                {totalDocs === 1 ? 'leitura concluída' : 'leituras concluídas'}{' '}
                ({progressPct}%)
              </span>
            </div>
          )}

          {nextUnreadTarget && (
            <div className="book-actions collection-hero-actions">
              <Link
                to={startUrl}
                className="read-button"
                onMouseEnter={() => prefetchBook(nextUnreadTarget.book.slug)}
                onFocus={() => prefetchBook(nextUnreadTarget.book.slug)}
              >
                {completedDocs > 0 ? 'Continuar coletânea' : 'Iniciar coletânea'}{' '}
                <span aria-hidden="true">→</span>
              </Link>
            </div>
          )}
        </section>

        {hasSuggestedTrail && (
          <nav
            className="collection-trail"
            aria-label="Trilha sugerida de leitura"
          >
            <span className="collection-trail-label">Trilha sugerida:</span>
            <ol className="collection-trail-list">
              {books.map((book, idx) => (
                <li key={book.slug} className="collection-trail-item">
                  {idx > 0 && (
                    <span className="collection-trail-arrow" aria-hidden="true">
                      →
                    </span>
                  )}
                  <Link
                    to={`/livros/${book.slug}`}
                    className="collection-trail-link"
                    onMouseEnter={() => prefetchBook(book.slug)}
                    onFocus={() => prefetchBook(book.slug)}
                  >
                    {book.meta.title}
                  </Link>
                </li>
              ))}
            </ol>
          </nav>
        )}

        {books.length === 0 ? (
          <section className="shelf-empty" role="status">
            <p>
              Ainda não há volumes publicados nesta coletânea. Adicione{' '}
              <code>collection: {collection.slug}</code> no{' '}
              <code>book.yaml</code> de um livro para incluí-lo aqui.
            </p>
          </section>
        ) : (
          <section
            className="shelf-gallery-grid collection-gallery-grid"
            aria-label={`Volumes da coletânea ${collection.title}`}
          >
            {books.map((book) => (
              <BookShelfTile key={book.slug} book={book} />
            ))}
          </section>
        )}
      </main>

      <footer className="site-footer">
        <span>Estante — Tratados didáticos interativos.</span>
        <Link to="/" className="contents-link">
          ← Voltar para a Estante
        </Link>
      </footer>
    </div>
  );
}

import { useEffect, useMemo, type CSSProperties } from 'react';
import { Link, useParams } from 'react-router-dom';
import { BookCard3D } from '../components/shelf/BookCard3D';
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

  if (!collection) {
    return (
      <div className="shelf-page">
        <header className="site-header">
          <Link to="/" className="brand">
            <span className="brand-dot" aria-hidden="true" />
            Estante.
          </Link>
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

  const firstBook = books[0];
  const firstDoc = firstBook ? firstBook.docOrder[0] : undefined;
  const startUrl =
    firstBook && firstDoc
      ? `/livros/${firstBook.slug}/${firstDoc.id}`
      : firstBook
        ? `/livros/${firstBook.slug}`
        : '/';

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

      <header className="site-header">
        <Link to="/" className="brand">
          <span className="brand-dot" aria-hidden="true" />
          Estante.
        </Link>

        <div className="header-actions">
          <Link to="/" className="header-action-btn">
            <span aria-hidden="true">←</span> Estante
          </Link>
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
        </div>
      </header>

      <main id="conteudo-principal" className="shelf-main">
        <section className="collection-hero">
          <span className="eyebrow">
            Coletânea ·{' '}
            {books.length === 1 ? '1 volume' : `${books.length} volumes`}
          </span>
          <h1>{collection.title}</h1>
          {collection.subtitle && (
            <p className="collection-hero-subtitle">{collection.subtitle}</p>
          )}
          <p className="collection-hero-desc">{collection.description}</p>

          {totalDocs > 0 && (
            <div className="collection-hero-progress">
              <div className="catalog-progress-track" aria-hidden="true">
                <div
                  className="catalog-progress-fill"
                  style={{ width: `${progressPct}%` }}
                />
              </div>
              <span className="catalog-progress-label tabular-nums">
                {completedDocs} de {totalDocs}{' '}
                {totalDocs === 1 ? 'leitura concluída' : 'leituras concluídas'}{' '}
                na coletânea ({progressPct}%)
              </span>
            </div>
          )}

          {firstBook && (
            <div className="book-actions" style={{ marginTop: '20px' }}>
              <Link
                to={startUrl}
                className="read-button"
                onMouseEnter={() => prefetchBook(firstBook.slug)}
                onFocus={() => prefetchBook(firstBook.slug)}
              >
                {completedDocs > 0 ? 'Continuar coletânea' : 'Iniciar coletânea'}{' '}
                <span aria-hidden="true">→</span>
              </Link>
            </div>
          )}
        </section>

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
            className="catalog-list"
            aria-label={`Volumes da coletânea ${collection.title}`}
          >
            {books.map((book, idx) => (
              <BookCard3D
                key={book.slug}
                book={book}
                displayNumber={String(idx + 1).padStart(2, '0')}
              />
            ))}
          </section>
        )}
      </main>

      <footer className="site-footer">
        <span>Estante — Biblioteca de livros didáticos interativos.</span>
        <Link to="/" className="contents-link">
          ← Voltar para a Estante
        </Link>
      </footer>
    </div>
  );
}

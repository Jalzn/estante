import { useEffect, useMemo, useState, type CSSProperties } from 'react';
import { Link } from 'react-router-dom';
import { BookCard3D } from '../components/shelf/BookCard3D';
import {
  getAllBooks,
  getAllCollections,
  getBooksInCollection,
  getProfileLabel,
  getStandaloneBooks,
  type BookSummary,
  type CollectionItem,
} from '../lib/books';
import { getReadDocs, getThemeLabel, useTheme } from '../lib/theme';
import type { BookProfile } from '../schema/blocks';

const PROFILES: readonly BookProfile[] = ['introdutorio', 'pratico', 'academico'];

function normalizeSearch(value: string): string {
  return value
    .normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '')
    .toLowerCase()
    .trim();
}

function CollectionGroupHeader({
  collection,
  books,
}: {
  collection: CollectionItem;
  books: BookSummary[];
}) {
  const totalDocs = books.reduce((sum, b) => sum + b.docOrder.length, 0);
  const completedDocs = books.reduce((sum, b) => {
    const read = new Set(getReadDocs(b.slug));
    return sum + b.docOrder.filter((d) => read.has(d.id)).length;
  }, 0);
  const progressPct =
    totalDocs > 0 ? Math.round((completedDocs / totalDocs) * 100) : 0;

  const scopeStyle = {
    ...(collection.accent_light
      ? { '--book-accent-light': collection.accent_light }
      : {}),
    ...(collection.accent_dark
      ? { '--book-accent-dark': collection.accent_dark }
      : {}),
  } as CSSProperties;

  return (
    <header className="collection-header book-scope" style={scopeStyle}>
      <div className="collection-header-copy">
        <span className="eyebrow collection-eyebrow">
          Coletânea · {books.length === 1 ? '1 volume' : `${books.length} volumes`}
        </span>
        <h2 className="collection-header-title">
          <Link to={`/coletaneas/${collection.slug}`}>{collection.title}</Link>
        </h2>
        <p className="collection-header-desc">
          {collection.subtitle ?? collection.description}
        </p>
      </div>

      <div className="collection-header-aside">
        {completedDocs > 0 && totalDocs > 0 && (
          <div className="collection-mini-progress">
            <div className="catalog-progress-track" aria-hidden="true">
              <div
                className="catalog-progress-fill"
                style={{ width: `${progressPct}%` }}
              />
            </div>
            <span className="catalog-progress-label tabular-nums">
              {completedDocs}/{totalDocs} lidos
            </span>
          </div>
        )}
        <Link
          to={`/coletaneas/${collection.slug}`}
          className="collection-open-link"
        >
          Abrir coletânea <span aria-hidden="true">→</span>
        </Link>
      </div>
    </header>
  );
}

export function ShelfPage() {
  const books = useMemo(() => getAllBooks(), []);
  const collections = useMemo(() => getAllCollections(), []);
  const { theme, cycleTheme } = useTheme();

  const [query, setQuery] = useState<string>('');
  const [selectedCollection, setSelectedCollection] = useState<string>('all');
  const [selectedDomain, setSelectedDomain] = useState<string>('all');
  const [selectedProfile, setSelectedProfile] = useState<BookProfile | 'all'>('all');

  useEffect(() => {
    document.title = 'Estante — Biblioteca Interativa';
  }, []);

  const populatedCollections = useMemo(() => {
    return collections
      .map((collection) => ({
        collection,
        books: getBooksInCollection(collection.slug, books),
      }))
      .filter((entry) => entry.books.length > 0);
  }, [collections, books]);

  const standaloneBooks = useMemo(() => getStandaloneBooks(books), [books]);

  const domains = useMemo(() => {
    const counts = new Map<string, number>();
    for (const book of books) {
      counts.set(book.meta.domain, (counts.get(book.meta.domain) ?? 0) + 1);
    }
    return Array.from(counts.entries());
  }, [books]);

  const profileCounts = useMemo(() => {
    const counts: Record<BookProfile, number> = {
      introdutorio: 0,
      pratico: 0,
      academico: 0,
    };
    for (const book of books) {
      counts[book.meta.profile] += 1;
    }
    return counts;
  }, [books]);

  const filteredBooks = useMemo(() => {
    const q = normalizeSearch(query);
    return books.filter((book) => {
      if (selectedCollection !== 'all') {
        if (selectedCollection === '__standalone__') {
          if (
            book.meta.collection &&
            collections.some((c) => c.slug === book.meta.collection)
          ) {
            return false;
          }
        } else if (book.meta.collection !== selectedCollection) {
          return false;
        }
      }
      if (selectedDomain !== 'all' && book.meta.domain !== selectedDomain) {
        return false;
      }
      if (selectedProfile !== 'all' && book.meta.profile !== selectedProfile) {
        return false;
      }
      if (q) {
        const haystack = normalizeSearch(
          [
            book.meta.title,
            book.meta.subtitle,
            book.meta.description,
            book.meta.domain,
            ...book.meta.tags,
          ].join(' '),
        );
        if (!haystack.includes(q)) return false;
      }
      return true;
    });
  }, [
    books,
    collections,
    query,
    selectedCollection,
    selectedDomain,
    selectedProfile,
  ]);

  const hasActiveFilters =
    query.trim().length > 0 ||
    selectedCollection !== 'all' ||
    selectedDomain !== 'all' ||
    selectedProfile !== 'all';

  const showGroupedByCollection =
    !hasActiveFilters && populatedCollections.length > 0;

  return (
    <div className="shelf-page">
      <a className="skip-link" href="#conteudo-principal">
        Pular para o conteúdo
      </a>

      <header className="site-header">
        <Link to="/" className="brand">
          <span className="brand-dot" aria-hidden="true" />
          Estante.
        </Link>

        <div className="header-actions">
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
        <section className="shelf-masthead">
          <div className="shelf-masthead-copy">
            <span className="eyebrow">Biblioteca interativa</span>
            <h1>
              Do conceito à <em>prática.</em>
            </h1>
            <p className="intro-note">
              Prosa editorial rigorosa, matemática anotada, código verificado e
              laboratórios manipuláveis para leitura calma no navegador.
            </p>
          </div>

          <div className="shelf-masthead-aside">
            <span className="shelf-volume-count tabular-nums">
              {books.length === 1
                ? '1 volume disponível'
                : `${books.length} volumes disponíveis`}
              {populatedCollections.length > 0 &&
                ` · ${populatedCollections.length} ${populatedCollections.length === 1 ? 'coletânea' : 'coletâneas'}`}
            </span>

            {books.length > 1 && (
              <label className="shelf-search-wrap">
                <span className="sr-only">Buscar livros por título ou tema</span>
                <svg
                  width="16"
                  height="16"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="1.8"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  aria-hidden="true"
                >
                  <circle cx="11" cy="11" r="7" />
                  <line x1="20" y1="20" x2="16.2" y2="16.2" />
                </svg>
                <input
                  type="search"
                  className="shelf-search-input"
                  placeholder="Buscar livro ou tema…"
                  value={query}
                  onChange={(e) => setQuery(e.target.value)}
                />
              </label>
            )}
          </div>
        </section>

        {books.length > 1 && (
          <section className="shelf-filters" aria-label="Filtros da biblioteca">
            {populatedCollections.length > 0 && (
              <div
                className="filter-group"
                role="group"
                aria-label="Filtrar por coletânea"
              >
                <span className="filter-group-label">Coletânea</span>
                <button
                  type="button"
                  className="filter-pill"
                  aria-pressed={selectedCollection === 'all'}
                  onClick={() => setSelectedCollection('all')}
                >
                  Todas
                  <span className="filter-pill-count">{books.length}</span>
                </button>
                {populatedCollections.map(({ collection, books: colBooks }) => (
                  <button
                    key={collection.slug}
                    type="button"
                    className="filter-pill"
                    aria-pressed={selectedCollection === collection.slug}
                    onClick={() => setSelectedCollection(collection.slug)}
                  >
                    {collection.title}
                    <span className="filter-pill-count">{colBooks.length}</span>
                  </button>
                ))}
                {standaloneBooks.length > 0 && (
                  <button
                    type="button"
                    className="filter-pill"
                    aria-pressed={selectedCollection === '__standalone__'}
                    onClick={() => setSelectedCollection('__standalone__')}
                  >
                    Avulsos
                    <span className="filter-pill-count">
                      {standaloneBooks.length}
                    </span>
                  </button>
                )}
              </div>
            )}

            {domains.length > 1 && populatedCollections.length === 0 && (
              <div
                className="filter-group"
                role="group"
                aria-label="Filtrar por domínio"
              >
                <span className="filter-group-label">Domínio</span>
                <button
                  type="button"
                  className="filter-pill"
                  aria-pressed={selectedDomain === 'all'}
                  onClick={() => setSelectedDomain('all')}
                >
                  Todos
                  <span className="filter-pill-count">{books.length}</span>
                </button>
                {domains.map(([domain, count]) => (
                  <button
                    key={domain}
                    type="button"
                    className="filter-pill"
                    aria-pressed={selectedDomain === domain}
                    onClick={() => setSelectedDomain(domain)}
                  >
                    {domain}
                    <span className="filter-pill-count">{count}</span>
                  </button>
                ))}
              </div>
            )}

            <div
              className="filter-group"
              role="group"
              aria-label="Filtrar por perfil"
            >
              <span className="filter-group-label">Perfil</span>
              <button
                type="button"
                className="filter-pill"
                aria-pressed={selectedProfile === 'all'}
                onClick={() => setSelectedProfile('all')}
              >
                Todos
              </button>
              {PROFILES.map((profile) => (
                <button
                  key={profile}
                  type="button"
                  className="filter-pill"
                  aria-pressed={selectedProfile === profile}
                  onClick={() => setSelectedProfile(profile)}
                >
                  {getProfileLabel(profile)}
                  {profileCounts[profile] > 0 && (
                    <span className="filter-pill-count">
                      {profileCounts[profile]}
                    </span>
                  )}
                </button>
              ))}
            </div>
          </section>
        )}

        {filteredBooks.length === 0 ? (
          <section className="shelf-empty" role="status">
            <p>
              {books.length === 0
                ? 'Nenhum volume publicado disponível na Estante no momento.'
                : 'Nenhum volume corresponde aos filtros selecionados.'}
            </p>
            {hasActiveFilters && (
              <button
                type="button"
                className="filter-pill is-active"
                onClick={() => {
                  setQuery('');
                  setSelectedCollection('all');
                  setSelectedDomain('all');
                  setSelectedProfile('all');
                }}
              >
                Limpar filtros
              </button>
            )}
          </section>
        ) : showGroupedByCollection ? (
          <div className="collections-stack">
            {standaloneBooks.length > 0 && (
              <section
                className="collection-section"
                aria-label="Catálogo geral"
              >
                <header className="collection-header">
                  <div className="collection-header-copy">
                    <span className="eyebrow collection-eyebrow">
                      Catálogo ·{' '}
                      {standaloneBooks.length === 1
                        ? '1 volume'
                        : `${standaloneBooks.length} volumes`}
                    </span>
                    <h2 className="collection-header-title">Volumes avulsos</h2>
                  </div>
                </header>
                <div className="catalog-list">
                  {standaloneBooks.map((book) => (
                    <BookCard3D key={book.slug} book={book} />
                  ))}
                </div>
              </section>
            )}

            {populatedCollections.map(({ collection, books: colBooks }) => (
              <section
                key={collection.slug}
                className="collection-section"
                aria-label={`Coletânea ${collection.title}`}
              >
                <CollectionGroupHeader
                  collection={collection}
                  books={colBooks}
                />
                <div className="catalog-list">
                  {colBooks.map((book) => (
                    <BookCard3D key={book.slug} book={book} />
                  ))}
                </div>
              </section>
            ))}
          </div>
        ) : (
          <section className="catalog-list" aria-label="Catálogo de volumes">
            {filteredBooks.map((book) => (
              <BookCard3D key={book.slug} book={book} />
            ))}
          </section>
        )}
      </main>

      <footer className="site-footer">
        <span>Estante — Biblioteca de livros didáticos interativos.</span>
        {import.meta.env.DEV && (
          <Link to="/sandbox" className="contents-link">
            Sandbox de Widgets
          </Link>
        )}
      </footer>
    </div>
  );
}

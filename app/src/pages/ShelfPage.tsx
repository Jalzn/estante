import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type CSSProperties,
  type ReactNode,
} from 'react';
import { Link } from 'react-router-dom';
import {
  BookShelfTile,
  formatCompactCounts,
  formatShortDomain,
} from '../components/shelf/BookCard3D';
import { CommandPalette } from '../components/shelf/CommandPalette';
import {
  CoverFlowStage,
  type CollectionFilterPill,
} from '../components/shelf/CoverFlowStage';
import {
  getAllBooks,
  getAllCollections,
  getBooksInCollection,
  getCollectionForBook,
  getStandaloneBooks,
  prefetchBook,
  type BookSummary,
  type CollectionItem,
} from '../lib/books';
import {
  getActiveReadingBooks,
  getReadDocs,
  getThemeLabel,
  useTheme,
} from '../lib/theme';

const SHORT_COLLECTION_LABELS: Record<string, string> = {
  'inteligencia-artificial': 'IA',
  'historia-sociedade': 'História',
  matematica: 'Matemática',
  'economia-financas': 'Economia',
};

type ViewMode = 'shelf' | 'index';

function getShortCollectionLabel(collection: CollectionItem): string {
  const mapped = SHORT_COLLECTION_LABELS[collection.slug];
  if (mapped) return mapped;
  const firstSegment = collection.title.split(/[&:–—,-]/)[0]?.trim();
  return firstSegment && firstSegment.length > 0
    ? firstSegment
    : collection.title;
}

function CollectionPlacard({
  collection,
  books,
}: {
  collection: CollectionItem;
  books: readonly BookSummary[];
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

  const countLabel =
    books.length === 1 ? '1 volume' : `${books.length} volumes`;

  return (
    <article className="collection-placard book-scope" style={scopeStyle}>
      <Link
        to={`/coletaneas/${collection.slug}`}
        className="collection-placard-link"
        aria-label={`Abrir coletânea ${collection.title} (${countLabel})`}
      >
        <div className="collection-placard-head">
          <span className="collection-placard-eyebrow">Coletânea</span>
          <h3 className="collection-placard-title">{collection.title}</h3>
          <p className="collection-placard-desc">
            {collection.subtitle ?? collection.description}
          </p>
        </div>

        <div className="collection-placard-foot">
          <div className="collection-placard-meta tabular-nums">
            <span>{countLabel}</span>
            {completedDocs > 0 && totalDocs > 0 && (
              <>
                <span aria-hidden="true">·</span>
                <span>{progressPct}% lido</span>
              </>
            )}
          </div>
          <span className="collection-placard-cta">
            <span className="collection-placard-cta-full">Abrir coletânea</span>
            <span className="collection-placard-cta-short">Abrir</span>
            <span aria-hidden="true">→</span>
          </span>
        </div>
      </Link>
    </article>
  );
}

function CollectionShelfRow({
  placard,
  books,
  ariaLabel,
}: {
  placard: ReactNode;
  books: readonly BookSummary[];
  ariaLabel: string;
}) {
  const trackRef = useRef<HTMLDivElement>(null);
  const [scrollState, setScrollState] = useState({
    canLeft: false,
    canRight: false,
  });

  const updateScrollState = useCallback(() => {
    const el = trackRef.current;
    if (!el) return;
    const canLeft = el.scrollLeft > 4;
    const canRight = el.scrollLeft + el.clientWidth < el.scrollWidth - 4;
    setScrollState((prev) =>
      prev.canLeft === canLeft && prev.canRight === canRight
        ? prev
        : { canLeft, canRight },
    );
  }, []);

  useEffect(() => {
    const el = trackRef.current;
    if (!el) return;

    updateScrollState();
    const rafId = window.requestAnimationFrame(updateScrollState);
    el.addEventListener('scroll', updateScrollState, { passive: true });
    window.addEventListener('resize', updateScrollState);

    let ro: ResizeObserver | null = null;
    if (typeof ResizeObserver !== 'undefined') {
      ro = new ResizeObserver(updateScrollState);
      ro.observe(el);
    }

    return () => {
      window.cancelAnimationFrame(rafId);
      el.removeEventListener('scroll', updateScrollState);
      window.removeEventListener('resize', updateScrollState);
      ro?.disconnect();
    };
  }, [books.length, updateScrollState]);

  const scrollTrack = (direction: -1 | 1) => {
    const el = trackRef.current;
    if (!el) return;
    const prefersReduced =
      typeof window !== 'undefined' &&
      window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
    el.scrollBy({
      left: direction * 300,
      behavior: prefersReduced ? 'auto' : 'smooth',
    });
  };

  return (
    <section className="collection-shelf-row" aria-label={ariaLabel}>
      {placard}

      <div
        className={`collection-shelf-rail${scrollState.canLeft ? ' has-fade-left' : ''}${scrollState.canRight ? ' has-fade-right' : ''}`}
      >
        {scrollState.canLeft && (
          <button
            type="button"
            className="collection-shelf-arrow collection-shelf-arrow--prev"
            onClick={() => scrollTrack(-1)}
            aria-label={`Rolar para a esquerda em ${ariaLabel}`}
          >
            <span aria-hidden="true">←</span>
          </button>
        )}

        <div ref={trackRef} className="collection-shelf-track">
          {books.map((book) => (
            <BookShelfTile key={book.slug} book={book} />
          ))}
        </div>

        {scrollState.canRight && (
          <button
            type="button"
            className="collection-shelf-arrow collection-shelf-arrow--next"
            onClick={() => scrollTrack(1)}
            aria-label={`Rolar para a direita em ${ariaLabel}`}
          >
            <span aria-hidden="true">→</span>
          </button>
        )}
      </div>
    </section>
  );
}

function CatalogIndexRow({ book }: { book: BookSummary }) {
  const { meta } = book;
  const collection = getCollectionForBook(book);
  const compactCounts = formatCompactCounts(book);
  const readCount = getReadDocs(book.slug).length;
  const totalDocs = book.docOrder.length;
  const progressPct =
    readCount > 0 && totalDocs > 0
      ? Math.round((readCount / totalDocs) * 100)
      : 0;

  const scopeStyle = {
    '--book-accent-light': meta.theme.accent_light,
    '--book-accent-dark': meta.theme.accent_dark,
  } as CSSProperties;

  const collectionLabel = collection
    ? getShortCollectionLabel(collection)
    : formatShortDomain(meta.domain);

  const handlePrefetch = () => prefetchBook(book.slug);

  return (
    <li className="catalog-index-item book-scope" style={scopeStyle}>
      <Link
        to={`/livros/${book.slug}`}
        className="catalog-index-row"
        onMouseEnter={handlePrefetch}
        onFocus={handlePrefetch}
      >
        <span className="catalog-index-main">
          <span className="catalog-index-title">{meta.title}</span>
          <span className="catalog-index-subtitle">{meta.subtitle}</span>
        </span>

        <span
          className="catalog-index-collection"
          title={collection?.title ?? meta.domain}
        >
          <span className="catalog-index-dot" aria-hidden="true" />
          <span>{collectionLabel}</span>
        </span>

        <span className="catalog-index-scope tabular-nums">
          <span>{compactCounts}</span>
          {progressPct > 0 && (
            <span className="catalog-index-progress">{progressPct}%</span>
          )}
        </span>

        <span className="catalog-index-action" aria-hidden="true">
          Ler →
        </span>
      </Link>
    </li>
  );
}

export function ShelfPage() {
  const books = useMemo(() => getAllBooks(), []);
  const collections = useMemo(() => getAllCollections(), []);
  const { theme, cycleTheme } = useTheme();

  const [selectedCollection, setSelectedCollection] = useState<string>('all');
  const [viewMode, setViewMode] = useState<ViewMode>('shelf');
  const [paletteOpen, setPaletteOpen] = useState<boolean>(false);
  const [storageTick, setStorageTick] = useState<number>(0);

  useEffect(() => {
    document.title = 'Estante — Biblioteca Interativa';
  }, []);

  useEffect(() => {
    const refresh = () => setStorageTick((t) => t + 1);
    window.addEventListener('storage', refresh);
    window.addEventListener('focus', refresh);
    return () => {
      window.removeEventListener('storage', refresh);
      window.removeEventListener('focus', refresh);
    };
  }, []);

  useEffect(() => {
    if (books.length === 0) return;

    const onKeyDown = (event: KeyboardEvent) => {
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === 'k') {
        event.preventDefault();
        setPaletteOpen((prev) => !prev);
        return;
      }

      if (
        event.key === '/' &&
        !event.metaKey &&
        !event.ctrlKey &&
        !event.altKey &&
        !paletteOpen
      ) {
        const target = event.target as HTMLElement | null;
        if (
          target &&
          (target.tagName === 'INPUT' ||
            target.tagName === 'TEXTAREA' ||
            target.tagName === 'SELECT' ||
            target.isContentEditable)
        ) {
          return;
        }
        event.preventDefault();
        setPaletteOpen(true);
      }
    };

    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [books.length, paletteOpen]);

  const closePalette = useCallback(() => setPaletteOpen(false), []);

  const activeReadings = useMemo(() => {
    void storageTick;
    return getActiveReadingBooks(books);
  }, [books, storageTick]);

  const populatedCollections = useMemo(() => {
    return collections
      .map((collection) => ({
        collection,
        books: getBooksInCollection(collection.slug, books),
      }))
      .filter((entry) => entry.books.length > 0);
  }, [collections, books]);

  const standaloneBooks = useMemo(() => getStandaloneBooks(books), [books]);

  const collectionPills = useMemo<CollectionFilterPill[]>(() => {
    if (populatedCollections.length === 0) return [];
    const pills: CollectionFilterPill[] = [{ id: 'all', label: 'Todas' }];
    for (const { collection } of populatedCollections) {
      pills.push({
        id: collection.slug,
        label: getShortCollectionLabel(collection),
        title: collection.title,
      });
    }
    if (standaloneBooks.length > 0) {
      pills.push({ id: '__standalone__', label: 'Avulsos' });
    }
    return pills;
  }, [populatedCollections, standaloneBooks.length]);

  const filteredBooks = useMemo(() => {
    if (selectedCollection === 'all') return books;
    if (selectedCollection === '__standalone__') {
      return standaloneBooks;
    }
    return getBooksInCollection(selectedCollection, books);
  }, [books, standaloneBooks, selectedCollection]);

  const hasActiveFilter = selectedCollection !== 'all';

  const activeCollectionItem =
    selectedCollection !== 'all' && selectedCollection !== '__standalone__'
      ? populatedCollections.find(
          (entry) => entry.collection.slug === selectedCollection,
        )?.collection
      : undefined;

  const clearFilters = () => {
    setSelectedCollection('all');
  };

  const countSummary = hasActiveFilter
    ? `${filteredBooks.length} de ${books.length} ${books.length === 1 ? 'volume' : 'volumes'}`
    : [
        `${books.length} ${books.length === 1 ? 'volume' : 'volumes'}`,
        populatedCollections.length > 0
          ? `${populatedCollections.length} ${populatedCollections.length === 1 ? 'coletânea' : 'coletâneas'}`
          : null,
      ]
        .filter(Boolean)
        .join(' · ');

  const catalogHeading = activeCollectionItem
    ? activeCollectionItem.title
    : selectedCollection === '__standalone__'
      ? 'Volumes avulsos'
      : 'Catálogo completo';

  const latestReading = activeReadings[0];
  const latestDocTag = latestReading
    ? latestReading.doc.kind === 'appendix'
      ? `Ap. ${latestReading.doc.number}`
      : `Cap. ${latestReading.doc.number}`
    : '';

  const showGroupedGallery =
    !hasActiveFilter && populatedCollections.length > 0;

  return (
    <div className="shelf-page">
      <a className="skip-link" href="#conteudo-principal">
        Pular para o conteúdo
      </a>

      <header className="site-header site-header--cinema">
        <Link to="/" className="brand" onClick={clearFilters}>
          <span className="brand-dot" aria-hidden="true" />
          Estante.
        </Link>

        <div className="header-actions header-actions--cinema">
          {books.length > 0 && (
            <button
              type="button"
              className="header-cmd-btn"
              onClick={() => setPaletteOpen(true)}
              aria-haspopup="dialog"
              aria-expanded={paletteOpen}
              aria-label="Buscar volumes na Estante (Command ou Ctrl + K)"
            >
              <svg
                width="15"
                height="15"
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
              <span>Buscar</span>
              <kbd className="header-cmd-kbd" aria-hidden="true">
                ⌘K
              </kbd>
            </button>
          )}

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

      {latestReading && (
        <nav className="shelf-resume-strip" aria-label="Retomar última leitura">
          <div className="shelf-resume-strip-inner">
            <Link
              to={`/livros/${latestReading.book.slug}/${latestReading.doc.id}?resume=1`}
              className="shelf-resume-link"
              onMouseEnter={() => prefetchBook(latestReading.book.slug)}
              onFocus={() => prefetchBook(latestReading.book.slug)}
            >
              <span className="shelf-resume-glyph" aria-hidden="true">
                ↳
              </span>
              <span className="shelf-resume-prefix">Retomar:</span>
              <strong className="shelf-resume-title">
                {latestReading.book.meta.title}
              </strong>
              <span className="shelf-resume-sep" aria-hidden="true">
                ·
              </span>
              <span className="shelf-resume-loc tabular-nums">
                {latestDocTag} ({latestReading.lastRead.scrollPct}%)
              </span>
              <span className="shelf-resume-go" aria-hidden="true">
                →
              </span>
            </Link>
          </div>
        </nav>
      )}

      <main id="conteudo-principal" className="shelf-main-cinema">
        <h1 className="sr-only">
          Estante — Biblioteca interativa de tratados e livros didáticos
        </h1>

        {filteredBooks.length > 0 && (
          <CoverFlowStage
            books={filteredBooks}
            collectionPills={collectionPills}
            selectedCollection={selectedCollection}
            onSelectCollection={setSelectedCollection}
            initialBookSlug={latestReading?.book.slug}
            keyboardDisabled={paletteOpen}
          />
        )}

        <div id="catalogo-completo" className="shelf-catalog-wrap">
          {books.length > 0 && (
            <section
              className="shelf-catalog-header"
              aria-label="Cabeçalho do catálogo completo"
            >
              <div className="shelf-catalog-heading-group">
                <h2 className="shelf-catalog-title">{catalogHeading}</h2>
                <span className="shelf-catalog-count tabular-nums">
                  {countSummary}
                </span>

                {activeCollectionItem && (
                  <Link
                    to={`/coletaneas/${activeCollectionItem.slug}`}
                    className="shelf-filter-col-link"
                  >
                    Abrir coletânea <span aria-hidden="true">→</span>
                  </Link>
                )}

                {hasActiveFilter && (
                  <button
                    type="button"
                    className="shelf-clear-btn"
                    onClick={clearFilters}
                  >
                    Ver todas
                  </button>
                )}
              </div>

              <div className="shelf-toolbar-end">
                <div
                  className="shelf-view-switch"
                  role="tablist"
                  aria-label="Modo de exibição do catálogo"
                >
                  <button
                    type="button"
                    role="tab"
                    className="shelf-view-tab"
                    aria-selected={viewMode === 'shelf'}
                    onClick={() => setViewMode('shelf')}
                  >
                    Prateleira
                  </button>
                  <button
                    type="button"
                    role="tab"
                    className="shelf-view-tab"
                    aria-selected={viewMode === 'index'}
                    onClick={() => setViewMode('index')}
                  >
                    Índice
                  </button>
                </div>
              </div>
            </section>
          )}

          {filteredBooks.length === 0 ? (
            <section className="shelf-empty" role="status">
              <p>
                {books.length === 0
                  ? 'Nenhum volume publicado disponível na Estante no momento.'
                  : 'Nenhum volume corresponde à coletânea selecionada.'}
              </p>
              {hasActiveFilter && (
                <button
                  type="button"
                  className="shelf-pill is-active"
                  onClick={clearFilters}
                >
                  Ver todas as coletâneas
                </button>
              )}
            </section>
          ) : viewMode === 'index' ? (
            <section
              className="catalog-index"
              aria-label="Índice catalográfico de volumes"
            >
              <div className="catalog-index-head" aria-hidden="true">
                <span>Título &amp; Subtítulo</span>
                <span>Coletânea</span>
                <span>Escopo</span>
                <span className="catalog-index-head-action">Ação</span>
              </div>
              <ol className="catalog-index-list">
                {filteredBooks.map((book) => (
                  <CatalogIndexRow key={book.slug} book={book} />
                ))}
              </ol>
            </section>
          ) : showGroupedGallery ? (
            <div
              className="collection-shelf-rows"
              aria-label="Prateleiras de volumes por coletânea"
            >
              {populatedCollections.map(({ collection, books: colBooks }) => (
                <CollectionShelfRow
                  key={collection.slug}
                  ariaLabel={`Coletânea ${collection.title}`}
                  books={colBooks}
                  placard={
                    <CollectionPlacard
                      collection={collection}
                      books={colBooks}
                    />
                  }
                />
              ))}

              {standaloneBooks.length > 0 && (
                <CollectionShelfRow
                  ariaLabel="Volumes avulsos"
                  books={standaloneBooks}
                  placard={
                    <article className="collection-placard collection-placard--standalone">
                      <div className="collection-placard-link">
                        <div className="collection-placard-head">
                          <span className="collection-placard-eyebrow">
                            Catálogo
                          </span>
                          <h3 className="collection-placard-title">
                            Volumes avulsos
                          </h3>
                          <p className="collection-placard-desc">
                            Edições independentes fora de trilhas temáticas.
                          </p>
                        </div>
                        <div className="collection-placard-foot">
                          <span className="collection-placard-meta tabular-nums">
                            {standaloneBooks.length === 1
                              ? '1 volume'
                              : `${standaloneBooks.length} volumes`}
                          </span>
                        </div>
                      </div>
                    </article>
                  }
                />
              )}
            </div>
          ) : (
            <section
              className="shelf-gallery-grid"
              aria-label="Volumes filtrados"
            >
              {filteredBooks.map((book) => (
                <BookShelfTile key={book.slug} book={book} />
              ))}
            </section>
          )}
        </div>
      </main>

      <footer className="site-footer">
        <span>Estante — Tratados didáticos interativos.</span>
        <div className="site-footer-links">
          {books.length > 0 && (
            <button
              type="button"
              className="footer-view-toggle"
              onClick={() => {
                setViewMode((prev) => (prev === 'shelf' ? 'index' : 'shelf'));
                const el = document.getElementById('catalogo-completo');
                el?.scrollIntoView({ behavior: 'smooth', block: 'start' });
              }}
            >
              {viewMode === 'shelf'
                ? 'Índice catalográfico →'
                : '← Vista em prateleira'}
            </button>
          )}
          {import.meta.env.DEV && (
            <Link to="/sandbox" className="contents-link">
              Sandbox de Widgets
            </Link>
          )}
        </div>
      </footer>

      <CommandPalette
        open={paletteOpen}
        onClose={closePalette}
        books={books}
        getShortCollectionLabel={getShortCollectionLabel}
      />
    </div>
  );
}

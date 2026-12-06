import { useEffect, useMemo, useRef, useState, type CSSProperties } from 'react';
import { Link, useLocation, useParams } from 'react-router-dom';
import type { BlockRenderContext } from '../components/BlockRenderer';
import { AppearanceDialog } from '../components/reader/AppearanceDialog';
import { MarginMiniToc } from '../components/reader/MarginMiniToc';
import { SearchDialog } from '../components/reader/SearchDialog';
import { TocDialog } from '../components/reader/TocDialog';
import { Toolbar } from '../components/reader/Toolbar';
import {
  computeCalloutAndFormulaLabels,
  getBookDoc,
  getBookSummaryBySlug,
  getDocOrder,
  getPartForDoc,
  getProfileLabel,
  renderInlineSimple,
  resolveAssetUrl,
  resolveInternalLink,
  useBook,
} from '../lib/books';
import {
  getLastRead,
  saveLastRead,
  useReadingProgress,
} from '../lib/theme';

type BlockRendererComponentType =
  typeof import('../components/BlockRenderer').BlockRenderer;

let resolvedBlockRenderer: BlockRendererComponentType | null = null;
let blockRendererPromise: Promise<BlockRendererComponentType> | null = null;

function loadBlockRenderer(): Promise<BlockRendererComponentType> {
  if (resolvedBlockRenderer) {
    return Promise.resolve(resolvedBlockRenderer);
  }
  if (!blockRendererPromise) {
    blockRendererPromise = import('../components/BlockRenderer')
      .then((mod) => {
        resolvedBlockRenderer = mod.BlockRenderer;
        return mod.BlockRenderer;
      })
      .catch((err) => {
        blockRendererPromise = null;
        throw err;
      });
  }
  return blockRendererPromise;
}

export function ReaderPage() {
  const { slug = '', docId = '' } = useParams<{ slug: string; docId: string }>();
  const location = useLocation();

  const summary = useMemo(() => getBookSummaryBySlug(slug), [slug]);
  const { book, loading: bookLoading, error: bookError } = useBook(slug);
  const [BlockRendererComponent, setBlockRendererComponent] =
    useState<BlockRendererComponentType | null>(() => resolvedBlockRenderer);
  const [rendererError, setRendererError] = useState<string | null>(null);

  useEffect(() => {
    if (resolvedBlockRenderer) {
      setBlockRendererComponent(() => resolvedBlockRenderer);
      return;
    }
    let cancelled = false;
    loadBlockRenderer()
      .then((comp) => {
        if (cancelled) return;
        setBlockRendererComponent(() => comp);
        setRendererError(null);
      })
      .catch((err: unknown) => {
        if (cancelled) return;
        setRendererError(
          err instanceof Error
            ? err.message
            : 'Não foi possível inicializar o leitor.',
        );
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const doc = useMemo(
    () => (book ? getBookDoc(book, docId) : undefined),
    [book, docId],
  );
  const docOrder = useMemo(() => (book ? getDocOrder(book) : []), [book]);
  const part = useMemo(
    () => (book && doc ? getPartForDoc(book, doc.id) : undefined),
    [book, doc],
  );
  const summaryDoc = useMemo(
    () => summary?.docOrder.find((item) => item.id === docId),
    [summary, docId],
  );

  const { readIds, isRead, markRead, toggleRead } = useReadingProgress(slug);

  const [tocOpen, setTocOpen] = useState(false);
  const [searchOpen, setSearchOpen] = useState(false);
  const [appearanceOpen, setAppearanceOpen] = useState(false);
  const [progressPercent, setProgressPercent] = useState(0);
  const [toolbarHidden, setToolbarHidden] = useState(false);

  const anyDialogOpen = tocOpen || searchOpen || appearanceOpen;
  const anyDialogOpenRef = useRef(anyDialogOpen);
  anyDialogOpenRef.current = anyDialogOpen;

  // Reexibe toolbar imediatamente ao abrir qualquer modal ou trocar de capítulo
  useEffect(() => {
    if (anyDialogOpen) {
      setToolbarHidden(false);
    }
  }, [anyDialogOpen]);

  useEffect(() => {
    setToolbarHidden(false);
  }, [slug, docId]);

  // Auto-hide editorial da toolbar no scroll da leitura (somente ReaderPage)
  useEffect(() => {
    if (!book || !doc || !BlockRendererComponent) return;

    let rafId = 0;
    let lastScrollY = Math.max(0, window.scrollY);
    let accumulatedDelta = 0;

    const handleScrollFrame = () => {
      rafId = 0;
      const currentY = Math.max(0, window.scrollY);
      const step = currentY - lastScrollY;
      lastScrollY = currentY;

      if (anyDialogOpenRef.current || currentY < 80) {
        accumulatedDelta = 0;
        setToolbarHidden(false);
        return;
      }

      if (
        (step > 0 && accumulatedDelta < 0) ||
        (step < 0 && accumulatedDelta > 0)
      ) {
        accumulatedDelta = step;
      } else {
        accumulatedDelta += step;
      }

      if (currentY > 120 && accumulatedDelta > 14) {
        setToolbarHidden(true);
        accumulatedDelta = 0;
      } else if (accumulatedDelta < -8) {
        setToolbarHidden(false);
        accumulatedDelta = 0;
      }
    };

    const scheduleCheck = () => {
      if (rafId === 0) {
        rafId = window.requestAnimationFrame(handleScrollFrame);
      }
    };

    window.addEventListener('scroll', scheduleCheck, { passive: true });
    return () => {
      if (rafId !== 0) {
        window.cancelAnimationFrame(rafId);
      }
      window.removeEventListener('scroll', scheduleCheck);
    };
  }, [book, doc, BlockRendererComponent]);

  // Atualiza <title> HTML com texto limpo (sem marcações InlineText)
  useEffect(() => {
    if (book && doc) {
      document.title = `${doc.plainTitle} · ${book.meta.title} — Estante`;
    } else if (bookLoading && summary) {
      document.title = summaryDoc
        ? `${summaryDoc.plainTitle} · ${summary.meta.title} — Estante`
        : `${summary.meta.title} — Estante`;
    } else if (bookLoading) {
      document.title = 'Carregando volume… — Estante';
    } else if (book) {
      document.title = `Leitura não encontrada · ${book.meta.title} — Estante`;
    } else {
      document.title = 'Leitura não encontrada — Estante';
    }
  }, [book, doc, bookLoading, summary, summaryDoc]);

  // Atalho Cmd/Ctrl + K para abrir/alternar busca
  useEffect(() => {
    if (!book || !doc) return;
    const handleKeyDown = (event: KeyboardEvent) => {
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === 'k') {
        event.preventDefault();
        setTocOpen(false);
        setAppearanceOpen(false);
        setSearchOpen((prev) => !prev);
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [book, doc]);

  // Scroll automático para #hash na URL, retomada exata (?resume=1) ou topo
  useEffect(() => {
    if (!book || !doc || !BlockRendererComponent) return;

    if (!location.hash) {
      const wantsResume =
        new URLSearchParams(location.search).get('resume') === '1';
      if (wantsResume) {
        const saved = getLastRead(book.slug);
        if (saved && saved.docId === doc.id && saved.scrollPct >= 5) {
          const restoreScroll = () => {
            const scrollable =
              document.documentElement.scrollHeight - window.innerHeight;
            if (scrollable > 0) {
              window.scrollTo({
                top: Math.round((saved.scrollPct / 100) * scrollable),
                behavior: 'auto',
              });
            }
          };
          const rafId = window.requestAnimationFrame(restoreScroll);
          const timerId = window.setTimeout(restoreScroll, 280);
          return () => {
            window.cancelAnimationFrame(rafId);
            window.clearTimeout(timerId);
          };
        }
      }
      window.scrollTo({ top: 0, behavior: 'auto' });
      return;
    }

    const targetId = decodeURIComponent(location.hash.slice(1));
    if (!targetId) return;

    const scrollToTarget = () => {
      const element = document.getElementById(targetId);
      if (element) {
        element.scrollIntoView({ behavior: 'smooth', block: 'start' });
        return true;
      }
      return false;
    };

    let timerId: number | undefined;
    const rafId = window.requestAnimationFrame(() => {
      if (!scrollToTarget()) {
        timerId = window.setTimeout(scrollToTarget, 180);
      }
    });

    return () => {
      window.cancelAnimationFrame(rafId);
      if (timerId !== undefined) {
        window.clearTimeout(timerId);
      }
    };
  }, [book, doc, BlockRendererComponent, location.hash, location.search]);

  // Barra de progresso real de scroll + salvamento de retomada + conclusão (>= 85%)
  useEffect(() => {
    if (!book || !doc || !BlockRendererComponent) return;

    let rafId = 0;
    let markedThisDoc = false;
    let lastSavedAt = 0;

    const updateProgress = () => {
      rafId = 0;
      const scrollTop = window.scrollY;
      const scrollable =
        document.documentElement.scrollHeight - window.innerHeight;
      const pct =
        scrollable <= 0
          ? 100
          : Math.max(0, Math.min(100, (scrollTop / scrollable) * 100));

      setProgressPercent(pct);

      const now = Date.now();
      if (now - lastSavedAt > 600) {
        lastSavedAt = now;
        saveLastRead(book.slug, doc.id, pct);
      }

      if (!markedThisDoc && (pct >= 85 || scrollable <= 120)) {
        markedThisDoc = true;
        markRead(doc.id);
      }
    };

    const scheduleUpdate = () => {
      if (rafId === 0) {
        rafId = window.requestAnimationFrame(updateProgress);
      }
    };

    updateProgress();
    window.addEventListener('scroll', scheduleUpdate, { passive: true });
    window.addEventListener('resize', scheduleUpdate, { passive: true });

    return () => {
      if (rafId !== 0) {
        window.cancelAnimationFrame(rafId);
      }
      window.removeEventListener('scroll', scheduleUpdate);
      window.removeEventListener('resize', scheduleUpdate);
    };
  }, [book, doc, BlockRendererComponent, markRead]);

  const labels = useMemo(
    () =>
      doc
        ? computeCalloutAndFormulaLabels(doc)
        : { calloutLabels: {}, formulaLabels: {} },
    [doc],
  );

  const renderContext = useMemo<BlockRenderContext | null>(() => {
    if (!book || !doc) return null;
    const effectiveProfile = doc.profileOverride ?? book.meta.profile;
    return {
      bookSlug: book.slug,
      docId: doc.id,
      profile: effectiveProfile,
      references: book.references,
      resolveAssetUrl: (relPath: string) => resolveAssetUrl(book.slug, relPath),
      resolveInternalLink: (href: string) =>
        resolveInternalLink(book.slug, doc.id, href),
      calloutLabels: labels.calloutLabels,
      formulaLabels: labels.formulaLabels,
    };
  }, [book, doc, labels]);

  const activeError = bookError ?? rendererError;
  const isWaitingForContent =
    bookLoading || (Boolean(book && doc) && !BlockRendererComponent && !rendererError);

  if (isWaitingForContent) {
    const activeMeta = book?.meta ?? summary?.meta;
    const pendingScopeStyle = activeMeta
      ? ({
          '--book-accent-light': activeMeta.theme.accent_light,
          '--book-accent-dark': activeMeta.theme.accent_dark,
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
            <p className="toolbar-title">
              {doc ? (
                <>
                  <strong>{doc.number}</strong> · {renderInlineSimple(doc.title)}
                </>
              ) : summaryDoc ? (
                <>
                  <strong>{summaryDoc.number}</strong> ·{' '}
                  {renderInlineSimple(summaryDoc.title)}
                </>
              ) : activeMeta ? (
                activeMeta.title
              ) : (
                'Carregando volume…'
              )}
            </p>
            <div className="toolbar-end" />
          </div>
        </header>
        <main id="conteudo-principal" className="reader-canvas">
          <section className="shelf-empty" role="status" aria-live="polite">
            <p>Carregando volume…</p>
          </section>
        </main>
      </div>
    );
  }

  if (activeError) {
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
            <h1>Erro ao carregar a leitura</h1>
            <p>{activeError}</p>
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

  if (!book || !doc || !renderContext || !BlockRendererComponent) {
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
            <h1>Leitura não encontrada</h1>
            <p>
              {book
                ? `O capítulo ou apêndice "${docId}" não existe em "${book.meta.title}".`
                : `Não encontramos o volume "${slug}" na Estante.`}
            </p>
            <div
              className="book-actions"
              style={{ justifyContent: 'center', marginTop: '20px' }}
            >
              {book ? (
                <Link to={`/livros/${book.slug}`} className="read-button">
                  Ver sumário do livro
                </Link>
              ) : (
                <Link to="/" className="read-button">
                  Voltar para a Estante
                </Link>
              )}
            </div>
          </section>
        </main>
      </div>
    );
  }

  const currentIdx = docOrder.findIndex((item) => item.id === doc.id);
  const prevDoc = currentIdx > 0 ? docOrder[currentIdx - 1] : undefined;
  const nextDoc =
    currentIdx >= 0 && currentIdx < docOrder.length - 1
      ? docOrder[currentIdx + 1]
      : undefined;

  const effectiveProfile = doc.profileOverride ?? book.meta.profile;
  const currentRead = isRead(doc.id);

  const bookScopeStyle = {
    '--book-accent-light': book.meta.theme.accent_light,
    '--book-accent-dark': book.meta.theme.accent_dark,
  } as CSSProperties;

  return (
    <div className="reader-shell book-scope" style={bookScopeStyle}>
      <a className="skip-link" href="#conteudo-principal">
        Pular para o conteúdo
      </a>

      <div
        className={`reader-toolbar-dock${toolbarHidden && !anyDialogOpen ? ' toolbar--hidden' : ''}`}
        onFocusCapture={() => setToolbarHidden(false)}
      >
        <Toolbar
          book={book}
          doc={doc}
          progressPercent={progressPercent}
          tocOpen={tocOpen}
          searchOpen={searchOpen}
          appearanceOpen={appearanceOpen}
          onOpenToc={() => {
            setSearchOpen(false);
            setAppearanceOpen(false);
            setTocOpen(true);
          }}
          onOpenSearch={() => {
            setTocOpen(false);
            setAppearanceOpen(false);
            setSearchOpen(true);
          }}
          onOpenAppearance={() => {
            setTocOpen(false);
            setSearchOpen(false);
            setAppearanceOpen(true);
          }}
        />
      </div>

      <MarginMiniToc headings={doc.headings} docId={doc.id} />

      <main id="conteudo-principal" className="reader-canvas">
        <article className="reader-page">
          <div className="running-head">
            <Link to={`/livros/${book.slug}`}>{book.meta.title}</Link>
            <span>
              {part
                ? `${part.number} · ${part.title}`
                : doc.kind === 'appendix'
                  ? 'Apêndice de referência'
                  : book.meta.domain}
            </span>
          </div>

          <header className="chapter-opener">
            <span className="eyebrow">
              {doc.kind === 'appendix' ? 'Apêndice' : 'Capítulo'}
            </span>
            <span className="numeral" aria-hidden="true">
              {doc.number}
            </span>
            <h1>{renderInlineSimple(doc.title)}</h1>
            <p className="chapter-summary">{renderInlineSimple(doc.summary)}</p>

            <div className="chapter-meta">
              <span className="chapter-meta-item">
                {doc.readingTimeMin} min de leitura
              </span>
              <span className="chapter-meta-dot" aria-hidden="true" />
              <span
                className={`profile-badge profile-badge--${effectiveProfile}`}
                data-profile={effectiveProfile}
              >
                {getProfileLabel(effectiveProfile)}
              </span>
              <span className="chapter-meta-dot" aria-hidden="true" />
              <span className="chapter-status-pill" data-status={doc.status}>
                {doc.status === 'revisado' ? 'Revisado' : 'Rascunho'}
              </span>
            </div>
          </header>

          <div className="chapter-body">
            <BlockRendererComponent
              blocks={doc.blocks}
              context={renderContext}
            />
          </div>

          {(prevDoc || nextDoc) && (
            <nav className="page-nav" aria-label="Navegação entre leituras">
              {prevDoc && (
                <Link
                  to={`/livros/${book.slug}/${prevDoc.id}`}
                  className="page-nav-link page-nav-link--prev"
                >
                  <span className="page-nav-label">← Leitura anterior</span>
                  <span className="page-nav-title">
                    {prevDoc.number} · {renderInlineSimple(prevDoc.title)}
                  </span>
                </Link>
              )}

              {nextDoc && (
                <Link
                  to={`/livros/${book.slug}/${nextDoc.id}`}
                  className="page-nav-link page-nav-link--next"
                >
                  <span className="page-nav-label">Próxima leitura →</span>
                  <span className="page-nav-title">
                    {nextDoc.number} · {renderInlineSimple(nextDoc.title)}
                  </span>
                </Link>
              )}
            </nav>
          )}

          <footer className="page-footer">
            <span>
              {book.meta.title} · v{book.meta.version}
            </span>
            <button
              type="button"
              className="toolbar-btn"
              onClick={() => toggleRead(doc.id)}
              aria-pressed={currentRead}
            >
              {currentRead ? '✓ Leitura concluída' : 'Marcar como lido'}
            </button>
          </footer>
        </article>
      </main>

      <TocDialog
        open={tocOpen}
        onClose={() => setTocOpen(false)}
        book={book}
        currentDoc={doc}
        readIds={readIds}
      />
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

import {
  useCallback,
  useEffect,
  useRef,
  useState,
  type CSSProperties,
  type MouseEvent as ReactMouseEvent,
  type PointerEvent as ReactPointerEvent,
} from 'react';
import { Link } from 'react-router-dom';
import {
  formatBookCounts,
  prefetchBook,
  type BookSummary,
} from '../../lib/books';
import { useLastRead, useReadingProgress } from '../../lib/theme';
import { BookCoverVisual, formatShortDomain } from './BookCard3D';

export interface CollectionFilterPill {
  id: string;
  label: string;
  title?: string;
}

export interface CoverFlowStageProps {
  books: readonly BookSummary[];
  collectionPills: readonly CollectionFilterPill[];
  selectedCollection: string;
  onSelectCollection: (id: string) => void;
  initialBookSlug?: string;
  keyboardDisabled?: boolean;
}

function getCircularOffset(index: number, active: number, total: number): number {
  if (total < 4) return index - active;
  let diff = (index - active) % total;
  if (diff < 0) diff += total;
  if (diff > total / 2) diff -= total;
  return diff;
}

function findInitialIndex(
  books: readonly BookSummary[],
  initialBookSlug?: string,
): number {
  if (!initialBookSlug || books.length === 0) return 0;
  const idx = books.findIndex((book) => book.slug === initialBookSlug);
  return idx >= 0 ? idx : 0;
}

function usePrefersReducedMotion(): boolean {
  const [reduced, setReduced] = useState<boolean>(() => {
    if (typeof window === 'undefined' || !window.matchMedia) return false;
    return window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  });

  useEffect(() => {
    if (typeof window === 'undefined' || !window.matchMedia) return;
    const mq = window.matchMedia('(prefers-reduced-motion: reduce)');
    const onChange = (event: MediaQueryListEvent) => setReduced(event.matches);
    setReduced(mq.matches);
    mq.addEventListener('change', onChange);
    return () => mq.removeEventListener('change', onChange);
  }, []);

  return reduced;
}

function getSlideTransform(offset: number): CSSProperties {
  if (offset === 0) {
    return {
      transform:
        'translate(-50%, -50%) translateX(var(--cf-drag-x, 0px)) translateZ(60px) rotateY(0deg) scale(1)',
      opacity: 1,
      zIndex: 10,
      pointerEvents: 'auto',
    };
  }

  const sign = offset > 0 ? 1 : -1;
  const abs = Math.abs(offset);

  if (abs === 1) {
    return {
      transform: `translate(-50%, -50%) translateX(calc(${sign} * var(--cf-step) + var(--cf-drag-x, 0px))) translateZ(-70px) rotateY(${-sign * 24}deg) scale(0.84)`,
      opacity: 0.78,
      zIndex: 7,
      pointerEvents: 'auto',
    };
  }

  if (abs === 2) {
    return {
      transform: `translate(-50%, -50%) translateX(calc(${sign} * var(--cf-step-far) + var(--cf-drag-x, 0px))) translateZ(-160px) rotateY(${-sign * 34}deg) scale(0.70)`,
      opacity: 0.44,
      zIndex: 4,
      pointerEvents: 'auto',
    };
  }

  if (abs === 3) {
    return {
      transform: `translate(-50%, -50%) translateX(calc(${sign} * var(--cf-step-edge))) translateZ(-230px) rotateY(${-sign * 40}deg) scale(0.58)`,
      opacity: 0.14,
      zIndex: 1,
      pointerEvents: 'none',
    };
  }

  return {
    transform: `translate(-50%, -50%) translateX(calc(${sign} * var(--cf-step-edge))) translateZ(-280px) rotateY(${-sign * 44}deg) scale(0.50)`,
    opacity: 0,
    zIndex: 0,
    pointerEvents: 'none',
    visibility: 'hidden',
  };
}

interface ActiveCaptionProps {
  book: BookSummary;
}

function ActiveBookCaption({ book }: ActiveCaptionProps) {
  const { meta } = book;
  const docs = book.docOrder;
  const { readIds, isRead } = useReadingProgress(book.slug);
  const lastRead = useLastRead(book.slug);

  const totalDocs = docs.length;
  const readCount = docs.filter((doc) => isRead(doc.id)).length;

  const lastReadDoc = lastRead
    ? docs.find((doc) => doc.id === lastRead.docId)
    : undefined;
  const canResumeExact =
    Boolean(lastReadDoc) &&
    lastRead !== null &&
    lastRead.scrollPct >= 5 &&
    lastRead.scrollPct < 95;

  const firstUnread = docs.find((doc) => !readIds.includes(doc.id)) ?? docs[0];
  const primaryDoc = canResumeExact
    ? lastReadDoc
    : readCount > 0
      ? firstUnread
      : docs[0];

  const readUrl = primaryDoc
    ? `/livros/${book.slug}/${primaryDoc.id}${canResumeExact ? '?resume=1' : ''}`
    : `/livros/${book.slug}`;
  const tocUrl = `/livros/${book.slug}`;

  const formatDocTag = (doc: NonNullable<typeof primaryDoc>) =>
    doc.kind === 'appendix' ? `Ap. ${doc.number}` : `Cap. ${doc.number}`;

  const primaryLabel =
    canResumeExact && primaryDoc
      ? `Retomar ${formatDocTag(primaryDoc)}`
      : readCount === 0
        ? 'Iniciar leitura'
        : readCount < totalDocs && primaryDoc
          ? `Continuar ${formatDocTag(primaryDoc)}`
          : 'Reler volume';

  const shortDomain = formatShortDomain(meta.domain);
  const counts = formatBookCounts(book);
  const isPreview = meta.status !== 'publicado';

  return (
    <div className="coverflow-caption" aria-live="polite">
      <p className="coverflow-meta tabular-nums">
        <span title={meta.domain}>{shortDomain}</span>
        {counts && (
          <>
            <span className="coverflow-meta-sep" aria-hidden="true">
              ·
            </span>
            <span>{counts}</span>
          </>
        )}
        {isPreview && (
          <>
            <span className="coverflow-meta-sep" aria-hidden="true">
              ·
            </span>
            <span className="coverflow-preview-badge">Prévia</span>
          </>
        )}
      </p>

      <h2 className="coverflow-title">{meta.title}</h2>
      <p className="coverflow-subtitle">{meta.subtitle}</p>

      <div className="coverflow-actions">
        <Link
          to={readUrl}
          className="read-button coverflow-primary-btn"
          onMouseEnter={() => prefetchBook(book.slug)}
          onFocus={() => prefetchBook(book.slug)}
        >
          <span>{primaryLabel}</span>
          <span aria-hidden="true">→</span>
        </Link>
        <Link
          to={tocUrl}
          className="contents-link coverflow-secondary-link"
          onMouseEnter={() => prefetchBook(book.slug)}
          onFocus={() => prefetchBook(book.slug)}
        >
          Ver sumário
        </Link>
      </div>
    </div>
  );
}

interface TiltState {
  rx: number;
  ry: number;
  gx: number;
  gy: number;
  active: boolean;
}

const NEUTRAL_TILT: TiltState = {
  rx: 0,
  ry: 0,
  gx: 50,
  gy: 35,
  active: false,
};

export function CoverFlowStage({
  books,
  collectionPills,
  selectedCollection,
  onSelectCollection,
  initialBookSlug,
  keyboardDisabled = false,
}: CoverFlowStageProps) {
  const [navState, setNavState] = useState<{ active: number; prev: number }>(
    () => {
      const initial = findInitialIndex(books, initialBookSlug);
      return { active: initial, prev: initial };
    },
  );
  const [tilt, setTilt] = useState<TiltState>(NEUTRAL_TILT);
  const [dragOffset, setDragOffset] = useState(0);
  const reducedMotion = usePrefersReducedMotion();

  const viewportRef = useRef<HTMLDivElement>(null);
  const wheelAccumRef = useRef(0);
  const lastWheelEventAtRef = useRef(0);
  const lastWheelStepAtRef = useRef(0);
  const pointerRef = useRef<{
    id: number;
    startX: number;
    startY: number;
    axis: 'x' | 'y' | null;
  } | null>(null);
  const didDragRef = useRef(false);
  const dragSuppressTimerRef = useRef<number | null>(null);

  useEffect(() => {
    const initial = findInitialIndex(books, initialBookSlug);
    setNavState({ active: initial, prev: initial });
    setTilt(NEUTRAL_TILT);
  }, [books, selectedCollection, initialBookSlug]);

  const total = books.length;
  const isCircular = total >= 4;
  const safeIndex = total > 0 ? Math.min(navState.active, total - 1) : 0;
  const safePrevIndex = total > 0 ? Math.min(navState.prev, total - 1) : 0;
  const activeBook = books[safeIndex];

  useEffect(() => {
    setTilt(NEUTRAL_TILT);
  }, [safeIndex]);

  useEffect(() => {
    if (total === 0) return;
    const prevIdx = isCircular ? (safeIndex - 1 + total) % total : safeIndex - 1;
    const nextIdx = isCircular ? (safeIndex + 1) % total : safeIndex + 1;
    const targets = [books[safeIndex], books[prevIdx], books[nextIdx]];
    for (const target of targets) {
      if (target) {
        prefetchBook(target.slug);
      }
    }
  }, [books, total, isCircular, safeIndex]);

  useEffect(() => {
    return () => {
      if (dragSuppressTimerRef.current !== null) {
        window.clearTimeout(dragSuppressTimerRef.current);
      }
    };
  }, []);

  const goToIndex = useCallback(
    (index: number) => {
      if (total === 0) return;
      const clampedTarget = Math.max(0, Math.min(index, total - 1));
      setNavState((curr) => ({
        active: clampedTarget,
        prev: Math.min(curr.active, total - 1),
      }));
    },
    [total],
  );

  const stepBy = useCallback(
    (delta: number) => {
      if (total <= 1) return;
      setNavState((curr) => {
        const clampedPrev = Math.min(curr.active, total - 1);
        if (total >= 4) {
          const next = (((clampedPrev + delta) % total) + total) % total;
          return { active: next, prev: clampedPrev };
        }
        const next = clampedPrev + delta;
        if (next < 0 || next >= total) return curr;
        return { active: next, prev: clampedPrev };
      });
    },
    [total],
  );

  useEffect(() => {
    if (keyboardDisabled || books.length <= 1) return;

    const onKeyDown = (event: KeyboardEvent) => {
      if (event.metaKey || event.ctrlKey || event.altKey) return;
      if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') return;

      const target = event.target as HTMLElement | null;
      if (target) {
        if (
          target.tagName === 'INPUT' ||
          target.tagName === 'TEXTAREA' ||
          target.tagName === 'SELECT' ||
          target.isContentEditable
        ) {
          return;
        }
        if (target.closest('[role="dialog"], [role="tablist"]')) {
          return;
        }
      }

      event.preventDefault();
      stepBy(event.key === 'ArrowRight' ? 1 : -1);
    };

    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [keyboardDisabled, books.length, stepBy]);

  useEffect(() => {
    const viewport = viewportRef.current;
    if (!viewport || books.length <= 1) return;

    const WHEEL_THRESHOLD = 45;
    const WHEEL_COOLDOWN_MS = 240;
    const WHEEL_RESET_GAP_MS = 320;

    const onWheel = (event: WheelEvent) => {
      const absX = Math.abs(event.deltaX);
      const absY = Math.abs(event.deltaY);
      const isHorizontal = absX > absY || (event.shiftKey && absY > 0);

      // Never intercept normal vertical page scrolling
      if (!isHorizontal) return;

      const rawDelta = absX > absY ? event.deltaX : event.deltaY;
      if (rawDelta === 0) return;

      event.preventDefault();

      const now = performance.now();
      const unitScale =
        event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? 120 : 1;
      const delta = rawDelta * unitScale;

      if (now - lastWheelStepAtRef.current < WHEEL_COOLDOWN_MS) {
        wheelAccumRef.current = 0;
        lastWheelEventAtRef.current = now;
        return;
      }

      if (
        now - lastWheelEventAtRef.current > WHEEL_RESET_GAP_MS ||
        (wheelAccumRef.current !== 0 &&
          Math.sign(delta) !== Math.sign(wheelAccumRef.current))
      ) {
        wheelAccumRef.current = 0;
      }

      lastWheelEventAtRef.current = now;
      wheelAccumRef.current += delta;

      if (Math.abs(wheelAccumRef.current) >= WHEEL_THRESHOLD) {
        const direction = wheelAccumRef.current > 0 ? 1 : -1;
        wheelAccumRef.current = 0;
        lastWheelStepAtRef.current = now;
        stepBy(direction);
      }
    };

    viewport.addEventListener('wheel', onWheel, { passive: false });
    return () => viewport.removeEventListener('wheel', onWheel);
  }, [books.length, stepBy]);

  const handleScenePointerDown = (event: ReactPointerEvent<HTMLDivElement>) => {
    if (books.length <= 1) return;
    if (event.pointerType === 'mouse' && event.button !== 0) return;

    pointerRef.current = {
      id: event.pointerId,
      startX: event.clientX,
      startY: event.clientY,
      axis: null,
    };
    didDragRef.current = false;
  };

  const handleScenePointerMove = (event: ReactPointerEvent<HTMLDivElement>) => {
    const state = pointerRef.current;
    if (!state || state.id !== event.pointerId) return;

    const dx = event.clientX - state.startX;
    const dy = event.clientY - state.startY;

    if (state.axis === null) {
      if (Math.abs(dx) < 8 && Math.abs(dy) < 8) return;
      if (Math.abs(dx) > Math.abs(dy) * 1.15) {
        state.axis = 'x';
      } else {
        state.axis = 'y';
        return;
      }
    }

    if (state.axis === 'x') {
      if (!reducedMotion) {
        const clamped = Math.max(-46, Math.min(46, dx * 0.28));
        setDragOffset(clamped);
      }
      if (Math.abs(dx) > 14) {
        didDragRef.current = true;
      }
    }
  };

  const finishDrag = (event: ReactPointerEvent<HTMLDivElement>) => {
    const state = pointerRef.current;
    if (!state || state.id !== event.pointerId) return;

    const dx = event.clientX - state.startX;
    pointerRef.current = null;
    setDragOffset(0);

    if (state.axis === 'x' && Math.abs(dx) > 36) {
      didDragRef.current = true;
      stepBy(dx < 0 ? 1 : -1);
      if (dragSuppressTimerRef.current !== null) {
        window.clearTimeout(dragSuppressTimerRef.current);
      }
      dragSuppressTimerRef.current = window.setTimeout(() => {
        didDragRef.current = false;
      }, 160);
    } else if (didDragRef.current) {
      if (dragSuppressTimerRef.current !== null) {
        window.clearTimeout(dragSuppressTimerRef.current);
      }
      dragSuppressTimerRef.current = window.setTimeout(() => {
        didDragRef.current = false;
      }, 120);
    }
  };

  const handleActiveTiltMove = (
    event: ReactPointerEvent<HTMLAnchorElement>,
  ) => {
    if (reducedMotion || event.pointerType === 'touch') return;
    if (pointerRef.current?.axis === 'x') return;

    const rect = event.currentTarget.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;

    const nx = ((event.clientX - rect.left) / rect.width) * 2 - 1;
    const ny = ((event.clientY - rect.top) / rect.height) * 2 - 1;

    setTilt({
      rx: Number((-ny * 6).toFixed(2)),
      ry: Number((nx * 6).toFixed(2)),
      gx: Number((((nx + 1) / 2) * 100).toFixed(1)),
      gy: Number((((ny + 1) / 2) * 100).toFixed(1)),
      active: true,
    });
  };

  const handleActiveTiltLeave = () => {
    setTilt(NEUTRAL_TILT);
  };

  const handleActiveClick = (event: ReactMouseEvent<HTMLAnchorElement>) => {
    if (didDragRef.current) {
      event.preventDefault();
    }
  };

  const handleSideClick = (index: number) => {
    if (didDragRef.current) return;
    goToIndex(index);
  };

  if (!activeBook) {
    return null;
  }

  const stageStyle = {
    '--book-accent-light': activeBook.meta.theme.accent_light,
    '--book-accent-dark': activeBook.meta.theme.accent_dark,
    '--cf-cover-bg': activeBook.meta.theme.cover_bg,
    '--cf-cover-accent': activeBook.meta.theme.cover_accent,
    '--cf-drag-x': `${dragOffset.toFixed(1)}px`,
  } as CSSProperties;

  const tiltStyle = {
    '--tilt-rx': reducedMotion ? '0deg' : `${tilt.rx}deg`,
    '--tilt-ry': reducedMotion ? '0deg' : `${tilt.ry}deg`,
    '--glare-x': `${tilt.gx}%`,
    '--glare-y': `${tilt.gy}%`,
    '--glare-opacity': !reducedMotion && tilt.active ? 1 : 0,
  } as CSSProperties;

  const canGoPrev = isCircular || safeIndex > 0;
  const canGoNext = isCircular || safeIndex < total - 1;

  return (
    <section
      className="coverflow-stage book-scope"
      style={stageStyle}
      aria-label="Vitrine interativa de volumes em destaque"
    >
      <div className="coverflow-ambient" aria-hidden="true">
        <div className="coverflow-ambient-glow" />
        <div className="coverflow-ambient-halo" />
      </div>

      <div className="coverflow-inner">
        {collectionPills.length > 1 && (
          <nav
            className="coverflow-filters"
            aria-label="Filtrar vitrine por coletânea"
          >
            <div className="coverflow-pills-track" role="group">
              {collectionPills.map((pill) => {
                const isSelected = selectedCollection === pill.id;
                return (
                  <button
                    key={pill.id}
                    type="button"
                    className="coverflow-pill"
                    title={pill.title}
                    aria-pressed={isSelected}
                    onClick={() => onSelectCollection(pill.id)}
                  >
                    {pill.label}
                  </button>
                );
              })}
            </div>
          </nav>
        )}

        <div
          ref={viewportRef}
          className={`coverflow-viewport${dragOffset !== 0 ? ' is-dragging' : ''}`}
          role="region"
          aria-roledescription="carrossel"
          aria-label="Navegação 3D de capas da Estante"
          onPointerDown={handleScenePointerDown}
          onPointerMove={handleScenePointerMove}
          onPointerUp={finishDrag}
          onPointerCancel={finishDrag}
        >
          {books.length > 1 && (
            <button
              type="button"
              className="coverflow-arrow coverflow-arrow--prev"
              onClick={() => stepBy(-1)}
              disabled={!canGoPrev}
              aria-label="Volume anterior"
            >
              <span aria-hidden="true">←</span>
            </button>
          )}

          <div className="coverflow-track">
            {books.map((book, idx) => {
              const offset = getCircularOffset(idx, safeIndex, total);
              const prevOffset = getCircularOffset(idx, safePrevIndex, total);
              const abs = Math.abs(offset);
              const isCenter = offset === 0;
              const isInteractive = abs <= 2;
              const wrappedAcrossSeam =
                isCircular && Math.abs(offset - prevOffset) > Math.floor(total / 2);
              const baseSlideStyle = getSlideTransform(offset);
              const slideStyle: CSSProperties = wrappedAcrossSeam
                ? { ...baseSlideStyle, transition: 'none' }
                : baseSlideStyle;

              return (
                <div
                  key={book.slug}
                  className={`coverflow-slide${isCenter ? ' is-active' : ''}${abs === 1 ? ' is-near' : ''}`}
                  style={slideStyle}
                  aria-hidden={!isInteractive}
                >
                  {isCenter ? (
                    <Link
                      to={`/livros/${book.slug}`}
                      className="coverflow-card coverflow-card--active"
                      style={tiltStyle}
                      onClick={handleActiveClick}
                      onPointerMove={handleActiveTiltMove}
                      onPointerLeave={handleActiveTiltLeave}
                      aria-label={`Abrir ${book.meta.title}`}
                      draggable={false}
                    >
                      <div className="coverflow-tilt-shell">
                        <BookCoverVisual book={book} eager />
                        <span
                          className="coverflow-glare"
                          aria-hidden="true"
                        />
                      </div>
                      <span
                        className="coverflow-floor-shadow"
                        aria-hidden="true"
                      />
                    </Link>
                  ) : (
                    <button
                      type="button"
                      className="coverflow-card coverflow-card--side"
                      tabIndex={isInteractive ? 0 : -1}
                      onClick={() => handleSideClick(idx)}
                      aria-label={`Centralizar ${book.meta.title}`}
                    >
                      <div className="coverflow-side-shell">
                        <BookCoverVisual book={book} eager={abs === 1} />
                      </div>
                    </button>
                  )}
                </div>
              );
            })}
          </div>

          {books.length > 1 && (
            <button
              type="button"
              className="coverflow-arrow coverflow-arrow--next"
              onClick={() => stepBy(1)}
              disabled={!canGoNext}
              aria-label="Próximo volume"
            >
              <span aria-hidden="true">→</span>
            </button>
          )}
        </div>

        {books.length > 1 && (
          <nav
            className="coverflow-indicators"
            aria-label="Selecionar volume na vitrine"
          >
            {books.map((book, idx) => {
              const isActive = idx === safeIndex;
              return (
                <button
                  key={book.slug}
                  type="button"
                  className={`coverflow-indicator-btn${isActive ? ' is-active' : ''}`}
                  aria-current={isActive ? 'true' : undefined}
                  aria-label={book.meta.title}
                  title={book.meta.title}
                  onClick={() => goToIndex(idx)}
                >
                  <span
                    className="coverflow-indicator-pill"
                    aria-hidden="true"
                  />
                </button>
              );
            })}
          </nav>
        )}

        <ActiveBookCaption book={activeBook} />
      </div>
    </section>
  );
}

import type { CSSProperties } from 'react';
import { Link } from 'react-router-dom';
import {
  formatBookCounts,
  getProfileLabel,
  getStatusLabel,
  prefetchBook,
  resolveAssetUrl,
  type BookSummary,
} from '../../lib/books';
import { useLastRead, useReadingProgress } from '../../lib/theme';

const SHORT_DOMAIN_MAP: Record<string, string> = {
  'inteligência artificial': 'IA',
  'história e economia política': 'História',
  'economia e macroeconomia': 'Economia',
  matemática: 'Matemática',
};

export function formatShortDomain(domain: string): string {
  const normalized = domain.trim().toLowerCase();
  if (SHORT_DOMAIN_MAP[normalized]) {
    return SHORT_DOMAIN_MAP[normalized];
  }
  if (domain.length <= 16) {
    return domain;
  }
  const primary = domain.split(/\s+(?:e|&)\s+|[,:–—]/i)[0]?.trim();
  return primary && primary.length > 0 ? primary : domain;
}

export function formatCompactCounts(
  book: Pick<BookSummary, 'slug' | 'meta'>,
): string {
  const chapterCount = book.meta.parts.reduce(
    (sum, part) => sum + part.chapters.length,
    0,
  );
  const appendixCount = book.meta.appendices?.length ?? 0;
  const parts: string[] = [];
  if (chapterCount > 0) parts.push(`${chapterCount} cap.`);
  if (appendixCount > 0) parts.push(`${appendixCount} ap.`);
  return parts.join(' · ');
}

export interface BookCoverVisualProps {
  book: Pick<BookSummary, 'slug' | 'meta' | 'coverSvgContent'>;
  eager?: boolean;
}

export function BookCoverVisual({ book, eager = false }: BookCoverVisualProps) {
  const { meta, coverSvgContent } = book;
  const hasCoverImage = Boolean(meta.theme.cover_image);
  const coverImageUrl = meta.theme.cover_image
    ? resolveAssetUrl(book.slug, meta.theme.cover_image)
    : null;

  const coverStyle = {
    '--cover-bg': meta.theme.cover_bg,
    '--cover-ink': meta.theme.cover_ink,
    '--cover-accent': meta.theme.cover_accent,
  } as CSSProperties;

  return (
    <div className="book-cover-object">
      <div
        className={
          hasCoverImage ? 'book-cover book-cover--illustrated' : 'book-cover'
        }
        style={coverStyle}
      >
        {coverImageUrl && (
          <img
            className="cover-bg-image"
            src={coverImageUrl}
            alt=""
            aria-hidden="true"
            loading={eager ? 'eager' : 'lazy'}
            decoding="async"
            draggable={false}
          />
        )}

        <div className="cover-top">
          {!hasCoverImage && <span className="cover-kicker">{meta.domain}</span>}
          <span className="cover-title">{meta.title}</span>
          {!hasCoverImage && <p className="cover-subtitle">{meta.subtitle}</p>}
        </div>

        {!hasCoverImage && (
          <div className="cover-art" aria-hidden="true">
            {coverSvgContent ? (
              <div
                style={{
                  width: '100%',
                  height: '100%',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                }}
                dangerouslySetInnerHTML={{ __html: coverSvgContent }}
              />
            ) : (
              <svg viewBox="0 0 120 120" fill="none">
                <circle
                  cx="60"
                  cy="60"
                  r="42"
                  stroke="currentColor"
                  strokeWidth="1.5"
                  strokeDasharray="4 4"
                  opacity="0.7"
                />
                <rect
                  x="34"
                  y="34"
                  width="52"
                  height="52"
                  rx="8"
                  stroke="currentColor"
                  strokeWidth="1.5"
                  opacity="0.85"
                />
              </svg>
            )}
          </div>
        )}

        <div className="cover-bottom">
          <span>{formatShortDomain(meta.domain)}</span>
          <span>v{meta.version}</span>
        </div>
      </div>

      <span className="book-cover-pages" aria-hidden="true" />
    </div>
  );
}

export interface BookShelfTileProps {
  book: BookSummary;
}

export function BookShelfTile({ book }: BookShelfTileProps) {
  const { meta } = book;
  const docs = book.docOrder;
  const { isRead } = useReadingProgress(book.slug);
  const lastRead = useLastRead(book.slug);

  const totalDocs = docs.length;
  const readCount = docs.filter((doc) => isRead(doc.id)).length;
  const hasStarted =
    readCount > 0 || (lastRead !== null && lastRead.scrollPct >= 5);
  const progressPct =
    totalDocs > 0
      ? readCount > 0
        ? Math.round((readCount / totalDocs) * 100)
        : Math.max(4, Math.round((lastRead?.scrollPct ?? 0) / totalDocs))
      : 0;

  const isPreview = meta.status !== 'publicado';
  const shortDomain = formatShortDomain(meta.domain);
  const compactCounts = formatCompactCounts(book);
  const tocUrl = `/livros/${book.slug}`;

  const bookScopeStyle = {
    '--book-accent-light': meta.theme.accent_light,
    '--book-accent-dark': meta.theme.accent_dark,
  } as CSSProperties;

  const handlePrefetch = () => prefetchBook(book.slug);

  return (
    <article className="shelf-tile book-scope" style={bookScopeStyle}>
      <Link
        to={tocUrl}
        className="shelf-tile-link"
        onMouseEnter={handlePrefetch}
        onFocus={handlePrefetch}
        aria-label={`${meta.title} — ${meta.domain}`}
      >
        <div className="shelf-tile-stage">
          <BookCoverVisual book={book} />
          <span className="shelf-tile-ledge" aria-hidden="true" />
        </div>

        <div className="shelf-tile-caption">
          <div className="shelf-tile-kicker">
            <span title={meta.domain}>{shortDomain}</span>
            {isPreview && (
              <>
                <span className="shelf-tile-sep" aria-hidden="true">
                  ·
                </span>
                <span className="shelf-tile-preview">Prévia</span>
              </>
            )}
          </div>

          <h3 className="shelf-tile-title">{meta.title}</h3>

          {compactCounts && (
            <p className="shelf-tile-counts tabular-nums">{compactCounts}</p>
          )}

          {hasStarted && totalDocs > 0 && (
            <div
              className="shelf-tile-progress"
              role="progressbar"
              aria-label={`Progresso de leitura de ${meta.title}: ${progressPct}%`}
              aria-valuenow={progressPct}
              aria-valuemin={0}
              aria-valuemax={100}
            >
              <span
                className="shelf-tile-progress-fill"
                style={{ width: `${progressPct}%` }}
              />
            </div>
          )}
        </div>
      </Link>
    </article>
  );
}

export interface BookCard3DProps {
  book: BookSummary;
}

export function BookCard3D({ book }: BookCard3DProps) {
  const { meta } = book;
  const docs = book.docOrder;
  const { readIds, isRead } = useReadingProgress(book.slug);
  const lastRead = useLastRead(book.slug);

  const totalDocs = docs.length;
  const readCount = docs.filter((doc) => isRead(doc.id)).length;
  const progressPct =
    totalDocs > 0 ? Math.round((readCount / totalDocs) * 100) : 0;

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
  const isPreview = meta.status !== 'publicado';

  const formatDocTag = (doc: NonNullable<typeof primaryDoc>) =>
    doc.kind === 'appendix' ? `Ap. ${doc.number}` : `Cap. ${doc.number}`;

  const primaryLabel =
    canResumeExact && primaryDoc && lastRead
      ? `Retomar · ${formatDocTag(primaryDoc)} (${lastRead.scrollPct}%)`
      : readCount === 0
        ? 'Iniciar leitura'
        : readCount < totalDocs && primaryDoc
          ? `Continuar · ${formatDocTag(primaryDoc)}`
          : 'Reler volume';

  const bookScopeStyle = {
    '--book-accent-light': meta.theme.accent_light,
    '--book-accent-dark': meta.theme.accent_dark,
  } as CSSProperties;

  const handlePrefetch = () => prefetchBook(book.slug);

  return (
    <article
      className="catalog-entry book-scope"
      style={bookScopeStyle}
      onMouseEnter={handlePrefetch}
      onFocus={handlePrefetch}
    >
      <div className="catalog-cover">
        <Link
          to={tocUrl}
          className="book-cover-link catalog-cover-link"
          aria-label={`Abrir sumário de ${meta.title}`}
        >
          <BookCoverVisual book={book} />
        </Link>
      </div>

      <div className="catalog-body">
        <div className="catalog-meta">
          <span>{meta.domain}</span>
          <span className="catalog-meta-sep" aria-hidden="true">
            ·
          </span>
          <span>{getProfileLabel(meta.profile)}</span>
          <span className="catalog-meta-sep" aria-hidden="true">
            ·
          </span>
          <span>{formatBookCounts(book)}</span>
          {isPreview && (
            <>
              <span className="catalog-meta-sep" aria-hidden="true">
                ·
              </span>
              <span className="catalog-status-note">
                {getStatusLabel(meta.status)}
              </span>
            </>
          )}
        </div>

        <h2 className="catalog-title">
          <Link to={tocUrl}>{meta.title}</Link>
        </h2>

        <p className="catalog-subtitle">{meta.subtitle}</p>

        <p className="catalog-description">{meta.description}</p>

        {meta.tags.length > 0 && (
          <p className="catalog-tags" aria-label="Temas do volume">
            {meta.tags.join('  ·  ')}
          </p>
        )}

        {readCount > 0 && totalDocs > 0 && (
          <div className="catalog-progress" aria-label="Progresso de leitura">
            <div className="catalog-progress-track" aria-hidden="true">
              <div
                className="catalog-progress-fill"
                style={{ width: `${progressPct}%` }}
              />
            </div>
            <span className="catalog-progress-label tabular-nums">
              {readCount} de {totalDocs}{' '}
              {totalDocs === 1 ? 'leitura concluída' : 'leituras concluídas'}
            </span>
          </div>
        )}

        <div className="book-actions catalog-actions">
          <Link to={readUrl} className="read-button">
            {primaryLabel} <span aria-hidden="true">→</span>
          </Link>
          <Link to={tocUrl} className="contents-link">
            Ver sumário
          </Link>
        </div>
      </div>
    </article>
  );
}

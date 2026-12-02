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

export interface BookCoverVisualProps {
  book: Pick<BookSummary, 'slug' | 'meta' | 'coverSvgContent'>;
}

export function BookCoverVisual({ book }: BookCoverVisualProps) {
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
          loading="lazy"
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
        <span>Vol. {meta.volume}</span>
        <span>v{meta.version}</span>
      </div>
    </div>
  );
}

export interface BookCard3DProps {
  book: BookSummary;
  displayNumber?: string;
}

export function BookCard3D({ book, displayNumber }: BookCard3DProps) {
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

  const numeral = displayNumber ?? meta.volume;

  const handlePrefetch = () => prefetchBook(book.slug);

  return (
    <article
      className="catalog-entry book-scope"
      style={bookScopeStyle}
      onMouseEnter={handlePrefetch}
      onFocus={handlePrefetch}
    >
      <span className="catalog-numeral" aria-hidden="true">
        {numeral}
      </span>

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
          <span className="catalog-numeral-inline" aria-hidden="true">
            Vol. {meta.volume}
          </span>
          <span
            className="catalog-meta-sep catalog-numeral-inline"
            aria-hidden="true"
          >
            ·
          </span>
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

import {
  useCallback,
  useEffect,
  useRef,
  useState,
  type JSX,
  type KeyboardEvent,
} from 'react';
import type {
  GalleryBlock as GalleryBlockData,
  GalleryItem,
} from '../../schema';
import { InlineRenderer } from '../InlineRenderer';
import { InlineSvgMedia } from './InlineSvgMedia';
import type { BlockRenderContext } from './types';
import { useTheme } from './useTheme';

export interface GalleryBlockProps {
  block: GalleryBlockData;
  context: BlockRenderContext;
}

export function GalleryBlock({
  block,
  context,
}: GalleryBlockProps): JSX.Element {
  const theme = useTheme();
  const [activeIdx, setActiveIdx] = useState<number>(0);
  const [splitPct, setSplitPct] = useState<number>(50);
  const [lightboxIdx, setLightboxIdx] = useState<number | null>(null);
  const dialogRef = useRef<HTMLDialogElement | null>(null);

  const itemCount = block.items.length;

  const resolveItemSrc = useCallback(
    (item: GalleryItem): string =>
      context.resolveAssetUrl(
        theme === 'dark' && item.src_dark ? item.src_dark : item.src,
      ),
    [context, theme],
  );

  const goPrev = useCallback(() => {
    setActiveIdx((prev) => (prev - 1 + itemCount) % itemCount);
  }, [itemCount]);

  const goNext = useCallback(() => {
    setActiveIdx((prev) => (prev + 1) % itemCount);
  }, [itemCount]);

  const lightboxPrev = useCallback(() => {
    setLightboxIdx((prev) =>
      prev === null ? null : (prev - 1 + itemCount) % itemCount,
    );
  }, [itemCount]);

  const lightboxNext = useCallback(() => {
    setLightboxIdx((prev) => (prev === null ? null : (prev + 1) % itemCount));
  }, [itemCount]);

  const closeLightbox = useCallback(() => setLightboxIdx(null), []);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) {
      return;
    }

    if (lightboxIdx !== null) {
      if (!dialog.open) {
        if (typeof dialog.showModal === 'function') {
          try {
            dialog.showModal();
          } catch {
            dialog.setAttribute('open', '');
          }
        } else {
          dialog.setAttribute('open', '');
        }
      }
    } else if (dialog.open) {
      if (typeof dialog.close === 'function') {
        dialog.close();
      } else {
        dialog.removeAttribute('open');
      }
    }
  }, [lightboxIdx]);

  useEffect(() => {
    if (lightboxIdx === null || typeof document === 'undefined') {
      return;
    }

    const handleKeyDown = (event: globalThis.KeyboardEvent) => {
      if (event.key === 'ArrowLeft') {
        event.preventDefault();
        lightboxPrev();
      } else if (event.key === 'ArrowRight') {
        event.preventDefault();
        lightboxNext();
      }
    };

    document.addEventListener('keydown', handleKeyDown);
    return () => document.removeEventListener('keydown', handleKeyDown);
  }, [lightboxIdx, lightboxPrev, lightboxNext]);

  const handleCarouselKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    if (event.key === 'ArrowLeft') {
      event.preventDefault();
      goPrev();
    } else if (event.key === 'ArrowRight') {
      event.preventDefault();
      goNext();
    }
  };

  const renderGrid = (): JSX.Element => {
    const cols = block.columns ?? (itemCount === 3 ? 3 : 2);
    return (
      <div className={`gallery-grid gallery-grid--cols-${cols}`}>
        {block.items.map((item, idx) => {
          const src = resolveItemSrc(item);
          return (
            <figure key={idx} className="gallery-card">
              <button
                type="button"
                className="gallery-card__trigger"
                onClick={() => setLightboxIdx(idx)}
                aria-label={`Ampliar imagem ${idx + 1}: ${item.alt}`}
              >
                <InlineSvgMedia
                  src={src}
                  alt={item.alt}
                  loading="lazy"
                  className="gallery-card__img"
                />
              </button>
              <figcaption className="gallery-card__body">
                {item.label && (
                  <span className="gallery-card__label">
                    <InlineRenderer text={item.label} context={context} />
                  </span>
                )}
                <p className="gallery-card__caption">
                  <InlineRenderer text={item.caption} context={context} />
                </p>
                {item.credit && (
                  <span className="gallery-card__credit">
                    <InlineRenderer text={item.credit} context={context} />
                  </span>
                )}
              </figcaption>
            </figure>
          );
        })}
      </div>
    );
  };

  const renderCarousel = (): JSX.Element => {
    const safeIdx = Math.min(activeIdx, itemCount - 1);
    const current = block.items[safeIdx];
    if (!current) {
      return <></>;
    }
    const currentSrc = resolveItemSrc(current);

    return (
      <div
        className="gallery-carousel"
        tabIndex={0}
        onKeyDown={handleCarouselKeyDown}
        aria-roledescription="carrossel"
        aria-label={block.title ?? 'Galeria de imagens'}
      >
        <div className="gallery-carousel__stage">
          <button
            type="button"
            className="gallery-nav-btn gallery-nav-btn--prev"
            onClick={goPrev}
            aria-label="Imagem anterior"
          >
            ←
          </button>

          <button
            type="button"
            className="gallery-carousel__img-trigger"
            onClick={() => setLightboxIdx(safeIdx)}
            aria-label={`Ampliar imagem ${safeIdx + 1} de ${itemCount}: ${current.alt}`}
          >
            <InlineSvgMedia
              src={currentSrc}
              alt={current.alt}
              loading="eager"
              className="gallery-carousel__img"
            />
          </button>

          <button
            type="button"
            className="gallery-nav-btn gallery-nav-btn--next"
            onClick={goNext}
            aria-label="Próxima imagem"
          >
            →
          </button>
        </div>

        <div className="gallery-carousel__meta" aria-live="polite">
          <div className="gallery-carousel__head">
            <span className="gallery-carousel__counter">
              {safeIdx + 1} / {itemCount}
            </span>
            {current.label && (
              <strong className="gallery-carousel__label">
                <InlineRenderer text={current.label} context={context} />
              </strong>
            )}
          </div>
          <p className="gallery-carousel__caption">
            <InlineRenderer text={current.caption} context={context} />
          </p>
          {current.credit && (
            <span className="gallery-carousel__credit">
              <InlineRenderer text={current.credit} context={context} />
            </span>
          )}
        </div>

        <div
          className="gallery-dots"
          role="tablist"
          aria-label="Selecionar imagem da galeria"
        >
          {block.items.map((item, idx) => (
            <button
              type="button"
              key={idx}
              role="tab"
              aria-selected={safeIdx === idx}
              className={`gallery-dot${safeIdx === idx ? ' is-active' : ''}`}
              onClick={() => setActiveIdx(idx)}
              aria-label={`Ir para imagem ${idx + 1}: ${item.alt}`}
            />
          ))}
        </div>
      </div>
    );
  };

  const renderCompare = (): JSX.Element => {
    const before = block.items[0];
    const after = block.items[1];
    if (!before || !after) {
      return <></>;
    }

    const beforeSrc = resolveItemSrc(before);
    const afterSrc = resolveItemSrc(after);

    return (
      <div className="gallery-compare">
        <div className="gallery-compare__stage">
          <InlineSvgMedia
            src={afterSrc}
            alt={after.alt}
            loading="eager"
            className="gallery-compare__img gallery-compare__img--after"
          />
          <div
            className="gallery-compare__before"
            style={{ clipPath: `inset(0 ${100 - splitPct}% 0 0)` }}
          >
            <InlineSvgMedia
              src={beforeSrc}
              alt={before.alt}
              loading="eager"
              className="gallery-compare__img gallery-compare__img--before"
            />
          </div>
          <span className="gallery-compare__tag gallery-compare__tag--left">
            {before.label ? (
              <InlineRenderer text={before.label} context={context} />
            ) : (
              'Antes'
            )}
          </span>
          <span className="gallery-compare__tag gallery-compare__tag--right">
            {after.label ? (
              <InlineRenderer text={after.label} context={context} />
            ) : (
              'Depois'
            )}
          </span>
          <div
            className="gallery-compare__divider"
            style={{ left: `${splitPct}%` }}
            aria-hidden="true"
          >
            <span className="gallery-compare__handle">↔</span>
          </div>
          <input
            type="range"
            min={0}
            max={100}
            value={splitPct}
            onChange={(e) => setSplitPct(Number(e.target.value))}
            className="gallery-compare__range"
            aria-label="Deslizar comparação entre imagem anterior e posterior"
          />
        </div>

        <div className="gallery-compare__captions">
          {[before, after].map((item, idx) => (
            <div key={idx} className="gallery-compare__cap">
              <strong className="gallery-compare__cap-label">
                {item.label ? (
                  <InlineRenderer text={item.label} context={context} />
                ) : idx === 0 ? (
                  'Antes'
                ) : (
                  'Depois'
                )}
              </strong>
              <p className="gallery-compare__cap-text">
                <InlineRenderer text={item.caption} context={context} />
              </p>
              {item.credit && (
                <span className="gallery-compare__cap-credit">
                  <InlineRenderer text={item.credit} context={context} />
                </span>
              )}
            </div>
          ))}
        </div>
      </div>
    );
  };

  const lightboxItem =
    lightboxIdx !== null ? block.items[lightboxIdx] : undefined;

  return (
    <section
      id={block.id}
      className={`block block-gallery block-gallery--${block.mode}`}
    >
      {block.title && (
        <header className="gallery-header">
          <h3 className="gallery-title">
            <InlineRenderer text={block.title} context={context} />
          </h3>
        </header>
      )}

      {block.mode === 'grid' && renderGrid()}
      {block.mode === 'carousel' && renderCarousel()}
      {block.mode === 'compare' && renderCompare()}

      {block.caption && (
        <p className="gallery-caption">
          <InlineRenderer text={block.caption} context={context} />
        </p>
      )}

      {block.mode !== 'compare' && (
        <dialog
          ref={dialogRef}
          className="figure-lightbox"
          onClick={(e) => {
            if (e.target === dialogRef.current) {
              closeLightbox();
            }
          }}
          onClose={closeLightbox}
        >
          {lightboxIdx !== null && lightboxItem && (
            <div className="figure-lightbox__content">
              <button
                type="button"
                className="figure-lightbox__close"
                onClick={closeLightbox}
                aria-label="Fechar visualização ampliada"
              >
                ×
              </button>

              <div className="figure-lightbox__stage">
                {itemCount > 1 && (
                  <button
                    type="button"
                    className="gallery-nav-btn gallery-nav-btn--prev"
                    onClick={lightboxPrev}
                    aria-label="Imagem anterior"
                  >
                    ←
                  </button>
                )}

                <InlineSvgMedia
                  src={resolveItemSrc(lightboxItem)}
                  alt={lightboxItem.alt}
                  loading="eager"
                  className="figure-lightbox__img"
                />

                {itemCount > 1 && (
                  <button
                    type="button"
                    className="gallery-nav-btn gallery-nav-btn--next"
                    onClick={lightboxNext}
                    aria-label="Próxima imagem"
                  >
                    →
                  </button>
                )}
              </div>

              <div className="figure-lightbox__caption">
                <p className="figure-lightbox__counter">
                  {lightboxIdx + 1} / {itemCount}
                  {lightboxItem.label && (
                    <>
                      {' · '}
                      <InlineRenderer
                        text={lightboxItem.label}
                        context={context}
                      />
                    </>
                  )}
                </p>
                <p className="figure-lightbox__caption-text">
                  <InlineRenderer
                    text={lightboxItem.caption}
                    context={context}
                  />
                </p>
                {lightboxItem.credit && (
                  <p className="figure-lightbox__meta">
                    <InlineRenderer
                      text={lightboxItem.credit}
                      context={context}
                    />
                  </p>
                )}
              </div>
            </div>
          )}
        </dialog>
      )}
    </section>
  );
}

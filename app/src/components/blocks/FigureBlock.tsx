import { useEffect, useRef, useState, type JSX } from 'react';
import type {
  FigureBlock as FigureBlockData,
  FigureKind,
} from '../../schema';
import { InlineRenderer } from '../InlineRenderer';
import { InlineSvgMedia } from './InlineSvgMedia';
import type { BlockRenderContext } from './types';
import { useTheme } from './useTheme';

export interface FigureBlockProps {
  block: FigureBlockData;
  context: BlockRenderContext;
}

const KIND_LABELS: Record<FigureKind, string> = {
  photo: 'Fotografia',
  archival: 'Arquivo histórico',
  map: 'Mapa',
  illustration: 'Ilustração',
};

export function FigureBlock({
  block,
  context,
}: FigureBlockProps): JSX.Element {
  const theme = useTheme();
  const [activeHotspot, setActiveHotspot] = useState<number>(0);
  const [lightboxOpen, setLightboxOpen] = useState<boolean>(false);
  const dialogRef = useRef<HTMLDialogElement | null>(null);

  const layout = block.layout ?? 'inline';
  const kind = block.kind;
  const hasDarkAsset = theme === 'dark' && Boolean(block.src_dark);
  const themeMode = hasDarkAsset ? 'none' : (block.theme_mode ?? 'none');
  const imgSrc = context.resolveAssetUrl(
    hasDarkAsset && block.src_dark ? block.src_dark : block.src,
  );

  const hotspots = block.hotspots;
  const safeHotspotIdx =
    hotspots && hotspots.length > 0
      ? Math.min(activeHotspot, hotspots.length - 1)
      : 0;
  const currentHotspot = hotspots?.[safeHotspotIdx];

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) {
      return;
    }

    if (lightboxOpen) {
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
  }, [lightboxOpen]);

  const openLightbox = () => setLightboxOpen(true);
  const closeLightbox = () => setLightboxOpen(false);

  const hasHeader = Boolean(block.title || kind);
  const showYearInHeader = hasHeader && block.year !== undefined;
  const showYearInFooter = !showYearInHeader && block.year !== undefined;
  const hasFooterMeta = Boolean(
    block.credit || block.license || showYearInFooter,
  );
  const lightboxImgClassName =
    themeMode === 'none'
      ? 'figure-lightbox__img'
      : `figure-lightbox__img figure-lightbox__img--theme-${themeMode}`;

  return (
    <figure
      id={block.id}
      className={`block block-figure block-figure--${layout}${kind ? ` block-figure--kind-${kind}` : ''}`}
    >
      {hasHeader && (
        <header className="figure-header">
          {(kind || showYearInHeader) && (
            <div className="figure-header__meta">
              {kind && (
                <span className="figure-kind-badge">{KIND_LABELS[kind]}</span>
              )}
              {showYearInHeader && (
                <span className="figure-year-badge">{String(block.year)}</span>
              )}
            </div>
          )}
          {block.title && (
            <p className="figure-title">
              <InlineRenderer text={block.title} context={context} />
            </p>
          )}
        </header>
      )}

      <div className="figure-body-grid">
        <div className="figure-stage-col">
          <div className={`figure-stage figure-stage--theme-${themeMode}`}>
            <div className="figure-img-wrap">
              <InlineSvgMedia
                src={imgSrc}
                alt={block.alt}
                loading="lazy"
                className="figure-img"
                onClick={openLightbox}
              />

              {hotspots?.map((hotspot, idx) => (
                <button
                  type="button"
                  key={idx}
                  className={`figure-hotspot-pin${safeHotspotIdx === idx ? ' is-active' : ''}`}
                  style={{ left: `${hotspot.x}%`, top: `${hotspot.y}%` }}
                  onClick={() => setActiveHotspot(idx)}
                  aria-pressed={safeHotspotIdx === idx}
                  aria-label={`Ponto ${idx + 1}`}
                >
                  {idx + 1}
                </button>
              ))}
            </div>
            <button
              type="button"
              className="figure-zoom-btn"
              onClick={openLightbox}
              aria-label="Ampliar imagem em tela cheia"
            >
              Ampliar
            </button>
          </div>

          {hotspots && hotspots.length > 0 && currentHotspot && (
            <div className="figure-hotspot-panel" aria-live="polite">
              <div
                className="figure-hotspot-pills"
                role="tablist"
                aria-label="Pontos anotados na figura"
              >
                {hotspots.map((hotspot, idx) => (
                  <button
                    type="button"
                    key={idx}
                    role="tab"
                    aria-selected={safeHotspotIdx === idx}
                    className={`figure-hotspot-pill${safeHotspotIdx === idx ? ' is-active' : ''}`}
                    onClick={() => setActiveHotspot(idx)}
                  >
                    <span className="figure-hotspot-pill__num">{idx + 1}</span>
                    <InlineRenderer text={hotspot.label} context={context} />
                  </button>
                ))}
              </div>

              <div className="figure-hotspot-detail" role="tabpanel">
                <div className="figure-hotspot-detail__head">
                  <span className="figure-hotspot-detail__num">
                    {safeHotspotIdx + 1}
                  </span>
                  <strong className="figure-hotspot-detail__title">
                    <InlineRenderer
                      text={currentHotspot.label}
                      context={context}
                    />
                  </strong>
                </div>
                <p className="figure-hotspot-note">
                  <InlineRenderer
                    text={currentHotspot.note}
                    context={context}
                  />
                </p>
              </div>
            </div>
          )}
        </div>

        {layout === 'split' && block.body && (
          <div className="figure-side-body">
            <InlineRenderer text={block.body} context={context} />
          </div>
        )}
      </div>

      <figcaption className="figure-caption">
        <span className="figure-caption__text">
          <InlineRenderer text={block.caption} context={context} />
        </span>

        {hasFooterMeta && (
          <span className="figure-meta">
            {block.credit && (
              <span className="figure-meta__item">
                <InlineRenderer text={block.credit} context={context} />
              </span>
            )}
            {showYearInFooter && (
              <span className="figure-meta__item">
                {block.credit ? ' · ' : ''}
                {String(block.year)}
              </span>
            )}
            {block.license && (
              <span className="figure-meta__item">
                {block.credit || showYearInFooter ? ' · ' : ''}
                {block.license}
              </span>
            )}
          </span>
        )}
      </figcaption>

      <dialog
        ref={dialogRef}
        className="figure-lightbox"
        onClick={(e) => {
          if (e.target === dialogRef.current) {
            closeLightbox();
          }
        }}
        onClose={() => setLightboxOpen(false)}
      >
        {lightboxOpen && (
          <div className="figure-lightbox__content">
            <button
              type="button"
              className="figure-lightbox__close"
              onClick={closeLightbox}
              aria-label="Fechar visualização ampliada"
            >
              ×
            </button>
            <InlineSvgMedia
              src={imgSrc}
              alt={block.alt}
              loading="eager"
              className={lightboxImgClassName}
            />
            <div className="figure-lightbox__caption">
              <p className="figure-lightbox__caption-text">
                <InlineRenderer text={block.caption} context={context} />
              </p>
              {(block.credit || block.year !== undefined || block.license) && (
                <p className="figure-lightbox__meta">
                  {block.credit && (
                    <InlineRenderer text={block.credit} context={context} />
                  )}
                  {block.year !== undefined && (
                    <>
                      {block.credit ? ' · ' : null}
                      {String(block.year)}
                    </>
                  )}
                  {block.license && (
                    <>
                      {block.credit || block.year !== undefined ? ' · ' : null}
                      {block.license}
                    </>
                  )}
                </p>
              )}
            </div>
          </div>
        )}
      </dialog>
    </figure>
  );
}

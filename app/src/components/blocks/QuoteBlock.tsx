import type { JSX } from 'react';
import type { QuoteBlock as QuoteBlockData } from '../../schema';
import { CiteLink, InlineRenderer } from '../InlineRenderer';
import type { BlockRenderContext } from './types';

export interface QuoteBlockProps {
  block: QuoteBlockData;
  context: BlockRenderContext;
}

export function QuoteBlock({ block, context }: QuoteBlockProps): JSX.Element {
  const isPrimarySource = block.variant === 'primary_source';
  const meta = block.source_meta;
  const metaDetails = [meta?.date, meta?.place, meta?.genre].filter(
    (part): part is string => Boolean(part && part.trim().length > 0),
  );
  const hasMetaHeader = Boolean(
    meta && (meta.author || metaDetails.length > 0 || meta.context),
  );

  return (
    <figure
      id={block.id}
      className={
        isPrimarySource
          ? 'block-quote block-quote--primary-source'
          : 'block-quote'
      }
      data-variant={block.variant ?? 'epigraph'}
    >
      {hasMetaHeader && meta && (
        <header className="quote-source-meta">
          {(meta.author || metaDetails.length > 0) && (
            <div className="quote-source-meta-line">
              {meta.author && (
                <span className="quote-source-author">
                  <InlineRenderer text={meta.author} context={context} />
                </span>
              )}
              {metaDetails.map((detail, idx) => (
                <span key={idx} className="quote-source-detail">
                  {detail}
                </span>
              ))}
            </div>
          )}
          {meta.context && (
            <p className="quote-source-context">
              <InlineRenderer text={meta.context} context={context} />
            </p>
          )}
        </header>
      )}

      <blockquote>
        <InlineRenderer text={block.text} context={context} />
      </blockquote>

      <figcaption className="quote-attribution">
        <InlineRenderer text={block.attribution} context={context} />
        {block.cite && (
          <>
            {' '}
            <CiteLink item={{ key: block.cite }} context={context} />
          </>
        )}
      </figcaption>

      {block.original_text && (
        <details className="quote-original">
          <summary>
            Texto original{block.original_lang ? ` (${block.original_lang})` : ''}
          </summary>
          <blockquote className="quote-original-text">
            <InlineRenderer text={block.original_text} context={context} />
          </blockquote>
        </details>
      )}

      {block.sourcing_note && (
        <details className="quote-sourcing-note">
          <summary>Nota de análise de fonte</summary>
          <div className="quote-sourcing-note-body">
            <InlineRenderer text={block.sourcing_note} context={context} />
          </div>
        </details>
      )}
    </figure>
  );
}

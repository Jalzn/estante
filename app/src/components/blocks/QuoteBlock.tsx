import type { JSX } from 'react';
import type { QuoteBlock as QuoteBlockData } from '../../schema';
import { CiteLink, InlineRenderer } from '../InlineRenderer';
import type { BlockRenderContext } from './types';

export interface QuoteBlockProps {
  block: QuoteBlockData;
  context: BlockRenderContext;
}

export function QuoteBlock({ block, context }: QuoteBlockProps): JSX.Element {
  return (
    <figure className="block-quote">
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
    </figure>
  );
}

import type { JSX } from 'react';
import {
  stripInlineMarkup,
  type HeadingBlock as HeadingBlockData,
} from '../../schema';
import { InlineRenderer } from '../InlineRenderer';
import type { BlockRenderContext } from './types';

export interface HeadingBlockProps {
  block: HeadingBlockData;
  context: BlockRenderContext;
}

export function HeadingBlock({
  block,
  context,
}: HeadingBlockProps): JSX.Element {
  const plainText = stripInlineMarkup(block.text);
  const HeadingTag = block.level === 2 ? 'h2' : 'h3';

  return (
    <HeadingTag
      id={block.id}
      className={`block-heading block-heading--h${block.level}`}
    >
      <InlineRenderer text={block.text} context={context} />
      <a
        className="heading-anchor"
        href={`#${block.id}`}
        aria-label={`Link permanente para a seção ${plainText}`}
      >
        #
      </a>
    </HeadingTag>
  );
}

import type { JSX } from 'react';
import type { ParagraphBlock as ParagraphBlockData, ParagraphSubBlock } from '../../schema';
import { InlineRenderer } from '../InlineRenderer';
import type { BlockRenderContext } from './types';

export interface ParagraphBlockProps {
  block: ParagraphBlockData | ParagraphSubBlock;
  context: BlockRenderContext;
}

export function ParagraphBlock({
  block,
  context,
}: ParagraphBlockProps): JSX.Element {
  return (
    <p className={block.lead ? 'block-paragraph lead' : 'block-paragraph'}>
      <InlineRenderer text={block.text} context={context} />
    </p>
  );
}

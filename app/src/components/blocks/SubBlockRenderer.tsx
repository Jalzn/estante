import type { JSX } from 'react';
import type { SubBlock } from '../../schema';
import { CodewalkBlock } from './CodewalkBlock';
import { DiagramBlock } from './DiagramBlock';
import { FormulaBlock } from './FormulaBlock';
import { ListBlock } from './ListBlock';
import { ParagraphBlock } from './ParagraphBlock';
import { QuoteBlock } from './QuoteBlock';
import { TableBlock } from './TableBlock';
import type { BlockRenderContext } from './types';

export interface SubBlockRendererProps {
  blocks: SubBlock[];
  context: BlockRenderContext;
}

export function SubBlockRenderer({
  blocks,
  context,
}: SubBlockRendererProps): JSX.Element {
  return (
    <>
      {blocks.map((block, idx) => {
        const key =
          'id' in block && typeof block.id === 'string'
            ? block.id
            : `${block.type}-${idx}`;

        switch (block.type) {
          case 'paragraph':
            return <ParagraphBlock key={key} block={block} context={context} />;
          case 'list':
            return <ListBlock key={key} block={block} context={context} />;
          case 'formula':
            return <FormulaBlock key={key} block={block} context={context} />;
          case 'codewalk':
            return <CodewalkBlock key={key} block={block} context={context} />;
          case 'table':
            return <TableBlock key={key} block={block} context={context} />;
          case 'diagram':
            return <DiagramBlock key={key} block={block} context={context} />;
          case 'quote':
            return <QuoteBlock key={key} block={block} context={context} />;
        }
      })}
    </>
  );
}

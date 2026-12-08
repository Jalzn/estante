import type { JSX } from 'react';
import type { SubBlock } from '../../schema';
import { ChartBlock } from './ChartBlock';
import { CodewalkBlock } from './CodewalkBlock';
import { DiagramBlock } from './DiagramBlock';
import { FigureBlock } from './FigureBlock';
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

function stripBlockId(block: SubBlock, context: BlockRenderContext): SubBlock {
  if (!context.suppressIds || !('id' in block) || !block.id) {
    return block;
  }

  if (block.type === 'formula') {
    const autoNumber = block.numbered ?? Boolean(block.id);
    const resolvedLabel =
      block.label ??
      (autoNumber ? context.formulaLabels?.[block.id] : undefined);
    return {
      ...block,
      id: undefined,
      label: resolvedLabel,
    };
  }

  return {
    ...block,
    id: undefined,
  };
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
            ? `${context.suppressIds ? 'print-' : ''}${block.id}`
            : `${block.type}-${idx}`;
        const effectiveBlock = stripBlockId(block, context);

        switch (effectiveBlock.type) {
          case 'paragraph':
            return (
              <ParagraphBlock
                key={key}
                block={effectiveBlock}
                context={context}
              />
            );
          case 'list':
            return (
              <ListBlock key={key} block={effectiveBlock} context={context} />
            );
          case 'formula':
            return (
              <FormulaBlock
                key={key}
                block={effectiveBlock}
                context={context}
              />
            );
          case 'codewalk':
            return (
              <CodewalkBlock
                key={key}
                block={effectiveBlock}
                context={context}
              />
            );
          case 'table':
            return (
              <TableBlock key={key} block={effectiveBlock} context={context} />
            );
          case 'diagram':
            return (
              <DiagramBlock
                key={key}
                block={effectiveBlock}
                context={context}
              />
            );
          case 'quote':
            return (
              <QuoteBlock key={key} block={effectiveBlock} context={context} />
            );
          case 'figure':
            return (
              <FigureBlock key={key} block={effectiveBlock} context={context} />
            );
          case 'chart':
            return (
              <ChartBlock key={key} block={effectiveBlock} context={context} />
            );
        }
      })}
    </>
  );
}

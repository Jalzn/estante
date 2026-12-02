import type { JSX } from 'react';
import type { Block, SubBlock } from '../schema';
import { AnimationBlock } from './blocks/AnimationBlock';
import { CalloutBlock } from './blocks/CalloutBlock';
import { ChapterContractBlock } from './blocks/ChapterContractBlock';
import { ChartBlock } from './blocks/ChartBlock';
import { CheckpointBlock } from './blocks/CheckpointBlock';
import { CodewalkBlock } from './blocks/CodewalkBlock';
import { DiagramBlock } from './blocks/DiagramBlock';
import { DividerBlock } from './blocks/DividerBlock';
import { ExerciseBlock } from './blocks/ExerciseBlock';
import { FigureBlock } from './blocks/FigureBlock';
import { FormulaBlock } from './blocks/FormulaBlock';
import { GalleryBlock } from './blocks/GalleryBlock';
import { HeadingBlock } from './blocks/HeadingBlock';
import { InteractiveLabBlock } from './blocks/InteractiveLabBlock';
import { ListBlock } from './blocks/ListBlock';
import { ParagraphBlock } from './blocks/ParagraphBlock';
import { QuoteBlock } from './blocks/QuoteBlock';
import { ReferencesBlock } from './blocks/ReferencesBlock';
import { SubBlockRenderer as InternalSubBlockRenderer } from './blocks/SubBlockRenderer';
import { TableBlock } from './blocks/TableBlock';
import { TimelineBlock } from './blocks/TimelineBlock';
import type { BlockRenderContext } from './blocks/types';
import { WorkedExampleBlock } from './blocks/WorkedExampleBlock';

export type { BlockRenderContext } from './blocks/types';

export interface BlockRendererProps {
  blocks: Block[];
  context: BlockRenderContext;
}

export function SubBlockRenderer({
  blocks,
  context,
}: {
  blocks: SubBlock[];
  context: BlockRenderContext;
}): JSX.Element {
  return <InternalSubBlockRenderer blocks={blocks} context={context} />;
}

export function BlockRenderer({
  blocks,
  context,
}: BlockRendererProps): JSX.Element {
  return (
    <>
      {blocks.map((block, idx) => {
        const key =
          'id' in block && typeof block.id === 'string'
            ? block.id
            : `${block.type}-${idx}`;

        switch (block.type) {
          case 'chapter_contract':
            return (
              <ChapterContractBlock key={key} block={block} context={context} />
            );
          case 'heading':
            return <HeadingBlock key={key} block={block} context={context} />;
          case 'paragraph':
            return <ParagraphBlock key={key} block={block} context={context} />;
          case 'list':
            return <ListBlock key={key} block={block} context={context} />;
          case 'divider':
            return <DividerBlock key={key} block={block} />;
          case 'callout':
            return <CalloutBlock key={key} block={block} context={context} />;
          case 'quote':
            return <QuoteBlock key={key} block={block} context={context} />;
          case 'formula':
            return <FormulaBlock key={key} block={block} context={context} />;
          case 'table':
            return <TableBlock key={key} block={block} context={context} />;
          case 'worked_example':
            return (
              <WorkedExampleBlock key={key} block={block} context={context} />
            );
          case 'checkpoint':
            return (
              <CheckpointBlock key={key} block={block} context={context} />
            );
          case 'codewalk':
            return <CodewalkBlock key={key} block={block} context={context} />;
          case 'diagram':
            return <DiagramBlock key={key} block={block} context={context} />;
          case 'interactive_lab':
            return (
              <InteractiveLabBlock key={key} block={block} context={context} />
            );
          case 'animation':
            return <AnimationBlock key={key} block={block} context={context} />;
          case 'exercise':
            return <ExerciseBlock key={key} block={block} context={context} />;
          case 'references':
            return (
              <ReferencesBlock key={key} block={block} context={context} />
            );
          case 'figure':
            return <FigureBlock key={key} block={block} context={context} />;
          case 'gallery':
            return <GalleryBlock key={key} block={block} context={context} />;
          case 'timeline':
            return <TimelineBlock key={key} block={block} context={context} />;
          case 'chart':
            return <ChartBlock key={key} block={block} context={context} />;
        }
      })}
    </>
  );
}

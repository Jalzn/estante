import { useState, type JSX } from 'react';
import {
  stripInlineMarkup,
  type CheckpointBlock as CheckpointBlockData,
} from '../../schema';
import { InlineRenderer } from '../InlineRenderer';
import { SubBlockRenderer } from './SubBlockRenderer';
import type { BlockRenderContext } from './types';

export interface CheckpointBlockProps {
  block: CheckpointBlockData;
  context: BlockRenderContext;
}

export function CheckpointBlock({
  block,
  context,
}: CheckpointBlockProps): JSX.Element {
  const [isOpen, setIsOpen] = useState(false);

  return (
    <section
      id={block.id}
      className="block-checkpoint"
      aria-label={`Ponto de verificação: ${stripInlineMarkup(block.title)}`}
    >
      <div className="checkpoint-eyebrow">Ponto de verificação</div>
      <div className="checkpoint-title">
        <InlineRenderer text={block.title} context={context} />
      </div>
      <p className="checkpoint-prompt">
        <InlineRenderer text={block.prompt} context={context} />
      </p>

      <details
        className="checkpoint-reveal"
        onToggle={(event) => setIsOpen(event.currentTarget.open)}
      >
        <summary>{isOpen ? 'Ocultar resposta' : 'Conferir resposta'}</summary>
        <div className="checkpoint-answer subblocks">
          <SubBlockRenderer blocks={block.answer} context={context} />
        </div>
      </details>
    </section>
  );
}

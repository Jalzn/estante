import type { JSX } from 'react';
import {
  stripInlineMarkup,
  type InteractiveLabBlock as InteractiveLabBlockData,
} from '../../schema';
import { InlineRenderer } from '../InlineRenderer';
import type { BlockRenderContext } from './types';
import { WidgetHost } from './WidgetHost';

export interface InteractiveLabBlockProps {
  block: InteractiveLabBlockData;
  context: BlockRenderContext;
}

export function InteractiveLabBlock({
  block,
  context,
}: InteractiveLabBlockProps): JSX.Element {
  return (
    <section
      id={block.id}
      className="block-interactive-lab"
      aria-label={`Laboratório interativo: ${stripInlineMarkup(block.title)}`}
    >
      <header className="lab-header">
        <div>
          <div className="lab-eyebrow">Laboratório interativo</div>
          <div className="lab-title">
            <InlineRenderer text={block.title} context={context} />
          </div>
        </div>
      </header>

      <div className="lab-predict-prompt">
        <span className="lab-predict-label">Preveja antes de interagir</span>
        <InlineRenderer text={block.predict_prompt} context={context} />
      </div>

      {block.instructions && (
        <p className="lab-instructions">
          <InlineRenderer text={block.instructions} context={context} />
        </p>
      )}

      <div className="lab-stage">
        <WidgetHost
          widgetId={block.widget}
          props={block.props}
          fallbackLabel={block.fallback_summary}
        />
      </div>

      <p className="lab-fallback-summary">{block.fallback_summary}</p>
    </section>
  );
}

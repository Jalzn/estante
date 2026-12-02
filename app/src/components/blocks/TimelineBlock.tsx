import type { JSX } from 'react';
import type { TimelineBlock as TimelineBlockData } from '../../schema';
import { CiteLink, InlineRenderer } from '../InlineRenderer';
import type { BlockRenderContext } from './types';

export interface TimelineBlockProps {
  block: TimelineBlockData;
  context: BlockRenderContext;
}

export function TimelineBlock({
  block,
  context,
}: TimelineBlockProps): JSX.Element {
  return (
    <section id={block.id} className="block block-timeline">
      {block.title && (
        <header className="timeline-header">
          <h3 className="timeline-title">
            <InlineRenderer text={block.title} context={context} />
          </h3>
        </header>
      )}

      <ol className="timeline-list">
        {block.events.map((ev, idx) => (
          <li key={idx} className="timeline-item">
            <div className="timeline-rail" aria-hidden="true">
              <span className="timeline-dot" />
            </div>

            <div className="timeline-content">
              <div className="timeline-meta">
                <span className="timeline-date">{ev.date}</span>
                {ev.tag && <span className="timeline-tag">{ev.tag}</span>}
              </div>

              <h4 className="timeline-event-title">
                <InlineRenderer text={ev.title} context={context} />
              </h4>

              <p className="timeline-summary">
                <InlineRenderer text={ev.summary} context={context} />
              </p>

              {ev.details && (
                <details className="timeline-details">
                  <summary className="timeline-details__toggle">
                    Aprofundar contexto
                  </summary>
                  <div className="timeline-details__body">
                    <InlineRenderer text={ev.details} context={context} />
                  </div>
                </details>
              )}

              {ev.cite && (
                <div className="timeline-cite">
                  <CiteLink item={{ key: ev.cite }} context={context} />
                </div>
              )}
            </div>
          </li>
        ))}
      </ol>

      {block.caption && (
        <p className="timeline-caption">
          <InlineRenderer text={block.caption} context={context} />
        </p>
      )}
    </section>
  );
}

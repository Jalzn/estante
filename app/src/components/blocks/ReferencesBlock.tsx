import type { JSX } from 'react';
import type {
  ReferenceItem,
  ReferencesBlock as ReferencesBlockData,
} from '../../schema';
import { InlineRenderer } from '../InlineRenderer';
import type { BlockRenderContext } from './types';

export interface ReferencesBlockProps {
  block: ReferencesBlockData;
  context: BlockRenderContext;
}

interface ResolvedReferenceEntry {
  key: string;
  ref: ReferenceItem | undefined;
  contextInline?: string;
  fallbackNote?: string;
}

function formatReferenceLinkLabel(rawUrl: string): string {
  try {
    const parsed = new URL(rawUrl);
    const host = parsed.hostname.replace(/^www\./, '');
    const path = parsed.pathname.replace(/\/+$/, '');

    if (host === 'doi.org' || host === 'dx.doi.org') {
      const doi = path.replace(/^\/+/, '');
      if (doi && doi.length <= 44) {
        return `DOI: ${doi}`;
      }
      return 'doi.org';
    }

    if (host === 'arxiv.org') {
      const arxivMatch = path.match(/^\/(?:abs|pdf)\/([^/]+?)(?:\.pdf)?$/i);
      if (arxivMatch?.[1]) {
        return `arXiv:${arxivMatch[1]}`;
      }
    }

    return host || 'Acessar fonte';
  } catch {
    return 'Acessar fonte';
  }
}

export function ReferencesBlock({
  block,
  context,
}: ReferencesBlockProps): JSX.Element {
  const title = block.title ?? 'Leituras e referências';

  const entries: ResolvedReferenceEntry[] = (() => {
    if (block.include_all === true) {
      const overrideContext = new Map<string, string>();
      for (const item of block.items ?? []) {
        if (item.context) {
          overrideContext.set(item.cite, item.context);
        }
      }
      return Object.values(context.references).map((ref) => ({
        key: ref.id,
        ref,
        contextInline: overrideContext.get(ref.id),
        fallbackNote: overrideContext.has(ref.id) ? undefined : ref.note,
      }));
    }

    return (block.items ?? []).map((item) => ({
      key: item.cite,
      ref: context.references[item.cite],
      contextInline: item.context,
    }));
  })();

  return (
    <section
      id="referencias"
      className="block-references"
      aria-label={title}
    >
      <h2 className="references-title">{title}</h2>

      <ol className="references-list">
        {entries.map(({ key, ref, contextInline, fallbackNote }) => {
          const venueParts = [ref?.venue, ref?.edition].filter(
            (v): v is string => Boolean(v && v.trim().length > 0),
          );

          return (
            <li key={key} id={`ref-${key}`} className="reference-item">
              <div>
                <span className="ref-key-badge">{key}</span>
                {ref?.type === 'primary_source' && (
                  <span
                    className="ref-type-badge ref-type-badge--primary-source"
                    data-ref-type="primary_source"
                  >
                    Fonte primária
                  </span>
                )}
                {ref?.type === 'dataset' && (
                  <span
                    className="ref-type-badge ref-type-badge--dataset"
                    data-ref-type="dataset"
                  >
                    Base de dados
                  </span>
                )}
                {ref ? (
                  <>
                    <span className="ref-authors">{ref.authors}</span>{' '}
                    <span className="ref-year">({String(ref.year)})</span>.{' '}
                    <span className="ref-title">{ref.title}</span>.
                    {venueParts.length > 0 && (
                      <>
                        {' '}
                        <span className="ref-venue">
                          {venueParts.join(', ')}.
                        </span>
                      </>
                    )}
                    {ref.accessed && (
                      <>
                        {' '}
                        <span className="ref-venue">
                          Acesso em {ref.accessed}.
                        </span>
                      </>
                    )}
                  </>
                ) : (
                  <span>Referência não encontrada: {key}</span>
                )}
              </div>

              {contextInline ? (
                <p className="ref-context">
                  <InlineRenderer text={contextInline} context={context} />
                </p>
              ) : fallbackNote ? (
                <p className="ref-context">{fallbackNote}</p>
              ) : null}

              {ref?.url && (
                <div>
                  <a
                    className="ref-link"
                    href={ref.url}
                    title={ref.url}
                    target="_blank"
                    rel="noopener noreferrer"
                  >
                    {formatReferenceLinkLabel(ref.url)} ↗
                  </a>
                </div>
              )}
            </li>
          );
        })}
      </ol>
    </section>
  );
}

import type { JSX } from 'react';
import type { ChapterContractBlock as ChapterContractBlockData } from '../../schema';
import { InlineRenderer } from '../InlineRenderer';
import type { BlockRenderContext } from './types';

export interface ChapterContractBlockProps {
  block: ChapterContractBlockData;
  context: BlockRenderContext;
}

export function ChapterContractBlock({
  block,
  context,
}: ChapterContractBlockProps): JSX.Element {
  const prereqCount = block.prerequisites.length;
  const objCount = block.objectives.length;
  const termCount = block.key_terms?.length ?? 0;

  const summaryParts: string[] = ['Mapa do capítulo'];
  if (prereqCount > 0) {
    summaryParts.push(
      `${prereqCount} ${prereqCount === 1 ? 'pré-requisito' : 'pré-requisitos'}`,
    );
  }
  if (objCount > 0) {
    summaryParts.push(
      `${objCount} ${objCount === 1 ? 'objetivo' : 'objetivos'}`,
    );
  }
  if (termCount > 0) {
    summaryParts.push(
      `${termCount} ${termCount === 1 ? 'termo-chave' : 'termos-chave'}`,
    );
  }

  return (
    <section className="block-contract" aria-label="Mapa do capítulo">
      {block.context && (
        <p className="contract-context">
          <InlineRenderer text={block.context} context={context} />
        </p>
      )}

      <details className="contract-details">
        <summary className="contract-details-summary tabular-nums">
          <span>{summaryParts.join(' · ')}</span>
        </summary>

        <div className="contract-details-body">
          <div className="contract-columns">
            <div>
              <div className="contract-section-title">Pré-requisitos</div>
              {block.prerequisites.length > 0 ? (
                <ul className="contract-list">
                  {block.prerequisites.map((item, idx) => (
                    <li key={idx}>
                      <InlineRenderer text={item} context={context} />
                    </li>
                  ))}
                </ul>
              ) : (
                <p className="contract-list" style={{ paddingLeft: 0 }}>
                  Nenhum pré-requisito prévio.
                </p>
              )}
            </div>

            <div>
              <div className="contract-section-title">
                Objetivos de aprendizagem
              </div>
              <ul className="contract-list">
                {block.objectives.map((item, idx) => (
                  <li key={idx}>
                    <InlineRenderer text={item} context={context} />
                  </li>
                ))}
              </ul>
            </div>
          </div>

          {block.key_terms && block.key_terms.length > 0 && (
            <div className="contract-terms">
              <div className="contract-section-title">
                Peças e termos-chave
              </div>
              <dl className="key-terms-grid">
                {block.key_terms.map((item, idx) => (
                  <div key={idx} className="key-term-card">
                    <dt className="key-term-name">
                      <InlineRenderer text={item.term} context={context} />
                    </dt>
                    <dd className="key-term-role">
                      <InlineRenderer text={item.role} context={context} />
                    </dd>
                  </div>
                ))}
              </dl>
            </div>
          )}
        </div>
      </details>
    </section>
  );
}

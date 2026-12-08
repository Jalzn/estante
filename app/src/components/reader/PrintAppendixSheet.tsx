import { useMemo, type JSX } from 'react';
import {
  computeCalloutAndFormulaLabels,
  renderInlineSimple,
  resolveAssetUrl,
  resolveInternalLink,
  type ComputedDocLabels,
  type LoadedBook,
  type LoadedDocument,
} from '../../lib/books';
import {
  getHintRoleLabel,
  getProblemsSectionTitle,
  getSolutionLabels,
} from '../../lib/epistemicLabels';
import type { ExerciseBlock as ExerciseBlockData } from '../../schema';
import { InlineRenderer } from '../InlineRenderer';
import { SubBlockRenderer } from '../blocks/SubBlockRenderer';
import type { BlockRenderContext } from '../blocks/types';
import type { ProblemPrintMode } from './ProblemSheetContext';

export interface PrintAppendixSheetProps {
  doc: LoadedDocument;
  context: BlockRenderContext;
  mode: ProblemPrintMode;
}

export interface BookmarkedPrintItem {
  exercise: ExerciseBlockData;
  sourceDoc: LoadedDocument;
  note?: string;
}

export interface BookmarkedPrintSheetProps {
  book: LoadedBook;
  items: readonly BookmarkedPrintItem[];
  mode: ProblemPrintMode;
  headingTitle?: string;
  eyebrow?: string;
}

function hasAnyHints(exercise: ExerciseBlockData): boolean {
  return Boolean(
    (exercise.hints && exercise.hints.length > 0) ||
      (exercise.hint && exercise.hint.length > 0),
  );
}

function formatSourceOrigin(doc: LoadedDocument): string {
  if (doc.kind === 'appendix') {
    return `Apêndice ${doc.number}`;
  }
  if (doc.kind === 'practice') {
    return doc.number;
  }
  return `Cap. ${doc.number}`;
}

function PrintHintsBody({
  exercise,
  context,
}: {
  exercise: ExerciseBlockData;
  context: BlockRenderContext;
}): JSX.Element {
  if (exercise.hints && exercise.hints.length > 0) {
    return (
      <div className="print-key-hints">
        {exercise.hints.map((layer, idx) => {
          const roleLabel = layer.role
            ? getHintRoleLabel(layer.role, context.epistemicMode)
            : undefined;
          return (
            <div key={idx} className="print-key-hint-layer">
              <span className="print-key-part-label">
                Dica {idx + 1}
                {roleLabel ? ` · ${roleLabel}` : ''}
              </span>
              <div className="subblocks">
                <SubBlockRenderer blocks={layer.blocks} context={context} />
              </div>
            </div>
          );
        })}
      </div>
    );
  }

  if (exercise.hint && exercise.hint.length > 0) {
    return (
      <div className="print-key-hints subblocks">
        <SubBlockRenderer blocks={exercise.hint} context={context} />
      </div>
    );
  }

  return <></>;
}

function PrintSolutionBody({
  exercise,
  context,
}: {
  exercise: ExerciseBlockData;
  context: BlockRenderContext;
}): JSX.Element | null {
  const sol = exercise.solution;
  if (!sol) return null;
  const labels = getSolutionLabels(context.epistemicMode);

  return (
    <div className="print-key-solution">
      {sol.verdict && (
        <div className="print-key-part solution-verdict">
          <span className="print-key-part-label">{labels.verdict}</span>
          <InlineRenderer text={sol.verdict} context={context} />
        </div>
      )}

      <div className="print-key-part solution-strategy">
        <span className="print-key-part-label">{labels.strategy}</span>
        <InlineRenderer text={sol.strategy} context={context} />
      </div>

      <div className="print-key-part solution-steps subblocks">
        <span className="print-key-part-label">{labels.steps}</span>
        <SubBlockRenderer blocks={sol.steps} context={context} />
      </div>

      {sol.audit_points && sol.audit_points.length > 0 && (
        <div className="print-key-part solution-audit">
          <span className="print-key-part-label">{labels.auditPoints}</span>
          <ul className="solution-audit-list">
            {sol.audit_points.map((point, idx) => (
              <li key={idx} className="solution-audit-item">
                <InlineRenderer text={point} context={context} />
              </li>
            ))}
          </ul>
        </div>
      )}

      {sol.common_pitfall && (
        <div className="print-key-part solution-pitfall">
          <span className="print-key-part-label">{labels.commonPitfall}</span>
          <InlineRenderer text={sol.common_pitfall} context={context} />
        </div>
      )}

      {sol.alternative_approach && (
        <div className="print-key-part solution-alt subblocks">
          <span className="print-key-part-label">
            {labels.alternativeApproach}
          </span>
          <p className="solution-alt-title">
            <InlineRenderer
              text={sol.alternative_approach.title}
              context={context}
            />
          </p>
          <SubBlockRenderer
            blocks={sol.alternative_approach.steps}
            context={context}
          />
        </div>
      )}

      {sol.sanity_check && (
        <div className="print-key-part solution-sanity">
          <span className="print-key-part-label">{labels.sanityCheck}</span>
          <InlineRenderer text={sol.sanity_check} context={context} />
        </div>
      )}

      {sol.insight && (
        <div className="print-key-part solution-insight">
          <span className="print-key-part-label">{labels.insight}</span>
          <InlineRenderer text={sol.insight} context={context} />
        </div>
      )}

      {sol.verified_by && (
        <span className="solution-verified">✓ Verificado</span>
      )}
    </div>
  );
}

export function PrintAppendixSheet({
  doc,
  context,
  mode,
}: PrintAppendixSheetProps): JSX.Element | null {
  const printContext = useMemo<BlockRenderContext>(
    () => ({ ...context, suppressIds: true }),
    [context],
  );

  const exercises = useMemo(
    () =>
      doc.blocks.filter(
        (block): block is ExerciseBlockData =>
          block.type === 'exercise' && block.level !== 'guiding',
      ),
    [doc.blocks],
  );

  if (mode === 'prompts') {
    return null;
  }

  const exercisesWithHints = exercises.filter(hasAnyHints);
  const exercisesWithSolutions = exercises.filter((ex) => Boolean(ex.solution));

  return (
    <div className="print-only-sheet" aria-hidden="true">
      {(mode === 'prompts_hints' || mode === 'full') &&
        exercisesWithHints.length > 0 && (
          <section className="print-appendix-sheet print-appendix-sheet--hints">
            <header className="print-appendix-header">
              <h2 className="print-appendix-title">
                Dicas — {doc.plainTitle}
              </h2>
            </header>
            <div className="print-appendix-list">
              {exercisesWithHints.map((ex, idx) => (
                <article key={`hint-${ex.id}`} className="print-key-item">
                  <header className="print-key-item-header">
                    <span className="print-key-item-num">
                      Exercício {ex.number ?? idx + 1}
                    </span>
                    <span className="print-key-item-title">
                      {renderInlineSimple(ex.title)}
                    </span>
                  </header>
                  <PrintHintsBody exercise={ex} context={printContext} />
                </article>
              ))}
            </div>
          </section>
        )}

      {mode === 'full' && exercisesWithSolutions.length > 0 && (
        <section className="print-appendix-sheet print-appendix-sheet--solutions">
          <header className="print-appendix-header">
            <h2 className="print-appendix-title">
              Gabarito Comentado — {doc.plainTitle}
            </h2>
          </header>
          <div className="print-appendix-list">
            {exercisesWithSolutions.map((ex, idx) => (
              <article key={`sol-${ex.id}`} className="print-key-item">
                <header className="print-key-item-header">
                  <span className="print-key-item-num">
                    Exercício {ex.number ?? idx + 1}
                  </span>
                  <span className="print-key-item-title">
                    {renderInlineSimple(ex.title)}
                  </span>
                </header>
                <PrintSolutionBody exercise={ex} context={printContext} />
              </article>
            ))}
          </div>
        </section>
      )}
    </div>
  );
}

export function BookmarkedPrintSheet({
  book,
  items,
  mode,
  headingTitle,
  eyebrow,
}: BookmarkedPrintSheetProps): JSX.Element | null {
  const docContexts = useMemo(() => {
    const labelCache = new Map<string, ComputedDocLabels>();
    const contextMap = new Map<string, BlockRenderContext>();

    for (const item of items) {
      const sourceDoc = item.sourceDoc;
      if (contextMap.has(sourceDoc.id)) continue;

      let computed = labelCache.get(sourceDoc.id);
      if (!computed) {
        computed = computeCalloutAndFormulaLabels(sourceDoc);
        labelCache.set(sourceDoc.id, computed);
      }

      contextMap.set(sourceDoc.id, {
        bookSlug: book.slug,
        docId: sourceDoc.id,
        profile: sourceDoc.profileOverride ?? book.meta.profile,
        epistemicMode:
          sourceDoc.epistemicModeOverride ?? book.meta.epistemic_mode,
        isPracticeDoc: sourceDoc.kind === 'practice',
        suppressIds: true,
        references: book.references,
        resolveAssetUrl: (relPath: string) =>
          resolveAssetUrl(book.slug, relPath),
        resolveInternalLink: (href: string) =>
          resolveInternalLink(book.slug, sourceDoc.id, href),
        calloutLabels: computed.calloutLabels,
        formulaLabels: computed.formulaLabels,
      });
    }

    return contextMap;
  }, [book, items]);

  if (items.length === 0) {
    return null;
  }

  const sectionTitle = getProblemsSectionTitle(book.meta.epistemic_mode);
  const resolvedEyebrow = eyebrow ?? `${book.meta.title} · ${sectionTitle}`;
  const resolvedHeading =
    headingTitle ?? 'Caderno de Revisão — Marcados para refazer';
  const itemsWithHints = items
    .map((item, idx) => ({ item, seqNum: idx + 1 }))
    .filter(({ item }) => hasAnyHints(item.exercise));
  const itemsWithSolutions = items
    .map((item, idx) => ({ item, seqNum: idx + 1 }))
    .filter(({ item }) => Boolean(item.exercise.solution));

  return (
    <div className="print-only-sheet print-bookmarked-sheet" aria-hidden="true">
      <section className="print-prompts-sheet">
        <header className="print-appendix-header">
          <p className="print-appendix-eyebrow">{resolvedEyebrow}</p>
          <h1 className="print-appendix-title">
            {resolvedHeading} ({items.length})
          </h1>
        </header>

        <div className="print-appendix-list">
          {items.map((item, idx) => {
            const ctx = docContexts.get(item.sourceDoc.id);
            if (!ctx) return null;
            const origin = `${formatSourceOrigin(item.sourceDoc)} · ${item.sourceDoc.plainTitle}${
              item.exercise.number !== undefined
                ? ` · Ex. ${item.exercise.number}`
                : ''
            }`;

            return (
              <article
                key={`prompt-${item.sourceDoc.id}-${item.exercise.id}`}
                className="print-prompt-item"
              >
                <header className="print-key-item-header">
                  <span className="print-key-item-num">
                    Problema {idx + 1}
                  </span>
                  <span className="print-key-item-title">
                    {renderInlineSimple(item.exercise.title)}
                  </span>
                  <span className="print-key-item-origin">{origin}</span>
                </header>

                {item.note && (
                  <p className="print-key-item-note">
                    <strong>Nota pessoal:</strong> {item.note}
                  </p>
                )}

                <div className="print-prompt-body subblocks">
                  <SubBlockRenderer
                    blocks={item.exercise.prompt}
                    context={ctx}
                  />
                </div>
              </article>
            );
          })}
        </div>
      </section>

      {(mode === 'prompts_hints' || mode === 'full') &&
        itemsWithHints.length > 0 && (
          <section className="print-appendix-sheet print-appendix-sheet--hints">
            <header className="print-appendix-header">
              <p className="print-appendix-eyebrow">{resolvedEyebrow}</p>
              <h2 className="print-appendix-title">
                Dicas — {resolvedHeading}
              </h2>
            </header>
            <div className="print-appendix-list">
              {itemsWithHints.map(({ item, seqNum }) => {
                const ctx = docContexts.get(item.sourceDoc.id);
                if (!ctx) return null;
                return (
                  <article
                    key={`bm-hint-${item.sourceDoc.id}-${item.exercise.id}`}
                    className="print-key-item"
                  >
                    <header className="print-key-item-header">
                      <span className="print-key-item-num">
                        Problema {seqNum}
                      </span>
                      <span className="print-key-item-title">
                        {renderInlineSimple(item.exercise.title)}
                      </span>
                    </header>
                    <PrintHintsBody exercise={item.exercise} context={ctx} />
                  </article>
                );
              })}
            </div>
          </section>
        )}

      {mode === 'full' && itemsWithSolutions.length > 0 && (
        <section className="print-appendix-sheet print-appendix-sheet--solutions">
          <header className="print-appendix-header">
            <p className="print-appendix-eyebrow">{resolvedEyebrow}</p>
            <h2 className="print-appendix-title">
              Gabarito Comentado — {resolvedHeading}
            </h2>
          </header>
          <div className="print-appendix-list">
            {itemsWithSolutions.map(({ item, seqNum }) => {
              const ctx = docContexts.get(item.sourceDoc.id);
              if (!ctx) return null;
              return (
                <article
                  key={`bm-sol-${item.sourceDoc.id}-${item.exercise.id}`}
                  className="print-key-item"
                >
                  <header className="print-key-item-header">
                    <span className="print-key-item-num">
                      Problema {seqNum}
                    </span>
                    <span className="print-key-item-title">
                      {renderInlineSimple(item.exercise.title)}
                    </span>
                  </header>
                  <PrintSolutionBody exercise={item.exercise} context={ctx} />
                </article>
              );
            })}
          </div>
        </section>
      )}
    </div>
  );
}

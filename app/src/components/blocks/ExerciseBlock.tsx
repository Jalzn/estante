import {
  useEffect,
  useState,
  type FormEvent,
  type JSX,
} from 'react';
import { Link } from 'react-router-dom';
import {
  stripInlineMarkup,
  type ExerciseBlock as ExerciseBlockData,
} from '../../schema';
import {
  MAX_BOOKMARK_NOTE_CHARS,
  useBookBookmarks,
} from '../../lib/bookmarks';
import {
  DIFFICULTY_LABELS,
  getHintRoleLabel,
  getSolutionLabels,
  resolveExerciseBadge,
} from '../../lib/epistemicLabels';
import { InlineRenderer } from '../InlineRenderer';
import { useProblemSheet } from '../reader/ProblemSheetContext';
import { NumericOracle } from './NumericOracle';
import { SubBlockRenderer } from './SubBlockRenderer';
import type { BlockRenderContext } from './types';

export interface ExerciseBlockProps {
  block: ExerciseBlockData;
  context: BlockRenderContext;
}

function formatSourceChapterLabel(chapterId: string): string {
  const capMatch = /^cap0*(\d+)$/i.exec(chapterId);
  if (capMatch) {
    return `Cap. ${capMatch[1]}`;
  }
  const apMatch = /^ap([a-z0-9]+)$/i.exec(chapterId);
  if (apMatch) {
    return `Ap. ${apMatch[1].toUpperCase()}`;
  }
  return chapterId;
}

function renderDifficultyDots(level: number): string {
  return '●'.repeat(level) + '○'.repeat(Math.max(0, 5 - level));
}

export function ExerciseBlock({
  block,
  context,
}: ExerciseBlockProps): JSX.Element {
  const sheet = useProblemSheet();
  const { store, isBookmarked, toggle, setNote } = useBookBookmarks(
    context.bookSlug,
  );

  const [revealedHintsCount, setRevealedHintsCount] = useState(0);
  const [editingNote, setEditingNote] = useState(false);
  const [noteDraft, setNoteDraft] = useState('');

  useEffect(() => {
    setRevealedHintsCount(0);
    setEditingNote(false);
  }, [block.id]);

  const isGuiding = block.level === 'guiding';
  const isCleanSheet = sheet.sheetMode === 'clean_sheet';
  const badge = resolveExerciseBadge(
    { archetype: block.archetype, level: block.level },
    context.epistemicMode,
  );
  const solutionLabels = getSolutionLabels(context.epistemicMode);
  const plainTitle = stripInlineMarkup(block.title);
  const headingAria =
    block.number !== undefined
      ? `Exercício ${block.number}: ${plainTitle}`
      : `${badge.label}: ${plainTitle}`;

  const bookmarked = !isGuiding && isBookmarked(block.id);
  const savedBookmark = bookmarked ? store.items[block.id] : undefined;

  const hasProgressiveHints =
    block.hints !== undefined && block.hints.length > 0;
  const hasClassicHint =
    !hasProgressiveHints && block.hint !== undefined && block.hint.length > 0;
  const hasSolution = Boolean(block.solution);
  const totalProgressiveHints = block.hints?.length ?? 0;

  const showStudyControls = !isGuiding && !isCleanSheet;
  const showDisclosures =
    showStudyControls && (hasProgressiveHints || hasClassicHint || hasSolution);

  const handleToggleBookmark = () => {
    const nextState = toggle({ itemId: block.id, docId: context.docId });
    if (!nextState) {
      setEditingNote(false);
    }
  };

  const handleOpenNoteEditor = () => {
    setNoteDraft(savedBookmark?.note ?? '');
    setEditingNote(true);
  };

  const handleSaveNote = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    setNote(block.id, context.docId, noteDraft);
    setEditingNote(false);
  };

  const difficultyLabel = block.difficulty
    ? DIFFICULTY_LABELS[block.difficulty]
    : undefined;

  return (
    <section
      id={context.suppressIds ? undefined : block.id}
      className={`block-exercise${isCleanSheet ? ' block-exercise--clean-sheet' : ''}`}
      data-clean-sheet={isCleanSheet ? 'true' : 'false'}
      aria-label={headingAria}
    >
      <header className="exercise-header">
        <div className="exercise-heading-group">
          {block.number !== undefined && (
            <span className="exercise-number">Exercício {block.number}</span>
          )}
          <div className="exercise-title">
            <InlineRenderer text={block.title} context={context} />
          </div>
        </div>

        <div className="exercise-header-meta">
          {block.difficulty && difficultyLabel && (
            <span
              className={`exercise-difficulty exercise-difficulty--${block.difficulty}`}
              data-difficulty={block.difficulty}
              title={`Dificuldade ${block.difficulty} de 5 — ${difficultyLabel}`}
              aria-label={`Dificuldade ${block.difficulty} de 5: ${difficultyLabel}`}
            >
              <span className="exercise-difficulty-dots" aria-hidden="true">
                {renderDifficultyDots(block.difficulty)}
              </span>
              <span className="exercise-difficulty-label">
                {difficultyLabel}
              </span>
            </span>
          )}

          {block.paper_time_min !== undefined && (
            <span className="exercise-paper-time tabular-nums">
              ~{block.paper_time_min} min no papel
            </span>
          )}

          <span
            className={`exercise-archetype exercise-archetype--${badge.key}`}
            data-archetype={badge.key}
          >
            {badge.label}
          </span>
        </div>
      </header>

      {block.source_chapters &&
        block.source_chapters.length > 0 &&
        !sheet.hideSourceChapters && (
          <div
            className="exercise-source-chapters"
            data-hidden-print={sheet.hideSourceChapters ? 'true' : 'false'}
            aria-label="Capítulos de origem"
          >
            {block.source_chapters.map((chId) => (
              <Link
                key={chId}
                to={context.resolveInternalLink(chId)}
                className="exercise-source-chip"
              >
                {formatSourceChapterLabel(chId)}
              </Link>
            ))}
          </div>
        )}

      <div className="exercise-prompt subblocks">
        <SubBlockRenderer blocks={block.prompt} context={context} />
      </div>

      {showStudyControls && (
        <div className="exercise-bookmark-bar">
          <button
            type="button"
            className={`exercise-bookmark-btn${bookmarked ? ' is-bookmarked' : ''}`}
            aria-pressed={bookmarked}
            onClick={handleToggleBookmark}
          >
            <span aria-hidden="true">⚑</span>
            <span>
              {bookmarked ? 'Marcado para refazer' : 'Marcar para refazer'}
            </span>
          </button>

          {bookmarked && !editingNote && (
            <button
              type="button"
              className="exercise-bookmark-note-trigger"
              onClick={handleOpenNoteEditor}
            >
              {savedBookmark?.note ? 'Editar nota' : '+ Nota pessoal'}
            </button>
          )}
        </div>
      )}

      {showStudyControls && bookmarked && savedBookmark?.note && !editingNote && (
        <p className="exercise-bookmark-note-display">
          <span className="exercise-bookmark-note-label">Nota pessoal:</span>{' '}
          {savedBookmark.note}
        </p>
      )}

      {showStudyControls && bookmarked && editingNote && (
        <form
          className="exercise-bookmark-note-form"
          onSubmit={handleSaveNote}
        >
          <label
            htmlFor={`${block.id}-bookmark-note`}
            className="sr-only"
          >
            Nota pessoal para este exercício
          </label>
          <input
            id={`${block.id}-bookmark-note`}
            type="text"
            className="exercise-bookmark-note-input"
            maxLength={MAX_BOOKMARK_NOTE_CHARS}
            value={noteDraft}
            placeholder="Ex.: Errei o sinal na etapa 2; refazer sem dica."
            onChange={(event) => setNoteDraft(event.target.value)}
            autoFocus
          />
          <button type="submit" className="exercise-bookmark-note-save">
            Salvar
          </button>
          <button
            type="button"
            className="exercise-bookmark-note-cancel"
            onClick={() => setEditingNote(false)}
          >
            Cancelar
          </button>
        </form>
      )}

      {showStudyControls && block.numeric_check && (
        <div className="exercise-oracle">
          <NumericOracle
            itemId={block.id}
            spec={block.numeric_check}
            context={context}
          />
        </div>
      )}

      {showDisclosures && (
        <div className="exercise-disclosures">
          {hasProgressiveHints && block.hints && (
            <div className="exercise-hints-progressive">
              {revealedHintsCount > 0 && (
                <div className="exercise-hints-list">
                  {block.hints
                    .slice(0, revealedHintsCount)
                    .map((layer, idx) => {
                      const roleLabel = layer.role
                        ? getHintRoleLabel(layer.role, context.epistemicMode)
                        : undefined;
                      return (
                        <div key={idx} className="exercise-hint-tier">
                          <span className="exercise-hint-tier-label">
                            Dica {idx + 1}
                            {roleLabel ? ` · ${roleLabel}` : ''}
                          </span>
                          <div className="exercise-hint-body subblocks">
                            <SubBlockRenderer
                              blocks={layer.blocks}
                              context={context}
                            />
                          </div>
                        </div>
                      );
                    })}
                </div>
              )}

              <div className="exercise-hints-actions">
                {revealedHintsCount < totalProgressiveHints && (
                  <button
                    type="button"
                    className="exercise-hint-reveal-btn"
                    onClick={() =>
                      setRevealedHintsCount((prev) =>
                        Math.min(totalProgressiveHints, prev + 1),
                      )
                    }
                  >
                    {revealedHintsCount === 0
                      ? `Ver dica 1 de ${totalProgressiveHints}`
                      : `Ver próxima dica (${revealedHintsCount + 1} de ${totalProgressiveHints})`}
                  </button>
                )}
                {revealedHintsCount > 0 && (
                  <button
                    type="button"
                    className="exercise-hint-reset-btn"
                    onClick={() => setRevealedHintsCount(0)}
                  >
                    Ocultar dicas
                  </button>
                )}
              </div>
            </div>
          )}

          {hasClassicHint && block.hint && (
            <details className="exercise-hint">
              <summary>Dica</summary>
              <div className="exercise-hint-body subblocks">
                <SubBlockRenderer blocks={block.hint} context={context} />
              </div>
            </details>
          )}

          {hasSolution && block.solution && (
            <details className="exercise-solution">
              <summary>Conferir solução</summary>
              <div className="exercise-solution-body">
                {block.solution.verdict && (
                  <div className="solution-part solution-verdict">
                    <span className="solution-part-label">
                      {solutionLabels.verdict}
                    </span>
                    <InlineRenderer
                      text={block.solution.verdict}
                      context={context}
                    />
                  </div>
                )}

                <div className="solution-part solution-strategy">
                  <span className="solution-part-label">
                    {solutionLabels.strategy}
                  </span>
                  <InlineRenderer
                    text={block.solution.strategy}
                    context={context}
                  />
                </div>

                <div className="solution-part solution-steps subblocks">
                  <span className="solution-part-label">
                    {solutionLabels.steps}
                  </span>
                  <SubBlockRenderer
                    blocks={block.solution.steps}
                    context={context}
                  />
                </div>

                {block.solution.audit_points &&
                  block.solution.audit_points.length > 0 && (
                    <div className="solution-part solution-audit">
                      <span className="solution-part-label">
                        {solutionLabels.auditPoints}
                      </span>
                      <p className="solution-audit-prompt">
                        Sua resolução no papel cobriu estes pontos?
                      </p>
                      <ul className="solution-audit-list">
                        {block.solution.audit_points.map((point, idx) => (
                          <li key={idx} className="solution-audit-item">
                            <InlineRenderer text={point} context={context} />
                          </li>
                        ))}
                      </ul>
                    </div>
                  )}

                {block.solution.common_pitfall && (
                  <div className="solution-part solution-pitfall">
                    <span className="solution-part-label">
                      {solutionLabels.commonPitfall}
                    </span>
                    <InlineRenderer
                      text={block.solution.common_pitfall}
                      context={context}
                    />
                  </div>
                )}

                {block.solution.alternative_approach && (
                  <div className="solution-part solution-alt subblocks">
                    <span className="solution-part-label">
                      {solutionLabels.alternativeApproach}
                    </span>
                    <p className="solution-alt-title">
                      <InlineRenderer
                        text={block.solution.alternative_approach.title}
                        context={context}
                      />
                    </p>
                    <SubBlockRenderer
                      blocks={block.solution.alternative_approach.steps}
                      context={context}
                    />
                  </div>
                )}

                {block.solution.sanity_check && (
                  <div className="solution-part solution-sanity">
                    <span className="solution-part-label">
                      {solutionLabels.sanityCheck}
                    </span>
                    <InlineRenderer
                      text={block.solution.sanity_check}
                      context={context}
                    />
                  </div>
                )}

                {block.solution.insight && (
                  <div className="solution-part solution-insight">
                    <span className="solution-part-label">
                      {solutionLabels.insight}
                    </span>
                    <InlineRenderer
                      text={block.solution.insight}
                      context={context}
                    />
                  </div>
                )}

                {block.solution.verified_by && (
                  <span
                    className="solution-verified"
                    title={`Verificado por ${block.solution.verified_by}`}
                    aria-label={`Verificado por ${block.solution.verified_by}`}
                  >
                    ✓ Verificado
                  </span>
                )}
              </div>
            </details>
          )}
        </div>
      )}
    </section>
  );
}

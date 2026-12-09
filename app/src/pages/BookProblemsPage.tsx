import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ChangeEvent,
  type CSSProperties,
} from 'react';
import { Link, useParams, useSearchParams } from 'react-router-dom';
import { AppearanceDialog } from '../components/reader/AppearanceDialog';
import {
  BookmarkedPrintSheet,
  type BookmarkedPrintItem,
} from '../components/reader/PrintAppendixSheet';
import type { ProblemPrintMode } from '../components/reader/ProblemSheetContext';
import { SearchDialog } from '../components/reader/SearchDialog';
import { useBookBookmarks } from '../lib/bookmarks';
import {
  getBookSummaryBySlug,
  getPracticeOrder,
  loadBookPractice,
  prefetchBookPractice,
  renderInlineSimple,
  useBook,
  type LoadedBook,
  type LoadedDocument,
} from '../lib/books';
import {
  ALL_EXERCISE_ARCHETYPES,
  DIFFICULTY_LABELS,
  getArchetypeLabel,
  getProblemsSectionTitle,
  resolveExerciseBadge,
  type ExerciseArchetype,
  type ExerciseDifficulty,
} from '../lib/epistemicLabels';
import { useReadingProgress } from '../lib/theme';
import {
  stripInlineMarkup,
  type ExerciseBlock as ExerciseBlockData,
} from '../schema';

interface UnifiedProblemItem {
  id: string;
  docId: string;
  docKind: 'chapter' | 'practice';
  docNumber: string;
  docTitle: string;
  scope: 'chapter' | 'part' | 'book';
  partId?: string;
  number?: number;
  title: string;
  plainTitle: string;
  resolvedArchetype: ExerciseArchetype;
  badgeLabel: string;
  difficulty?: ExerciseDifficulty;
  paperTimeMin?: number;
  sourceChapters: string[];
  hasNumericOracle: boolean;
}

interface PrintSheetState {
  items: BookmarkedPrintItem[];
  mode: ProblemPrintMode;
  eyebrow: string;
  headingTitle: string;
  requestId: number;
}

const LARGE_PRINT_SELECTION_THRESHOLD = 30;

function buildSelectionPrintMeta(
  book: LoadedBook,
  filters: {
    scopeFilter: string;
    archetypeFilter: ExerciseArchetype | 'all';
    difficultyFilter: ExerciseDifficulty | 'all';
    onlyBookmarked: boolean;
  },
): { eyebrow: string; headingTitle: string } {
  const sectionTitle = getProblemsSectionTitle(book.meta.epistemic_mode);
  const eyebrow = `${book.meta.title} · ${sectionTitle}`;
  const parts: string[] = [];

  if (filters.scopeFilter === 'chapters') {
    parts.push('Somente capítulos');
  } else if (filters.scopeFilter === 'practices') {
    parts.push('Somente listas');
  } else if (filters.scopeFilter.startsWith('part:')) {
    const partId = filters.scopeFilter.slice('part:'.length);
    const part = book.meta.parts.find((p) => p.id === partId);
    if (part) {
      parts.push(`${part.number} · ${part.title}`);
    }
  } else if (filters.scopeFilter.startsWith('chapter:')) {
    const chapterId = filters.scopeFilter.slice('chapter:'.length);
    const ch = book.chapters[chapterId];
    if (ch) {
      parts.push(`Cap. ${ch.number} · ${ch.plainTitle}`);
    }
  } else if (filters.scopeFilter.startsWith('doc:')) {
    const docId = filters.scopeFilter.slice('doc:'.length);
    const meta = book.practiceMeta[docId];
    if (meta) {
      parts.push(`${meta.number} · ${meta.plainTitle}`);
    }
  }

  if (filters.archetypeFilter !== 'all') {
    parts.push(
      getArchetypeLabel(filters.archetypeFilter, book.meta.epistemic_mode),
    );
  }

  if (filters.difficultyFilter !== 'all') {
    parts.push(
      `Dificuldade ${filters.difficultyFilter} (${DIFFICULTY_LABELS[filters.difficultyFilter]})`,
    );
  }

  if (filters.onlyBookmarked) {
    return {
      eyebrow,
      headingTitle:
        parts.length > 0
          ? `Caderno de Revisão — Marcados (${parts.join(' · ')})`
          : 'Caderno de Revisão — Marcados para refazer',
    };
  }

  if (parts.length > 0) {
    return {
      eyebrow,
      headingTitle: `Lista Personalizada — ${parts.join(' · ')}`,
    };
  }

  return {
    eyebrow,
    headingTitle: 'Lista Personalizada — Todo o volume',
  };
}

const ALL_DIFFICULTIES: readonly ExerciseDifficulty[] = [1, 2, 3, 4, 5];

function renderDifficultyDots(level: number): string {
  return '●'.repeat(level) + '○'.repeat(Math.max(0, 5 - level));
}

function buildUnifiedProblems(book: LoadedBook): UnifiedProblemItem[] {
  const result: UnifiedProblemItem[] = [];
  const seen = new Set<string>();

  for (const part of book.meta.parts) {
    for (const chapterId of part.chapters) {
      const chapter = book.chapters[chapterId];
      if (!chapter) continue;
      const mode = chapter.epistemicModeOverride ?? book.meta.epistemic_mode;

      for (const block of chapter.blocks) {
        if (block.type !== 'exercise' || block.level === 'guiding') continue;
        const dedupeKey = `${chapter.id}:${block.id}`;
        if (seen.has(dedupeKey)) continue;
        seen.add(dedupeKey);

        const badge = resolveExerciseBadge(
          { archetype: block.archetype, level: block.level },
          mode,
        );
        const resolvedArchetype: ExerciseArchetype =
          badge.key === 'guiding' ? 'apply' : badge.key;

        result.push({
          id: block.id,
          docId: chapter.id,
          docKind: 'chapter',
          docNumber: chapter.number,
          docTitle: chapter.title,
          scope: 'chapter',
          partId: part.id,
          number: block.number,
          title: block.title,
          plainTitle: stripInlineMarkup(block.title),
          resolvedArchetype,
          badgeLabel: badge.label,
          difficulty: block.difficulty,
          paperTimeMin: block.paper_time_min,
          sourceChapters:
            block.source_chapters && block.source_chapters.length > 0
              ? block.source_chapters
              : [chapter.id],
          hasNumericOracle: Boolean(block.numeric_check),
        });
      }
    }
  }

  for (const item of book.practiceProblemIndex ?? []) {
    const dedupeKey = `${item.docId}:${item.id}`;
    if (seen.has(dedupeKey)) continue;
    seen.add(dedupeKey);

    const badge = resolveExerciseBadge(
      { archetype: item.archetype, level: item.level },
      book.meta.epistemic_mode,
    );
    const resolvedArchetype: ExerciseArchetype =
      badge.key === 'guiding' ? 'apply' : badge.key;

    result.push({
      id: item.id,
      docId: item.docId,
      docKind: 'practice',
      docNumber: item.docNumber,
      docTitle: item.docTitle,
      scope: item.scope,
      partId: item.partId,
      number: item.number,
      title: item.title,
      plainTitle: item.plainTitle,
      resolvedArchetype,
      badgeLabel: badge.label,
      difficulty: item.difficulty,
      paperTimeMin: item.paperTimeMin,
      sourceChapters: item.sourceChapters,
      hasNumericOracle: item.hasNumericOracle,
    });
  }

  return result;
}

function formatProblemOrigin(item: UnifiedProblemItem): string {
  const docLabel =
    item.docKind === 'chapter' ? `Cap. ${item.docNumber}` : item.docNumber;
  return item.number !== undefined ? `${docLabel} · Ex. ${item.number}` : docLabel;
}

export function BookProblemsPage() {
  const { slug = '' } = useParams<{ slug: string }>();
  const [searchParams] = useSearchParams();

  const summary = useMemo(() => getBookSummaryBySlug(slug), [slug]);
  const { book, loading, error } = useBook(slug);
  const { readIds } = useReadingProgress(slug);
  const {
    store: bookmarkStore,
    count: bookmarkCount,
    isBookmarked,
    toggle: toggleBookmark,
    remove: removeBookmark,
    exportJson,
    importJson,
  } = useBookBookmarks(slug);

  const [searchOpen, setSearchOpen] = useState(false);
  const [appearanceOpen, setAppearanceOpen] = useState(false);

  const [scopeFilter, setScopeFilter] = useState<string>('all');
  const [archetypeFilter, setArchetypeFilter] = useState<
    ExerciseArchetype | 'all'
  >('all');
  const [difficultyFilter, setDifficultyFilter] = useState<
    ExerciseDifficulty | 'all'
  >('all');
  const [onlyBookmarked, setOnlyBookmarked] = useState<boolean>(
    () => searchParams.get('marcados') === '1',
  );

  const [backupFeedback, setBackupFeedback] = useState<{
    kind: 'ok' | 'error';
    message: string;
  } | null>(null);
  const [printLoading, setPrintLoading] = useState(false);
  const [printError, setPrintError] = useState<string | null>(null);
  const [printSheetState, setPrintSheetState] =
    useState<PrintSheetState | null>(null);
  const importInputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    setScopeFilter('all');
    setArchetypeFilter('all');
    setDifficultyFilter('all');
    setOnlyBookmarked(searchParams.get('marcados') === '1');
    setBackupFeedback(null);
    setPrintError(null);
    setPrintSheetState(null);
  }, [slug, searchParams]);

  const allProblems = useMemo(
    () => (book ? buildUnifiedProblems(book) : []),
    [book],
  );

  const practiceOrder = useMemo(
    () => (book ? getPracticeOrder(book) : []),
    [book],
  );

  const partPractices = useMemo(
    () => practiceOrder.filter((item) => item.scope === 'part'),
    [practiceOrder],
  );

  const bookProblemSets = useMemo(
    () => practiceOrder.filter((item) => item.scope === 'book'),
    [practiceOrder],
  );

  const hasAnyDifficulty = useMemo(
    () => allProblems.some((item) => item.difficulty !== undefined),
    [allProblems],
  );

  const archetypeCounts = useMemo(() => {
    const counts: Record<ExerciseArchetype, number> = {
      apply: 0,
      variation_chain: 0,
      claim_eval: 0,
      construct: 0,
      critique: 0,
      synthesis: 0,
    };
    for (const item of allProblems) {
      counts[item.resolvedArchetype] += 1;
    }
    return counts;
  }, [allProblems]);

  const filteredProblems = useMemo(() => {
    return allProblems.filter((item) => {
      if (onlyBookmarked && !isBookmarked(item.id)) {
        return false;
      }

      if (scopeFilter === 'chapters' && item.docKind !== 'chapter') {
        return false;
      } else if (scopeFilter === 'practices' && item.docKind !== 'practice') {
        return false;
      } else if (scopeFilter.startsWith('part:')) {
        const targetPartId = scopeFilter.slice('part:'.length);
        if (item.partId !== targetPartId) return false;
      } else if (scopeFilter.startsWith('chapter:')) {
        const targetChapterId = scopeFilter.slice('chapter:'.length);
        const matchesDirect = item.docId === targetChapterId;
        const matchesSource = item.sourceChapters.includes(targetChapterId);
        if (!matchesDirect && !matchesSource) return false;
      } else if (scopeFilter.startsWith('doc:')) {
        const targetDocId = scopeFilter.slice('doc:'.length);
        if (item.docId !== targetDocId) return false;
      }

      if (
        archetypeFilter !== 'all' &&
        item.resolvedArchetype !== archetypeFilter
      ) {
        return false;
      }

      if (
        difficultyFilter !== 'all' &&
        item.difficulty !== difficultyFilter
      ) {
        return false;
      }

      return true;
    });
  }, [
    allProblems,
    onlyBookmarked,
    isBookmarked,
    scopeFilter,
    archetypeFilter,
    difficultyFilter,
  ]);

  const hasActiveFilters =
    scopeFilter !== 'all' ||
    archetypeFilter !== 'all' ||
    difficultyFilter !== 'all' ||
    onlyBookmarked;

  // Atualiza <title> da página
  useEffect(() => {
    if (book) {
      const title = getProblemsSectionTitle(book.meta.epistemic_mode);
      document.title = `${title} · ${book.meta.title} — Estante`;
    } else if (summary) {
      const title = getProblemsSectionTitle(summary.meta.epistemic_mode);
      document.title = `${title} · ${summary.meta.title} — Estante`;
    } else if (loading) {
      document.title = 'Carregando caderno de problemas… — Estante';
    } else {
      document.title = 'Livro não encontrado — Estante';
    }
  }, [book, summary, loading]);

  // Atalho Cmd/Ctrl + K
  useEffect(() => {
    if (!book) return;
    const handleKeyDown = (event: KeyboardEvent) => {
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === 'k') {
        event.preventDefault();
        setAppearanceOpen(false);
        setSearchOpen((prev) => !prev);
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [book]);

  // Ciclo seguro de impressão dos problemas marcados: rAF × 2 -> window.print() -> afterprint
  useEffect(() => {
    if (!printSheetState) return undefined;

    const handleAfterPrint = () => {
      setPrintSheetState(null);
    };

    window.addEventListener('afterprint', handleAfterPrint);

    let innerRaf = 0;
    const outerRaf = window.requestAnimationFrame(() => {
      innerRaf = window.requestAnimationFrame(() => {
        window.print();
      });
    });

    return () => {
      window.cancelAnimationFrame(outerRaf);
      if (innerRaf !== 0) {
        window.cancelAnimationFrame(innerRaf);
      }
      window.removeEventListener('afterprint', handleAfterPrint);
    };
  }, [printSheetState]);

  const handlePrintSelection = useCallback(
    async (mode: ProblemPrintMode) => {
      if (!book || filteredProblems.length === 0) return;

      setPrintError(null);
      setPrintLoading(true);
      try {
        const needsPracticeBundle = filteredProblems.some(
          (item) => item.docKind === 'practice',
        );

        const practiceBundle = needsPracticeBundle
          ? await loadBookPractice(book.slug)
          : undefined;

        const resolved: BookmarkedPrintItem[] = [];
        for (const item of filteredProblems) {
          const sourceDoc: LoadedDocument | undefined =
            item.docKind === 'practice'
              ? practiceBundle?.practices[item.docId]
              : (book.chapters[item.docId] ?? book.appendices[item.docId]);
          if (!sourceDoc) continue;

          const exercise = sourceDoc.blocks.find(
            (b): b is ExerciseBlockData =>
              b.type === 'exercise' && b.id === item.id,
          );
          if (!exercise) continue;

          const savedBookmark = bookmarkStore.items[item.id];
          resolved.push({
            exercise,
            sourceDoc,
            note: savedBookmark?.note,
          });
        }

        if (resolved.length === 0) {
          setPrintError(
            'Não foi possível localizar os enunciados dos problemas selecionados neste volume.',
          );
          return;
        }

        const { eyebrow, headingTitle } = buildSelectionPrintMeta(book, {
          scopeFilter,
          archetypeFilter,
          difficultyFilter,
          onlyBookmarked,
        });

        setPrintSheetState((prev) => ({
          items: resolved,
          mode,
          eyebrow,
          headingTitle,
          requestId: (prev?.requestId ?? 0) + 1,
        }));
      } catch (err: unknown) {
        setPrintError(
          err instanceof Error
            ? err.message
            : 'Não foi possível preparar a impressão dos problemas selecionados.',
        );
      } finally {
        setPrintLoading(false);
      }
    },
    [
      book,
      filteredProblems,
      bookmarkStore.items,
      scopeFilter,
      archetypeFilter,
      difficultyFilter,
      onlyBookmarked,
    ],
  );

  const handleExportBookmarks = () => {
    if (!book) return;
    const json = exportJson();
    const blob = new Blob([json], { type: 'application/json;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `estante-marcados-${book.slug}.json`;
    document.body.appendChild(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);
    setBackupFeedback({
      kind: 'ok',
      message: `Marcações exportadas (${bookmarkCount} ${bookmarkCount === 1 ? 'problema' : 'problemas'}).`,
    });
  };

  const handleImportBookmarksFile = async (
    event: ChangeEvent<HTMLInputElement>,
  ) => {
    const file = event.target.files?.[0];
    event.target.value = '';
    if (!file) return;
    try {
      const rawText = await file.text();
      const result = importJson(rawText);
      if (result.ok) {
        setBackupFeedback({
          kind: 'ok',
          message: `Marcações importadas com sucesso (${result.importedCount} ${result.importedCount === 1 ? 'problema' : 'problemas'}).`,
        });
      } else {
        setBackupFeedback({
          kind: 'error',
          message: result.error,
        });
      }
    } catch {
      setBackupFeedback({
        kind: 'error',
        message: 'Não foi possível ler o arquivo selecionado.',
      });
    }
  };

  const resetFilters = () => {
    setScopeFilter('all');
    setArchetypeFilter('all');
    setDifficultyFilter('all');
    setOnlyBookmarked(false);
  };

  if (loading) {
    const pendingScopeStyle = summary
      ? ({
          '--book-accent-light': summary.meta.theme.accent_light,
          '--book-accent-dark': summary.meta.theme.accent_dark,
        } as CSSProperties)
      : undefined;

    return (
      <div className="reader-shell book-scope" style={pendingScopeStyle}>
        <header className="toolbar toolbar--toc problems-header">
          <div className="toolbar-inner">
            <div className="toolbar-start">
              <Link to={`/livros/${slug}`} className="toolbar-link problems-header-back">
                <span className="problems-header-back-arrow" aria-hidden="true">←</span>
                <span className="problems-header-back-label">Sumário</span>
              </Link>
            </div>
            <div className="toolbar-end" />
          </div>
        </header>
        <main id="conteudo-principal" className="problems-page">
          <section className="shelf-empty" role="status" aria-live="polite">
            <p>Carregando caderno de problemas…</p>
          </section>
        </main>
      </div>
    );
  }

  if (error) {
    return (
      <div className="reader-shell">
        <header className="site-header">
          <Link to="/" className="brand">
            <span className="brand-dot" aria-hidden="true" />
            Estante.
          </Link>
        </header>
        <main className="problems-page">
          <section className="shelf-empty" role="alert">
            <h1>Erro ao carregar o volume</h1>
            <p>{error}</p>
            <div
              className="book-actions"
              style={{ justifyContent: 'center', marginTop: '20px' }}
            >
              <button
                type="button"
                className="read-button"
                onClick={() => window.location.reload()}
              >
                Tentar novamente
              </button>
              <Link to="/" className="contents-link">
                Voltar para a Estante
              </Link>
            </div>
          </section>
        </main>
      </div>
    );
  }

  if (!book) {
    return (
      <div className="reader-shell">
        <header className="site-header">
          <Link to="/" className="brand">
            <span className="brand-dot" aria-hidden="true" />
            Estante.
          </Link>
        </header>
        <main className="problems-page">
          <section className="shelf-empty">
            <h1>Volume não encontrado</h1>
            <p>
              Não encontramos nenhum livro com o identificador{' '}
              <code>{slug}</code> na Estante.
            </p>
            <Link to="/" className="read-button">
              Voltar para a Estante
            </Link>
          </section>
        </main>
      </div>
    );
  }

  const problemsTitle = getProblemsSectionTitle(book.meta.epistemic_mode);
  const chapterProblemCount = allProblems.filter(
    (item) => item.docKind === 'chapter',
  ).length;
  const practiceProblemCount = allProblems.length - chapterProblemCount;

  const printSelectionLabel = onlyBookmarked
    ? `Imprimir marcados (${filteredProblems.length})`
    : hasActiveFilters
      ? `Imprimir seleção (${filteredProblems.length})`
      : `Imprimir todos (${filteredProblems.length})`;
  const isLargePrintSelection =
    filteredProblems.length > LARGE_PRINT_SELECTION_THRESHOLD;
  const largeSelectionHint = isLargePrintSelection
    ? `Seleção ampla (${filteredProblems.length} problemas): a impressão pode gerar várias páginas. Filtre por escopo, arquétipo ou dificuldade para uma folha mais curta.`
    : undefined;

  const bookScopeStyle = {
    '--book-accent-light': book.meta.theme.accent_light,
    '--book-accent-dark': book.meta.theme.accent_dark,
  } as CSSProperties;

  return (
    <div
      className={`reader-shell book-scope problems-page-shell${printSheetState ? ' problems-page-shell--printing' : ''}`}
      style={bookScopeStyle}
    >
      <div className="problems-screen-only">
        <a className="skip-link" href="#conteudo-principal">
          Pular para a lista de problemas
        </a>

        <header className="toolbar toolbar--toc problems-header">
          <div className="toolbar-inner">
            <div className="toolbar-start">
              <Link
                to={`/livros/${book.slug}`}
                className="toolbar-link problems-header-back"
                aria-label={`Voltar para o sumário de ${book.meta.title}`}
                title={book.meta.title}
              >
                <span className="problems-header-back-arrow" aria-hidden="true">←</span>
                <span className="problems-header-back-label">{book.meta.title}</span>
              </Link>
            </div>

            <div className="toolbar-end">
              <button
                type="button"
                className="toolbar-btn"
                onClick={() => {
                  setAppearanceOpen(false);
                  setSearchOpen(true);
                }}
                aria-expanded={searchOpen}
                aria-haspopup="dialog"
                aria-label="Buscar neste livro (Command ou Ctrl + K)"
              >
                <svg
                  width="17"
                  height="17"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="2"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  aria-hidden="true"
                >
                  <circle cx="11" cy="11" r="7" />
                  <line x1="20" y1="20" x2="16.2" y2="16.2" />
                </svg>
                <span className="toolbar-label-desktop">Busca</span>
                <kbd className="toolbar-kbd" aria-hidden="true">
                  ⌘K
                </kbd>
              </button>
              <button
                type="button"
                className="toolbar-btn"
                onClick={() => {
                  setSearchOpen(false);
                  setAppearanceOpen(true);
                }}
                aria-expanded={appearanceOpen}
                aria-haspopup="dialog"
                aria-label="Ajustar aparência e tema de leitura"
              >
                <span style={{ fontFamily: 'var(--font-display)', fontWeight: 600 }}>
                  Aa
                </span>
              </button>
            </div>
          </div>
        </header>

        <main id="conteudo-principal" className="problems-page">
          <header className="problems-page-hero">
            <div className="problems-page-hero-text">
              <span className="problems-page-eyebrow">
                {book.meta.title}
                <span aria-hidden="true"> · </span>
                {book.meta.domain}
              </span>
              <h1>{problemsTitle}</h1>
              <p className="problems-page-summary tabular-nums">
                <strong>{allProblems.length}</strong>{' '}
                {allProblems.length === 1 ? 'problema' : 'problemas'} no volume
                {chapterProblemCount > 0 && practiceProblemCount > 0 && (
                  <>
                    {' '}
                    ({chapterProblemCount} nos capítulos e {practiceProblemCount}{' '}
                    em listas)
                  </>
                )}
                {practiceOrder.length > 0 && (
                  <>
                    {' · '}
                    <strong>{practiceOrder.length}</strong>{' '}
                    {practiceOrder.length === 1 ? 'lista dedicada' : 'listas dedicadas'}
                  </>
                )}
                {bookmarkCount > 0 && (
                  <>
                    {' · '}
                    <span className="problems-page-summary-bookmarks">
                      ⚑ {bookmarkCount}{' '}
                      {bookmarkCount === 1
                        ? 'marcado para refazer'
                        : 'marcados para refazer'}
                    </span>
                  </>
                )}
              </p>
            </div>

            <div className="problems-backup-bar">
              <button
                type="button"
                className="problems-backup-btn"
                disabled={bookmarkCount === 0}
                onClick={handleExportBookmarks}
              >
                Exportar marcados (JSON)
              </button>
              <button
                type="button"
                className="problems-backup-btn"
                onClick={() => importInputRef.current?.click()}
              >
                Importar marcados
              </button>
              <input
                ref={importInputRef}
                type="file"
                accept=".json,application/json"
                className="sr-only"
                aria-label="Importar arquivo JSON de problemas marcados"
                onChange={handleImportBookmarksFile}
              />
            </div>

            {backupFeedback && (
              <p
                className={`problems-feedback problems-feedback--${backupFeedback.kind}`}
                role={backupFeedback.kind === 'error' ? 'alert' : 'status'}
                aria-live="polite"
              >
                {backupFeedback.message}
              </p>
            )}
          </header>

          {practiceOrder.length > 0 && (
            <section
              className="problems-sets-section"
              aria-label="Listas de problemas e exames integradores"
            >
              {partPractices.length > 0 && (
                <div className="problems-sets-group">
                  <h2 className="problems-section-heading">Listas por Parte</h2>
                  <div className="problems-sets-grid">
                    {partPractices.map((meta) => {
                      const done = readIds.includes(meta.id);
                      return (
                        <Link
                          key={meta.id}
                          to={`/livros/${book.slug}/${meta.id}`}
                          className={`problems-set-card${done ? ' problems-set-card--done' : ''}`}
                          onMouseEnter={() => prefetchBookPractice(book.slug)}
                          onFocus={() => prefetchBookPractice(book.slug)}
                        >
                          <div className="problems-set-card-top">
                            <span className="problems-set-card-badge">
                              Lista da Parte
                            </span>
                            <span className="problems-set-card-num tabular-nums">
                              {meta.number}
                            </span>
                            {done && (
                              <span className="problems-set-card-done">
                                ✓ Concluída
                              </span>
                            )}
                          </div>
                          <span className="problems-set-card-title">
                            {renderInlineSimple(meta.title)}
                          </span>
                          <span className="problems-set-card-meta tabular-nums">
                            {meta.exerciseCount}{' '}
                            {meta.exerciseCount === 1
                              ? 'problema'
                              : 'problemas'}{' '}
                            · ~{meta.practiceTimeMin ?? 30} min no papel
                          </span>
                          {meta.summary && (
                            <p className="problems-set-card-summary">
                              {renderInlineSimple(meta.summary)}
                            </p>
                          )}
                        </Link>
                      );
                    })}
                  </div>
                </div>
              )}

              {bookProblemSets.length > 0 && (
                <div className="problems-sets-group">
                  <h2 className="problems-section-heading">
                    Exames &amp; Listas Integradoras
                  </h2>
                  <div className="problems-sets-grid">
                    {bookProblemSets.map((meta) => {
                      const done = readIds.includes(meta.id);
                      return (
                        <Link
                          key={meta.id}
                          to={`/livros/${book.slug}/${meta.id}`}
                          className={`problems-set-card problems-set-card--book${done ? ' problems-set-card--done' : ''}`}
                          onMouseEnter={() => prefetchBookPractice(book.slug)}
                          onFocus={() => prefetchBookPractice(book.slug)}
                        >
                          <div className="problems-set-card-top">
                            <span className="problems-set-card-badge problems-set-card-badge--book">
                              Lista Integradora
                            </span>
                            <span className="problems-set-card-num tabular-nums">
                              {meta.number}
                            </span>
                            {done && (
                              <span className="problems-set-card-done">
                                ✓ Concluída
                              </span>
                            )}
                          </div>
                          <span className="problems-set-card-title">
                            {renderInlineSimple(meta.title)}
                          </span>
                          <span className="problems-set-card-meta tabular-nums">
                            {meta.exerciseCount}{' '}
                            {meta.exerciseCount === 1
                              ? 'problema'
                              : 'problemas'}{' '}
                            · ~{meta.practiceTimeMin ?? 45} min no papel
                          </span>
                          {meta.summary && (
                            <p className="problems-set-card-summary">
                              {renderInlineSimple(meta.summary)}
                            </p>
                          )}
                        </Link>
                      );
                    })}
                  </div>
                </div>
              )}
            </section>
          )}

          <section
            className="problems-explorer"
            aria-label="Explorador de problemas do volume"
          >
            <div className="problems-explorer-header">
              <h2 className="problems-section-heading">
                Todos os problemas do volume
              </h2>
              <span className="problems-explorer-count tabular-nums">
                {filteredProblems.length} de {allProblems.length}
              </span>
            </div>

            <div className="problems-filters">
              <div className="problems-filter-row problems-filter-row--top">
                <div className="problems-scope-control">
                  <label
                    htmlFor="problems-scope-select"
                    className="problems-filter-label"
                  >
                    Escopo
                  </label>
                  <select
                    id="problems-scope-select"
                    className="problems-scope-select"
                    value={scopeFilter}
                    onChange={(event) => setScopeFilter(event.target.value)}
                  >
                    <option value="all">
                      Todo o volume ({allProblems.length})
                    </option>
                    {chapterProblemCount > 0 && practiceProblemCount > 0 && (
                      <>
                        <option value="chapters">
                          Somente capítulos ({chapterProblemCount})
                        </option>
                        <option value="practices">
                          Somente listas ({practiceProblemCount})
                        </option>
                      </>
                    )}
                    {book.meta.parts.length > 1 && (
                      <optgroup label="Partes">
                        {book.meta.parts.map((part) => (
                          <option key={part.id} value={`part:${part.id}`}>
                            {part.number} · {part.title}
                          </option>
                        ))}
                      </optgroup>
                    )}
                    <optgroup label="Capítulos">
                      {book.meta.parts.flatMap((part) =>
                        part.chapters.map((chapterId) => {
                          const ch = book.chapters[chapterId];
                          if (!ch) return null;
                          return (
                            <option
                              key={ch.id}
                              value={`chapter:${ch.id}`}
                            >
                              Cap. {ch.number} · {ch.plainTitle}
                            </option>
                          );
                        }),
                      )}
                    </optgroup>
                    {bookProblemSets.length > 0 && (
                      <optgroup label="Listas Integradoras">
                        {bookProblemSets.map((meta) => (
                          <option key={meta.id} value={`doc:${meta.id}`}>
                            {meta.number} · {meta.plainTitle}
                          </option>
                        ))}
                      </optgroup>
                    )}
                  </select>
                </div>

                <div className="problems-bookmarks-controls">
                  <button
                    type="button"
                    className={`problems-bookmark-filter-btn${onlyBookmarked ? ' is-active' : ''}`}
                    aria-pressed={onlyBookmarked}
                    onClick={() => setOnlyBookmarked((prev) => !prev)}
                  >
                    <span aria-hidden="true">⚑</span>
                    <span>
                      Marcados para refazer ({bookmarkCount})
                    </span>
                  </button>

                  {filteredProblems.length > 0 && (
                    <div
                      className="problems-print-group"
                      role="group"
                      aria-label={printSelectionLabel}
                      title={largeSelectionHint}
                    >
                      <span className="problems-print-label tabular-nums">
                        {printLoading
                          ? 'Preparando impressão…'
                          : printSelectionLabel}
                      </span>
                      <button
                        type="button"
                        className="problems-print-btn"
                        disabled={printLoading}
                        title={largeSelectionHint}
                        onClick={() => void handlePrintSelection('prompts')}
                      >
                        Só enunciados
                      </button>
                      <button
                        type="button"
                        className="problems-print-btn"
                        disabled={printLoading}
                        title={largeSelectionHint}
                        onClick={() =>
                          void handlePrintSelection('prompts_hints')
                        }
                      >
                        + Dicas
                      </button>
                      <button
                        type="button"
                        className="problems-print-btn"
                        disabled={printLoading}
                        title={largeSelectionHint}
                        onClick={() => void handlePrintSelection('full')}
                      >
                        + Gabarito separado
                      </button>
                    </div>
                  )}
                </div>
              </div>

              {isLargePrintSelection && (
                <p className="problems-print-notice">
                  Seleção com {filteredProblems.length} problemas: a impressão
                  pode gerar várias páginas — filtre por escopo, arquétipo ou
                  dificuldade para montar uma folha mais enxuta.
                </p>
              )}

              {printError && (
                <p
                  className="problems-feedback problems-feedback--error"
                  role="alert"
                >
                  {printError}
                </p>
              )}

              <div
                className="problems-filter-row problems-filter-chips"
                role="group"
                aria-label="Filtrar por arquétipo"
              >
                <span className="problems-filter-label">Arquétipo</span>
                <button
                  type="button"
                  className={`problems-chip${archetypeFilter === 'all' ? ' is-active' : ''}`}
                  aria-pressed={archetypeFilter === 'all'}
                  onClick={() => setArchetypeFilter('all')}
                >
                  Todos
                </button>
                {ALL_EXERCISE_ARCHETYPES.map((arch) => {
                  const count = archetypeCounts[arch];
                  const active = archetypeFilter === arch;
                  return (
                    <button
                      key={arch}
                      type="button"
                      className={`problems-chip${active ? ' is-active' : ''}`}
                      aria-pressed={active}
                      disabled={count === 0 && !active}
                      onClick={() =>
                        setArchetypeFilter(active ? 'all' : arch)
                      }
                    >
                      <span>
                        {getArchetypeLabel(arch, book.meta.epistemic_mode)}
                      </span>
                      <span className="problems-chip-count tabular-nums">
                        {count}
                      </span>
                    </button>
                  );
                })}
              </div>

              {hasAnyDifficulty && (
                <div
                  className="problems-filter-row problems-filter-difficulty"
                  role="group"
                  aria-label="Filtrar por dificuldade"
                >
                  <span className="problems-filter-label">Dificuldade</span>
                  <button
                    type="button"
                    className={`problems-chip${difficultyFilter === 'all' ? ' is-active' : ''}`}
                    aria-pressed={difficultyFilter === 'all'}
                    onClick={() => setDifficultyFilter('all')}
                  >
                    Todas
                  </button>
                  {ALL_DIFFICULTIES.map((diff) => {
                    const active = difficultyFilter === diff;
                    return (
                      <button
                        key={diff}
                        type="button"
                        className={`problems-chip${active ? ' is-active' : ''}`}
                        aria-pressed={active}
                        onClick={() =>
                          setDifficultyFilter(active ? 'all' : diff)
                        }
                      >
                        <span
                          className="exercise-difficulty-dots"
                          aria-hidden="true"
                        >
                          {renderDifficultyDots(diff)}
                        </span>
                        <span>{DIFFICULTY_LABELS[diff]}</span>
                      </button>
                    );
                  })}
                </div>
              )}
            </div>

            {filteredProblems.length === 0 ? (
              <div className="problems-empty" role="status">
                <p>
                  {onlyBookmarked && bookmarkCount === 0
                    ? 'Você ainda não marcou nenhum problema para refazer neste volume. Use o botão ⚑ em qualquer exercício para montar sua lista pessoal.'
                    : 'Nenhum problema corresponde aos filtros selecionados.'}
                </p>
                {hasActiveFilters && (
                  <button
                    type="button"
                    className="problems-clear-btn"
                    onClick={resetFilters}
                  >
                    Limpar filtros
                  </button>
                )}
              </div>
            ) : (
              <ol className="problems-list">
                {filteredProblems.map((item) => {
                  const bookmarked = isBookmarked(item.id);
                  const savedBookmark = bookmarked
                    ? bookmarkStore.items[item.id]
                    : undefined;

                  return (
                    <li
                      key={`${item.docId}:${item.id}`}
                      className={`problem-row${bookmarked ? ' problem-row--bookmarked' : ''}`}
                    >
                      <div className="problem-row-main">
                        <Link
                          to={`/livros/${book.slug}/${item.docId}#${item.id}`}
                          className="problem-row-link"
                          onMouseEnter={() => {
                            if (item.docKind === 'practice') {
                              prefetchBookPractice(book.slug);
                            }
                          }}
                          onFocus={() => {
                            if (item.docKind === 'practice') {
                              prefetchBookPractice(book.slug);
                            }
                          }}
                        >
                          <div className="problem-row-top">
                            <span className="problem-row-origin tabular-nums">
                              {formatProblemOrigin(item)}
                            </span>
                            <span
                              className={`exercise-archetype exercise-archetype--${item.resolvedArchetype}`}
                              data-archetype={item.resolvedArchetype}
                            >
                              {item.badgeLabel}
                            </span>
                            {item.difficulty && (
                              <span
                                className={`exercise-difficulty exercise-difficulty--${item.difficulty}`}
                                title={`Dificuldade ${item.difficulty} de 5 — ${DIFFICULTY_LABELS[item.difficulty]}`}
                                aria-label={`Dificuldade ${item.difficulty} de 5: ${DIFFICULTY_LABELS[item.difficulty]}`}
                              >
                                <span
                                  className="exercise-difficulty-dots"
                                  aria-hidden="true"
                                >
                                  {renderDifficultyDots(item.difficulty)}
                                </span>
                              </span>
                            )}
                            {item.paperTimeMin !== undefined && (
                              <span className="problem-row-time tabular-nums">
                                ~{item.paperTimeMin} min
                              </span>
                            )}
                            {item.hasNumericOracle && (
                              <span className="problem-row-oracle">
                                Oráculo numérico
                              </span>
                            )}
                          </div>
                          <span className="problem-row-title">
                            {renderInlineSimple(item.title)}
                          </span>
                        </Link>

                        <button
                          type="button"
                          className={`problem-row-bookmark-btn${bookmarked ? ' is-bookmarked' : ''}`}
                          aria-pressed={bookmarked}
                          aria-label={
                            bookmarked
                              ? `Remover “${item.plainTitle}” dos marcados para refazer`
                              : `Marcar “${item.plainTitle}” para refazer`
                          }
                          title={
                            bookmarked
                              ? 'Remover dos marcados'
                              : 'Marcar para refazer'
                          }
                          onClick={() =>
                            toggleBookmark({
                              itemId: item.id,
                              docId: item.docId,
                            })
                          }
                        >
                          <span aria-hidden="true">⚑</span>
                        </button>
                      </div>

                      {bookmarked && (savedBookmark?.note || onlyBookmarked) && (
                        <div className="problem-row-bookmark-meta">
                          {savedBookmark?.note && (
                            <p className="problem-row-note">
                              <span className="problem-row-note-label">
                                Nota pessoal:
                              </span>{' '}
                              {savedBookmark.note}
                            </p>
                          )}
                          {onlyBookmarked && (
                            <button
                              type="button"
                              className="problem-row-remove-btn"
                              onClick={() => removeBookmark(item.id)}
                            >
                              Remover dos marcados
                            </button>
                          )}
                        </div>
                      )}
                    </li>
                  );
                })}
              </ol>
            )}
          </section>
        </main>

        <SearchDialog
          open={searchOpen}
          onClose={() => setSearchOpen(false)}
          book={book}
        />
        <AppearanceDialog
          open={appearanceOpen}
          onClose={() => setAppearanceOpen(false)}
        />
      </div>

      {printSheetState && (
        <BookmarkedPrintSheet
          book={book}
          items={printSheetState.items}
          mode={printSheetState.mode}
          eyebrow={printSheetState.eyebrow}
          headingTitle={printSheetState.headingTitle}
        />
      )}
    </div>
  );
}

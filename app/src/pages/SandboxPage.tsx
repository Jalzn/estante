import {
  Component,
  type CSSProperties,
  type ReactNode,
  useEffect,
  useMemo,
  useState,
} from 'react';
import { Link, useParams } from 'react-router-dom';
import { widgetRegistry } from '../widgets/registry';
import { isWidgetDefinition, type WidgetDefinition } from '../widgets/types';

type SandboxTheme = 'light' | 'sepia' | 'dark';
type ViewportMode = 'desktop' | 'mobile';

interface DiscoveredWidget {
  definition: WidgetDefinition<any>;
  sourcePath: string;
  isRegistered: boolean;
}

const THEME_TOKENS: Record<SandboxTheme, Record<string, string>> = {
  light: {
    '--paper': '#f4f2eb',
    '--surface': '#ebe7dc',
    '--ink': '#253b32',
    '--muted': '#576156',
    '--line': '#d7d9cb',
    '--border-strong': '#737c70',
    '--focus-ring': '#214c42',
    '--accent': '#214c42',
    '--accent-soft': '#e2ece7',
    '--warn': '#9e4d34',
    '--ok': '#1e6647',
  },
  sepia: {
    '--paper': '#f2e7d3',
    '--surface': '#e8dac1',
    '--ink': '#2f261c',
    '--muted': '#5d4e3c',
    '--line': '#d9c9ad',
    '--border-strong': '#796852',
    '--focus-ring': '#214c42',
    '--accent': '#214c42',
    '--accent-soft': '#e2dcc9',
    '--warn': '#96452c',
    '--ok': '#1d5e41',
  },
  dark: {
    '--paper': '#181d1b',
    '--surface': '#222926',
    '--ink': '#ebe8df',
    '--muted': '#a6afa6',
    '--line': '#323b37',
    '--border-strong': '#6f7c76',
    '--focus-ring': '#8ec3b0',
    '--accent': '#8ec3b0',
    '--accent-soft': '#243832',
    '--warn': '#e59275',
    '--ok': '#74cba2',
  },
};

const KIND_LABELS: Record<WidgetDefinition<any>['kind'], string> = {
  interactive_lab: 'Laboratório interativo',
  diagram: 'Diagrama React',
  animation: 'Animação controlada',
};

const rawWidgetModules = import.meta.glob<Record<string, unknown>>('../widgets/**/*.tsx', {
  eager: true,
});

function discoverWidgets(): DiscoveredWidget[] {
  const seen = new Set<string>();
  const discovered: DiscoveredWidget[] = [];

  for (const [sourcePath, mod] of Object.entries(rawWidgetModules)) {
    const candidates: unknown[] = [];
    if (mod && typeof mod === 'object') {
      if ('default' in mod) {
        candidates.push(mod.default);
      }
      for (const [exportKey, exportVal] of Object.entries(mod)) {
        if (exportKey !== 'default') {
          candidates.push(exportVal);
        }
      }
    }

    for (const candidate of candidates) {
      if (!isWidgetDefinition(candidate)) {
        continue;
      }
      const compositeKey = `${candidate.bookSlug}/${candidate.id}`;
      if (seen.has(compositeKey)) {
        continue;
      }
      seen.add(compositeKey);
      discovered.push({
        definition: candidate,
        sourcePath,
        isRegistered: Boolean(widgetRegistry[candidate.id]),
      });
    }
  }

  return discovered.sort((a, b) => {
    const bySlug = a.definition.bookSlug.localeCompare(b.definition.bookSlug);
    return bySlug !== 0 ? bySlug : a.definition.id.localeCompare(b.definition.id);
  });
}

interface BoundaryProps {
  resetKey: string;
  children: ReactNode;
}

interface BoundaryState {
  error: Error | null;
}

class WidgetErrorBoundary extends Component<BoundaryProps, BoundaryState> {
  state: BoundaryState = { error: null };

  static getDerivedStateFromError(error: Error): BoundaryState {
    return { error };
  }

  componentDidCatch(): void {
    // Erro capturado e exibido na interface do Sandbox
  }

  componentDidUpdate(prevProps: BoundaryProps): void {
    if (prevProps.resetKey !== this.props.resetKey && this.state.error) {
      this.setState({ error: null });
    }
  }

  render(): ReactNode {
    if (this.state.error) {
      return (
        <div
          role="alert"
          style={{
            padding: '1rem',
            borderRadius: '8px',
            border: '1px solid var(--warn)',
            background: 'var(--surface)',
            color: 'var(--ink)',
          }}
        >
          <strong style={{ color: 'var(--warn)' }}>Erro em tempo de execução no widget:</strong>
          <pre
            style={{
              margin: '0.5rem 0 0',
              whiteSpace: 'pre-wrap',
              fontFamily: "'IBM Plex Mono', monospace",
              fontSize: '0.82rem',
            }}
          >
            {this.state.error.message}
          </pre>
        </div>
      );
    }
    return this.props.children;
  }
}

export function SandboxPage() {
  const { slug, widgetId } = useParams<{ slug?: string; widgetId?: string }>();
  const discovered = useMemo(() => discoverWidgets(), []);

  const [theme, setTheme] = useState<SandboxTheme>('light');
  const [viewport, setViewport] = useState<ViewportMode>('desktop');
  const [simulatedStep, setSimulatedStep] = useState<number | undefined>(undefined);

  const selectedEntry = useMemo(() => {
    if (!slug || !widgetId) {
      return undefined;
    }
    return discovered.find(
      (entry) => entry.definition.bookSlug === slug && entry.definition.id === widgetId,
    );
  }, [discovered, slug, widgetId]);

  const [propsJson, setPropsJson] = useState<string>('');
  const [lastValidProps, setLastValidProps] = useState<Record<string, unknown>>({});

  useEffect(() => {
    if (!selectedEntry) {
      setPropsJson('');
      setLastValidProps({});
      setSimulatedStep(undefined);
      return;
    }
    const defaults = selectedEntry.definition.defaultProps as Record<string, unknown>;
    setPropsJson(JSON.stringify(defaults, null, 2));
    setLastValidProps(defaults);
    setSimulatedStep(undefined);
  }, [selectedEntry]);

  const validation = useMemo(() => {
    if (!selectedEntry) {
      return { ok: true as const, parsedProps: {} as Record<string, unknown>, errors: [] as string[] };
    }
    let jsonObj: unknown;
    try {
      jsonObj = JSON.parse(propsJson);
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'JSON inválido.';
      return {
        ok: false as const,
        parsedProps: lastValidProps,
        errors: [`Erro de sintaxe JSON: ${msg}`],
      };
    }

    const result = selectedEntry.definition.propsSchema.safeParse(jsonObj);
    if (!result.success) {
      const errors = result.error.issues.map((issue) => {
        const path = issue.path.length > 0 ? issue.path.join('.') : '(raiz)';
        return `${path}: ${issue.message}`;
      });
      return {
        ok: false as const,
        parsedProps: lastValidProps,
        errors,
      };
    }

    return {
      ok: true as const,
      parsedProps: result.data as Record<string, unknown>,
      errors: [] as string[],
    };
  }, [selectedEntry, propsJson, lastValidProps]);

  useEffect(() => {
    if (validation.ok && selectedEntry) {
      setLastValidProps(validation.parsedProps);
    }
  }, [validation.ok, validation.parsedProps, selectedEntry]);

  const groupedByBook = useMemo(() => {
    const groups = new Map<string, DiscoveredWidget[]>();
    for (const item of discovered) {
      const key = item.definition.bookSlug;
      const list = groups.get(key) ?? [];
      list.push(item);
      groups.set(key, list);
    }
    return Array.from(groups.entries());
  }, [discovered]);

  const previewThemeStyle = THEME_TOKENS[theme] as CSSProperties;

  const renderedProps = useMemo(() => {
    const base = validation.ok ? validation.parsedProps : lastValidProps;
    if (selectedEntry?.definition.kind === 'animation' && simulatedStep !== undefined) {
      return { ...base, activeStepIndex: simulatedStep };
    }
    return base;
  }, [validation.ok, validation.parsedProps, lastValidProps, selectedEntry, simulatedStep]);

  const handleResetProps = () => {
    if (!selectedEntry) {
      return;
    }
    setPropsJson(JSON.stringify(selectedEntry.definition.defaultProps, null, 2));
    setSimulatedStep(undefined);
  };

  const handleFormatJson = () => {
    try {
      const parsed = JSON.parse(propsJson);
      setPropsJson(JSON.stringify(parsed, null, 2));
    } catch {
      // Mantém texto original quando houver erro de sintaxe
    }
  };

  const WidgetComponent = selectedEntry?.definition.Component;

  return (
    <div
      className="sbx-shell"
      data-theme={theme}
      style={{
        ...previewThemeStyle,
        minHeight: '100vh',
        background: 'var(--paper)',
        color: 'var(--ink)',
        fontFamily: "'DM Sans', system-ui, -apple-system, sans-serif",
      }}
    >
      <style>{`
        .sbx-shell {
          box-sizing: border-box;
        }
        .sbx-shell *, .sbx-shell *::before, .sbx-shell *::after {
          box-sizing: border-box;
        }
        .sbx-topbar {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 0.75rem;
          padding: 0.9rem 1.25rem;
          background: var(--surface);
          border-bottom: 1px solid var(--line);
        }
        .sbx-brand {
          display: flex;
          align-items: center;
          gap: 0.65rem;
          flex-wrap: wrap;
        }
        .sbx-brand-title {
          font-family: 'Lora', 'Source Serif 4', Georgia, serif;
          font-size: 1.15rem;
          font-weight: 700;
          color: var(--ink);
          text-decoration: none;
        }
        .sbx-pill {
          font-family: 'IBM Plex Mono', ui-monospace, monospace;
          font-size: 0.74rem;
          padding: 0.18rem 0.5rem;
          border-radius: 999px;
          background: var(--accent-soft);
          color: var(--accent);
          border: 1px solid var(--accent);
        }
        .sbx-controls-bar {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          gap: 0.6rem;
        }
        .sbx-seg {
          display: inline-flex;
          border: 1px solid var(--border-strong);
          border-radius: 7px;
          overflow: hidden;
          background: var(--paper);
        }
        .sbx-seg-btn {
          min-height: 36px;
          padding: 0.3rem 0.7rem;
          border: none;
          border-right: 1px solid var(--line);
          background: transparent;
          color: var(--ink);
          font-size: 0.82rem;
          font-weight: 600;
          cursor: pointer;
        }
        .sbx-seg-btn:last-child {
          border-right: none;
        }
        .sbx-seg-btn[aria-pressed="true"] {
          background: var(--accent);
          color: var(--paper);
        }
        .sbx-seg-btn:focus-visible,
        .sbx-action-btn:focus-visible,
        .sbx-link:focus-visible,
        .sbx-textarea:focus-visible {
          outline: 2px solid var(--focus-ring);
          outline-offset: 2px;
        }
        .sbx-main {
          max-width: 1200px;
          margin: 0 auto;
          padding: 1.25rem;
        }
        .sbx-grid {
          display: grid;
          grid-template-columns: repeat(auto-fill, minmax(290px, 1fr));
          gap: 1rem;
          margin-top: 0.75rem;
        }
        .sbx-card {
          background: var(--surface);
          border: 1px solid var(--line);
          border-radius: 10px;
          padding: 1rem;
          display: flex;
          flex-direction: column;
          gap: 0.5rem;
        }
        .sbx-card-meta {
          display: flex;
          flex-wrap: wrap;
          gap: 0.4rem;
          align-items: center;
        }
        .sbx-badge-ok {
          font-size: 0.72rem;
          font-weight: 600;
          color: var(--ok);
          border: 1px solid var(--ok);
          padding: 0.1rem 0.45rem;
          border-radius: 999px;
        }
        .sbx-badge-warn {
          font-size: 0.72rem;
          font-weight: 600;
          color: var(--warn);
          border: 1px solid var(--warn);
          padding: 0.1rem 0.45rem;
          border-radius: 999px;
        }
        .sbx-link {
          color: var(--accent);
          font-weight: 600;
          text-decoration: underline;
          text-underline-offset: 2px;
        }
        .sbx-detail-layout {
          display: grid;
          grid-template-columns: minmax(0, 1.45fr) minmax(280px, 0.85fr);
          gap: 1.25rem;
          align-items: start;
        }
        @media (max-width: 900px) {
          .sbx-detail-layout {
            grid-template-columns: 1fr;
          }
        }
        .sbx-stage-outer {
          background: var(--surface);
          border: 1px solid var(--line);
          border-radius: 10px;
          padding: 1rem;
          overflow-x: auto;
        }
        .sbx-viewport-frame {
          margin: 0 auto;
          background: var(--paper);
          color: var(--ink);
          border-radius: 10px;
          transition: width 180ms ease;
        }
        .sbx-viewport-frame[data-mode="desktop"] {
          width: 100%;
          max-width: 740px;
        }
        .sbx-viewport-frame[data-mode="mobile"] {
          width: 390px;
          max-width: 100%;
          padding: 0.75rem;
          border: 2px dashed var(--border-strong);
        }
        .sbx-editor-card {
          background: var(--surface);
          border: 1px solid var(--line);
          border-radius: 10px;
          padding: 1rem;
          display: flex;
          flex-direction: column;
          gap: 0.65rem;
        }
        .sbx-textarea {
          width: 100%;
          min-height: 240px;
          padding: 0.75rem;
          border-radius: 8px;
          border: 1px solid var(--border-strong);
          background: var(--paper);
          color: var(--ink);
          font-family: 'IBM Plex Mono', ui-monospace, monospace;
          font-size: 0.82rem;
          line-height: 1.5;
          resize: vertical;
        }
        .sbx-action-btn {
          min-height: 36px;
          padding: 0.35rem 0.75rem;
          border-radius: 6px;
          border: 1px solid var(--border-strong);
          background: var(--paper);
          color: var(--ink);
          font-size: 0.82rem;
          font-weight: 600;
          cursor: pointer;
        }
        .sbx-action-btn:hover {
          background: var(--accent-soft);
          border-color: var(--accent);
        }
        .sbx-error-list {
          margin: 0;
          padding: 0.65rem 0.85rem 0.65rem 1.4rem;
          border-radius: 8px;
          border: 1px solid var(--warn);
          background: var(--paper);
          color: var(--warn);
          font-size: 0.82rem;
          line-height: 1.45;
        }
        .sbx-ok-banner {
          padding: 0.5rem 0.75rem;
          border-radius: 8px;
          border: 1px solid var(--ok);
          background: var(--paper);
          color: var(--ok);
          font-size: 0.82rem;
          font-weight: 600;
        }
      `}</style>

      <header className="sbx-topbar">
        <div className="sbx-brand">
          <Link to="/sandbox" className="sbx-brand-title">
            Sandbox de Widgets
          </Link>
          <span className="sbx-pill">DEV ONLY</span>
          <Link to="/" className="sbx-link" style={{ fontSize: '0.85rem' }}>
            Voltar à Estante
          </Link>
        </div>

        <div className="sbx-controls-bar">
          <div className="sbx-seg" role="group" aria-label="Selecionar tema de leitura">
            {(['light', 'sepia', 'dark'] as const).map((t) => (
              <button
                key={t}
                type="button"
                className="sbx-seg-btn"
                aria-pressed={theme === t}
                onClick={() => setTheme(t)}
              >
                {t === 'light' ? 'Claro' : t === 'sepia' ? 'Sépia' : 'Escuro'}
              </button>
            ))}
          </div>

          {selectedEntry && (
            <div className="sbx-seg" role="group" aria-label="Selecionar largura da viewport">
              <button
                type="button"
                className="sbx-seg-btn"
                aria-pressed={viewport === 'desktop'}
                onClick={() => setViewport('desktop')}
              >
                Desktop
              </button>
              <button
                type="button"
                className="sbx-seg-btn"
                aria-pressed={viewport === 'mobile'}
                onClick={() => setViewport('mobile')}
              >
                Mobile 390px
              </button>
            </div>
          )}
        </div>
      </header>

      <main className="sbx-main">
        {!slug || !widgetId ? (
          <section>
            <h1
              style={{
                fontFamily: "'Lora', 'Source Serif 4', Georgia, serif",
                fontSize: '1.6rem',
                margin: '0 0 0.4rem',
              }}
            >
              Widgets descobertos automaticamente ({discovered.length})
            </h1>
            <p style={{ color: 'var(--muted)', margin: '0 0 1.25rem', maxWidth: '72ch' }}>
              Todos os arquivos em <code>app/src/widgets/**/*.tsx</code> que exportam um{' '}
              <code>WidgetDefinition</code> aparecem aqui automaticamente, mesmo antes de serem
              adicionados ao <code>registry.ts</code>.
            </p>

            {groupedByBook.length === 0 ? (
              <div className="sbx-card">
                Nenhum widget descoberto em <code>app/src/widgets/**/*.tsx</code>.
              </div>
            ) : (
              groupedByBook.map(([bookSlug, entries]) => (
                <div key={bookSlug} style={{ marginBottom: '1.75rem' }}>
                  <h2
                    style={{
                      fontSize: '1.05rem',
                      fontFamily: "'IBM Plex Mono', monospace",
                      margin: '0 0 0.5rem',
                      color: 'var(--muted)',
                    }}
                  >
                    Livro: {bookSlug}
                  </h2>
                  <div className="sbx-grid">
                    {entries.map((entry) => (
                      <article key={entry.definition.id} className="sbx-card">
                        <div className="sbx-card-meta">
                          <span className="sbx-pill">{KIND_LABELS[entry.definition.kind]}</span>
                          {entry.isRegistered ? (
                            <span className="sbx-badge-ok">Registrado</span>
                          ) : (
                            <span className="sbx-badge-warn">Descoberta automática</span>
                          )}
                        </div>
                        <h3 style={{ margin: '0.15rem 0', fontSize: '1.05rem' }}>
                          {entry.definition.title}
                        </h3>
                        <div
                          style={{
                            fontFamily: "'IBM Plex Mono', monospace",
                            fontSize: '0.78rem',
                            color: 'var(--muted)',
                          }}
                        >
                          id: {entry.definition.id}
                        </div>
                        <div style={{ marginTop: 'auto', paddingTop: '0.4rem' }}>
                          <Link
                            to={`/sandbox/${entry.definition.bookSlug}/${entry.definition.id}`}
                            className="sbx-link"
                          >
                            Abrir no Sandbox →
                          </Link>
                        </div>
                      </article>
                    ))}
                  </div>
                </div>
              ))
            )}
          </section>
        ) : !selectedEntry ? (
          <section className="sbx-card">
            <h1 style={{ margin: 0, fontSize: '1.35rem' }}>Widget não encontrado</h1>
            <p style={{ margin: '0.4rem 0', color: 'var(--muted)' }}>
              Não foi possível localizar <code>{slug}/{widgetId}</code> entre os widgets descobertos.
            </p>
            <div>
              <Link to="/sandbox" className="sbx-link">
                Ver índice completo do Sandbox
              </Link>
            </div>
          </section>
        ) : (
          <section>
            <div
              style={{
                display: 'flex',
                flexWrap: 'wrap',
                justifyContent: 'space-between',
                alignItems: 'baseline',
                gap: '0.6rem',
                marginBottom: '1rem',
              }}
            >
              <div>
                <div style={{ fontSize: '0.82rem', color: 'var(--muted)', marginBottom: '0.2rem' }}>
                  <Link to="/sandbox" className="sbx-link">
                    Sandbox
                  </Link>{' '}
                  / <code>{selectedEntry.definition.bookSlug}</code> /{' '}
                  <code>{selectedEntry.definition.id}</code>
                </div>
                <h1
                  style={{
                    fontFamily: "'Lora', 'Source Serif 4', Georgia, serif",
                    fontSize: '1.45rem',
                    margin: 0,
                  }}
                >
                  {selectedEntry.definition.title}
                </h1>
              </div>

              <div className="sbx-card-meta">
                <span className="sbx-pill">{KIND_LABELS[selectedEntry.definition.kind]}</span>
                {selectedEntry.isRegistered ? (
                  <span className="sbx-badge-ok">Registrado em registry.ts</span>
                ) : (
                  <span className="sbx-badge-warn">Ainda não registrado em registry.ts</span>
                )}
              </div>
            </div>

            <div className="sbx-detail-layout">
              <div className="sbx-stage-outer">
                <div
                  style={{
                    display: 'flex',
                    flexWrap: 'wrap',
                    justifyContent: 'space-between',
                    alignItems: 'center',
                    gap: '0.5rem',
                    marginBottom: '0.75rem',
                    fontSize: '0.8rem',
                    color: 'var(--muted)',
                  }}
                >
                  <span>
                    Pré-visualização ({theme === 'light' ? 'Claro' : theme === 'sepia' ? 'Sépia' : 'Escuro'} ·{' '}
                    {viewport === 'desktop' ? 'Desktop' : 'Mobile 390px'})
                  </span>
                  {selectedEntry.definition.kind === 'animation' && (
                    <div style={{ display: 'flex', alignItems: 'center', gap: '0.35rem', flexWrap: 'wrap' }}>
                      <span>Etapa (activeStepIndex):</span>
                      {[undefined, 0, 1, 2, 3].map((step) => (
                        <button
                          key={String(step)}
                          type="button"
                          className="sbx-action-btn"
                          style={
                            simulatedStep === step
                              ? {
                                  background: 'var(--accent)',
                                  color: 'var(--paper)',
                                  borderColor: 'var(--accent)',
                                }
                              : undefined
                          }
                          onClick={() => setSimulatedStep(step)}
                        >
                          {step === undefined ? 'Livre' : `#${step}`}
                        </button>
                      ))}
                    </div>
                  )}
                </div>

                <div
                  className="sbx-viewport-frame"
                  data-theme={theme}
                  data-mode={viewport}
                  style={previewThemeStyle}
                >
                  <WidgetErrorBoundary resetKey={`${selectedEntry.definition.id}:${propsJson}`}>
                    {WidgetComponent ? <WidgetComponent {...renderedProps} /> : null}
                  </WidgetErrorBoundary>
                </div>
              </div>

              <aside className="sbx-editor-card">
                <div
                  style={{
                    display: 'flex',
                    justifyContent: 'space-between',
                    alignItems: 'center',
                    gap: '0.5rem',
                    flexWrap: 'wrap',
                  }}
                >
                  <label htmlFor="sbx-props-json" style={{ fontWeight: 700, fontSize: '0.92rem' }}>
                    Editor de props (JSON + Zod)
                  </label>
                  <div style={{ display: 'flex', gap: '0.4rem' }}>
                    <button type="button" className="sbx-action-btn" onClick={handleFormatJson}>
                      Formatar
                    </button>
                    <button type="button" className="sbx-action-btn" onClick={handleResetProps}>
                      Restaurar padrão
                    </button>
                  </div>
                </div>

                <textarea
                  id="sbx-props-json"
                  className="sbx-textarea"
                  value={propsJson}
                  spellCheck={false}
                  onChange={(e) => setPropsJson(e.target.value)}
                />

                {validation.ok ? (
                  <div className="sbx-ok-banner" role="status">
                    Props válidas segundo o schema Zod do widget.
                  </div>
                ) : (
                  <ul className="sbx-error-list" role="alert">
                    {validation.errors.map((err, idx) => (
                      <li key={idx}>{err}</li>
                    ))}
                  </ul>
                )}

                <div style={{ fontSize: '0.76rem', color: 'var(--muted)' }}>
                  Origem descoberta: <code>{selectedEntry.sourcePath}</code>
                </div>
              </aside>
            </div>
          </section>
        )}
      </main>
    </div>
  );
}

export default SandboxPage;

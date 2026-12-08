import { useEffect, useId, useState, type JSX } from 'react';
import type { DiagramBlock as DiagramBlockData } from '../../schema';
import { InlineRenderer } from '../InlineRenderer';
import type { BlockRenderContext } from './types';
import { useTheme, type EstanteTheme } from './useTheme';
import { WidgetHost } from './WidgetHost';

export interface DiagramBlockProps {
  block: DiagramBlockData;
  context: BlockRenderContext;
}

const FALLBACK_PALETTES: Record<
  EstanteTheme,
  {
    paper: string;
    surface: string;
    surfaceElevated: string;
    ink: string;
    muted: string;
    line: string;
    borderStrong: string;
    accent: string;
    accentSoft: string;
  }
> = {
  light: {
    paper: '#f8f7f3',
    surface: '#efede6',
    surfaceElevated: '#fdfcf9',
    ink: '#1f2421',
    muted: '#555c57',
    line: '#dcdad2',
    borderStrong: '#707772',
    accent: '#2b4c6f',
    accentSoft: '#e6edf4',
  },
  sepia: {
    paper: '#f2e7d3',
    surface: '#e8dac1',
    surfaceElevated: '#f7eedc',
    ink: '#2f261c',
    muted: '#5d4e3c',
    line: '#d9c9ad',
    borderStrong: '#796852',
    accent: '#294666',
    accentSoft: '#dfe0d5',
  },
  dark: {
    paper: '#161717',
    surface: '#1f2120',
    surfaceElevated: '#262928',
    ink: '#ecebe6',
    muted: '#a4a8a5',
    line: '#2f3231',
    borderStrong: '#717774',
    accent: '#7aa6d4',
    accentSoft: '#1d2833',
  },
};

function resolveMermaidColor(value: string, fallback: string): string {
  const trimmed = value.trim();
  if (!trimmed) {
    return fallback;
  }
  if (
    /^#[0-9a-fA-F]{3,8}$/.test(trimmed) ||
    /^rgba?\(\s*\d/.test(trimmed) ||
    /^hsla?\(\s*\d/.test(trimmed)
  ) {
    return trimmed;
  }
  if (typeof document !== 'undefined') {
    try {
      const canvas = document.createElement('canvas');
      canvas.width = 1;
      canvas.height = 1;
      const ctx = canvas.getContext('2d');
      if (ctx) {
        ctx.clearRect(0, 0, 1, 1);
        ctx.fillStyle = trimmed;
        ctx.fillRect(0, 0, 1, 1);
        const [r, g, b, a] = ctx.getImageData(0, 0, 1, 1).data;
        if (a > 0) {
          const toHex = (n: number) => n.toString(16).padStart(2, '0');
          return `#${toHex(r)}${toHex(g)}${toHex(b)}`;
        }
      }
    } catch {
      // Usa fallback seguro quando o ambiente não suporta canvas 2D.
    }
  }
  return fallback;
}

function readCssVar(name: string, fallback: string): string {
  if (typeof window === 'undefined' || typeof document === 'undefined') {
    return fallback;
  }
  const scope =
    document.querySelector('.book-scope') ?? document.documentElement;
  const value = getComputedStyle(scope).getPropertyValue(name).trim();
  return resolveMermaidColor(value, fallback);
}

function getMermaidThemeVariables(theme: EstanteTheme): Record<string, string> {
  const fb = FALLBACK_PALETTES[theme];
  const paper = readCssVar('--paper', fb.paper);
  const surface = readCssVar('--surface', fb.surface);
  const surfaceElevated = readCssVar('--surface-elevated', fb.surfaceElevated);
  const ink = readCssVar('--ink', fb.ink);
  const muted = readCssVar('--muted', fb.muted);
  const line = readCssVar('--line', fb.line);
  const borderStrong = readCssVar('--border-strong', fb.borderStrong);
  const accent = readCssVar('--accent', fb.accent);
  const accentSoft = readCssVar('--accent-soft', fb.accentSoft);

  return {
    background: paper,
    primaryColor: accentSoft,
    primaryTextColor: ink,
    primaryBorderColor: accent,
    secondaryColor: surface,
    secondaryTextColor: ink,
    secondaryBorderColor: borderStrong,
    tertiaryColor: surfaceElevated,
    tertiaryTextColor: ink,
    tertiaryBorderColor: line,
    lineColor: borderStrong,
    textColor: ink,
    mainBkg: accentSoft,
    nodeBorder: accent,
    clusterBkg: surface,
    clusterBorder: borderStrong,
    titleColor: ink,
    edgeLabelBackground: paper,
    actorBkg: accentSoft,
    actorBorder: accent,
    actorTextColor: ink,
    signalColor: ink,
    signalTextColor: ink,
    labelBoxBkgColor: surface,
    labelBoxBorderColor: borderStrong,
    labelTextColor: ink,
    noteBkgColor: surfaceElevated,
    noteBorderColor: muted,
    noteTextColor: ink,
    fontFamily: "'DM Sans', system-ui, -apple-system, sans-serif",
  };
}

type MermaidApi = (typeof import('mermaid'))['default'];

let cachedMermaid: MermaidApi | null = null;
let mermaidQueue: Promise<void> = Promise.resolve();
let mermaidRenderCounter = 0;

async function loadMermaid(): Promise<MermaidApi> {
  if (cachedMermaid) {
    return cachedMermaid;
  }
  const { default: mermaid } = await import('mermaid');
  cachedMermaid = mermaid;
  return mermaid;
}

function renderMermaidQueued(
  source: string,
  theme: EstanteTheme,
  idPrefix: string,
): Promise<string> {
  return new Promise<string>((resolve, reject) => {
    mermaidQueue = mermaidQueue.then(async () => {
      try {
        const mermaid = await loadMermaid();
        mermaid.initialize({
          startOnLoad: false,
          theme: 'base',
          securityLevel: 'strict',
          themeVariables: getMermaidThemeVariables(theme),
        });
        mermaidRenderCounter += 1;
        const renderId = `mmd-${idPrefix}-${mermaidRenderCounter}`;
        const result = await mermaid.render(renderId, source);
        resolve(result.svg);
      } catch (err) {
        reject(err);
      }
    });
  });
}

function MermaidDiagramStage({
  source,
  alt,
  theme,
}: {
  source: string;
  alt: string;
  theme: EstanteTheme;
}): JSX.Element {
  const rawId = useId();
  const idPrefix = rawId.replace(/[^a-zA-Z0-9_-]/g, '');
  const [svg, setSvg] = useState<string>('');
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    setError(null);

    renderMermaidQueued(source, theme, idPrefix)
      .then((renderedSvg) => {
        if (!cancelled) {
          setSvg(renderedSvg);
        }
      })
      .catch((err: unknown) => {
        if (!cancelled) {
          setError(
            err instanceof Error
              ? err.message
              : 'Falha ao renderizar o diagrama Mermaid.',
          );
        }
      });

    return () => {
      cancelled = true;
    };
  }, [source, theme, idPrefix]);

  if (error) {
    return (
      <div className="diagram-stage diagram-mermaid" role="alert">
        <div
          style={{
            fontFamily: 'var(--font-sans)',
            fontSize: '0.86rem',
            color: 'var(--danger)',
          }}
        >
          <strong>Erro ao renderizar diagrama Mermaid:</strong> {error}
          <p style={{ margin: '6px 0 0', color: 'var(--muted)' }}>{alt}</p>
        </div>
      </div>
    );
  }

  return (
    <div
      className="diagram-stage diagram-mermaid"
      role="img"
      aria-label={alt}
      dangerouslySetInnerHTML={svg ? { __html: svg } : undefined}
    >
      {svg ? null : (
        <span
          style={{
            fontFamily: 'var(--font-sans)',
            fontSize: '0.84rem',
            color: 'var(--muted)',
          }}
        >
          Renderizando diagrama…
        </span>
      )}
    </div>
  );
}

function scopeSvgIds(svgMarkup: string, prefix: string): string {
  const sanitized = svgMarkup
    .replace(/<script[\s\S]*?<\/script>/gi, '')
    .replace(/\son[a-z]+\s*=\s*(['"])[\s\S]*?\1/gi, '');

  const ids = new Set<string>();
  for (const match of sanitized.matchAll(/\bid="([^"]+)"/g)) {
    if (match[1]) {
      ids.add(match[1]);
    }
  }
  if (ids.size === 0) {
    return sanitized;
  }

  let scoped = sanitized;
  for (const id of ids) {
    const escaped = id.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
    const nextId = `${prefix}-${id}`;
    scoped = scoped
      .replace(new RegExp(`\\bid="${escaped}"`, 'g'), `id="${nextId}"`)
      .replace(new RegExp(`url\\(#${escaped}\\)`, 'g'), `url(#${nextId})`)
      .replace(
        new RegExp(`(xlink:href|href)="#${escaped}"`, 'g'),
        `$1="#${nextId}"`,
      );
  }
  return scoped;
}

function InlineSvgAssetStage({
  src,
  alt,
}: {
  src: string;
  alt: string;
}): JSX.Element {
  const rawId = useId();
  const idPrefix = `svg-${rawId.replace(/[^a-zA-Z0-9_-]/g, '')}`;
  const [svgMarkup, setSvgMarkup] = useState<string | null>(null);
  const [failed, setFailed] = useState<boolean>(false);

  useEffect(() => {
    let cancelled = false;
    setFailed(false);
    setSvgMarkup(null);

    fetch(src)
      .then((res) => {
        if (!res.ok) {
          throw new Error(`HTTP ${res.status}`);
        }
        return res.text();
      })
      .then((text) => {
        if (cancelled) return;
        const trimmed = text.trim();
        if (!trimmed.includes('<svg')) {
          setFailed(true);
          return;
        }
        setSvgMarkup(scopeSvgIds(trimmed, idPrefix));
      })
      .catch(() => {
        if (!cancelled) {
          setFailed(true);
        }
      });

    return () => {
      cancelled = true;
    };
  }, [src, idPrefix]);

  if (svgMarkup) {
    return (
      <div
        className="diagram-stage diagram-svg-inline"
        role="img"
        aria-label={alt}
        dangerouslySetInnerHTML={{ __html: svgMarkup }}
      />
    );
  }

  return (
    <div className="diagram-stage">
      <img
        className="diagram-image"
        src={src}
        alt={alt}
        loading={failed ? 'eager' : 'lazy'}
      />
    </div>
  );
}

export function DiagramBlock({
  block,
  context,
}: DiagramBlockProps): JSX.Element {
  const theme = useTheme();

  const renderStage = (): JSX.Element => {
    switch (block.engine) {
      case 'mermaid':
        return (
          <MermaidDiagramStage
            source={block.source}
            alt={block.alt}
            theme={theme}
          />
        );

      case 'svg_asset': {
        const assetPath =
          theme === 'dark' && block.src_dark ? block.src_dark : block.src;
        const resolvedUrl = context.resolveAssetUrl(assetPath);
        return <InlineSvgAssetStage src={resolvedUrl} alt={block.alt} />;
      }

      case 'image_asset': {
        const hasDarkAsset = theme === 'dark' && Boolean(block.src_dark);
        const assetPath =
          hasDarkAsset && block.src_dark ? block.src_dark : block.src;
        const resolvedUrl = context.resolveAssetUrl(assetPath);
        const effectiveThemeMode = hasDarkAsset
          ? 'none'
          : (block.theme_mode ?? 'frame');
        return (
          <div className="diagram-stage" data-theme-mode={effectiveThemeMode}>
            <picture>
              <img
                className={`diagram-image theme-mode-${effectiveThemeMode}`}
                src={resolvedUrl}
                alt={block.alt}
                loading="lazy"
              />
            </picture>
          </div>
        );
      }

      case 'react_component':
        return (
          <div className="diagram-stage" role="img" aria-label={block.alt}>
            <WidgetHost
              widgetId={block.component}
              props={block.props}
              fallbackLabel={block.alt}
            />
          </div>
        );
    }
  };

  return (
    <figure id={block.id} className="block-diagram">
      <div className="diagram-header">
        <div className="diagram-title">
          <InlineRenderer text={block.title} context={context} />
        </div>
      </div>

      {renderStage()}

      <figcaption className="diagram-caption">
        <InlineRenderer text={block.caption} context={context} />
        {block.credit && (
          <div className="media-credit">
            Fonte / crédito:{' '}
            <InlineRenderer text={block.credit} context={context} />
          </div>
        )}
      </figcaption>
    </figure>
  );
}

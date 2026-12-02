import { useEffect, useId, useState, type JSX, type MouseEventHandler } from 'react';

const SVG_EXT_RE = /\.svg(?:$|[?#])/i;

function isSvgUrl(src: string): boolean {
  return SVG_EXT_RE.test(src);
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

export interface InlineSvgMediaProps {
  src: string;
  alt: string;
  className?: string;
  loading?: 'lazy' | 'eager';
  onClick?: MouseEventHandler<HTMLElement>;
}

/**
 * Renderiza assets `.svg` inline para que herdem variáveis CSS semânticas nos
 * 3 temas (Claro, Sépia e Escuro), e usa `<img>` padrão para imagens raster.
 */
export function InlineSvgMedia({
  src,
  alt,
  className,
  loading = 'lazy',
  onClick,
}: InlineSvgMediaProps): JSX.Element {
  const svgAsset = isSvgUrl(src);
  const rawId = useId();
  const idPrefix = `isvg-${rawId.replace(/[^a-zA-Z0-9_-]/g, '')}`;
  const [svgMarkup, setSvgMarkup] = useState<string | null>(null);

  useEffect(() => {
    if (!svgAsset) {
      setSvgMarkup(null);
      return;
    }

    let cancelled = false;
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
        if (!trimmed.includes('<svg')) return;
        setSvgMarkup(scopeSvgIds(trimmed, idPrefix));
      })
      .catch(() => {
        // Mantém fallback <img> em caso de falha de rede.
      });

    return () => {
      cancelled = true;
    };
  }, [src, svgAsset, idPrefix]);

  if (svgAsset && svgMarkup) {
    return (
      <div
        className={className ? `${className} inline-svg-media` : 'inline-svg-media'}
        role="img"
        aria-label={alt}
        onClick={onClick}
        dangerouslySetInnerHTML={{ __html: svgMarkup }}
      />
    );
  }

  return (
    <img
      src={src}
      alt={alt}
      loading={loading}
      className={className}
      onClick={onClick as MouseEventHandler<HTMLImageElement> | undefined}
    />
  );
}

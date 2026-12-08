// @vitest-environment node
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';
import { hasWidget, loadWidget, widgetManifest } from './registry';
import { widgetRegistry } from './registry.node';
import { isWidgetDefinition } from './types';

const WIDGETS_DIR = path.dirname(fileURLToPath(import.meta.url));

function discoverDiskWidgets(): Array<{ bookSlug: string; id: string; relPath: string }> {
  const entries = fs.readdirSync(WIDGETS_DIR, { withFileTypes: true });
  const discovered: Array<{ bookSlug: string; id: string; relPath: string }> = [];

  for (const entry of entries) {
    if (!entry.isDirectory() || entry.name === '_shared') {
      continue;
    }

    const bookSlug = entry.name;
    const bookDir = path.join(WIDGETS_DIR, bookSlug);
    const files = fs.readdirSync(bookDir, { withFileTypes: true });

    for (const file of files) {
      if (!file.isFile()) {
        continue;
      }
      if (!file.name.endsWith('.tsx') || /\.test\.[^.]+$/.test(file.name)) {
        continue;
      }

      const id = file.name.slice(0, -'.tsx'.length);
      discovered.push({
        bookSlug,
        id,
        relPath: `${bookSlug}/${file.name}`,
      });
    }
  }

  return discovered.sort((a, b) => a.relPath.localeCompare(b.relPath));
}

describe('widget registry contract (lazy manifest ↔ node registry ↔ disco)', () => {
  it('mantém paridade 1:1:1 entre widgetManifest, widgetRegistry e arquivos físicos .tsx', () => {
    const manifestIds = Object.keys(widgetManifest).sort();
    const registryIds = Object.keys(widgetRegistry).sort();
    const diskWidgets = discoverDiskWidgets();
    const diskIds = diskWidgets.map((w) => w.id).sort();

    // Nenhum duplicado de id em pastas diferentes no disco
    expect(new Set(diskIds).size).toBe(diskIds.length);

    // Paridade exata das chaves entre manifest lazy, registro síncrono e arquivos em disco
    expect(manifestIds).toEqual(registryIds);
    expect(diskIds).toEqual(registryIds);
    expect(registryIds.length).toBeGreaterThanOrEqual(60);

    // Paridade exata de pares <bookSlug>/<id> (nenhum widget órfão nem registro em pasta errada)
    const diskPairs = diskWidgets.map((w) => `${w.bookSlug}/${w.id}`).sort();
    const manifestPairs = Object.entries(widgetManifest)
      .map(([id, meta]) => `${meta.bookSlug}/${id}`)
      .sort();
    const registryPairs = Object.entries(widgetRegistry)
      .map(([id, def]) => `${def.bookSlug}/${id}`)
      .sort();

    expect(manifestPairs).toEqual(diskPairs);
    expect(registryPairs).toEqual(diskPairs);
  });

  it('valida o contrato completo de todos os widgets registrados e o carregamento lazy', async () => {
    const entries = Object.entries(widgetRegistry);
    expect(entries.length).toBeGreaterThanOrEqual(60);

    for (const [id, def] of entries) {
      expect(isWidgetDefinition(def), `isWidgetDefinition(${id})`).toBe(true);
      expect(def.id, `def.id para ${id}`).toBe(id);

      const meta = widgetManifest[id];
      expect(meta, `widgetManifest[${id}]`).toBeDefined();
      expect(meta.id, `meta.id para ${id}`).toBe(id);
      expect(meta.kind, `meta.kind para ${id}`).toBe(def.kind);
      expect(meta.bookSlug, `meta.bookSlug para ${id}`).toBe(def.bookSlug);
      expect(hasWidget(id), `hasWidget(${id})`).toBe(true);

      const parsedDefault = def.propsSchema.safeParse(def.defaultProps);
      expect(
        parsedDefault.success,
        `propsSchema.safeParse(defaultProps) falhou para ${id}: ${
          parsedDefault.success ? '' : parsedDefault.error.message
        }`,
      ).toBe(true);

      const parsedEmpty = def.propsSchema.safeParse({});
      expect(
        parsedEmpty.success,
        `propsSchema.safeParse({}) falhou para ${id}: ${
          parsedEmpty.success ? '' : parsedEmpty.error.message
        }`,
      ).toBe(true);

      const loaded = await loadWidget(id);
      expect(loaded, `loadWidget(${id})`).toBeDefined();
      expect(loaded?.id, `loadWidget(${id}).id`).toBe(id);
      expect(loaded, `loadWidget(${id}) deve resolver para a mesma definição`).toBe(def);
    }

    expect(hasWidget('__nonexistent-widget-id__')).toBe(false);
    expect(await loadWidget('__nonexistent-widget-id__')).toBeUndefined();
  });

  it('garante isolamento de bundle: registry.ts não possui imports estáticos de subpastas ./<slug>/', () => {
    const registryPath = path.join(WIDGETS_DIR, 'registry.ts');
    const source = fs.readFileSync(registryPath, 'utf8');

    // Remove comentários de linha e de bloco para evitar falsos positivos em docs
    const stripped = source
      .replace(/\/\*[\s\S]*?\*\//g, '')
      .replace(/\/\/[^\n]*/g, '');

    // Captura imports/exports estáticos (inclusive multilinha e side-effect) apontando para ./<subpasta>/...
    const staticSubdirImports = stripped.match(
      /(?:^|;|\n)\s*(?:import|export)(?:\s+type)?\s+(?:[^;()]*?\s+from\s+)?['"]\.\/[^/'"]+\/[^'"]+['"]/g,
    );

    expect(staticSubdirImports ?? []).toEqual([]);

    // Também não deve importar o registro síncrono do Node
    expect(stripped).not.toMatch(/['"]\.\/registry\.node(?:\.ts)?['"]/);
  });
});

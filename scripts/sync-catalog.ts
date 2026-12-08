import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseDocument } from '../app/node_modules/yaml/dist/index.js';
import { BookMetaSchema, type BookMeta } from '../app/src/schema/index';

const SCRIPT_DIR = path.dirname(fileURLToPath(import.meta.url));
const DEFAULT_REPO_ROOT = path.resolve(SCRIPT_DIR, '..');

export interface CatalogBookEntry {
  meta: BookMeta;
  chapterCount: number;
  appendixCount: number;
}

function listYamlFiles(dirPath: string): string[] {
  if (!fs.existsSync(dirPath) || !fs.statSync(dirPath).isDirectory()) {
    return [];
  }
  return fs
    .readdirSync(dirPath)
    .filter((name) => !name.startsWith('.') && /\.ya?ml$/i.test(name))
    .sort();
}

function escapeTableCell(text: string): string {
  return text.replace(/\|/g, '\\|').replace(/\r?\n/g, ' ').trim();
}

function compareVolumeAndSlug(a: CatalogBookEntry, b: CatalogBookEntry): number {
  const numA = Number.parseInt(a.meta.volume, 10);
  const numB = Number.parseInt(b.meta.volume, 10);
  const aIsNum = Number.isFinite(numA) && /^\d+$/.test(a.meta.volume.trim());
  const bIsNum = Number.isFinite(numB) && /^\d+$/.test(b.meta.volume.trim());

  if (aIsNum && bIsNum && numA !== numB) {
    return numA - numB;
  }
  if (aIsNum !== bIsNum) {
    return aIsNum ? -1 : 1;
  }
  const volCmp = a.meta.volume.localeCompare(b.meta.volume, 'en', {
    numeric: true,
  });
  if (volCmp !== 0) return volCmp;
  return a.meta.slug.localeCompare(b.meta.slug, 'en');
}

export function loadCatalogEntries(repoRoot: string = DEFAULT_REPO_ROOT): CatalogBookEntry[] {
  const booksRoot = path.join(repoRoot, 'books');
  if (!fs.existsSync(booksRoot) || !fs.statSync(booksRoot).isDirectory()) {
    return [];
  }

  const dirs = fs
    .readdirSync(booksRoot)
    .sort()
    .filter((name) => !name.startsWith('_') && !name.startsWith('.'))
    .map((name) => path.join(booksRoot, name))
    .filter((fullPath) => {
      try {
        return (
          fs.statSync(fullPath).isDirectory() &&
          fs.existsSync(path.join(fullPath, 'book.yaml'))
        );
      } catch {
        return false;
      }
    });

  const entries: CatalogBookEntry[] = [];

  for (const bookDir of dirs) {
    const bookYamlPath = path.join(bookDir, 'book.yaml');
    const raw = fs.readFileSync(bookYamlPath, 'utf8');
    const doc = parseDocument(raw, {
      version: '1.2',
      uniqueKeys: true,
      strict: true,
    });
    if (doc.errors.length > 0) {
      const firstErr = doc.errors[0];
      throw new Error(
        `Erro de sintaxe YAML em ${path.relative(repoRoot, bookYamlPath)}: ${firstErr?.message ?? 'desconhecido'}`,
      );
    }

    const parsed = BookMetaSchema.safeParse(doc.toJS());
    if (!parsed.success) {
      const firstIssue = parsed.error.issues[0];
      throw new Error(
        `Metadados inválidos em ${path.relative(repoRoot, bookYamlPath)} (${firstIssue?.path.join('.') || 'raiz'}): ${firstIssue?.message ?? 'erro de schema'}`,
      );
    }

    const meta = parsed.data;
    if (meta.slug.startsWith('_')) {
      continue;
    }

    const chapterCount = listYamlFiles(path.join(bookDir, 'chapters')).length;
    const appendixCount = listYamlFiles(path.join(bookDir, 'appendices')).length;

    entries.push({
      meta,
      chapterCount,
      appendixCount,
    });
  }

  entries.sort(compareVolumeAndSlug);
  return entries;
}

export function generateCatalogMarkdown(repoRoot: string = DEFAULT_REPO_ROOT): string {
  const entries = loadCatalogEntries(repoRoot);

  const rows = entries.map(({ meta, chapterCount, appendixCount }) => {
    const vol = escapeTableCell(meta.volume);
    const titleCell = `\`${meta.slug}\` — ${escapeTableCell(meta.title)}`;
    const domain = escapeTableCell(meta.domain);
    const profile = `\`${meta.profile}\``;
    const mode = `\`${meta.epistemic_mode ?? '—'}\``;
    const scope = `${chapterCount} cap. · ${appendixCount} ap.`;
    const version = `\`${escapeTableCell(meta.version)}\``;
    const status = `\`${meta.status}\``;
    const related =
      meta.related_books && meta.related_books.length > 0
        ? meta.related_books.map((slug) => `\`${slug}\``).join(', ')
        : '—';
    const artifacts = `[SPEC](books/${meta.slug}/SPEC.md) · [book.yaml](books/${meta.slug}/book.yaml)`;

    return `| ${vol} | ${titleCell} | ${domain} | ${profile} | ${mode} | ${scope} | ${version} | ${status} | ${related} | ${artifacts} |`;
  });

  const lines: string[] = [
    '# Catálogo da Biblioteca (`CATALOG.md`)',
    '',
    '> **Arquivo gerado automaticamente** por `npm --prefix app run sync-catalog`.',
    '> **Fonte Única de Verdade (SSOT):** `books/*/book.yaml`. Não edite esta tabela manualmente — atualize `book.yaml` e execute `sync-catalog` (ver [AGENTS.md](AGENTS.md) e [book-architect](.agents/skills/book-architect/SKILL.md)).',
    '',
    '---',
    '',
    '## Estante de Livros',
    '',
    '| Vol. | Livro (`slug`) | Domínio | Perfil | Modo | Escopo | Versão | Status | Relacionados | Artefatos |',
    '|---:|---|---|---|---|---|---|---|---|---|',
    ...rows,
    '',
    '> **Notas sobre as colunas:**',
    '> - **Perfil:** `introdutorio`, `pratico` ou `academico` (eixo de profundidade e *scaffolding*).',
    '> - **Modo:** `epistemic_mode` declarado em `books/<slug>/book.yaml` (`formal`, `construtivo`, `interpretativo`, `empirico`, `argumentativo` ou `projetual`).',
    '> - **Escopo:** contagem física de arquivos YAML em `chapters/` e `appendices/`.',
    '> - **Status:** `planejado`, `em_producao`, `revisado` ou `publicado` (apenas livros `publicado` aparecem na vitrine pública da Estante web).',
    '> - **Relacionados:** slugs declarados em `related_books` no `book.yaml`.',
    '',
  ];

  return lines.join('\n');
}

function buildDiffSummary(current: string, expected: string, maxLines: number = 30): string {
  const curLines = current.split(/\r?\n/);
  const expLines = expected.split(/\r?\n/);
  const maxLen = Math.max(curLines.length, expLines.length);
  const diffLines: string[] = [];

  for (let i = 0; i < maxLen; i += 1) {
    const cur = curLines[i];
    const exp = expLines[i];
    if (cur === exp) continue;

    if (cur !== undefined) {
      diffLines.push(`L${i + 1} - ${cur}`);
    }
    if (exp !== undefined) {
      diffLines.push(`L${i + 1} + ${exp}`);
    }
    if (diffLines.length >= maxLines) {
      diffLines.push(`... (diff truncado após ${maxLines} linhas)`);
      break;
    }
  }

  return diffLines.join('\n');
}

function printUsage(): void {
  console.log(
    [
      'Uso: sync-catalog [--check | --dry-run]',
      '',
      'Opções:',
      '  (sem flag)  Gera e grava CATALOG.md a partir de books/*/book.yaml.',
      '  --check     Compara CATALOG.md atual com o gerado (exit 1 se divergir).',
      '  --dry-run   Imprime o Markdown gerado no stdout sem gravar em disco.',
      '  -h, --help  Exibe esta ajuda.',
    ].join('\n'),
  );
}

function runCli(argv: string[]): number {
  let checkMode = false;
  let dryRunMode = false;

  for (const arg of argv) {
    if (arg === '--check') {
      checkMode = true;
    } else if (arg === '--dry-run') {
      dryRunMode = true;
    } else if (arg === '--help' || arg === '-h') {
      printUsage();
      return 0;
    } else {
      console.error(`[ERRO] Opção desconhecida: "${arg}". Use --help para ver as opções.`);
      return 1;
    }
  }

  if (checkMode && dryRunMode) {
    console.error('[ERRO] As opções --check e --dry-run são mutuamente exclusivas.');
    return 1;
  }

  let generated: string;
  try {
    generated = generateCatalogMarkdown(DEFAULT_REPO_ROOT);
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    console.error(`[ERRO] Falha ao gerar catálogo: ${message}`);
    return 1;
  }

  if (dryRunMode) {
    process.stdout.write(generated);
    return 0;
  }

  const catalogPath = path.join(DEFAULT_REPO_ROOT, 'CATALOG.md');

  if (checkMode) {
    if (!fs.existsSync(catalogPath)) {
      console.error('[FALHA] CATALOG.md não encontrado. Execute "npm --prefix app run sync-catalog".');
      return 1;
    }
    const current = fs.readFileSync(catalogPath, 'utf8');
    if (current === generated) {
      console.log('[OK] CATALOG.md está sincronizado com books/*/book.yaml.');
      return 0;
    }
    console.error('[FALHA] CATALOG.md diverge dos metadados em books/*/book.yaml.');
    console.error(buildDiffSummary(current, generated));
    console.error('Execute "npm --prefix app run sync-catalog" para sincronizar.');
    return 1;
  }

  fs.writeFileSync(catalogPath, generated, 'utf8');
  console.log(`[OK] CATALOG.md atualizado com sucesso (${path.relative(DEFAULT_REPO_ROOT, catalogPath)}).`);
  return 0;
}

const isMain =
  typeof process !== 'undefined' &&
  process.argv[1] !== undefined &&
  path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);

if (isMain) {
  process.exit(runCli(process.argv.slice(2)));
}

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseDocument } from '../app/node_modules/yaml/dist/index.js';
import {
  ReferencesFileSchema,
  extractLinks,
} from '../app/src/schema/index';

const SCRIPT_DIR = path.dirname(fileURLToPath(import.meta.url));
const DEFAULT_REPO_ROOT = path.resolve(SCRIPT_DIR, '..');

const EXTERNAL_URL_REGEX = /^https?:\/\/\S+$/i;
const DEFAULT_TIMEOUT_MS = 8000;
const DEFAULT_CONCURRENCY = 6;
const USER_AGENT =
  'Mozilla/5.0 (compatible; EstanteUrlChecker/1.0; +https://github.com/estante-biblioteca)';

export type UrlCheckStatus = 'OK' | 'WARN' | 'FAIL';

export interface UrlCheckResult {
  url: string;
  status: UrlCheckStatus;
  httpStatus: number | null;
  method: 'HEAD' | 'GET';
  detail: string;
  sources: string[];
}

export interface BookUrlCheckSummary {
  slug: string;
  results: UrlCheckResult[];
  ok: number;
  warn: number;
  fail: number;
}

function parseYamlFile(absPath: string): unknown {
  const raw = fs.readFileSync(absPath, 'utf8');
  const doc = parseDocument(raw, {
    version: '1.2',
    uniqueKeys: true,
    strict: true,
  });
  if (doc.errors.length > 0) {
    throw new Error(
      `Erro YAML em ${absPath}: ${doc.errors[0]?.message ?? 'sintaxe inválida'}`,
    );
  }
  return doc.toJS();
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

function discoverAllBookDirs(booksRoot: string): string[] {
  if (!fs.existsSync(booksRoot) || !fs.statSync(booksRoot).isDirectory()) {
    return [];
  }
  return fs
    .readdirSync(booksRoot)
    .sort()
    .filter((entry) => !entry.startsWith('_') && !entry.startsWith('.'))
    .map((entry) => path.join(booksRoot, entry))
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
}

function resolveBookTarget(arg: string, booksRoot: string): string {
  if (fs.existsSync(arg) && fs.statSync(arg).isDirectory()) {
    return path.resolve(arg);
  }
  return path.join(booksRoot, arg);
}

function collectMarkdownExternalLinks(
  value: unknown,
  sourceLabel: string,
  urlMap: Map<string, Set<string>>,
): void {
  if (typeof value === 'string') {
    if (value.includes('http://') || value.includes('https://')) {
      for (const href of extractLinks(value)) {
        if (EXTERNAL_URL_REGEX.test(href)) {
          let sources = urlMap.get(href);
          if (!sources) {
            sources = new Set<string>();
            urlMap.set(href, sources);
          }
          sources.add(sourceLabel);
        }
      }
    }
    return;
  }

  if (Array.isArray(value)) {
    for (const item of value) {
      collectMarkdownExternalLinks(item, sourceLabel, urlMap);
    }
    return;
  }

  if (value !== null && typeof value === 'object') {
    for (const val of Object.values(value as Record<string, unknown>)) {
      collectMarkdownExternalLinks(val, sourceLabel, urlMap);
    }
  }
}

export function extractBookUrls(bookDir: string): Map<string, string[]> {
  const resolvedBookDir = path.resolve(bookDir);
  const urlMap = new Map<string, Set<string>>();

  const addUrl = (url: string, source: string) => {
    const trimmed = url.trim();
    if (!EXTERNAL_URL_REGEX.test(trimmed)) return;
    let sources = urlMap.get(trimmed);
    if (!sources) {
      sources = new Set<string>();
      urlMap.set(trimmed, sources);
    }
    sources.add(source);
  };

  // 1. URLs de books/<slug>/references.yaml
  const refsPath = path.join(resolvedBookDir, 'references.yaml');
  if (fs.existsSync(refsPath)) {
    const rawRefs = parseYamlFile(refsPath);
    const parsedRefs = ReferencesFileSchema.safeParse(rawRefs);
    if (parsedRefs.success) {
      for (const ref of parsedRefs.data.references) {
        if (ref.url) {
          addUrl(ref.url, `references.yaml#${ref.id}`);
        }
      }
    } else if (
      rawRefs !== null &&
      typeof rawRefs === 'object' &&
      'references' in rawRefs &&
      Array.isArray((rawRefs as { references?: unknown }).references)
    ) {
      for (const item of (rawRefs as { references: unknown[] }).references) {
        if (item !== null && typeof item === 'object') {
          const rec = item as Record<string, unknown>;
          if (typeof rec.url === 'string') {
            const id = typeof rec.id === 'string' ? rec.id : 'sem-id';
            addUrl(rec.url, `references.yaml#${id}`);
          }
        }
      }
    }
  }

  // 2. Links externos em book.yaml, chapters/*.yaml e appendices/*.yaml
  const bookYamlPath = path.join(resolvedBookDir, 'book.yaml');
  if (fs.existsSync(bookYamlPath)) {
    collectMarkdownExternalLinks(parseYamlFile(bookYamlPath), 'book.yaml', urlMap);
  }

  for (const folder of ['chapters', 'appendices'] as const) {
    const folderPath = path.join(resolvedBookDir, folder);
    for (const fileName of listYamlFiles(folderPath)) {
      const absFile = path.join(folderPath, fileName);
      const data = parseYamlFile(absFile);
      collectMarkdownExternalLinks(data, `${folder}/${fileName}`, urlMap);
    }
  }

  const normalized = new Map<string, string[]>();
  for (const [url, sources] of urlMap.entries()) {
    normalized.set(url, [...sources].sort());
  }
  return normalized;
}

function classifyHttpStatus(httpStatus: number): UrlCheckStatus {
  if (httpStatus >= 200 && httpStatus < 400) {
    return 'OK';
  }
  if (httpStatus === 403 || httpStatus === 429) {
    return 'WARN';
  }
  return 'FAIL';
}

function formatFetchError(err: unknown): string {
  if (!(err instanceof Error)) {
    return String(err);
  }
  const cause = (err as Error & { cause?: unknown }).cause;
  if (cause instanceof Error) {
    const code = (cause as Error & { code?: string }).code;
    if (code) return `${err.name}: ${code} (${cause.message})`;
    return `${err.name}: ${cause.message}`;
  }
  return `${err.name}: ${err.message}`;
}

async function probeSingleUrl(
  url: string,
  sources: string[],
  timeoutMs: number,
): Promise<UrlCheckResult> {
  const attempt = async (method: 'HEAD' | 'GET'): Promise<Response> => {
    return fetch(url, {
      method,
      redirect: 'follow',
      signal: AbortSignal.timeout(timeoutMs),
      headers: {
        'user-agent': USER_AGENT,
        accept: 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
      },
    });
  };

  try {
    let method: 'HEAD' | 'GET' = 'HEAD';
    let response = await attempt('HEAD');
    await response.body?.cancel().catch(() => undefined);

    if (response.status === 405 || response.status === 501) {
      method = 'GET';
      response = await attempt('GET');
      await response.body?.cancel().catch(() => undefined);
    }

    const status = classifyHttpStatus(response.status);
    const detail =
      status === 'WARN'
        ? `HTTP ${response.status} (paywall/rate-limit comum em editoras)`
        : `HTTP ${response.status}`;

    return {
      url,
      status,
      httpStatus: response.status,
      method,
      detail,
      sources,
    };
  } catch (err) {
    return {
      url,
      status: 'FAIL',
      httpStatus: null,
      method: 'HEAD',
      detail: formatFetchError(err),
      sources,
    };
  }
}

async function runWithConcurrency<T, R>(
  items: readonly T[],
  concurrency: number,
  worker: (item: T) => Promise<R>,
): Promise<R[]> {
  const results: R[] = new Array<R>(items.length);
  let nextIndex = 0;

  const workerCount = Math.max(1, Math.min(concurrency, items.length));
  const workers: Promise<void>[] = [];

  for (let w = 0; w < workerCount; w += 1) {
    workers.push(
      (async () => {
        while (true) {
          const current = nextIndex;
          if (current >= items.length) break;
          nextIndex += 1;
          results[current] = await worker(items[current]!);
        }
      })(),
    );
  }

  await Promise.all(workers);
  return results;
}

export async function checkBookUrls(
  bookDir: string,
  opts: { timeoutMs?: number; concurrency?: number } = {},
): Promise<BookUrlCheckSummary> {
  const resolvedBookDir = path.resolve(bookDir);
  const slug = path.basename(resolvedBookDir);
  const timeoutMs = opts.timeoutMs ?? DEFAULT_TIMEOUT_MS;
  const concurrency = opts.concurrency ?? DEFAULT_CONCURRENCY;

  const urlMap = extractBookUrls(resolvedBookDir);
  const entries = [...urlMap.entries()].sort(([a], [b]) => a.localeCompare(b));

  const results = await runWithConcurrency(
    entries,
    concurrency,
    ([url, sources]) => probeSingleUrl(url, sources, timeoutMs),
  );

  let ok = 0;
  let warn = 0;
  let fail = 0;
  for (const r of results) {
    if (r.status === 'OK') ok += 1;
    else if (r.status === 'WARN') warn += 1;
    else fail += 1;
  }

  return { slug, results, ok, warn, fail };
}

function printBookReport(summary: BookUrlCheckSummary): void {
  console.log(`\n=== ${summary.slug} (${summary.results.length} URLs únicas) ===`);
  for (const r of summary.results) {
    if (r.status === 'OK') continue;
    const srcPreview =
      r.sources.length <= 3
        ? r.sources.join(', ')
        : `${r.sources.slice(0, 3).join(', ')} (+${r.sources.length - 3})`;
    console.log(`  [${r.status}] (${r.method} ${r.detail}) ${r.url}`);
    console.log(`         origem: ${srcPreview}`);
  }
  console.log(
    `Resumo ${summary.slug}: OK=${summary.ok} | WARN=${summary.warn} | FAIL=${summary.fail}`,
  );
}

function printUsage(): void {
  console.log(
    [
      'Uso: check-urls (<slug>... | --all) [--timeout <ms>] [--concurrency <n>]',
      '',
      'Opções:',
      '  --all                  Verifica todos os livros em books/.',
      `  --timeout <ms>         Timeout por requisição em ms (padrão: ${DEFAULT_TIMEOUT_MS}).`,
      `  --concurrency <n>      Requisições simultâneas (padrão: ${DEFAULT_CONCURRENCY}).`,
      '  -h, --help             Exibe esta ajuda.',
      '',
      'Classificação:',
      '  OK    2xx / 3xx',
      '  WARN  403 / 429 (paywall ou rate-limit comum em editoras — não falha exit code)',
      '  FAIL  404 / demais 4xx-5xx / DNS / timeout / erro de rede (exit 1)',
    ].join('\n'),
  );
}

function parsePositiveInt(raw: string, flagName: string): number | null {
  const num = Number.parseInt(raw, 10);
  if (!Number.isFinite(num) || num <= 0 || String(num) !== raw.trim()) {
    console.error(`[ERRO] ${flagName} exige um inteiro positivo (recebido "${raw}").`);
    return null;
  }
  return num;
}

async function runCli(argv: string[]): Promise<number> {
  const booksRoot = path.join(DEFAULT_REPO_ROOT, 'books');
  let runAll = false;
  let timeoutMs = DEFAULT_TIMEOUT_MS;
  let concurrency = DEFAULT_CONCURRENCY;
  const targets: string[] = [];

  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i]!;
    if (arg === '--all') {
      runAll = true;
    } else if (arg === '--timeout') {
      const next = argv[i + 1];
      if (!next) {
        console.error('[ERRO] --timeout exige um valor em milissegundos.');
        return 1;
      }
      const parsed = parsePositiveInt(next, '--timeout');
      if (parsed === null) return 1;
      timeoutMs = parsed;
      i += 1;
    } else if (arg.startsWith('--timeout=')) {
      const parsed = parsePositiveInt(arg.slice('--timeout='.length), '--timeout');
      if (parsed === null) return 1;
      timeoutMs = parsed;
    } else if (arg === '--concurrency') {
      const next = argv[i + 1];
      if (!next) {
        console.error('[ERRO] --concurrency exige um inteiro positivo.');
        return 1;
      }
      const parsed = parsePositiveInt(next, '--concurrency');
      if (parsed === null) return 1;
      concurrency = parsed;
      i += 1;
    } else if (arg.startsWith('--concurrency=')) {
      const parsed = parsePositiveInt(arg.slice('--concurrency='.length), '--concurrency');
      if (parsed === null) return 1;
      concurrency = parsed;
    } else if (arg === '--help' || arg === '-h') {
      printUsage();
      return 0;
    } else if (arg.startsWith('-')) {
      console.error(`[ERRO] Opção desconhecida: "${arg}". Use --help para ver as opções.`);
      return 1;
    } else {
      targets.push(arg);
    }
  }

  const bookDirs = runAll
    ? discoverAllBookDirs(booksRoot)
    : targets.map((t) => resolveBookTarget(t, booksRoot));

  if (bookDirs.length === 0) {
    console.error('[ERRO] Informe --all ou ao menos um <slug> de livro.');
    return 1;
  }

  let totalOk = 0;
  let totalWarn = 0;
  let totalFail = 0;
  let totalUrls = 0;

  for (const dir of bookDirs) {
    if (!fs.existsSync(dir) || !fs.statSync(dir).isDirectory()) {
      console.error(`[ERRO] Diretório do livro não encontrado: "${dir}".`);
      return 1;
    }
    try {
      const summary = await checkBookUrls(dir, { timeoutMs, concurrency });
      printBookReport(summary);
      totalOk += summary.ok;
      totalWarn += summary.warn;
      totalFail += summary.fail;
      totalUrls += summary.results.length;
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      console.error(`[ERRO] Falha ao verificar "${dir}": ${msg}`);
      return 1;
    }
  }

  console.log(`\n=== TOTAL GERAL (${bookDirs.length} livro(s), ${totalUrls} URLs verificadas) ===`);
  console.log(`OK=${totalOk} | WARN=${totalWarn} | FAIL=${totalFail}`);

  return totalFail > 0 ? 1 : 0;
}

const isMain =
  typeof process !== 'undefined' &&
  process.argv[1] !== undefined &&
  path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);

if (isMain) {
  runCli(process.argv.slice(2))
    .then((code) => process.exit(code))
    .catch((err) => {
      console.error(`[ERRO] ${err instanceof Error ? err.message : String(err)}`);
      process.exit(1);
    });
}

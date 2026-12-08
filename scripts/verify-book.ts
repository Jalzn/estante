import { spawnSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseDocument } from '../app/node_modules/yaml/dist/index.js';

// ============================================================================
// Tipos Públicos
// ============================================================================

export interface VerificationRunItem {
  kind: 'script' | 'codewalk';
  label: string;
  command: string;
  ok: boolean;
  exitCode: number | null;
  stdout: string;
  stderr: string;
  error?: string;
}

export interface VerifyBookResult {
  ok: boolean;
  slug: string;
  bookDir: string;
  notApplicable: boolean;
  runs: VerificationRunItem[];
}

// ============================================================================
// Constantes e Runners
// ============================================================================

const SCRIPT_DIR = path.dirname(fileURLToPath(import.meta.url));
const DEFAULT_REPO_ROOT = path.resolve(SCRIPT_DIR, '..');

function resolveTsxBinary(): string {
  const localTsx = path.join(DEFAULT_REPO_ROOT, 'app', 'node_modules', '.bin', 'tsx');
  if (fs.existsSync(localTsx)) {
    return localTsx;
  }
  return 'tsx';
}

interface RunnerSpec {
  bin: string;
  ext: string;
}

function getRunnerForScriptExt(ext: string): RunnerSpec | null {
  switch (ext.toLowerCase()) {
    case '.py':
      return { bin: 'python3', ext: '.py' };
    case '.ts':
      return { bin: resolveTsxBinary(), ext: '.ts' };
    case '.js':
      return { bin: 'node', ext: '.js' };
    default:
      return null;
  }
}

function getRunnerForLanguage(language: string): RunnerSpec | null {
  switch (language.trim().toLowerCase()) {
    case 'python':
    case 'py':
      return { bin: 'python3', ext: '.py' };
    case 'ts':
    case 'typescript':
      return { bin: resolveTsxBinary(), ext: '.ts' };
    case 'js':
    case 'javascript':
      return { bin: 'node', ext: '.js' };
    default:
      return null;
  }
}

interface ExtractedCodewalk {
  sourceFile: string;
  blockId: string;
  language: string;
  code: string;
}

export interface ExtractedNumericCheck {
  docId: string;
  expected: number;
  tol_abs: number | null;
  tol_rel: number | null;
  verified_by: string | null;
}

function collectExecutableCodewalksFromBlocks(
  blocks: unknown,
  sourceFile: string,
  out: ExtractedCodewalk[],
  counter: { value: number },
): void {
  if (!Array.isArray(blocks)) return;

  for (const rawBlock of blocks) {
    if (!rawBlock || typeof rawBlock !== 'object') continue;
    const block = rawBlock as Record<string, unknown>;

    if (
      block.type === 'codewalk' &&
      block.executable === true &&
      typeof block.language === 'string' &&
      typeof block.code === 'string'
    ) {
      counter.value += 1;
      const blockId =
        typeof block.id === 'string' && block.id.trim().length > 0
          ? block.id.trim()
          : `codewalk_${counter.value}`;
      out.push({
        sourceFile,
        blockId,
        language: block.language,
        code: block.code,
      });
    }

    if (block.type === 'callout') {
      collectExecutableCodewalksFromBlocks(block.blocks, sourceFile, out, counter);
      if (block.proof && typeof block.proof === 'object') {
        const proof = block.proof as Record<string, unknown>;
        collectExecutableCodewalksFromBlocks(proof.blocks, sourceFile, out, counter);
      }
    } else if (block.type === 'worked_example') {
      if (Array.isArray(block.steps)) {
        for (const rawStep of block.steps) {
          if (rawStep && typeof rawStep === 'object') {
            collectExecutableCodewalksFromBlocks(
              (rawStep as Record<string, unknown>).blocks,
              sourceFile,
              out,
              counter,
            );
          }
        }
      }
    } else if (block.type === 'checkpoint') {
      collectExecutableCodewalksFromBlocks(block.answer, sourceFile, out, counter);
    } else if (block.type === 'exercise') {
      collectExecutableCodewalksFromBlocks(block.prompt, sourceFile, out, counter);
      collectExecutableCodewalksFromBlocks(block.hint, sourceFile, out, counter);
      if (Array.isArray(block.hints)) {
        for (const layer of block.hints) {
          if (Array.isArray(layer)) {
            collectExecutableCodewalksFromBlocks(layer, sourceFile, out, counter);
          } else if (layer && typeof layer === 'object') {
            collectExecutableCodewalksFromBlocks(
              (layer as Record<string, unknown>).blocks,
              sourceFile,
              out,
              counter,
            );
          }
        }
      }
      if (block.solution && typeof block.solution === 'object') {
        const solution = block.solution as Record<string, unknown>;
        collectExecutableCodewalksFromBlocks(
          solution.steps,
          sourceFile,
          out,
          counter,
        );
        if (
          solution.alternative_approach &&
          typeof solution.alternative_approach === 'object'
        ) {
          const alt = solution.alternative_approach as Record<string, unknown>;
          collectExecutableCodewalksFromBlocks(
            alt.steps,
            sourceFile,
            out,
            counter,
          );
        }
      }
    }
  }
}

function collectNumericChecksFromBlocks(
  blocks: unknown,
  docId: string,
  out: Record<string, ExtractedNumericCheck>,
): void {
  if (!Array.isArray(blocks)) return;

  for (const rawBlock of blocks) {
    if (!rawBlock || typeof rawBlock !== 'object') continue;
    const block = rawBlock as Record<string, unknown>;
    if (block.type !== 'checkpoint' && block.type !== 'exercise') continue;

    const nc = block.numeric_check;
    if (!nc || typeof nc !== 'object') continue;
    const numericCheck = nc as Record<string, unknown>;

    const blockId =
      typeof block.id === 'string' && block.id.trim().length > 0
        ? block.id.trim()
        : null;
    if (!blockId) continue;

    if (
      typeof numericCheck.expected !== 'number' ||
      !Number.isFinite(numericCheck.expected)
    ) {
      continue;
    }

    let verifiedBy: string | null = null;
    if (block.type === 'checkpoint') {
      verifiedBy =
        typeof block.verified_by === 'string' ? block.verified_by : null;
    } else if (block.solution && typeof block.solution === 'object') {
      const sol = block.solution as Record<string, unknown>;
      verifiedBy = typeof sol.verified_by === 'string' ? sol.verified_by : null;
    }

    out[blockId] = {
      docId,
      expected: numericCheck.expected,
      tol_abs:
        typeof numericCheck.tol_abs === 'number' ? numericCheck.tol_abs : null,
      tol_rel:
        typeof numericCheck.tol_rel === 'number' ? numericCheck.tol_rel : null,
      verified_by: verifiedBy,
    };
  }
}

function listYamlFiles(dirPath: string): string[] {
  if (!fs.existsSync(dirPath) || !fs.statSync(dirPath).isDirectory()) {
    return [];
  }
  return fs
    .readdirSync(dirPath)
    .filter((f) => f.endsWith('.yaml') || f.endsWith('.yml'))
    .sort()
    .map((f) => path.join(dirPath, f));
}

function listVerificationScripts(verificationDir: string): string[] {
  if (!fs.existsSync(verificationDir) || !fs.statSync(verificationDir).isDirectory()) {
    return [];
  }
  return fs
    .readdirSync(verificationDir)
    .filter((name) => getRunnerForScriptExt(path.extname(name)) !== null)
    .sort()
    .map((name) => path.join(verificationDir, name));
}

function executeFile(
  runnerBin: string,
  filePath: string,
  cwd: string,
  kind: 'script' | 'codewalk',
  label: string,
  extraEnv?: Record<string, string>,
): VerificationRunItem {
  const proc = spawnSync(runnerBin, [filePath], {
    cwd,
    encoding: 'utf8',
    stdio: ['ignore', 'pipe', 'pipe'],
    ...(extraEnv ? { env: { ...process.env, ...extraEnv } } : {}),
  });

  const command = `${path.basename(runnerBin)} ${filePath}`;
  if (proc.error) {
    return {
      kind,
      label,
      command,
      ok: false,
      exitCode: proc.status,
      stdout: proc.stdout ?? '',
      stderr: proc.stderr ?? '',
      error: proc.error.message,
    };
  }

  return {
    kind,
    label,
    command,
    ok: proc.status === 0,
    exitCode: proc.status,
    stdout: proc.stdout ?? '',
    stderr: proc.stderr ?? '',
  };
}

// ============================================================================
// Função Programática Principal: verifyBook
// ============================================================================

export function verifyBook(bookDir: string): VerifyBookResult {
  const resolvedBookDir = path.resolve(bookDir);
  const slug = path.basename(resolvedBookDir);
  const runs: VerificationRunItem[] = [];

  if (!fs.existsSync(resolvedBookDir) || !fs.statSync(resolvedBookDir).isDirectory()) {
    return {
      ok: false,
      slug,
      bookDir: resolvedBookDir,
      notApplicable: false,
      runs: [
        {
          kind: 'script',
          label: slug,
          command: '(check)',
          ok: false,
          exitCode: 1,
          stdout: '',
          stderr: '',
          error: `Diretório do livro não encontrado: "${resolvedBookDir}".`,
        },
      ],
    };
  }

  // (a) Scripts persistentes em books/<slug>/verification/
  const verificationDir = path.join(resolvedBookDir, 'verification');
  const verificationScripts = listVerificationScripts(verificationDir);

  // (b) Blocos codewalk com executable: true e numeric_check em chapters/*.yaml, appendices/*.yaml e practice/*.yaml
  const yamlFiles = [
    ...listYamlFiles(path.join(resolvedBookDir, 'chapters')),
    ...listYamlFiles(path.join(resolvedBookDir, 'appendices')),
    ...listYamlFiles(path.join(resolvedBookDir, 'practice')),
  ];

  const extractedCodewalks: ExtractedCodewalk[] = [];
  const extractedNumericChecks: Record<string, ExtractedNumericCheck> = {};
  const codewalkCounter = { value: 0 };

  for (const yamlPath of yamlFiles) {
    const relSource = path.relative(resolvedBookDir, yamlPath);
    const raw = fs.readFileSync(yamlPath, 'utf8');
    const parsedDoc = parseDocument(raw, {
      version: '1.2',
      uniqueKeys: true,
      strict: true,
    });
    if (parsedDoc.errors.length > 0) {
      runs.push({
        kind: 'codewalk',
        label: relSource,
        command: '(yaml parse)',
        ok: false,
        exitCode: 1,
        stdout: '',
        stderr: '',
        error: `Falha ao analisar YAML de "${relSource}": ${parsedDoc.errors.map((e) => e.message).join('; ')}`,
      });
      continue;
    }

    const data: unknown = parsedDoc.toJS();
    if (data && typeof data === 'object' && 'blocks' in data) {
      const record = data as Record<string, unknown>;
      const docId =
        typeof record.id === 'string' && record.id.trim().length > 0
          ? record.id.trim()
          : path.basename(yamlPath, path.extname(yamlPath));
      collectExecutableCodewalksFromBlocks(
        record.blocks,
        relSource,
        extractedCodewalks,
        codewalkCounter,
      );
      collectNumericChecksFromBlocks(
        record.blocks,
        docId,
        extractedNumericChecks,
      );
    }
  }

  if (
    verificationScripts.length === 0 &&
    extractedCodewalks.length === 0 &&
    runs.length === 0
  ) {
    return {
      ok: true,
      slug,
      bookDir: resolvedBookDir,
      notApplicable: true,
      runs: [],
    };
  }

  const numericChecksEnv = {
    ESTANTE_NUMERIC_CHECKS_JSON: JSON.stringify(extractedNumericChecks),
  };

  // Executa (a) scripts em verification/
  for (const scriptPath of verificationScripts) {
    const relScript = path.relative(resolvedBookDir, scriptPath);
    const runner = getRunnerForScriptExt(path.extname(scriptPath));
    if (!runner) continue;
    runs.push(
      executeFile(
        runner.bin,
        scriptPath,
        resolvedBookDir,
        'script',
        relScript,
        numericChecksEnv,
      ),
    );
  }

  // Executa (b) codewalks executable: true em /tmp/verify_<slug>_<pid>/ com limpeza em finally
  if (extractedCodewalks.length > 0) {
    const safeSlug = slug.replace(/[^a-zA-Z0-9_-]/g, '_');
    const tmpDir = path.join('/tmp', `verify_${safeSlug}_${process.pid}`);
    fs.mkdirSync(tmpDir, { recursive: true });

    try {
      extractedCodewalks.forEach((cw, idx) => {
        const label = `${cw.sourceFile}#${cw.blockId} (${cw.language})`;
        const runner = getRunnerForLanguage(cw.language);
        if (!runner) {
          runs.push({
            kind: 'codewalk',
            label,
            command: '(runner)',
            ok: false,
            exitCode: 1,
            stdout: '',
            stderr: '',
            error: `Linguagem "${cw.language}" não possui runner suportado em verify-book (suportados: python, ts, js).`,
          });
          return;
        }

        const safeBlockName = cw.blockId.replace(/[^a-zA-Z0-9_-]/g, '_');
        const tmpFile = path.join(
          tmpDir,
          `${String(idx + 1).padStart(2, '0')}_${safeBlockName}${runner.ext}`,
        );
        fs.writeFileSync(tmpFile, cw.code, 'utf8');
        runs.push(
          executeFile(runner.bin, tmpFile, resolvedBookDir, 'codewalk', label),
        );
      });
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  }

  const allOk = runs.every((r) => r.ok);
  return {
    ok: allOk,
    slug,
    bookDir: resolvedBookDir,
    notApplicable: false,
    runs,
  };
}

// ============================================================================
// Interface CLI
// ============================================================================

function discoverAllBookDirs(booksRoot: string): string[] {
  if (!fs.existsSync(booksRoot) || !fs.statSync(booksRoot).isDirectory()) {
    return [];
  }
  return fs
    .readdirSync(booksRoot)
    .sort()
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

function printVerifyResult(result: VerifyBookResult): void {
  if (result.notApplicable) {
    console.log(
      `[N/A] ${result.slug}: N/A (nenhum script de verificação ou codewalk executável)`,
    );
    return;
  }

  for (const run of result.runs) {
    const tag = run.ok ? '[OK]' : '[ERRO]';
    const prefix = run.kind === 'script' ? 'verification' : 'codewalk';
    if (run.ok) {
      console.log(`${tag} ${result.slug} > ${prefix} > ${run.label}`);
    } else {
      console.error(
        `${tag} ${result.slug} > ${prefix} > ${run.label} (exit=${String(run.exitCode)}): ${run.error ?? 'falha na execução'}`,
      );
      if (run.stdout.trim().length > 0) {
        console.error(`--- stdout ---\n${run.stdout.trimEnd()}`);
      }
      if (run.stderr.trim().length > 0) {
        console.error(`--- stderr ---\n${run.stderr.trimEnd()}`);
      }
    }
  }

  const passed = result.runs.filter((r) => r.ok).length;
  const total = result.runs.length;
  if (result.ok) {
    console.log(`[OK] ${result.slug}: ${passed}/${total} verificações aprovadas.`);
  } else {
    console.error(
      `[FALHA] ${result.slug}: ${total - passed}/${total} verificações falharam.`,
    );
  }
}

function runCli(argv: string[]): number {
  const booksRoot = path.join(DEFAULT_REPO_ROOT, 'books');
  let runAll = false;
  const targets: string[] = [];

  for (const arg of argv) {
    if (arg === '--all') {
      runAll = true;
    } else if (arg === '--help' || arg === '-h') {
      console.log(
        'Uso: verify-book [--all | <slug> ...]\n' +
          'Exemplo: tsx ../scripts/verify-book.ts _platform-demo',
      );
      return 0;
    } else if (arg.startsWith('-')) {
      console.error(`[ERRO] CLI > argumento: opção desconhecida "${arg}".`);
      return 1;
    } else {
      targets.push(arg);
    }
  }

  const bookDirs = runAll
    ? discoverAllBookDirs(booksRoot)
    : targets.map((t) => resolveBookTarget(t, booksRoot));

  if (bookDirs.length === 0) {
    console.error(
      '[ERRO] CLI > argumentos: informe --all ou ao menos um <slug> de livro.',
    );
    return 1;
  }

  let hasFailure = false;
  for (const dir of bookDirs) {
    const result = verifyBook(dir);
    printVerifyResult(result);
    if (!result.ok) {
      hasFailure = true;
    }
  }

  return hasFailure ? 1 : 0;
}

const isMain =
  typeof process !== 'undefined' &&
  process.argv[1] !== undefined &&
  path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);

if (isMain) {
  process.exit(runCli(process.argv.slice(2)));
}

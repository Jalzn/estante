import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { afterAll, describe, expect, it } from '../app/node_modules/vitest/dist/index.js';
import { validateBook } from './validate-book';
import { verifyBook } from './verify-book';
import { lintBook } from './lint-pedagogy';

const SCRIPT_DIR = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(SCRIPT_DIR, '..');
const PUBLISHED_BOOK_DIR = path.join(REPO_ROOT, 'books', 'fundamentos-dl-mlp');

const TMP_ROOT = path.join('/tmp', `validate-book-test-${process.pid}`);
fs.mkdirSync(TMP_ROOT, { recursive: true });

afterAll(() => {
  fs.rmSync(TMP_ROOT, { recursive: true, force: true });
});

interface FixtureOverrides {
  bookYaml?: string;
  referencesYaml?: string;
  cap01Yaml?: string;
  extraChapters?: Record<string, string>;
  practiceFiles?: Record<string, string>;
  skipCoverAsset?: boolean;
  includeSvgAsset?: boolean;
}

function createSyntheticBook(
  slug: string,
  overrides: FixtureOverrides = {},
): string {
  const bookDir = path.join(TMP_ROOT, slug);
  fs.rmSync(bookDir, { recursive: true, force: true });
  fs.mkdirSync(path.join(bookDir, 'chapters'), { recursive: true });
  fs.mkdirSync(path.join(bookDir, 'assets', 'diagrams'), { recursive: true });

  if (!overrides.skipCoverAsset) {
    fs.writeFileSync(
      path.join(bookDir, 'assets', 'cover.svg'),
      '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"></svg>\n',
      'utf8',
    );
  }

  if (overrides.includeSvgAsset) {
    fs.writeFileSync(
      path.join(bookDir, 'assets', 'diagrams', 'ok.svg'),
      '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"></svg>\n',
      'utf8',
    );
  }

  const defaultBookYaml = `slug: ${slug}
volume: "99"
domain: "Teste"
title: "Livro Sintético de Teste"
subtitle: "Validação determinística das 14 regras"
description: "Fixture sintético gerado em /tmp para testes automatizados."
language: "pt-BR"
profile: academico
status: em_producao
version: "0.1"
tags:
  - "Teste"
prerequisites:
  - "Noções básicas de álgebra."
theme:
  cover_bg: "#214c42"
  cover_ink: "#e7edce"
  cover_accent: "#cfdda7"
  accent_light: "#214c42"
  accent_dark: "#8ec3b0"
  cover_svg: "assets/cover.svg"
parts:
  - id: parte-1
    number: "Parte I"
    title: "Parte de Teste"
    chapters:
      - cap01
`;

  const defaultReferencesYaml = `references:
  - id: shannon1948
    type: paper
    authors: "Claude E. Shannon"
    year: 1948
    title: "A Mathematical Theory of Communication"
    venue: "Bell System Technical Journal"
`;

  const defaultCap01Yaml = `id: cap01
kind: chapter
number: "01"
title: 'Capítulo sintético com $x^2$'
summary: 'Resumo de teste citando [@shannon1948].'
status: rascunho
blocks:
  - type: chapter_contract
    context: "Contexto inicial do capítulo de teste."
    prerequisites:
      - "Nenhum pré-requisito avançado."
    objectives:
      - "Validar o funcionamento completo do schema."
    key_terms:
      - term: 'Entropia ($H$)'
        role: "Medida de incerteza."
  - type: paragraph
    lead: true
    text: 'Parágrafo introdutório com referência a [@shannon1948] e link para a [equação](#cap01-eq-1).'
  - type: formula
    id: cap01-eq-1
    latex: 'H(p) = -\sum_{i=1}^{K} p_i \log_2 p_i'
    annotations:
      - symbol: 'p_i'
        meaning: "Probabilidade do estado $i$."
  - type: references
    items:
      - cite: shannon1948
        context: "Referência fundadora usada no teste."
`;

  fs.writeFileSync(
    path.join(bookDir, 'book.yaml'),
    overrides.bookYaml ?? defaultBookYaml,
    'utf8',
  );
  fs.writeFileSync(
    path.join(bookDir, 'references.yaml'),
    overrides.referencesYaml ?? defaultReferencesYaml,
    'utf8',
  );
  fs.writeFileSync(
    path.join(bookDir, 'chapters', 'cap01.yaml'),
    overrides.cap01Yaml ?? defaultCap01Yaml,
    'utf8',
  );

  if (overrides.extraChapters) {
    for (const [name, content] of Object.entries(overrides.extraChapters)) {
      fs.writeFileSync(
        path.join(bookDir, 'chapters', `${name}.yaml`),
        content,
        'utf8',
      );
    }
  }

  if (overrides.practiceFiles) {
    fs.mkdirSync(path.join(bookDir, 'practice'), { recursive: true });
    for (const [name, content] of Object.entries(overrides.practiceFiles)) {
      fs.writeFileSync(
        path.join(bookDir, 'practice', `${name}.yaml`),
        content,
        'utf8',
      );
    }
  }

  return bookDir;
}

describe('validateBook e verifyBook em livros reais e executáveis', () => {
  it('aprova livro publicado do catálogo (ou fixture publicado se a estante estiver vazia) com ok: true e zero erros', () => {
    const booksRoot = path.join(REPO_ROOT, 'books');
    const existingBooks = fs.existsSync(booksRoot)
      ? fs
          .readdirSync(booksRoot, { withFileTypes: true })
          .filter(
            (e) =>
              e.isDirectory() &&
              !e.name.startsWith('.') &&
              !e.name.startsWith('_') &&
              fs.existsSync(path.join(booksRoot, e.name, 'book.yaml')),
          )
          .map((e) => path.join(booksRoot, e.name))
      : [];

    if (fs.existsSync(PUBLISHED_BOOK_DIR) || existingBooks.length > 0) {
      const targetDir = fs.existsSync(PUBLISHED_BOOK_DIR)
        ? PUBLISHED_BOOK_DIR
        : existingBooks[0]!;
      const result = validateBook(targetDir, { checkCatalog: true });
      expect(result.errors).toEqual([]);
      expect(result.ok).toBe(true);
      expect(result.stats.chapters).toBeGreaterThanOrEqual(1);
      expect(result.stats.totalBlocks).toBeGreaterThan(0);
    } else {
      const dir = createSyntheticBook('fixture-published-fallback', {
        bookYaml: `slug: fixture-published-fallback
volume: "01"
domain: "Teste"
title: "Livro Publicado Sintético"
subtitle: "Fallback quando books/ está vazia"
description: "Valida o fluxo completo de livro publicado sem depender de volumes físicos."
language: "pt-BR"
profile: academico
epistemic_mode: formal
status: publicado
version: "1.0"
tags: ["Teste"]
prerequisites: ["Nenhum."]
theme:
  cover_bg: "#1f3a52"
  cover_ink: "#f8f7f3"
  cover_accent: "#c5d8eb"
  accent_light: "#2c5282"
  accent_dark: "#90cdf4"
  cover_svg: "assets/cover.svg"
parts:
  - id: parte-1
    number: "Parte I"
    title: "Parte Única"
    chapters: [cap01]
`,
        cap01Yaml: `id: cap01
kind: chapter
number: "01"
title: "Capítulo revisado"
summary: "Resumo citando [@shannon1948]."
status: revisado
blocks:
  - type: chapter_contract
    context: "Contexto inicial."
    prerequisites: ["Nenhum."]
    objectives: ["Validar livro publicado."]
  - type: paragraph
    lead: true
    text: "Texto inicial [@shannon1948]."
  - type: references
    items:
      - cite: shannon1948
        context: "Referência base."
`,
      });
      const result = validateBook(dir, { checkCatalog: false });
      expect(result.errors).toEqual([]);
      expect(result.ok).toBe(true);
      expect(result.stats.chapters).toBe(1);
    }
  });

  it('verifyBook executa verification/ e codewalk[executable=true] em fixture sintético', () => {
    const dir = createSyntheticBook('fixture-verify-exec', {
      cap01Yaml: `id: cap01
kind: chapter
number: "01"
title: "Capítulo com verificação executável"
summary: "Exercita verification/ e codewalk executável."
status: rascunho
blocks:
  - type: chapter_contract
    context: "Contexto de verificação."
    prerequisites: ["Nenhum."]
    objectives: ["Validar execução Python."]
    key_terms:
      - term: "Verificação"
        role: "Checagem determinística."
  - type: codewalk
    id: cap01-code-check
    title: "Soma verificada"
    language: python
    executable: true
    code: |
      assert 2 + 2 == 4
      print("ok")
`,
    });
    fs.mkdirSync(path.join(dir, 'verification'), { recursive: true });
    fs.writeFileSync(
      path.join(dir, 'verification', 'cap01_verify.py'),
      'assert abs(sum([0.5, 0.5]) - 1.0) < 1e-12\nprint("verified")\n',
      'utf8',
    );

    const result = verifyBook(dir);
    expect(result.notApplicable).toBe(false);
    expect(result.ok).toBe(true);
    expect(result.runs.some((r) => r.kind === 'script')).toBe(true);
    expect(result.runs.some((r) => r.kind === 'codewalk')).toBe(true);
  });
});

describe('validateBook em fixtures sintéticos (14 regras determinísticas)', () => {
  it('aprova fixture sintético base sem erros', () => {
    const dir = createSyntheticBook('fixture-ok');
    const result = validateBook(dir, { checkCatalog: false });
    expect(result.errors).toEqual([]);
    expect(result.ok).toBe(true);
  });

  it('rejeita escape YAML corrompido "\\approx" em aspas duplas virando \\x07 (Regra 5)', () => {
    const dir = createSyntheticBook('fixture-bel', {
      cap01Yaml: `id: cap01
kind: chapter
number: "01"
title: "Teste de escape BEL"
summary: "Detecta caractere ASCII BEL."
status: rascunho
blocks:
  - type: chapter_contract
    context: "Contexto."
    prerequisites: ["Nenhum."]
    objectives: ["Detectar BEL."]
    key_terms:
      - term: "BEL"
        role: "Caractere de controle corrompido."
  - type: paragraph
    text: "Valor $x \\approx 1$ escrito incorretamente com aspas duplas."
`,
    });

    const result = validateBook(dir, { checkCatalog: false });
    expect(result.ok).toBe(false);
    expect(
      result.errors.some(
        (e) =>
          e.rule === 5 &&
          (e.message.includes('\\x07') ||
            e.message.includes('controle ASCII')),
      ),
    ).toBe(true);
  });

  it('rejeita KaTeX inválido em InlineText, formula.latex, symbol e worked_example.steps[].formula (Regra 6)', () => {
    const dir = createSyntheticBook('fixture-katex', {
      cap01Yaml: `id: cap01
kind: chapter
number: "01"
title: "Teste KaTeX inválido"
summary: "Exercita erros de KaTeX."
status: rascunho
blocks:
  - type: chapter_contract
    context: "Contexto."
    prerequisites: ["Nenhum."]
    objectives: ["Detectar KaTeX inválido."]
    key_terms:
      - term: "KaTeX"
        role: "Renderizador."
  - type: paragraph
    text: 'Expressão quebrada $\\frac{1}{2$ no meio da frase.'
  - type: formula
    id: cap01-eq-bad
    latex: '\\comandoInexistente{x}'
    annotations:
      - symbol: '\\sqrt{'
        meaning: "Símbolo inválido."
  - type: worked_example
    title: "Exemplo com fórmula inválida"
    setup: "Setup."
    steps:
      - label: "Passo 1"
        text: "Texto do passo."
        formula: '\\frac{a}{'
`,
    });

    const result = validateBook(dir, { checkCatalog: false });
    expect(result.ok).toBe(false);
    const katexErrors = result.errors.filter((e) => e.rule === 6);
    expect(katexErrors.length).toBeGreaterThanOrEqual(4);
  });

  it('rejeita citação inexistente em InlineText, quote.cite e references.items[].cite (Regra 7)', () => {
    const dir = createSyntheticBook('fixture-cite', {
      cap01Yaml: `id: cap01
kind: chapter
number: "01"
title: "Teste citações"
summary: "Citação inexistente."
status: rascunho
blocks:
  - type: chapter_contract
    context: "Contexto."
    prerequisites: ["Nenhum."]
    objectives: ["Detectar citação quebrada."]
    key_terms:
      - term: "Citação"
        role: "Referência bibliográfica."
  - type: paragraph
    text: "Afirmação sem fonte [@fantasma2099, p. 10]."
  - type: quote
    text: "Frase famosa."
    attribution: "Autor"
    cite: inexistente2000
  - type: references
    items:
      - cite: outra-chave-falsa
        context: "Chave inexistente."
`,
    });

    const result = validateBook(dir, { checkCatalog: false });
    expect(result.ok).toBe(false);
    const citeErrors = result.errors.filter((e) => e.rule === 7);
    expect(citeErrors.length).toBe(3);
  });

  it('rejeita link interno quebrado, eq_ref inexistente e asset ausente (Regra 8)', () => {
    const dir = createSyntheticBook('fixture-links-assets', {
      cap01Yaml: `id: cap01
kind: chapter
number: "01"
title: "Teste links e assets"
summary: "Links quebrados e imagem ausente."
status: rascunho
blocks:
  - type: chapter_contract
    context: "Contexto."
    prerequisites: ["Nenhum."]
    objectives: ["Detectar links quebrados."]
    key_terms:
      - term: "Link"
        role: "Referência interna."
  - type: paragraph
    text: "Veja [âncora falsa](#cap01-nao-existe) e [capítulo ausente](cap99#sec-1)."
  - type: codewalk
    title: "Trecho com eq_ref quebrada"
    language: python
    executable: false
    code: |
      x = 1
      y = 2
    annotations:
      - lines: "1"
        note: "Aponta para equação inexistente."
        eq_ref: "#cap01-eq-fantasma"
  - type: diagram
    title: "Diagrama ausente"
    engine: svg_asset
    src: "assets/diagrams/nao-existe.svg"
    caption: "Legenda."
    alt: "Descrição acessível."
`,
    });

    const result = validateBook(dir, { checkCatalog: false });
    expect(result.ok).toBe(false);
    const rule8 = result.errors.filter((e) => e.rule === 8);
    expect(rule8.length).toBeGreaterThanOrEqual(4);
  });

  it('rejeita widget desconhecido (e props inválidas quando há widget registrado) (Regra 9)', async () => {
    const { listWidgets } = await import('../app/src/widgets/registry.node');
    const firstRegistered = listWidgets()[0];
    const extraBadPropsBlock = firstRegistered
      ? `  - type: interactive_lab
    id: cap01-lab-bad-props
    title: "Lab com props inválidas"
    widget: ${firstRegistered.id}
    props:
      __invalid_prop_xyz__: 999
    predict_prompt: "Preveja o resultado."
    fallback_summary: "Resumo de acessibilidade."
`
      : '';

    const dir = createSyntheticBook('fixture-widgets', {
      cap01Yaml: `id: cap01
kind: chapter
number: "01"
title: "Teste widgets"
summary: "Widget inexistente e props inválidas."
status: rascunho
blocks:
  - type: chapter_contract
    context: "Contexto."
    prerequisites: ["Nenhum."]
    objectives: ["Detectar widgets inválidos."]
    key_terms:
      - term: "Widget"
        role: "Componente interativo."
  - type: interactive_lab
    id: cap01-lab-unknown
    title: "Lab inexistente"
    widget: widget-fantasma
    predict_prompt: "Preveja o resultado."
    fallback_summary: "Resumo de acessibilidade."
${extraBadPropsBlock}`,
    });

    const result = validateBook(dir, { checkCatalog: false });
    expect(result.ok).toBe(false);
    const rule9 = result.errors.filter((e) => e.rule === 9);
    expect(rule9.length).toBeGreaterThanOrEqual(1);
    expect(rule9.some((e) => e.message.includes('widget-fantasma'))).toBe(true);
  });

  it('rejeita worked_example com faded: true sem prompt (Regra 11)', () => {
    const dir = createSyntheticBook('fixture-faded', {
      cap01Yaml: `id: cap01
kind: chapter
number: "01"
title: "Teste faded"
summary: "Passo faded sem prompt."
status: rascunho
blocks:
  - type: chapter_contract
    context: "Contexto."
    prerequisites: ["Nenhum."]
    objectives: ["Detectar faded sem prompt."]
    key_terms:
      - term: "Fading"
        role: "Desvanecimento."
  - type: worked_example
    title: "Exemplo com fading inválido"
    setup: "Setup."
    steps:
      - label: "Passo 1"
        faded: true
        text: "Resposta sem prompt."
`,
    });

    const result = validateBook(dir, { checkCatalog: false });
    expect(result.ok).toBe(false);
    expect(
      result.errors.some((e) => e.message.includes('prompt é obrigatório')),
    ).toBe(true);
  });

  it('rejeita exercise guiding com solution e exercício regular sem sanity_check/insight em academico (Regra 12)', () => {
    const dir = createSyntheticBook('fixture-exercise', {
      cap01Yaml: `id: cap01
kind: chapter
number: "01"
title: "Teste exercícios"
summary: "Violação em guiding e em perfil academico."
status: rascunho
blocks:
  - type: chapter_contract
    context: "Contexto."
    prerequisites: ["Nenhum."]
    objectives: ["Validar exercícios."]
    key_terms:
      - term: "Exercício"
        role: "Prática."
  - type: exercise
    id: cap01-ex-guiding-bad
    level: guiding
    title: "Guiding com solution ilegal"
    prompt:
      - type: paragraph
        text: "Enunciado."
    solution:
      strategy: "Ilegal em guiding."
      steps:
        - type: paragraph
          text: "Passo."
`,
    });

    const resGuiding = validateBook(dir, { checkCatalog: false });
    expect(resGuiding.ok).toBe(false);
    expect(
      resGuiding.errors.some((e) => e.message.includes('exercise.solution é proibido')),
    ).toBe(true);

    const dirProfile = createSyntheticBook('fixture-exercise-profile', {
      cap01Yaml: `id: cap01
kind: chapter
number: "01"
title: "Teste exercício perfil acadêmico"
summary: "Falta sanity_check e insight."
status: rascunho
blocks:
  - type: chapter_contract
    context: "Contexto."
    prerequisites: ["Nenhum."]
    objectives: ["Validar solução em 4 partes."]
    key_terms:
      - term: "Solução"
        role: "Conferência."
  - type: exercise
    id: cap01-ex-01
    number: 1
    level: application
    title: "Aplicação sem sanity_check e insight"
    prompt:
      - type: paragraph
        text: "Enunciado."
    hint:
      - type: paragraph
        text: "Dica."
    solution:
      strategy: "Estratégia."
      steps:
        - type: paragraph
          text: "Passo."
`,
    });

    const resProfile = validateBook(dirProfile, { checkCatalog: false });
    expect(resProfile.ok).toBe(false);
    expect(
      resProfile.errors.some(
        (e) => e.rule === 12 && e.path.includes('sanity_check'),
      ),
    ).toBe(true);
    expect(
      resProfile.errors.some((e) => e.rule === 12 && e.path.includes('insight')),
    ).toBe(true);
  });

  it('rejeita SubBlock ilegal (callout aninhado e paragraph com lead: true) (Regra 13)', () => {
    const dir = createSyntheticBook('fixture-subblock', {
      cap01Yaml: `id: cap01
kind: chapter
number: "01"
title: "Teste SubBlock ilegal"
summary: "Aninhamento proibido."
status: rascunho
blocks:
  - type: chapter_contract
    context: "Contexto."
    prerequisites: ["Nenhum."]
    objectives: ["Detectar SubBlock ilegal."]
    key_terms:
      - term: "SubBlock"
        role: "Whitelist de 7 blocos."
  - type: callout
    variant: note
    title: "Externo"
    blocks:
      - type: callout
        variant: intuition
        title: "Aninhado ilegal"
        blocks:
          - type: paragraph
            text: "Proibido."
  - type: checkpoint
    id: cap01-chk-lead
    title: "Checkpoint com lead ilegal"
    prompt: "Pergunta?"
    answer:
      - type: paragraph
        lead: true
        text: "lead: true proibido em SubBlock."
`,
    });

    const result = validateBook(dir, { checkCatalog: false });
    expect(result.ok).toBe(false);
    expect(result.errors.length).toBeGreaterThanOrEqual(2);
  });

  it('rejeita codewalk.annotations[].lines fora dos limites do código (Regra 11)', () => {
    const dir = createSyntheticBook('fixture-codewalk-lines', {
      cap01Yaml: `id: cap01
kind: chapter
number: "01"
title: "Teste limites de codewalk"
summary: "Linha fora do total de linhas."
status: rascunho
blocks:
  - type: chapter_contract
    context: "Contexto."
    prerequisites: ["Nenhum."]
    objectives: ["Detectar linha fora dos limites."]
    key_terms:
      - term: "Codewalk"
        role: "Código anotado."
  - type: codewalk
    title: "Código de 2 linhas"
    language: python
    executable: false
    code: |
      a = 1
      b = 2
    annotations:
      - lines: "1-5"
        note: "Linha 5 não existe."
`,
    });

    const result = validateBook(dir, { checkCatalog: false });
    expect(result.ok).toBe(false);
    expect(
      result.errors.some((e) => e.message.includes('excede o total de linhas')),
    ).toBe(true);
  });

  it('aceita chapter_contract sem key_terms nem context no perfil academico e rejeita capítulo órfão (Regra 2)', () => {
    const dir = createSyntheticBook('fixture-keyterms-orphan', {
      cap01Yaml: `id: cap01
kind: chapter
number: "01"
title: "Sem key_terms e sem context"
summary: "key_terms e context agora são opcionais em todos os perfis."
status: rascunho
blocks:
  - type: chapter_contract
    prerequisites: ["Nenhum."]
    objectives: ["Testar key_terms e context opcionais."]
  - type: paragraph
    text: "Conteúdo."
`,
      extraChapters: {
        cap99: `id: cap99
kind: chapter
number: "99"
title: "Órfão"
summary: "Não listado em book.yaml."
status: rascunho
blocks:
  - type: chapter_contract
    prerequisites: ["Nenhum."]
    objectives: ["Ser órfão."]
`,
      },
    });

    const result = validateBook(dir, { checkCatalog: false });
    expect(result.ok).toBe(false);
    expect(
      result.errors.some((e) => e.path.includes('key_terms')),
    ).toBe(false);
    expect(
      result.errors.some(
        (e) => e.rule === 2 && e.file === 'chapters/cap99.yaml',
      ),
    ).toBe(true);
  });

  it('emite warning quando reading_time_min diverge mais de 30% da estimativa (Regra 11) e verifyBook retorna N/A sem código executável', () => {
    const dir = createSyntheticBook('fixture-reading-time', {
      cap01Yaml: `id: cap01
kind: chapter
number: "01"
title: "Teste reading_time_min"
summary: "Tempo informado muito maior que o texto."
status: rascunho
reading_time_min: 15
blocks:
  - type: chapter_contract
    context: "Contexto curto."
    prerequisites: ["Nenhum."]
    objectives: ["Gerar aviso de tempo de leitura."]
    key_terms:
      - term: "Tempo"
        role: "Estimativa."
  - type: paragraph
    text: "Apenas uma frase breve."
`,
    });

    const valRes = validateBook(dir, { checkCatalog: false });
    expect(valRes.ok).toBe(true);
    expect(
      valRes.warnings.some(
        (w) => w.rule === 11 && w.path === 'reading_time_min',
      ),
    ).toBe(true);

    const verRes = verifyBook(dir);
    expect(verRes.ok).toBe(true);
    expect(verRes.notApplicable).toBe(true);
  });

  it('aprova os 4 novos blocos (figure, gallery, timeline, chart) com assets físicos, citações, KaTeX e âncoras', () => {
    const dir = createSyntheticBook('fixture-new-blocks-ok', {
      cap01Yaml: `id: cap01
kind: chapter
number: "01"
title: "Novos blocos editoriais"
summary: "Valida figure, gallery, timeline e chart."
status: rascunho
blocks:
  - type: chapter_contract
    context: "Apresenta os novos blocos de mídia e dados."
    prerequisites: ["Nenhum."]
    objectives: ["Validar figure, gallery, timeline e chart."]
    key_terms:
      - term: "Prancha"
        role: "Bloco visual editorial."
  - type: paragraph
    lead: true
    text: "Consulte a [prancha principal](#cap01-fig-1) e o [gráfico](#cap01-chart-1)."
  - type: figure
    id: cap01-fig-1
    title: "Prancha com $H(X)$"
    src: "assets/images/foto.png"
    src_dark: "assets/images/foto-dark.svg"
    theme_mode: frame
    kind: archival
    layout: split
    body: "Comentário analítico lateral baseado em [@shannon1948]."
    hotspots:
      - x: 30
        y: 60
        label: "Detalhe $A$"
        note: "Explicação do detalhe citado em [@shannon1948]."
    caption: "Legenda com *itálico*."
    alt: "Descrição acessível da prancha."
    year: 1948
    credit: "Acervo de [@shannon1948]."
    license: "Domínio público"
  - type: gallery
    id: cap01-gal-1
    title: "Comparação visual"
    mode: compare
    items:
      - src: "assets/images/foto.png"
        label: "Antes"
        caption: "Versão inicial."
        alt: "Imagem antes."
      - src: "assets/images/foto-dark.svg"
        label: "Depois"
        caption: "Versão revisada."
        alt: "Imagem depois."
    caption: "Legenda geral da galeria."
  - type: timeline
    id: cap01-tl-1
    title: "Marcos da teoria da informação"
    events:
      - date: "1948"
        title: "Artigo fundador"
        summary: "Shannon formaliza a entropia $H$."
        details: "Publicação no *Bell System Technical Journal* [@shannon1948]."
        tag: "Teoria"
        cite: shannon1948
      - date: "1950–1960"
        title: "Expansão"
        summary: "Códigos corretores de erro ganham escala."
    caption: "Linha do tempo resumida."
  - type: chart
    id: cap01-chart-1
    title: "Entropia binária $H(p)$"
    kind: line
    x_label: "Probabilidade $p$"
    y_label: "Entropia"
    y_unit: "bits"
    y_min: 0
    y_max: 1.2
    labels: ["0.0", "0.5", "1.0"]
    series:
      - name: "H(p)"
        values: [0, 1, 0]
        style: solid
    annotations:
      - axis: x
        at: "0.5"
        label: "Máximo"
      - axis: y
        at: 1
        label: "1 bit"
    caption: "Curva da entropia binária."
    alt: "Gráfico em sino com pico em p = 0,5 e valor 1 bit."
    source: "Calculado segundo [@shannon1948]."
  - type: references
    items:
      - cite: shannon1948
        context: "Fonte central do capítulo."
`,
    });

    // Criar os assets físicos sob assets/images/
    const imagesDir = path.join(dir, 'assets', 'images');
    fs.mkdirSync(imagesDir, { recursive: true });
    fs.writeFileSync(path.join(imagesDir, 'foto.png'), Buffer.from([0x89, 0x50, 0x4e, 0x47]));
    fs.writeFileSync(
      path.join(imagesDir, 'foto-dark.svg'),
      '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10"></svg>\n',
      'utf8',
    );

    const result = validateBook(dir, { checkCatalog: false });
    expect(result.errors).toEqual([]);
    expect(result.ok).toBe(true);
    expect(result.stats.totalBlocks).toBe(7);
    expect(result.stats.totalWords).toBeGreaterThan(50);
  });

  it('rejeita assets ausentes em figure/gallery, citação inexistente em timeline e KaTeX inválido em figure/chart', () => {
    const dir = createSyntheticBook('fixture-new-blocks-errors', {
      cap01Yaml: `id: cap01
kind: chapter
number: "01"
title: "Erros nos novos blocos"
summary: "Exercita erros determinísticos em figure, gallery, timeline e chart."
status: rascunho
blocks:
  - type: chapter_contract
    context: "Contexto."
    prerequisites: ["Nenhum."]
    objectives: ["Detectar erros nos 4 novos blocos."]
    key_terms:
      - term: "Validação"
        role: "Checagem determinística."
  - type: figure
    src: "assets/images/ausente.png"
    src_dark: "assets/images/ausente-dark.webp"
    hotspots:
      - x: 50
        y: 50
        label: "Ponto"
        note: 'KaTeX quebrado $\\frac{1}{2$ no hotspot.'
    caption: "Legenda."
    alt: "Alt."
  - type: gallery
    mode: grid
    columns: 2
    items:
      - src: "assets/images/gal-ausente-1.jpg"
        caption: "Item 1."
        alt: "Alt 1."
      - src: "assets/images/gal-ausente-2.svg"
        src_dark: "assets/images/gal-ausente-2-dark.png"
        caption: "Item 2."
        alt: "Alt 2."
  - type: timeline
    events:
      - date: "1948"
        title: "Evento com cite inexistente"
        summary: "Resumo."
        cite: chave-fantasma
      - date: "1950"
        title: "Evento 2"
        summary: "Resumo."
        details: "Detalhe citando [@outra-fantasma]."
  - type: chart
    title: "Gráfico com KaTeX quebrado"
    kind: bar
    labels: ["A", "B"]
    series:
      - name: "S1"
        values: [1, 2]
    caption: 'Fórmula inválida $\\comandoFalso{x}$.'
    alt: "Alt."
`,
    });

    const result = validateBook(dir, { checkCatalog: false });
    expect(result.ok).toBe(false);

    // Regra 8: 2 assets ausentes em figure + 3 em gallery = 5
    const rule8 = result.errors.filter((e) => e.rule === 8);
    expect(rule8.length).toBe(5);

    // Regra 7: 1 cite em timeline.events[0].cite + 1 citação inline em timeline.events[1].details = 2
    const rule7 = result.errors.filter((e) => e.rule === 7);
    expect(rule7.length).toBe(2);

    // Regra 6: 1 KaTeX quebrado em figure.hotspots[0].note + 1 em chart.caption = 2
    const rule6 = result.errors.filter((e) => e.rule === 6);
    expect(rule6.length).toBe(2);
  });

  it('rejeita violações estruturais de schema em figure (split sem body), gallery (compare com 3 itens) e chart (values !== labels)', () => {
    const dirSplit = createSyntheticBook('fixture-figure-split', {
      cap01Yaml: `id: cap01
kind: chapter
number: "01"
title: "Figure split sem body"
summary: "Erro de schema."
status: rascunho
blocks:
  - type: chapter_contract
    context: "Contexto."
    prerequisites: ["Nenhum."]
    objectives: ["Testar split."]
    key_terms:
      - term: "Split"
        role: "Layout."
  - type: figure
    src: "assets/cover.svg"
    layout: split
    caption: "Legenda."
    alt: "Alt."
`,
    });
    const resSplit = validateBook(dirSplit, { checkCatalog: false });
    expect(resSplit.ok).toBe(false);
    expect(
      resSplit.errors.some((e) => e.message.includes('figure.body é obrigatório')),
    ).toBe(true);

    const dirCompare = createSyntheticBook('fixture-gallery-compare', {
      cap01Yaml: `id: cap01
kind: chapter
number: "01"
title: "Gallery compare com 3 itens"
summary: "Erro de schema."
status: rascunho
blocks:
  - type: chapter_contract
    context: "Contexto."
    prerequisites: ["Nenhum."]
    objectives: ["Testar compare."]
    key_terms:
      - term: "Compare"
        role: "Galeria."
  - type: gallery
    mode: compare
    items:
      - src: "assets/cover.svg"
        caption: "A"
        alt: "A"
      - src: "assets/cover.svg"
        caption: "B"
        alt: "B"
      - src: "assets/cover.svg"
        caption: "C"
        alt: "C"
`,
    });
    const resCompare = validateBook(dirCompare, { checkCatalog: false });
    expect(resCompare.ok).toBe(false);
    expect(
      resCompare.errors.some((e) => e.message.includes('exatamente 2 itens')),
    ).toBe(true);

    const dirChart = createSyntheticBook('fixture-chart-mismatch', {
      cap01Yaml: `id: cap01
kind: chapter
number: "01"
title: "Chart desalinhado"
summary: "Erro de schema."
status: rascunho
blocks:
  - type: chapter_contract
    context: "Contexto."
    prerequisites: ["Nenhum."]
    objectives: ["Testar chart."]
    key_terms:
      - term: "Chart"
        role: "Gráfico."
  - type: chart
    title: "Desalinhado"
    kind: line
    labels: ["2020", "2021", "2022"]
    series:
      - name: "S1"
        values: [1, 2]
    caption: "Legenda."
    alt: "Alt."
`,
    });
    const resChart = validateBook(dirChart, { checkCatalog: false });
    expect(resChart.ok).toBe(false);
    expect(
      resChart.errors.some((e) => e.message.includes('chart.labels possui 3')),
    ).toBe(true);
  });

  it('permite chapter_contract após gancho de abertura antes do primeiro heading e rejeita após heading (Regra 3)', () => {
    const dirOk = createSyntheticBook('fixture-contract-post-hook', {
      cap01Yaml: `id: cap01
kind: chapter
number: "01"
title: "Abertura narrativa"
summary: "Gancho antes do chapter_contract."
status: rascunho
blocks:
  - type: quote
    text: "A comunicação exige uma medida precisa de surpresa."
    attribution: "Shannon"
    cite: shannon1948
  - type: paragraph
    lead: true
    text: "Um gancho motivador antes do contrato."
  - type: chapter_contract
    prerequisites: ["Nenhum."]
    objectives: ["Permitir abertura narrativa antes do contrato."]
  - type: heading
    id: cap01-sec-1
    level: 2
    text: "Primeira seção"
  - type: paragraph
    text: "Desenvolvimento."
`,
    });
    const resOk = validateBook(dirOk, { checkCatalog: false });
    expect(resOk.errors).toEqual([]);
    expect(resOk.ok).toBe(true);

    const dirBad = createSyntheticBook('fixture-contract-after-heading', {
      cap01Yaml: `id: cap01
kind: chapter
number: "01"
title: "Contrato tardio"
summary: "Contrato após heading deve falhar."
status: rascunho
blocks:
  - type: heading
    id: cap01-sec-1
    level: 2
    text: "Primeira seção"
  - type: chapter_contract
    prerequisites: ["Nenhum."]
    objectives: ["Falhar por estar após heading."]
`,
    });
    const resBad = validateBook(dirBad, { checkCatalog: false });
    expect(resBad.ok).toBe(false);
    expect(
      resBad.errors.some(
        (e) => e.rule === 3 && e.message.includes('chapter_contract'),
      ),
    ).toBe(true);
  });

  it('valida verified_by para script válido (com e sem ::simbolo), quebrado (arquivo/símbolo ausentes) e texto documental/N/A', () => {
    const dirOk = createSyntheticBook('fixture-verified-by-ok', {
      cap01Yaml: `id: cap01
kind: chapter
number: "01"
title: "Verificação retrocompatível"
summary: "Testa formatos válidos de verified_by."
status: rascunho
blocks:
  - type: chapter_contract
    prerequisites: ["Nenhum."]
    objectives: ["Validar verified_by."]
  - type: worked_example
    title: "Exemplo com símbolo"
    setup: "Setup."
    steps:
      - label: "Passo 1"
        text: "Cálculo $2 + 2 = 4$."
    verified_by: "verification/cap01_verify.py::verify_ex_1"
  - type: worked_example
    title: "Exemplo apenas com script"
    setup: "Setup."
    steps:
      - label: "Passo 1"
        text: "Cálculo simples."
    verified_by: "verification/cap01_verify.py"
  - type: worked_example
    title: "Exemplo documental"
    setup: "Setup."
    steps:
      - label: "Passo 1"
        text: "Leitura de fonte primária."
    verified_by: "Verificação documental em Shannon (1948) e verification/cap01_verify.py."
  - type: exercise
    id: cap01-ex-01
    number: 1
    level: warmup
    title: "Exercício conceitual"
    prompt:
      - type: paragraph
        text: "Explique a ideia."
    hint:
      - type: paragraph
        text: "Releia o exemplo."
    solution:
      strategy: "Argumento direto."
      steps:
        - type: paragraph
          text: "Resposta conceitual."
      verified_by: "N/A — exercício puramente conceitual"
`,
    });
    fs.mkdirSync(path.join(dirOk, 'verification'), { recursive: true });
    fs.writeFileSync(
      path.join(dirOk, 'verification', 'cap01_verify.py'),
      'def verify_ex_1():\n    assert 2 + 2 == 4\n',
      'utf8',
    );
    const resOk = validateBook(dirOk, { checkCatalog: false });
    expect(resOk.errors).toEqual([]);
    expect(resOk.ok).toBe(true);

    const dirBad = createSyntheticBook('fixture-verified-by-bad', {
      cap01Yaml: `id: cap01
kind: chapter
number: "01"
title: "Verificação quebrada"
summary: "Arquivo e símbolo ausentes em verified_by."
status: rascunho
blocks:
  - type: chapter_contract
    prerequisites: ["Nenhum."]
    objectives: ["Detectar verified_by quebrado."]
  - type: worked_example
    title: "Arquivo inexistente"
    setup: "Setup."
    steps:
      - label: "Passo 1"
        text: "Passo."
    verified_by: "verification/nao_existe.py::fn"
  - type: exercise
    id: cap01-ex-01
    number: 1
    level: warmup
    title: "Símbolo inexistente"
    prompt:
      - type: paragraph
        text: "Enunciado."
    hint:
      - type: paragraph
        text: "Dica."
    solution:
      strategy: "Estratégia."
      steps:
        - type: paragraph
          text: "Passo."
      verified_by: "verification/cap01_verify.py::simbolo_fantasma"
`,
    });
    fs.mkdirSync(path.join(dirBad, 'verification'), { recursive: true });
    fs.writeFileSync(
      path.join(dirBad, 'verification', 'cap01_verify.py'),
      'def outra_funcao():\n    pass\n',
      'utf8',
    );
    const resBad = validateBook(dirBad, { checkCatalog: false });
    expect(resBad.ok).toBe(false);
    expect(
      resBad.errors.some(
        (e) =>
          e.rule === 8 &&
          e.path.includes('verified_by') &&
          e.message.includes('nao_existe.py'),
      ),
    ).toBe(true);
    expect(
      resBad.errors.some(
        (e) =>
          e.rule === 8 &&
          e.path.includes('solution.verified_by') &&
          e.message.includes('simbolo_fantasma'),
      ),
    ).toBe(true);
  });

  it('valida figure, chart e novos campos InlineText em SubBlocks (callout, worked_example.steps[].blocks) e rejeita asset/KaTeX quebrados aninhados', () => {
    const dirOk = createSyntheticBook('fixture-subblocks-rich-ok', {
      cap01Yaml: `id: cap01
kind: chapter
number: "01"
title: "SubBlocks enriquecidos"
summary: "Testa figure/chart aninhados, steps[].blocks e novos InlineText."
status: rascunho
blocks:
  - type: chapter_contract
    prerequisites: ["Nenhum."]
    objectives: ["Validar figure/chart em SubBlock e novos campos InlineText."]
  - type: paragraph
    text: "Referência à [figura no passo](#cap01-step-fig) e ao [gráfico na nota](#cap01-sub-chart)."
  - type: callout
    variant: theorem
    id: cap01-thm-1
    title: "Teorema de teste"
    blocks:
      - type: formula
        id: cap01-eq-thm
        latex: 'H(X) \\ge 0'
        intuition: "A incerteza média de [@shannon1948] nunca é negativa para $H(X)$."
      - type: chart
        id: cap01-sub-chart
        title: "Escala logarítmica $y$"
        kind: line
        y_scale: log
        y_min: 1
        y_max: 100
        labels: ["A", "B", "C"]
        series:
          - name: "Curva"
            values: [1, 10, 100]
        annotations:
          - axis: y
            at: 10
            label: "Década"
        caption: "Crescimento exponencial [@shannon1948]."
        alt: "Gráfico em escala logarítmica de 1 a 100."
        source: "Baseado em [@shannon1948]."
    proof:
      collapsible: true
      idea: 'Ideia visível usando $p_i \\in [0, 1]$ conforme [@shannon1948].'
      blocks:
        - type: paragraph
          text: "Passo interno colapsado da demonstração."
  - type: worked_example
    title: "Exemplo com SubBlocks em passo"
    setup: "Setup."
    steps:
      - label: "Passo 1"
        text: "Observe a figura e a tabela."
        blocks:
          - type: figure
            id: cap01-step-fig
            src: "assets/cover.svg"
            caption: "Figura aninhada em passo."
            alt: "Descrição da figura aninhada."
          - type: table
            caption: "Tabela no passo."
            columns: ["Item", "Valor"]
            rows: [["$x$", "1"]]
            source: "Dados de [@shannon1948]."
          - type: quote
            variant: primary_source
            text: "A informação reduz incerteza."
            attribution: "Shannon"
            cite: shannon1948
            source_meta:
              author: "Claude E. Shannon [@shannon1948]"
              context: "Artigo original de $1948$."
            original_text: "Information resolves uncertainty."
            sourcing_note: "Tradução livre de [@shannon1948]."
`,
    });
    const resOk = validateBook(dirOk, { checkCatalog: false });
    expect(resOk.errors).toEqual([]);
    expect(resOk.ok).toBe(true);
    // proof.idea conta em visibleWords; proof.blocks colapsados contam em practiceWords
    expect(resOk.stats.visibleWords).toBeGreaterThan(0);
    expect(resOk.stats.practiceWords).toBeGreaterThan(0);
    expect(resOk.stats.totalWords).toBe(
      resOk.stats.visibleWords + resOk.stats.practiceWords,
    );

    const dirBad = createSyntheticBook('fixture-subblocks-rich-bad', {
      cap01Yaml: `id: cap01
kind: chapter
number: "01"
title: "Erros em SubBlocks e novos InlineText"
summary: "Verifica validação profunda em SubBlocks."
status: rascunho
blocks:
  - type: chapter_contract
    prerequisites: ["Nenhum."]
    objectives: ["Detectar erros aninhados."]
  - type: callout
    variant: theorem
    id: cap01-thm-bad
    title: "Teorema com erros"
    blocks:
      - type: formula
        latex: 'x = 1'
        intuition: "Citação quebrada [@naoexiste1]."
      - type: table
        caption: "Tabela."
        columns: ["A"]
        rows: [["1"]]
        source: "Fonte quebrada [@naoexiste2]."
      - type: quote
        text: "Texto."
        attribution: "Autor."
        source_meta:
          author: "Autor [@naoexiste3]"
          context: "Contexto [@naoexiste4]"
        original_text: "Original [@naoexiste5]"
        sourcing_note: "Nota [@naoexiste6]"
    proof:
      idea: "Ideia com citação quebrada [@naoexiste7]."
      blocks:
        - type: paragraph
          text: "Prova."
  - type: worked_example
    title: "Passo com figure sem asset e chart com KaTeX inválido"
    setup: "Setup."
    steps:
      - label: "Passo 1"
        text: "Texto."
        blocks:
          - type: figure
            src: "assets/images/inexistente-aninhado.png"
            caption: "Legenda."
            alt: "Alt."
          - type: chart
            title: 'Gráfico com $\\invalido{x}$'
            kind: line
            labels: ["A", "B"]
            series:
              - name: "S"
                values: [1, 2]
            caption: "Legenda."
            alt: "Alt."
`,
    });
    const resBad = validateBook(dirBad, { checkCatalog: false });
    expect(resBad.ok).toBe(false);
    // 7 citações quebradas nos novos campos InlineText
    expect(resBad.errors.filter((e) => e.rule === 7).length).toBe(7);
    // 1 asset ausente em figure aninhada dentro de worked_example.steps[0].blocks[0]
    expect(
      resBad.errors.some(
        (e) =>
          e.rule === 8 &&
          e.path.includes('steps[0].blocks[0].src'),
      ),
    ).toBe(true);
    // 1 KaTeX inválido em chart aninhado dentro de worked_example.steps[0].blocks[1]
    expect(
      resBad.errors.some(
        (e) =>
          e.rule === 6 &&
          e.path.includes('steps[0].blocks[1].title'),
      ),
    ).toBe(true);
  });

  it('rejeita chart com y_scale: log inválido (kind bar, valor <= 0 ou y_min <= 0) com Regra 11', () => {
    const dirLogBar = createSyntheticBook('fixture-chart-log-bar', {
      cap01Yaml: `id: cap01
kind: chapter
number: "01"
title: "Chart log inválido"
summary: "y_scale log em bar e valores <= 0."
status: rascunho
blocks:
  - type: chapter_contract
    prerequisites: ["Nenhum."]
    objectives: ["Rejeitar y_scale log inválido."]
  - type: chart
    title: "Barra log ilegal"
    kind: bar
    y_scale: log
    y_min: 0
    labels: ["A", "B"]
    series:
      - name: "S1"
        values: [0, 10]
    caption: "Legenda."
    alt: "Alt."
`,
    });
    const res = validateBook(dirLogBar, { checkCatalog: false });
    expect(res.ok).toBe(false);
    const rule11 = res.errors.filter((e) => e.rule === 11);
    expect(rule11.length).toBeGreaterThanOrEqual(3);
    expect(
      rule11.some((e) => e.message.includes('chart.y_scale')),
    ).toBe(true);
  });

  it('valida CATALOG.md dinamicamente mesmo sem a coluna Nota', () => {
    const dir = createSyntheticBook('fixture-catalog-no-nota');
    const catalogOkPath = path.join(TMP_ROOT, 'CATALOG-no-nota-ok.md');
    fs.writeFileSync(
      catalogOkPath,
      `# Catálogo\n\n| Vol. | Livro (\`slug\`) | Domínio | Perfil | Escopo | Versão | Status | Pré-requisitos | Artefatos |\n|---:|---|---|---|---|---|---|---|---|\n| 99 | \`fixture-catalog-no-nota\` — Livro Sintético | Teste | \`academico\` | 1 cap. | \`0.1\` | \`em_producao\` | — | [book.yaml](books/fixture-catalog-no-nota/book.yaml) |\n`,
      'utf8',
    );
    const resOk = validateBook(dir, {
      checkCatalog: true,
      catalogPath: catalogOkPath,
    });
    expect(resOk.ok).toBe(true);
    expect(resOk.warnings.filter((w) => w.file === 'CATALOG.md')).toEqual([]);

    const catalogDriftPath = path.join(TMP_ROOT, 'CATALOG-no-nota-drift.md');
    fs.writeFileSync(
      catalogDriftPath,
      `# Catálogo\n\n| Vol. | Livro (\`slug\`) | Domínio | Perfil | Escopo | Versão | Status | Pré-requisitos | Artefatos |\n|---:|---|---|---|---|---|---|---|---|\n| 99 | \`fixture-catalog-no-nota\` — Livro Sintético | Teste | \`academico\` | 1 cap. | \`0.1\` | \`publicado\` | — | [book.yaml](books/fixture-catalog-no-nota/book.yaml) |\n`,
      'utf8',
    );
    const resDrift = validateBook(dir, {
      checkCatalog: true,
      catalogPath: catalogDriftPath,
    });
    expect(resDrift.ok).toBe(true);
    expect(
      resDrift.warnings.some(
        (w) =>
          w.file === 'CATALOG.md' &&
          w.path === 'fixture-catalog-no-nota.status' &&
          w.message.includes('Status divergente'),
      ),
    ).toBe(true);
  });
});

describe('Prática Paper-First (practice/, problem_sets, hints em camadas, verifyBook e lintPracticeDocument)', () => {
  const buildBookYamlWithPractice = (
    slug: string,
    opts: {
      profile?: 'introdutorio' | 'pratico' | 'academico';
      partPractice?: string;
      problemSets?: string[];
      chapters?: string[];
    } = {},
  ) => {
    const profile = opts.profile ?? 'introdutorio';
    const chapters = opts.chapters ?? ['cap01', 'cap02'];
    const chaptersBlock = chapters.map((c) => `      - ${c}`).join('\n');
    const practiceLine = opts.partPractice
      ? `\n    practice: ${opts.partPractice}`
      : '';
    const problemSetsBlock =
      opts.problemSets && opts.problemSets.length > 0
        ? `\nproblem_sets:\n${opts.problemSets.map((p) => `  - ${p}`).join('\n')}`
        : '';

    return `slug: ${slug}
volume: "99"
domain: "Teste"
title: "Livro com Prática Paper-First"
subtitle: "Validação de practice/, problem_sets e exercícios Paper-First"
description: "Fixture sintético com cadernos de prática."
language: "pt-BR"
profile: ${profile}
status: em_producao
version: "0.1"
tags:
  - "Teste"
prerequisites:
  - "Álgebra básica."
theme:
  cover_bg: "#214c42"
  cover_ink: "#e7edce"
  cover_accent: "#cfdda7"
  accent_light: "#214c42"
  accent_dark: "#8ec3b0"
  cover_svg: "assets/cover.svg"
parts:
  - id: parte-1
    number: "Parte I"
    title: "Fundamentos"
    chapters:
${chaptersBlock}${practiceLine}${problemSetsBlock}
`;
  };

  const cap02SimpleYaml = `id: cap02
kind: chapter
number: "02"
title: "Segundo capítulo"
summary: "Capítulo auxiliar para intercalação."
status: rascunho
blocks:
  - type: chapter_contract
    prerequisites: ["Nenhum."]
    objectives: ["Servir de destino para covers_chapters e source_chapters."]
  - type: paragraph
    text: "Conteúdo do segundo capítulo."
`;

  it('aprova practice/*.yaml válido em parts[].practice e problem_sets[] com hints em camadas, alternative_approach, numeric_check verificado e ESTANTE_NUMERIC_CHECKS_JSON', () => {
    const dir = createSyntheticBook('fixture-practice-paper-first-ok', {
      bookYaml: buildBookYamlWithPractice('fixture-practice-paper-first-ok', {
        profile: 'academico',
        partPractice: 'pratica-p1',
        problemSets: ['lista-tematica'],
      }),
      extraChapters: { cap02: cap02SimpleYaml },
      practiceFiles: {
        'pratica-p1': `id: pratica-p1
kind: practice
number: "P1"
title: "Caderno de Prática da Parte I"
summary: "Exercícios intercalados dos capítulos 1 e 2."
status: rascunho
practice_time_min: 40
covers_chapters:
  - cap01
  - cap02
blocks:
  - type: paragraph
    text: "Consulte a [fórmula da dica](#p1-hint-eq) e a [via alternativa](#p1-alt-eq) caso queira comparar abordagens."
  - type: exercise
    id: p1-ex-01
    number: 1
    archetype: apply
    difficulty: 1
    paper_time_min: 5
    source_chapters: [cap01]
    title: "Aquecimento isento de sanity_check/insight por difficulty 1"
    prompt:
      - type: paragraph
        text: 'Mostre que $H(p) \\ge 0$ para qualquer distribuição discreta.'
    hints:
      - role: orientation
        blocks:
          - type: formula
            id: p1-hint-eq
            latex: 'p_i \\in [0, 1]'
            intuition: "Observe o domínio de cada probabilidade."
    solution:
      strategy: 'Analisar o sinal de cada parcela da soma de entropia.'
      steps:
        - type: paragraph
          text: 'Como cada peso probabilístico pertence ao intervalo unitário fechado, o logaritmo na base dois resulta não positivo e o sinal negativo da definição garante que todas as parcelas contribuem de modo não negativo para o total.'
  - type: exercise
    id: p1-ex-02
    number: 2
    archetype: claim_eval
    difficulty: 3
    paper_time_min: 10
    source_chapters: [cap02]
    title: "Avaliação de afirmação com verdict e audit_points"
    prompt:
      - type: paragraph
        text: "Avalie a afirmação: toda distribuição com suporte de tamanho 4 tem entropia igual a 2 bits."
    hints:
      - role: orientation
        blocks:
          - type: paragraph
            text: "Teste o caso degenerado em que toda a massa recai em um único símbolo."
    solution:
      verdict: "Falsa: 2 bits é apenas o limite superior, atingido exclusivamente na distribuição uniforme."
      strategy: "Construir um contraexemplo explícito com probabilidade concentrada."
      steps:
        - type: paragraph
          text: 'Considere a distribuição $(1, 0, 0, 0)$ sobre quatro símbolos possíveis. Pela convenção de continuidade $0 \\log_2 0 = 0$, cada termo se anula e a entropia total resulta exatamente igual a zero bits, contradizendo a igualdade universal anunciada.'
      audit_points:
        - "Contraexemplo válido pertencente ao simplex de quatro estados."
        - 'Cálculo explícito de $H(1,0,0,0) = 0 \\neq 2$.'
      common_pitfall: 'Confundir o valor máximo $\\log_2 K$ com um valor constante independente das probabilidades.'
      sanity_check: "Para a distribuição uniforme $(1/4,1/4,1/4,1/4)$, recuperamos $H = 2$ bits."
      insight: "A entropia mede a dispersão da massa probabilística, não apenas a cardinalidade do alfabeto."
  - type: exercise
    id: p1-ex-03
    number: 3
    archetype: construct
    difficulty: 4
    paper_time_min: 12
    source_chapters: [cap01]
    title: "Checagem numérica verificada com abordagem alternativa"
    prompt:
      - type: paragraph
        text: "Calcule a entropia em bits de uma distribuição uniforme sobre 16 símbolos equiprováveis e confirme a relação com o número de perguntas binárias."
    hint:
      - type: paragraph
        text: "Relacione a cardinalidade do conjunto com uma potência de dois."
    numeric_check:
      expected: 4.0
      tol_abs: 0.001
      unit: "bits"
      traps:
        - value: 16
          feedback: 'Você respondeu o número de estados $K$, e não $\\log_2 K$.'
    solution:
      strategy: "Aplicar a fórmula de Shannon para distribuição uniforme [@shannon1948]."
      steps:
        - type: paragraph
          text: 'Como cada um dos dezesseis símbolos ocorre com probabilidade $p_i = 1/16$, a soma de dezesseis parcelas idênticas produz $-16 \\cdot (1/16) \\log_2(1/16) = \\log_2 16 = 4{,}0$ bits de incerteza média.'
      alternative_approach:
        title: "Via busca binária balanceada em árvore"
        steps:
          - type: formula
            id: p1-alt-eq
            latex: '2^4 = 16 \\implies 4 \\text{ bits}'
            intuition: "Quatro perguntas binárias perfeitas distinguem dezesseis estados."
      sanity_check: "Dobrar para 32 símbolos soma exatamente 1 bit (passando a 5 bits)."
      insight: "Em distribuições uniformes, a entropia coincide com a profundidade mínima de uma árvore binária de decisão."
      verified_by: "verification/p1_verify.py::verify_uniform_16"
  - type: exercise
    id: p1-ex-04
    number: 4
    archetype: critique
    difficulty: 3
    source_chapters: [cap02]
    title: "Crítica de argumento falho"
    prompt:
      - type: paragraph
        text: "Critique o raciocínio de um aluno que afirmou que a entropia pode ser negativa quando $p_i < 0{,}5$."
    hint:
      - type: paragraph
        text: "Confira o sinal que precede o somatório na definição formal."
    solution:
      strategy: "Inspecionar o sinal negativo externo multiplicado pelo logaritmo negativo."
      steps:
        - type: paragraph
          text: "Quando uma probabilidade é menor do que um, seu logaritmo em base dois é negativo; contudo, a fórmula de Shannon inclui um sinal negativo explícito à frente da soma, invertendo cada parcela para um valor estritamente positivo."
      sanity_check: 'Para $p = 0{,}25$, $-0{,}25 \\log_2(0{,}25) = +0{,}5 > 0$.'
      insight: 'Erros de sinal na definição costumam surgir ao esquecer que $\\log_2 p_i \\le 0$ no domínio probabilístico.'
  - type: exercise
    id: p1-ex-05
    number: 5
    archetype: synthesis
    difficulty: 5
    source_chapters: [cap01, cap02]
    title: "Síntese sobre extremos da entropia"
    prompt:
      - type: paragraph
        text: "Compare os dois extremos da curva de entropia binária e interprete seu significado operacional."
    hint:
      - type: paragraph
        text: "Avalie o comportamento nas fronteiras do intervalo e no ponto médio."
    solution:
      strategy: "Contrastar incerteza máxima no ponto simétrico com determinismo nas extremidades."
      steps:
        - type: paragraph
          text: "Nas fronteiras $p = 0$ e $p = 1$, o desfecho é totalmente previsível e a entropia colapsa para zero bits. Já no ponto central $p = 0{,}5$, a concavidade estrita atinge o máximo de um bit, exigindo a maior taxa média de codificação sem perdas."
      sanity_check: "A curva é simétrica em torno de $p = 0{,}5$, pois $H(p) = H(1-p)$."
      insight: "A entropia quantifica simultaneamente incerteza a priori e limite fundamental de compressão."
`,
        'lista-tematica': `id: lista-tematica
kind: practice
number: "L1"
title: "Lista Temática de Problemas"
summary: "Lista adicional declarada em book.yaml problem_sets[]."
status: rascunho
practice_time_min: 20
covers_chapters:
  - cap01
  - cap02
blocks:
  - type: exercise
    id: lt-ex-01
    number: 1
    archetype: apply
    difficulty: 1
    source_chapters: [cap01]
    title: "Problema temático 1"
    prompt:
      - type: paragraph
        text: "Calcule a surpresa de um evento de probabilidade $1/8$."
    hint:
      - type: paragraph
        text: "Use a definição logarítmica na base dois."
    solution:
      strategy: 'Avaliar $-\\log_2(1/8)$ diretamente.'
      steps:
        - type: paragraph
          text: "Como oito equivale à terceira potência de dois, a surpresa individual de um evento com probabilidade um oitavo resulta exatamente igual a três bits de informação."
  - type: exercise
    id: lt-ex-02
    number: 2
    archetype: variation_chain
    difficulty: 2
    source_chapters: [cap02]
    title: "Problema temático 2"
    prompt:
      - type: paragraph
        text: "Compare a surpresa de eventos com probabilidades $1/4$ e $1/16$."
    hint:
      - type: paragraph
        text: "Compare as potências de dois associadas a cada fração."
    solution:
      strategy: "Aplicar o logaritmo negativo a ambas as probabilidades."
      steps:
        - type: paragraph
          text: "Um evento de probabilidade um quarto carrega dois bits de surpresa, enquanto um evento de probabilidade um dezesseis avos carrega quatro bits, ilustrando a aditividade da informação em eventos independentes."
      sanity_check: "A diferença é de exatamente 2 bits, coerente com o fator 4 de redução."
      insight: "Eventos raros carregam mais informação em escala logarítmica."
  - type: exercise
    id: lt-ex-03
    number: 3
    archetype: apply
    difficulty: 3
    source_chapters: [cap01]
    title: "Problema temático 3"
    prompt:
      - type: paragraph
        text: "Verifique a aditividade da entropia para duas moedas justas independentes."
    hint:
      - type: paragraph
        text: "Liste os quatro pares equiprováveis do espaço produto."
    solution:
      strategy: "Comparar a entropia conjunta com a soma das marginais."
      steps:
        - type: paragraph
          text: "Os quatro pares possíveis têm probabilidade um quarto cada, resultando em dois bits de entropia conjunta, o que coincide exatamente com a soma de um bit de cada moeda independente."
      sanity_check: "Para $n$ moedas justas independentes, obtém-se $n$ bits."
      insight: "Independência estatística transforma produtos de probabilidades em somas de entropias."
  - type: exercise
    id: lt-ex-04
    number: 4
    archetype: construct
    difficulty: 4
    source_chapters: [cap02]
    title: "Problema temático 4"
    prompt:
      - type: paragraph
        text: "Construa uma distribuição sobre 3 estados com entropia estritamente entre 1 e 1,5 bits."
    hint:
      - type: paragraph
        text: "Experimente uma distribuição assimétrica com um peso igual a metade."
    solution:
      strategy: "Escolher pesos diádicos $(1/2, 1/4, 1/4)$."
      steps:
        - type: paragraph
          text: 'Com pesos $(1/2, 1/4, 1/4)$, o somatório produz exatamente $0{,}5 \\cdot 1 + 0{,}25 \\cdot 2 + 0{,}25 \\cdot 2 = 1{,}5$ bit; perturbar ligeiramente para $(0{,}6, 0{,}2, 0{,}2)$ reduz a entropia para cerca de $1{,}37$ bit.'
      sanity_check: "O valor $1{,}37$ situa-se estritamente entre $1$ e $1{,}5$ bit."
      insight: "Pesos diádicos fornecem referências mentais imediatas para estimar entropias."
  - type: exercise
    id: lt-ex-05
    number: 5
    archetype: synthesis
    difficulty: 4
    source_chapters: [cap01, cap02]
    title: "Problema temático 5"
    prompt:
      - type: paragraph
        text: "Explique por que códigos de prefixo respeitam a desigualdade de Kraft."
    hint:
      - type: paragraph
        text: "Represente cada palavra-código como uma folha em uma árvore binária."
    solution:
      strategy: "Associar comprimentos de palavras a frações de folhas no nível máximo."
      steps:
        - type: paragraph
          text: 'Em uma árvore binária de profundidade máxima $L$, uma folha de profundidade $\\ell_i$ bloqueia $2^{L-\\ell_i}$ descendentes potenciais no nível final; como os subconjuntos bloqueados são disjuntos, a soma das frações $2^{-\\ell_i}$ não pode exceder a unidade.'
      sanity_check: "Para duas palavras de comprimento 1, $2^{-1} + 2^{-1} = 1$."
      insight: "A desigualdade de Kraft traduz a restrição de prefixo em um orçamento geométrico finito."
`,
      },
    });

    fs.mkdirSync(path.join(dir, 'verification'), { recursive: true });
    fs.writeFileSync(
      path.join(dir, 'verification', 'p1_verify.py'),
      'import json, math, os\n' +
        'def verify_uniform_16():\n' +
        '    h = math.log2(16)\n' +
        '    checks = json.loads(os.environ.get("ESTANTE_NUMERIC_CHECKS_JSON", "{}"))\n' +
        '    assert "p1-ex-03" in checks\n' +
        '    assert checks["p1-ex-03"]["docId"] == "pratica-p1"\n' +
        '    assert abs(h - checks["p1-ex-03"]["expected"]) <= checks["p1-ex-03"]["tol_abs"]\n' +
        'verify_uniform_16()\n',
      'utf8',
    );

    const valRes = validateBook(dir, { checkCatalog: false });
    expect(valRes.errors).toEqual([]);
    expect(valRes.warnings).toEqual([]);
    expect(valRes.ok).toBe(true);
    expect(valRes.stats.practice).toBe(2);

    const verRes = verifyBook(dir);
    expect(verRes.ok).toBe(true);
    expect(verRes.notApplicable).toBe(false);

    const lintRes = lintBook(dir);
    const p1Lint = lintRes.chapters.find((c) => c.chapterId === 'pratica-p1');
    const ltLint = lintRes.chapters.find((c) => c.chapterId === 'lista-tematica');
    expect(p1Lint?.status).toBe('VERDE');
    expect(p1Lint?.findings).toEqual([]);
    expect(ltLint?.status).toBe('VERDE');
    expect(ltLint?.findings).toEqual([]);
  });

  it('rejeita órfão em practice/, duplicata/sobreposição em problem_sets[], colisão de ID e RESERVED_DOC_IDS ("problemas")', () => {
    const dir = createSyntheticBook('fixture-practice-problem-sets-errors', {
      bookYaml: buildBookYamlWithPractice('fixture-practice-problem-sets-errors', {
        partPractice: 'pratica-p1',
        problemSets: ['pratica-p1', 'lista-dup', 'lista-dup', 'cap01', 'problemas'],
      }),
      extraChapters: { cap02: cap02SimpleYaml },
      practiceFiles: {
        'pratica-p1': `id: pratica-p1
kind: practice
number: "P1"
title: "Prática 1"
summary: "Com covers_chapters quebrado."
status: rascunho
covers_chapters: [cap01, cap99]
blocks:
  - type: exercise
    id: p1-ex-01
    number: 1
    level: warmup
    source_chapters: [cap88]
    title: "Exercício com capítulo inexistente"
    prompt:
      - type: paragraph
        text: "Enunciado."
    hint:
      - type: paragraph
        text: "Oriente-se pela definição."
    solution:
      strategy: "Estratégia."
      steps:
        - type: paragraph
          text: "Passo detalhado."
`,
        'lista-dup': `id: lista-dup
kind: practice
number: "L1"
title: "Lista duplicada"
summary: "Lista válida carregada uma vez."
status: rascunho
practice_time_min: 15
blocks:
  - type: paragraph
    text: "Conteúdo."
`,
        problemas: `id: problemas
kind: practice
number: "L2"
title: "ID reservado"
summary: "Usa ID reservado pela plataforma."
status: rascunho
practice_time_min: 15
blocks:
  - type: paragraph
    text: "Conteúdo."
`,
        'pratica-orfao': `id: pratica-orfao
kind: practice
number: "P9"
title: "Órfão"
summary: "Não referenciado em book.yaml."
status: rascunho
practice_time_min: 20
blocks:
  - type: paragraph
    text: "Conteúdo órfão."
`,
      },
    });

    const result = validateBook(dir, { checkCatalog: false });
    expect(result.ok).toBe(false);

    // Órfão em practice/
    expect(
      result.errors.some(
        (e) => e.rule === 2 && e.file === 'practice/pratica-orfao.yaml',
      ),
    ).toBe(true);
    // Sobreposição entre parts[].practice e problem_sets[]
    expect(
      result.errors.some(
        (e) =>
          e.rule === 2 &&
          e.file === 'book.yaml' &&
          e.path === 'problem_sets[0]' &&
          e.message.includes('sobrepõe-se'),
      ),
    ).toBe(true);
    // Duplicata dentro de problem_sets[]
    expect(
      result.errors.some(
        (e) =>
          e.rule === 2 &&
          e.file === 'book.yaml' &&
          e.path === 'problem_sets[2]' &&
          e.message.includes('duplicada'),
      ),
    ).toBe(true);
    // Colisão de ID entre problem_sets[] e chapters/
    expect(
      result.errors.some(
        (e) =>
          e.rule === 4 &&
          e.file === 'book.yaml' &&
          e.path === 'problem_sets[3]' &&
          e.message.includes('Colisão de ID'),
      ),
    ).toBe(true);
    // RESERVED_DOC_IDS ('problemas') em book.yaml e no documento
    expect(
      result.errors.some(
        (e) =>
          e.rule === 4 &&
          e.file === 'book.yaml' &&
          e.path === 'problem_sets[4]' &&
          e.message.includes('problemas'),
      ),
    ).toBe(true);
    expect(
      result.errors.some(
        (e) =>
          e.rule === 4 &&
          e.file === 'practice/problemas.yaml' &&
          e.path === 'id' &&
          e.message.includes('problemas'),
      ),
    ).toBe(true);
    // covers_chapters e source_chapters inválidos + warning practice_time_min
    expect(
      result.errors.some(
        (e) =>
          e.rule === 2 &&
          e.file === 'practice/pratica-p1.yaml' &&
          e.path === 'covers_chapters[1]',
      ),
    ).toBe(true);
    expect(
      result.errors.some(
        (e) =>
          e.rule === 2 &&
          e.file === 'practice/pratica-p1.yaml' &&
          e.path.includes('source_chapters[0]'),
      ),
    ).toBe(true);
    expect(
      result.warnings.some(
        (w) =>
          w.file === 'practice/pratica-p1.yaml' &&
          w.path === 'practice_time_min',
      ),
    ).toBe(true);
  });

  it('rejeita claim_eval sem verdict, hint + hints simultâneos e duplicação exata de dica vs. solução (Regra 12)', () => {
    const dirSchema = createSyntheticBook('fixture-exercise-paper-first-schema', {
      cap01Yaml: `id: cap01
kind: chapter
number: "01"
title: "Invariantes Paper-First"
summary: "Testa claim_eval sem verdict e hint XOR hints."
status: rascunho
blocks:
  - type: chapter_contract
    prerequisites: ["Nenhum."]
    objectives: ["Validar invariantes de exercise."]
  - type: exercise
    id: cap01-ex-claim-no-verdict
    number: 1
    archetype: claim_eval
    difficulty: 2
    title: "Claim eval sem verdict"
    prompt:
      - type: paragraph
        text: "Avalie se a afirmação procede."
    hint:
      - type: paragraph
        text: "Teste um caso extremo simples."
    solution:
      strategy: "Construir contraexemplo."
      steps:
        - type: paragraph
          text: "O contraexemplo refuta a afirmação."
      sanity_check: "Checagem rápida."
      insight: "Ideia central."
  - type: exercise
    id: cap01-ex-hint-and-hints
    number: 2
    archetype: apply
    difficulty: 1
    title: "Hint e hints simultâneos"
    prompt:
      - type: paragraph
        text: "Calcule o resultado."
    hint:
      - type: paragraph
        text: "Dica única."
    hints:
      - role: orientation
        blocks:
          - type: paragraph
            text: "Camada 1."
    solution:
      strategy: "Aplicação direta."
      steps:
        - type: paragraph
          text: "Resolução direta."
`,
    });

    const resSchema = validateBook(dirSchema, { checkCatalog: false });
    expect(resSchema.ok).toBe(false);
    expect(
      resSchema.errors.some(
        (e) =>
          e.rule === 12 &&
          e.message.includes('verdict é obrigatório quando archetype é "claim_eval"'),
      ),
    ).toBe(true);
    expect(
      resSchema.errors.some(
        (e) =>
          e.rule === 12 &&
          e.message.includes('não pode declarar "hint" e "hints" simultaneamente'),
      ),
    ).toBe(true);

    // Hard Gate determinístico anti-duplicação de dica vs. solution.strategy e solution.steps
    const dirDup = createSyntheticBook('fixture-hint-exact-dup', {
      cap01Yaml: `id: cap01
kind: chapter
number: "01"
title: "Duplicação exata de dica"
summary: "Rejeita dica com texto normalizado idêntico à solução sem falso positivo em fórmulas."
status: rascunho
blocks:
  - type: chapter_contract
    prerequisites: ["Nenhum."]
    objectives: ["Detectar duplicação exata de dica."]
  - type: exercise
    id: cap01-ex-dup-strategy
    number: 1
    archetype: apply
    difficulty: 1
    title: "Dica idêntica à estratégia"
    prompt:
      - type: paragraph
        text: "Resolva o problema."
    hint:
      - type: paragraph
        text: "Aplique a decomposição em valores singulares diretamente."
    solution:
      strategy: "Aplique a decomposição em valores singulares diretamente."
      steps:
        - type: paragraph
          text: "Escreva a matriz na forma fatorada e leia os valores singulares."
  - type: exercise
    id: cap01-ex-dup-step
    number: 2
    archetype: apply
    difficulty: 1
    title: "Camada de hints idêntica a parágrafo de solution.steps"
    prompt:
      - type: paragraph
        text: "Demonstre a identidade."
    hints:
      - role: key_idea
        blocks:
          - type: paragraph
            text: "Substitua a matriz ortogonal na expressão quadrática e simplifique o produto interno."
    solution:
      strategy: "Usar preservação de norma por matrizes ortogonais."
      steps:
        - type: paragraph
          text: "Substitua a matriz ortogonal na expressão quadrática e simplifique o produto interno."
  - type: exercise
    id: cap01-ex-formula-ok
    number: 3
    archetype: apply
    difficulty: 1
    title: "Fórmula idêntica não gera falso positivo"
    prompt:
      - type: paragraph
        text: "Verifique a fórmula."
    hints:
      - role: tool
        blocks:
          - type: paragraph
            text: '$A = U \\Sigma V^T$'
    solution:
      strategy: "Identificar os fatores ortogonais e diagonais."
      steps:
        - type: paragraph
          text: '$A = U \\Sigma V^T$'
`,
    });

    const resDup = validateBook(dirDup, { checkCatalog: false });
    expect(resDup.ok).toBe(false);
    expect(
      resDup.errors.some(
        (e) =>
          e.rule === 12 &&
          e.path.includes('blocks[1].hint[0].text') &&
          e.message.includes('solution.strategy'),
      ),
    ).toBe(true);
    expect(
      resDup.errors.some(
        (e) =>
          e.rule === 12 &&
          e.path.includes('blocks[2].hints[0].blocks[0].text') &&
          e.message.includes('solution.steps'),
      ),
    ).toBe(true);
    // Sem falso positivo no exercício 3 (fórmula pura)
    expect(
      resDup.errors.some((e) => e.path.includes('blocks[3]')),
    ).toBe(false);
  });

  it('exige verified_by apontando para script real em verification/ quando numeric_check está presente', () => {
    const dir = createSyntheticBook('fixture-numeric-verified-by', {
      cap01Yaml: `id: cap01
kind: chapter
number: "01"
title: "Verificação obrigatória em numeric_check"
summary: "Rejeita N/A ou script inexistente em numeric_check."
status: rascunho
blocks:
  - type: chapter_contract
    prerequisites: ["Nenhum."]
    objectives: ["Garantir verificação real em numeric_check."]
  - type: checkpoint
    id: cap01-chk-num-na
    title: "Checkpoint com N/A ilegal"
    prompt: "Quanto vale $2 + 2$?"
    numeric_check:
      expected: 4
      tol_abs: 0.01
    verified_by: "N/A — cálculo mental"
    answer:
      - type: paragraph
        text: "Vale 4."
  - type: exercise
    id: cap01-ex-num-missing
    number: 1
    level: warmup
    title: "Exercício com script ausente"
    prompt:
      - type: paragraph
        text: 'Quanto vale $3 \\times 3$?'
    hint:
      - type: paragraph
        text: "Multiplique 3 por 3."
    numeric_check:
      expected: 9
      tol_abs: 0.01
    solution:
      strategy: "Multiplicação direta."
      steps:
        - type: paragraph
          text: "Resultado: 9."
      verified_by: "verification/inexistente.py::check_nine"
`,
    });

    const result = validateBook(dir, { checkCatalog: false });
    expect(result.ok).toBe(false);
    expect(
      result.errors.some(
        (e) =>
          e.rule === 8 &&
          e.path.includes('blocks[1].verified_by') &&
          e.message.includes('numeric_check'),
      ),
    ).toBe(true);
    expect(
      result.errors.some(
        (e) =>
          e.rule === 8 &&
          e.path.includes('blocks[2].solution.verified_by') &&
          e.message.includes('inexistente.py'),
      ),
    ).toBe(true);
  });

  it('valida KaTeX e IDs duplicados em alternative_approach.steps e executa codewalk executable: true em hints[].blocks e alternative_approach.steps', () => {
    const dirBad = createSyntheticBook('fixture-alt-approach-errors', {
      cap01Yaml: `id: cap01
kind: chapter
number: "01"
title: "Erros em alternative_approach"
summary: "Valida KaTeX quebrado e IDs duplicados em alternative_approach.steps."
status: rascunho
blocks:
  - type: chapter_contract
    prerequisites: ["Nenhum."]
    objectives: ["Detectar erros em alternative_approach.steps."]
  - type: exercise
    id: cap01-ex-alt-bad
    number: 1
    archetype: apply
    difficulty: 1
    title: "Abordagem alternativa com KaTeX quebrado"
    prompt:
      - type: paragraph
        text: "Resolva o exercício."
    hint:
      - type: paragraph
        text: "Pense na fatoração."
    solution:
      strategy: "Resolução padrão."
      steps:
        - type: paragraph
          text: "Passo padrão."
      alternative_approach:
        title: 'Via com KaTeX quebrado $\\frac{1}{2$'
        steps:
          - type: formula
            id: cap01-ex-alt-bad-eq
            latex: '\\comandoInexistente{z}'
`,
    });
    const resBad = validateBook(dirBad, { checkCatalog: false });
    expect(resBad.ok).toBe(false);
    expect(
      resBad.errors.some(
        (e) => e.rule === 6 && e.path.includes('alternative_approach.title'),
      ),
    ).toBe(true);
    expect(
      resBad.errors.some(
        (e) => e.rule === 6 && e.path.includes('alternative_approach.steps[0].latex'),
      ),
    ).toBe(true);

    const dirDupId = createSyntheticBook('fixture-alt-approach-dup-id', {
      cap01Yaml: `id: cap01
kind: chapter
number: "01"
title: "ID duplicado em alternative_approach"
summary: "Rejeita colisão de ID entre solution.steps e alternative_approach.steps."
status: rascunho
blocks:
  - type: chapter_contract
    prerequisites: ["Nenhum."]
    objectives: ["Detectar ID duplicado em alternative_approach."]
  - type: exercise
    id: cap01-ex-dup-id
    number: 1
    archetype: apply
    difficulty: 1
    title: "Colisão de ID"
    prompt:
      - type: paragraph
        text: "Resolva."
    hint:
      - type: paragraph
        text: "Dica breve."
    solution:
      strategy: "Estratégia."
      steps:
        - type: formula
          id: eq-colisao
          latex: 'a = b'
      alternative_approach:
        title: "Segunda via"
        steps:
          - type: formula
            id: eq-colisao
            latex: 'b = a'
`,
    });
    const resDupId = validateBook(dirDupId, { checkCatalog: false });
    expect(resDupId.ok).toBe(false);
    expect(
      resDupId.errors.some(
        (e) => e.rule === 4 && e.message.includes('eq-colisao'),
      ),
    ).toBe(true);

    // verifyBook deve executar codewalk executable: true em hints[].blocks e alternative_approach.steps
    const dirExec = createSyntheticBook('fixture-verify-hints-alt-codewalk', {
      bookYaml: buildBookYamlWithPractice('fixture-verify-hints-alt-codewalk', {
        partPractice: 'pratica-p1',
      }),
      extraChapters: { cap02: cap02SimpleYaml },
      practiceFiles: {
        'pratica-p1': `id: pratica-p1
kind: practice
number: "P1"
title: "Caderno com codewalks aninhados"
summary: "Executa codewalks em hints[].blocks e alternative_approach.steps."
status: rascunho
practice_time_min: 15
blocks:
  - type: exercise
    id: p1-ex-cw
    number: 1
    archetype: construct
    difficulty: 1
    title: "Exercício com código executável"
    prompt:
      - type: paragraph
        text: "Verifique a soma dos primeiros inteiros."
    hints:
      - role: tool
        blocks:
          - type: codewalk
            id: p1-hint-cw
            title: "Checagem na dica"
            language: python
            executable: true
            code: |
              assert sum(range(5)) == 10
              print("hint-cw-ok")
    solution:
      strategy: "Usar a fórmula de Gauss."
      steps:
        - type: paragraph
          text: "A soma dos primeiros inteiros de 0 a 4 vale 10."
      alternative_approach:
        title: "Verificação iterativa em Python"
        steps:
          - type: codewalk
            id: p1-alt-cw
            title: "Checagem na abordagem alternativa"
            language: python
            executable: true
            code: |
              assert 4 * 5 // 2 == 10
              print("alt-cw-ok")
`,
      },
    });

    const valExec = validateBook(dirExec, { checkCatalog: false });
    expect(valExec.errors).toEqual([]);
    expect(valExec.ok).toBe(true);

    const verExec = verifyBook(dirExec);
    expect(verExec.ok).toBe(true);
    expect(
      verExec.runs.some(
        (r) => r.kind === 'codewalk' && r.label.includes('practice/pratica-p1.yaml#p1-hint-cw'),
      ),
    ).toBe(true);
    expect(
      verExec.runs.some(
        (r) => r.kind === 'codewalk' && r.label.includes('practice/pratica-p1.yaml#p1-alt-cw'),
      ),
    ).toBe(true);
  });

  it('lintPracticeDocument calibra difficulty por perfil (introdutorio vs. academico), checa variedade de archetype e dispara detectores anti-bottom-out de dicas', () => {
    // 1. Calibração de difficulty: mesma distribuição (4x nível 2 + 2x nível 3 = 67% em 1-2, 0 em >= 4)
    //    -> VERDE em introdutorio (67% <= 85% e tem nível >= 3)
    //    -> AMBER em academico (67% > 60% e 0 em nível >= 4)
    const buildSixExercisePractice = () => `id: pratica-p1
kind: practice
number: "P1"
title: "Lista calibrada por perfil"
summary: "Seis exercícios com 4 em nível 2 e 2 em nível 3."
status: rascunho
practice_time_min: 30
covers_chapters: [cap01, cap02]
blocks:
${[1, 2, 3, 4, 5, 6]
  .map((n) => {
    const diff = n <= 4 ? 2 : 3;
    const ch = n % 2 === 1 ? 'cap01' : 'cap02';
    return `  - type: exercise
    id: p1-ex-0${n}
    number: ${n}
    archetype: apply
    difficulty: ${diff}
    source_chapters: [${ch}]
    title: "Exercício ${n}"
    prompt:
      - type: paragraph
        text: "Enunciado do exercício ${n}."
    hint:
      - type: paragraph
        text: "Pense na definição."
    solution:
      strategy: "Aplicar a definição principal do tópico."
      steps:
        - type: paragraph
          text: "Resolvemos o problema ${n} aplicando diretamente a propriedade estrutural vista na seção correspondente do capítulo."
      sanity_check: "Conferência dimensional ok."
      insight: "Síntese conceitual do problema ${n}."`;
  })
  .join('\n')}
`;

    const dirIntro = createSyntheticBook('fixture-lint-diff-intro', {
      bookYaml: buildBookYamlWithPractice('fixture-lint-diff-intro', {
        profile: 'introdutorio',
        partPractice: 'pratica-p1',
      }),
      extraChapters: { cap02: cap02SimpleYaml },
      practiceFiles: { 'pratica-p1': buildSixExercisePractice() },
    });
    const lintIntro = lintBook(dirIntro).chapters.find(
      (c) => c.chapterId === 'pratica-p1',
    );
    expect(lintIntro).toBeDefined();
    expect(
      lintIntro?.findings.some((f) => f.rule === 'amber-problem-difficulty-spread'),
    ).toBe(false);

    const dirAcad = createSyntheticBook('fixture-lint-diff-acad', {
      bookYaml: buildBookYamlWithPractice('fixture-lint-diff-acad', {
        profile: 'academico',
        partPractice: 'pratica-p1',
      }),
      extraChapters: { cap02: cap02SimpleYaml },
      practiceFiles: { 'pratica-p1': buildSixExercisePractice() },
    });
    const lintAcad = lintBook(dirAcad).chapters.find(
      (c) => c.chapterId === 'pratica-p1',
    );
    expect(lintAcad).toBeDefined();
    expect(
      lintAcad?.findings.some((f) => f.rule === 'amber-problem-difficulty-spread'),
    ).toBe(true);

    // 2. Variedade de arquétipos (>= 8 exercícios anotados) + detectores anti-bottom-out
    //    (amber-hint-verdict-spoiler, amber-hint-numeric-leak, amber-hint-solution-overlap)
    const dirFlags = createSyntheticBook('fixture-lint-paper-first-flags', {
      bookYaml: buildBookYamlWithPractice('fixture-lint-paper-first-flags', {
        profile: 'academico',
        partPractice: 'pratica-p1',
        problemSets: ['lista-tematica'],
      }),
      extraChapters: { cap02: cap02SimpleYaml },
      practiceFiles: {
        'pratica-p1': `id: pratica-p1
kind: practice
number: "P1"
title: "Caderno com baixa variedade e dicas spoiler"
summary: "Exercita archetype variety e os três detectores anti-bottom-out."
status: rascunho
practice_time_min: 45
covers_chapters: [cap01, cap02]
blocks:
  - type: exercise
    id: p1-ex-01
    number: 1
    archetype: claim_eval
    difficulty: 2
    source_chapters: [cap01]
    title: "Dica entrega veredito fora de aspas"
    prompt:
      - type: paragraph
        text: "Avalie a afirmação proposta."
    hint:
      - type: paragraph
        text: "Como o contraexemplo funciona, a afirmação é falsa neste caso."
    solution:
      verdict: "Falsa."
      strategy: "Contraexemplo."
      steps:
        - type: paragraph
          text: "Basta exibir um vetor não nulo no núcleo para refutar a injetividade anunciada."
      sanity_check: "Ok."
      insight: "Ok."
  - type: exercise
    id: p1-ex-02
    number: 2
    archetype: claim_eval
    difficulty: 3
    source_chapters: [cap02]
    title: "Citação entre aspas não dispara verdict spoiler"
    prompt:
      - type: paragraph
        text: "Avalie a afirmação proposta."
    hint:
      - type: paragraph
        text: "Pergunte-se sob quais hipóteses o enunciado “é falsa” ou resiste a perturbações."
    solution:
      verdict: "Verdadeira."
      strategy: "Prova direta."
      steps:
        - type: paragraph
          text: "A positividade dos autovalores assegura a inversibilidade da transformação linear em todo o domínio."
      sanity_check: "Ok."
      insight: "Ok."
  - type: exercise
    id: p1-ex-03
    number: 3
    archetype: apply
    difficulty: 2
    source_chapters: [cap01]
    title: "Dica vaza valor esperado em numeric_check"
    prompt:
      - type: paragraph
        text: "Calcule o determinante."
    hints:
      - role: key_idea
        blocks:
          - type: paragraph
            text: "Após simplificar os cofatores, o resultado vale 42."
    numeric_check:
      expected: 42
      tol_abs: 0.01
    solution:
      strategy: "Expansão de Laplace."
      steps:
        - type: paragraph
          text: "Expandindo pela primeira linha e somando os produtos dos cofatores correspondentes, concluímos que o determinante procurado assume o valor exato quarenta e dois."
      sanity_check: "Ok."
      insight: "Ok."
      verified_by: "verification/p1_verify.py::check_42"
  - type: exercise
    id: p1-ex-04
    number: 4
    archetype: apply
    difficulty: 4
    source_chapters: [cap02]
    title: "Dica com sobreposição de 4-gramas com solution.steps"
    prompt:
      - type: paragraph
        text: "Mostre a ortogonalidade."
    hint:
      - type: paragraph
        text: "Multiplique os vetores da base ortonormal e verifique que o produto interno zera imediatamente."
    solution:
      strategy: "Cálculo direto do produto interno."
      steps:
        - type: paragraph
          text: "Multiplique os vetores da base ortonormal e verifique que o produto interno zera imediatamente em cada par distinto de índices."
      sanity_check: "Ok."
      insight: "Ok."
${[5, 6, 7, 8]
  .map(
    (n) => `  - type: exercise
    id: p1-ex-0${n}
    number: ${n}
    archetype: apply
    difficulty: 4
    source_chapters: [${n % 2 === 1 ? 'cap01' : 'cap02'}]
    title: "Exercício extra ${n}"
    prompt:
      - type: paragraph
        text: "Enunciado ${n}."
    hint:
      - type: paragraph
        text: "Observe a simetria."
    solution:
      strategy: "Explorar simetria."
      steps:
        - type: paragraph
          text: "A simetria da matriz reduz o cálculo a apenas dois termos independentes na diagonal principal."
      sanity_check: "Ok."
      insight: "Ok."`,
  )
  .join('\n')}
`,
        // Lista temática em problem_sets[] com 8 exercícios e 2 arquétipos distintos -> relaxado para >= 2 (NÃO dispara!)
        'lista-tematica': `id: lista-tematica
kind: practice
number: "L1"
title: "Lista temática com 2 arquétipos"
summary: "Em problem_sets, 2 arquétipos distintos em 8 exercícios é suficiente."
status: rascunho
practice_time_min: 40
covers_chapters: [cap01, cap02]
blocks:
${[1, 2, 3, 4, 5, 6, 7, 8]
  .map(
    (n) => `  - type: exercise
    id: lt-ex-0${n}
    number: ${n}
    archetype: ${n <= 4 ? 'apply' : 'construct'}
    difficulty: ${n <= 4 ? 2 : 4}
    source_chapters: [${n % 2 === 1 ? 'cap01' : 'cap02'}]
    title: "Problema temático ${n}"
    prompt:
      - type: paragraph
        text: "Enunciado temático ${n}."
    hint:
      - type: paragraph
        text: "Relembre o lema."
    solution:
      strategy: "Usar o lema auxiliar."
      steps:
        - type: paragraph
          text: "Aplicando o lema auxiliar sobre o subespaço gerado, obtemos diretamente a decomposição requerida no enunciado."
      sanity_check: "Ok."
      insight: "Ok."`,
  )
  .join('\n')}
`,
      },
    });
    fs.mkdirSync(path.join(dirFlags, 'verification'), { recursive: true });
    fs.writeFileSync(
      path.join(dirFlags, 'verification', 'p1_verify.py'),
      'def check_42():\n    assert 6 * 7 == 42\ncheck_42()\n',
      'utf8',
    );

    const lintFlags = lintBook(dirFlags);
    const p1Flags = lintFlags.chapters.find((c) => c.chapterId === 'pratica-p1');
    const ltFlags = lintFlags.chapters.find((c) => c.chapterId === 'lista-tematica');

    expect(p1Flags).toBeDefined();
    // 8 exercícios em pratica-p1 com apenas 2 arquétipos distintos (claim_eval, apply) -> dispara (< 3)
    expect(
      p1Flags?.findings.some((f) => f.rule === 'amber-problem-archetype-variety'),
    ).toBe(true);
    // amber-hint-verdict-spoiler apenas no exercício 1 (não no exercício 2 onde está entre aspas)
    const verdictSpoilers =
      p1Flags?.findings.filter((f) => f.rule === 'amber-hint-verdict-spoiler') ?? [];
    expect(verdictSpoilers.length).toBe(1);
    expect(verdictSpoilers[0]?.location).toBe('blocks[0].hint');
    // amber-hint-numeric-leak no exercício 3
    expect(
      p1Flags?.findings.some(
        (f) => f.rule === 'amber-hint-numeric-leak' && f.location === 'blocks[2].hints[0]',
      ),
    ).toBe(true);
    // amber-hint-solution-overlap no exercício 4
    expect(
      p1Flags?.findings.some(
        (f) => f.rule === 'amber-hint-solution-overlap' && f.location === 'blocks[3].hint',
      ),
    ).toBe(true);

    // Em problem_sets ('book'), 2 arquétipos distintos em 8 exercícios NÃO dispara amber-problem-archetype-variety
    expect(ltFlags).toBeDefined();
    expect(
      ltFlags?.findings.some((f) => f.rule === 'amber-problem-archetype-variety'),
    ).toBe(false);
  });

  it('lintPracticeDocument acusa RED (<5 exercícios e falha de intercalação)', () => {
    const dir = createSyntheticBook('fixture-practice-lint-red', {
      bookYaml: buildBookYamlWithPractice('fixture-practice-lint-red', {
        profile: 'introdutorio',
        partPractice: 'pratica-p1',
      }),
      extraChapters: { cap02: cap02SimpleYaml },
      practiceFiles: {
        'pratica-p1': `id: pratica-p1
kind: practice
number: "P1"
title: "Caderno incompleto"
summary: "Apenas 3 exercícios e todos do mesmo capítulo."
status: rascunho
practice_time_min: 15
covers_chapters:
  - cap01
  - cap02
blocks:
${[1, 2, 3]
  .map(
    (n) => `  - type: exercise
    id: p1-ex-0${n}
    number: ${n}
    level: warmup
    source_chapters: [cap01]
    title: "Questão ${n}"
    prompt:
      - type: paragraph
        text: "Pergunta ${n}."
    hint:
      - type: paragraph
        text: "Pista ${n}."
    solution:
      strategy: "Estratégia."
      steps:
        - type: paragraph
          text: "Passo detalhado da questão ${n}."`,
  )
  .join('\n')}
`,
      },
    });

    const lintRes = lintBook(dir);
    const practiceLint = lintRes.chapters.find((c) => c.chapterId === 'pratica-p1');
    expect(practiceLint).toBeDefined();
    expect(practiceLint?.status).toBe('VERMELHO');

    const rules = new Set(practiceLint?.findings.map((f) => f.rule));
    expect(rules.has('red-practice-min-exercises')).toBe(true);
    expect(rules.has('red-practice-no-interleaving')).toBe(true);
  });
});

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { afterAll, describe, expect, it } from '../app/node_modules/vitest/dist/index.js';
import { validateBook } from './validate-book';
import { verifyBook } from './verify-book';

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

  return bookDir;
}

describe('validateBook e verifyBook em livros reais e executáveis', () => {
  it('aprova livro publicado do catálogo com ok: true e zero erros', () => {
    const result = validateBook(PUBLISHED_BOOK_DIR, { checkCatalog: true });
    expect(result.errors).toEqual([]);
    expect(result.ok).toBe(true);
    expect(result.stats.slug).toBe('fundamentos-dl-mlp');
    expect(result.stats.chapters).toBeGreaterThanOrEqual(1);
    expect(result.stats.totalBlocks).toBeGreaterThan(15);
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

  it('rejeita widget desconhecido e props inválidas de widget registrado (Regra 9)', () => {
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
  - type: interactive_lab
    id: cap01-lab-bad-props
    title: "Lab com props inválidas"
    widget: svd-geometry-lab
    props:
      a11: 999
    predict_prompt: "Preveja o resultado."
    fallback_summary: "Resumo de acessibilidade."
`,
    });

    const result = validateBook(dir, { checkCatalog: false });
    expect(result.ok).toBe(false);
    const rule9 = result.errors.filter((e) => e.rule === 9);
    expect(rule9.length).toBe(2);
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

  it('rejeita chapter_contract sem key_terms no perfil academico e capítulo órfão (Regras 2 e 11)', () => {
    const dir = createSyntheticBook('fixture-keyterms-orphan', {
      cap01Yaml: `id: cap01
kind: chapter
number: "01"
title: "Sem key_terms"
summary: "Omissão de key_terms em perfil academico."
status: rascunho
blocks:
  - type: chapter_contract
    context: "Contexto."
    prerequisites: ["Nenhum."]
    objectives: ["Testar key_terms."]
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
    context: "Contexto."
    prerequisites: ["Nenhum."]
    objectives: ["Ser órfão."]
    key_terms:
      - term: "Órfão"
        role: "Não referenciado."
`,
      },
    });

    const result = validateBook(dir, { checkCatalog: false });
    expect(result.ok).toBe(false);
    expect(
      result.errors.some((e) => e.rule === 11 && e.path.includes('key_terms')),
    ).toBe(true);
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
});

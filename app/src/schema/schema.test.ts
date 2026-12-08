import { describe, it, expect } from 'vitest';
import {
  AnimationBlockSchema,
  BlockSchema,
  BookMetaSchema,
  CalloutBlockSchema,
  ChapterContractBlockSchema,
  ChapterDocumentSchema,
  ChartBlockSchema,
  CheckpointBlockSchema,
  CodewalkBlockSchema,
  DiagramBlockSchema,
  EpistemicModeSchema,
  ExerciseAlternativeApproachSchema,
  ExerciseArchetypeSchema,
  ExerciseBlockSchema,
  ExerciseDifficultySchema,
  ExerciseSolutionSchema,
  FigureBlockSchema,
  FormulaBlockSchema,
  GalleryBlockSchema,
  HeadingBlockSchema,
  HintLayerSchema,
  HintRoleSchema,
  NumericCheckSchema,
  QuoteBlockSchema,
  ReferencesFileSchema,
  SubBlockSchema,
  TableBlockSchema,
  TimelineBlockSchema,
  WorkedExampleBlockSchema,
  extractCitations,
  extractInlineMath,
  extractLinks,
  hasAsciiControlChars,
  parseInlineText,
  stripInlineMarkup,
  validateInlineText,
  type Block,
  type ChapterDocument,
} from './index';

describe('InlineText parser e validadores (inline.ts)', () => {
  it('converte cifrão escapado US\\$ 100 e R\\$ 50 em $ literal', () => {
    const tokens = parseInlineText('O curso custa US\\$ 100 ou R\\$ 50.');
    expect(tokens).toEqual([
      { type: 'text', value: 'O curso custa US$ 100 ou R$ 50.' },
    ]);
    expect(extractInlineMath('O curso custa US\\$ 100 ou R\\$ 50.')).toEqual([]);
    expect(stripInlineMarkup('O curso custa US\\$ 100 ou R\\$ 50.')).toBe(
      'O curso custa US$ 100 ou R$ 50.',
    );
  });

  it('respeita precedência estrita: `code` > $math$ > [@cite]/[link] > **bold** > *italic*', () => {
    const input =
      'Use `$x$` e `[@falsa]` como código, mas $a * b + c$ como matemática e **negrito com *itálico*** no final.';
    const tokens = parseInlineText(input);

    expect(tokens).toEqual([
      { type: 'text', value: 'Use ' },
      { type: 'code', value: '$x$' },
      { type: 'text', value: ' e ' },
      { type: 'code', value: '[@falsa]' },
      { type: 'text', value: ' como código, mas ' },
      { type: 'math', latex: 'a * b + c' },
      { type: 'text', value: ' como matemática e ' },
      {
        type: 'bold',
        children: [
          { type: 'text', value: 'negrito com ' },
          { type: 'italic', children: [{ type: 'text', value: 'itálico' }] },
        ],
      },
      { type: 'text', value: ' no final.' },
    ]);

    expect(extractInlineMath(input)).toEqual(['a * b + c']);
    expect(extractCitations(input)).toEqual([]);
  });

  it('impede que $ dentro de `code` feche um $ solto anterior', () => {
    const input = 'O valor $x e o trecho `foo$` ficam intactos.';
    const tokens = parseInlineText(input);
    expect(tokens).toEqual([
      { type: 'text', value: 'O valor $x e o trecho ' },
      { type: 'code', value: 'foo$' },
      { type: 'text', value: ' ficam intactos.' },
    ]);
    expect(extractInlineMath(input)).toEqual([]);
  });

  it('aplica regras Pandoc para $math$ (sem espaço adjacente e sem dígito pós-fechamento)', () => {
    expect(extractInlineMath('Fórmula $\\sqrt{d_k}$ e $n$ tokens.')).toEqual([
      '\\sqrt{d_k}',
      'n',
    ]);
    expect(extractInlineMath('Preço $ 10 ou $5 e $10 não são math.')).toEqual(
      [],
    );
    expect(extractInlineMath('Com cifrão escapado: $x = \\$5$.')).toEqual([
      'x = \\$5',
    ]);
  });

  it('interpreta citações simples, com localizador e múltiplas chaves', () => {
    const input =
      'Veja [@vaswani2017attention], [@smith1776wealth, p. 42] e [@chave1; @chave2, Sec. 2].';
    const tokens = parseInlineText(input);

    expect(tokens).toEqual([
      { type: 'text', value: 'Veja ' },
      { type: 'cite', items: [{ key: 'vaswani2017attention' }] },
      { type: 'text', value: ', ' },
      {
        type: 'cite',
        items: [{ key: 'smith1776wealth', locator: 'p. 42' }],
      },
      { type: 'text', value: ' e ' },
      {
        type: 'cite',
        items: [{ key: 'chave1' }, { key: 'chave2', locator: 'Sec. 2' }],
      },
      { type: 'text', value: '.' },
    ]);

    expect(extractCitations(input)).toEqual([
      'vaswani2017attention',
      'smith1776wealth',
      'chave1',
      'chave2',
    ]);
  });

  it('interpreta links com formatação interna e URLs com parênteses', () => {
    const input =
      'Consulte [a função *softmax* e $\\sqrt{d_k}$](cap02#eq-sdpa) e [Wiki](https://en.wikipedia.org/wiki/Attention_(machine_learning)).';
    const tokens = parseInlineText(input);

    expect(tokens[1]).toEqual({
      type: 'link',
      href: 'cap02#eq-sdpa',
      label: [
        { type: 'text', value: 'a função ' },
        { type: 'italic', children: [{ type: 'text', value: 'softmax' }] },
        { type: 'text', value: ' e ' },
        { type: 'math', latex: '\\sqrt{d_k}' },
      ],
    });
    expect(extractLinks(input)).toEqual([
      'cap02#eq-sdpa',
      'https://en.wikipedia.org/wiki/Attention_(machine_learning)',
    ]);
    expect(stripInlineMarkup(input)).toBe(
      'Consulte a função softmax e \\sqrt{d_k} e Wiki.',
    );
  });

  it('não confunde multiplicação "2 * 3 * 4" com itálico e trata ***ambos***', () => {
    expect(parseInlineText('Produto 2 * 3 * 4 = 24')).toEqual([
      { type: 'text', value: 'Produto 2 * 3 * 4 = 24' },
    ]);
    expect(parseInlineText('***ênfase máxima***')).toEqual([
      {
        type: 'bold',
        children: [
          {
            type: 'italic',
            children: [{ type: 'text', value: 'ênfase máxima' }],
          },
        ],
      },
    ]);
  });

  it('bloqueia HTML cru, caractere ASCII BEL (\\x07), \\n\\n, $$ e Markdown de bloco', () => {
    expect(hasAsciiControlChars('texto normal\tcom\nquebra')).toBe(false);
    expect(hasAsciiControlChars('escape corrompido \x07pprox')).toBe(true);

    expect(validateInlineText('Expressão válida: x - y = 3.14')).toEqual([]);
    expect(
      validateInlineText('Renderiza `<dl>` sem ser HTML cru.'),
    ).toEqual([]);

    expect(validateInlineText('Texto com <div>HTML</div>').length).toBeGreaterThan(
      0,
    );
    expect(validateInlineText('Quebra <br> proibida').length).toBeGreaterThan(0);
    expect(
      validateInlineText('Fórmula corrompida \x07pprox').length,
    ).toBeGreaterThan(0);
    expect(
      validateInlineText('Parágrafo 1\n\nParágrafo 2').length,
    ).toBeGreaterThan(0);
    expect(validateInlineText('## Título indevido').length).toBeGreaterThan(0);
    expect(validateInlineText('- item de lista').length).toBeGreaterThan(0);
    expect(validateInlineText('1. item numerado').length).toBeGreaterThan(0);
    expect(validateInlineText('> citação de bloco').length).toBeGreaterThan(0);
    expect(validateInlineText('```python').length).toBeGreaterThan(0);
    expect(validateInlineText('$$x^2$$').length).toBeGreaterThan(0);
    expect(validateInlineText('---').length).toBeGreaterThan(0);
    expect(
      validateInlineText('Veja [capítulo](cap01)', { allowLinks: false }).length,
    ).toBeGreaterThan(0);
  });
});

describe('Schemas de livro (BookMetaSchema e ReferencesFileSchema)', () => {
  it('valida book.yaml completo e rejeita campos extras ou cor inválida', () => {
    const validBook = {
      slug: 'transformers-llms',
      volume: '01',
      domain: 'Inteligência Artificial',
      title: 'Transformers e Grandes Modelos de Linguagem',
      subtitle: 'Da tokenização ao alinhamento, passo a passo',
      description: 'Jornada completa da intuição geométrica à implementação.',
      language: 'pt-BR',
      profile: 'academico',
      status: 'em_producao',
      version: '0.1',
      tags: ['IA', 'LLMs'],
      prerequisites: ['Álgebra linear básica'],
      related_books: ['algebra-linear-visual'],
      theme: {
        cover_bg: '#214c42',
        cover_ink: '#e7edce',
        cover_accent: '#cfdda7',
        accent_light: '#214c42',
        accent_dark: '#8ec3b0',
        cover_svg: 'assets/cover.svg',
      },
      parts: [
        {
          id: 'parte-1',
          number: 'Parte I',
          title: 'Do texto aos vetores',
          chapters: ['cap00', 'cap01'],
        },
      ],
      appendices: ['apendice-a'],
    };

    expect(BookMetaSchema.safeParse(validBook).success).toBe(true);
    for (const mode of EpistemicModeSchema.options) {
      expect(
        BookMetaSchema.safeParse({ ...validBook, epistemic_mode: mode })
          .success,
      ).toBe(true);
    }
    expect(
      BookMetaSchema.safeParse({ ...validBook, epistemic_mode: 'invalido' })
        .success,
    ).toBe(false);
    expect(
      BookMetaSchema.safeParse({ ...validBook, campo_extra: true }).success,
    ).toBe(false);
    expect(
      BookMetaSchema.safeParse({
        ...validBook,
        theme: { ...validBook.theme, cover_bg: '#fff' },
      }).success,
    ).toBe(false);
  });

  it('valida references.yaml e rejeita chaves duplicadas', () => {
    const validRefs = {
      references: [
        {
          id: 'vaswani2017attention',
          type: 'paper',
          authors: 'Ashish Vaswani et al.',
          year: 2017,
          title: 'Attention Is All You Need',
          venue: 'NeurIPS',
          url: 'https://arxiv.org/abs/1706.03762',
        },
        {
          id: 'euclides',
          type: 'primary_source',
          authors: 'Euclides',
          year: 'c. 300 a.C.',
          title: 'Os Elementos',
        },
      ],
    };

    expect(ReferencesFileSchema.safeParse(validRefs).success).toBe(true);
    expect(
      ReferencesFileSchema.safeParse({
        references: [validRefs.references[0], validRefs.references[0]],
      }).success,
    ).toBe(false);
  });
});

describe('Catálogo completo dos 21 blocos atômicos e ChapterDocumentSchema', () => {
  const allTwentyOneBlocks: Block[] = [
    // 1. chapter_contract
    {
      type: 'chapter_contract',
      context: 'Conectamos o capítulo anterior ao problema de atenção.',
      prerequisites: ['Produto interno e função *softmax*.'],
      objectives: ['Derivar a variância do produto interno.'],
      key_terms: [
        { term: 'Consulta ($\\mathbf{q}$)', role: 'Vetor de busca do token.' },
      ],
    },
    // 2. heading
    {
      type: 'heading',
      id: 'cap02-intro',
      level: 2,
      text: 'Atenção por produto interno escalonado',
    },
    // 3. paragraph (com lead: true)
    {
      type: 'paragraph',
      lead: true,
      text: 'O mecanismo de atenção [@vaswani2017attention] pondera valores conforme afinidade.',
    },
    // 4. list
    {
      type: 'list',
      style: 'definition',
      items: [
        { title: 'Consulta', text: 'O que o token busca.' },
        { title: 'Chave', text: 'O que cada token anuncia.' },
      ],
    },
    // 5. divider
    {
      type: 'divider',
      label: 'Da intuição à matemática',
    },
    // 6. callout (theorem com id e proof)
    {
      type: 'callout',
      variant: 'theorem',
      id: 'cap02-thm-variancia',
      title: 'Variância do produto interno',
      blocks: [
        {
          type: 'paragraph',
          text: 'Se $q_i, k_i$ são independentes com média $0$ e variância $1$, então $\\operatorname{Var}(\\mathbf{q}\\cdot\\mathbf{k}) = d_k$.',
        },
      ],
      proof: {
        collapsible: false,
        blocks: [
          {
            type: 'formula',
            latex: '\\operatorname{Var}\\left(\\sum_{i=1}^{d_k} q_i k_i\\right) = d_k',
          },
        ],
      },
    },
    // 7. quote
    {
      type: 'quote',
      text: 'Atenção é tudo de que você precisa.',
      attribution: 'Vaswani et al., *Attention Is All You Need*',
      cite: 'vaswani2017attention',
    },
    // 8. formula
    {
      type: 'formula',
      id: 'cap02-eq-sdpa',
      numbered: true,
      label: '(2.1)',
      latex: '\\operatorname{Attention}(\\mathbf{Q},\\mathbf{K},\\mathbf{V}) = \\operatorname{softmax}\\left(\\frac{\\mathbf{Q}\\mathbf{K}^\\top}{\\sqrt{d_k}}\\right)\\mathbf{V}',
      annotations: [
        { symbol: '\\sqrt{d_k}', meaning: 'Fator de escala.' },
      ],
    },
    // 9. table
    {
      type: 'table',
      id: 'cap02-tab-escala',
      caption: 'Efeito de $d_k$ na variância',
      columns: ['$d_k$', 'Variância sem escala'],
      align: ['right', 'right'],
      rows: [
        ['64', '64'],
        ['512', '512'],
      ],
    },
    // 10. worked_example (com passo faded)
    {
      type: 'worked_example',
      id: 'cap02-ex-calculo',
      title: 'Exemplo 2.1: Produto escalonado',
      setup: 'Considere $\\mathbf{q} = (1, 1)$ e $\\mathbf{k} = (2, 0)$ com $d_k = 2$.',
      steps: [
        {
          label: 'Produto interno',
          text: 'Calculamos $\\mathbf{q} \\cdot \\mathbf{k} = 2$.',
          formula: '1 \\cdot 2 + 1 \\cdot 0 = 2',
        },
        {
          label: 'Escalonamento',
          faded: true,
          prompt: 'Divida o resultado anterior por $\\sqrt{d_k}$.',
          text: 'Obtemos $2 / \\sqrt{2} = \\sqrt{2} \\approx 1{,}414$.',
        },
      ],
      takeaway: 'A escala mantém os *logits* moderados.',
      verified_by: 'verification/cap02_verify.py::ex_2_1',
    },
    // 11. checkpoint
    {
      type: 'checkpoint',
      id: 'cap02-chk-escala',
      title: 'Previsão rápida',
      prompt: 'O que acontece com o gradiente da *softmax* se $d_k = 512$ sem escala?',
      answer: [
        {
          type: 'paragraph',
          text: 'Os gradientes tendem a zero devido à saturação.',
        },
      ],
    },
    // 12. codewalk
    {
      type: 'codewalk',
      id: 'cap02-code-sdpa',
      title: 'Atenção escalonada em Python',
      language: 'python',
      executable: true,
      code: 'scores = (Q @ K.T) / math.sqrt(d_k)\nweights = softmax(scores)\nout = weights @ V',
      annotations: [
        {
          lines: '1',
          note: 'Calcula *scores* escalonados.',
          shape: '(n, n)',
          eq_ref: '#cap02-eq-sdpa',
        },
        {
          lines: '2-3',
          note: 'Normaliza e pondera valores.',
        },
      ],
    },
    // 13. diagram
    {
      type: 'diagram',
      id: 'cap02-diag-fluxo',
      title: 'Fluxo de dados da atenção',
      engine: 'mermaid',
      source: 'flowchart LR\n  Q --> S[Scores]\n  K --> S\n  S --> Out',
      caption: 'Pipeline básico de atenção.',
      alt: 'Fluxograma conectando Q e K aos Scores e à saída.',
    },
    // 14. interactive_lab
    {
      type: 'interactive_lab',
      id: 'cap02-lab-sdpa',
      title: 'Saturação da *softmax*',
      widget: 'sdpa-scale-lab',
      props: { default_dk: 64, scaled: false },
      predict_prompt: 'Preveja o comportamento ao elevar $d_k$ de $4$ para $512$.',
      instructions: 'Arraste o controle de dimensão.',
      fallback_summary: 'Sem escalonamento, a distribuição satura rapidamente.',
    },
    // 15. animation (manim_video)
    {
      type: 'animation',
      id: 'cap02-anim-rotacao',
      title: 'Projeção de consultas e chaves',
      engine: 'manim_video',
      src: 'assets/animations/sdpa.mp4',
      poster: 'assets/animations/sdpa.png',
      steps: [
        { time_s: 0, label: 'Entrada', note: 'Vetores iniciais.' },
        { time_s: 4.5, label: 'Produto interno', note: 'Alinhamento angular.' },
      ],
      caption: 'Visualização contínua da atenção.',
      alt: 'Animação de vetores se alinhando e ponderando valores.',
    },
    // 16. exercise (regular + guiding)
    {
      type: 'exercise',
      id: 'cap02-ex-guiding',
      level: 'guiding',
      title: 'Reflexão aberta',
      prompt: [
        {
          type: 'paragraph',
          text: 'Que fenômenos linguísticos exigem dependências de longa distância?',
        },
      ],
    },
    {
      type: 'exercise',
      id: 'cap02-ex-01',
      number: 1,
      level: 'warmup',
      title: 'Escalonamento numérico',
      prompt: [
        {
          type: 'paragraph',
          text: 'Calcule o fator de escala para $d_k = 64$.',
        },
      ],
      hint: [
        {
          type: 'paragraph',
          text: 'Avalie $1/\\sqrt{64}$.',
        },
      ],
      solution: {
        strategy: 'Substituímos $d_k = 64$ diretamente na raiz.',
        steps: [
          {
            type: 'formula',
            latex: '\\frac{1}{\\sqrt{64}} = \\frac{1}{8} = 0{,}125',
          },
        ],
        sanity_check: 'Como $64 > 1$, o fator deve ser menor que $1$.',
        insight: 'O fator reduz o desvio-padrão em $8\\times$.',
      },
    },
    // 17. figure
    {
      type: 'figure',
      id: 'cap02-fig-matriz',
      title: 'Mapa de pesos de atenção',
      src: 'assets/images/atencao.png',
      src_dark: 'assets/images/atencao-dark.png',
      theme_mode: 'frame',
      kind: 'illustration',
      layout: 'split',
      body: 'A diagonal principal concentra atenção local em tokens adjacentes.',
      hotspots: [
        {
          x: 25,
          y: 75,
          label: 'Foco local',
          note: 'Peso alto entre sujeito e verbo.',
        },
      ],
      caption: 'Distribuição dos pesos após *softmax*.',
      alt: 'Mapa de calor mostrando os pesos de atenção entre tokens.',
      year: 2017,
      credit: 'Adaptado de [@vaswani2017attention].',
      license: 'CC BY 4.0',
    },
    // 18. gallery
    {
      type: 'gallery',
      id: 'cap02-gal-antes-depois',
      title: 'Com e sem fator $1/\\sqrt{d_k}$',
      mode: 'compare',
      items: [
        {
          src: 'assets/images/sem-escala.png',
          label: 'Sem escala',
          caption: 'Distribuição saturada.',
          alt: 'Histograma concentrado nos extremos.',
        },
        {
          src: 'assets/images/com-escala.png',
          label: 'Com escala',
          caption: 'Distribuição equilibrada.',
          alt: 'Histograma bem distribuído.',
        },
      ],
      caption: 'Comparação direta do escalonamento.',
    },
    // 19. timeline
    {
      type: 'timeline',
      id: 'cap02-tl-evolucao',
      title: 'Evolução dos mecanismos de atenção',
      events: [
        {
          date: '2014',
          title: 'Atenção aditiva',
          summary: 'Alinhamento dinâmico em tradução neural.',
          tag: 'Fundação',
        },
        {
          date: 'Jun. 2017',
          title: 'Arquitetura *Transformer*',
          summary: 'Autoatenção escalonada substitui recorrência.',
          details: 'Introduzido em [@vaswani2017attention].',
          tag: 'Arquitetura',
          cite: 'vaswani2017attention',
        },
      ],
      caption: 'Principais marcos históricos.',
    },
    // 20. chart
    {
      type: 'chart',
      id: 'cap02-chart-variancia',
      title: 'Variância dos *logits* por $d_k$',
      kind: 'line',
      x_label: 'Dimensão',
      y_label: 'Variância',
      y_unit: 'u.a.',
      y_min: 0,
      y_max: 600,
      labels: ['16', '64', '256', '512'],
      series: [
        { name: 'Sem escala', values: [16, 64, 256, 512], style: 'solid' },
        { name: 'Escalonado', values: [1, 1, 1, 1], style: 'dashed' },
      ],
      annotations: [
        { axis: 'x', at: '64', label: 'Padrão por cabeça' },
        { axis: 'y', at: 1, label: 'Variância unitária' },
      ],
      caption: 'Crescimento linear da variância sem normalização.',
      alt: 'Gráfico de linhas comparando variância sem escala e escalonada.',
      source: 'Simulação própria baseada em [@vaswani2017attention].',
    },
    // 21. references
    {
      type: 'references',
      items: [
        {
          cite: 'vaswani2017attention',
          context: 'Introduz a atenção por produto interno escalonado.',
        },
      ],
    },
  ];

  it('valida todos os 21 blocos atômicos dentro de um ChapterDocument', () => {
    for (const block of allTwentyOneBlocks) {
      const res = BlockSchema.safeParse(block);
      expect(res.success).toBe(true);
    }

    const doc: ChapterDocument = {
      id: 'cap02',
      kind: 'chapter',
      number: '02',
      title: 'Atenção escalonada e $\\sqrt{d_k}$',
      summary: 'Como o fator $1/\\sqrt{d_k}$ estabiliza a *softmax*.',
      status: 'rascunho',
      reading_time_min: 11,
      profile_override: null,
      blocks: allTwentyOneBlocks,
    };

    const parsed = ChapterDocumentSchema.safeParse(doc);
    expect(parsed.success).toBe(true);
  });

  it('rejeita campos extras via strict() em blocos e no documento', () => {
    expect(
      BlockSchema.safeParse({
        type: 'paragraph',
        text: 'Texto válido.',
        campo_inesperado: 123,
      }).success,
    ).toBe(false);

    expect(
      ChapterDocumentSchema.safeParse({
        id: 'apendice-a',
        kind: 'appendix',
        number: 'A',
        title: 'Notação',
        summary: 'Resumo.',
        status: 'revisado',
        extra_meta: true,
        blocks: [{ type: 'paragraph', text: 'Conteúdo.' }],
      }).success,
    ).toBe(false);
  });

  it('aplica whitelist estrita de SubBlock (rejeita callout aninhado e lead: true)', () => {
    expect(
      SubBlockSchema.safeParse({
        type: 'paragraph',
        text: 'Subparágrafo normal.',
      }).success,
    ).toBe(true);

    expect(
      SubBlockSchema.safeParse({
        type: 'paragraph',
        text: 'Lead proibido em SubBlock.',
        lead: true,
      }).success,
    ).toBe(false);

    expect(
      CalloutBlockSchema.safeParse({
        type: 'callout',
        variant: 'note',
        title: 'Externo',
        blocks: [
          {
            type: 'callout',
            variant: 'intuition',
            title: 'Aninhado ilegal',
            blocks: [{ type: 'paragraph', text: 'Não permitido.' }],
          },
        ],
      }).success,
    ).toBe(false);
  });

  it('valida regras condicionais de callout (id obrigatório e proof restrito)', () => {
    expect(
      CalloutBlockSchema.safeParse({
        type: 'callout',
        variant: 'definition',
        title: 'Definição sem id',
        blocks: [{ type: 'paragraph', text: 'Falta id.' }],
      }).success,
    ).toBe(false);

    expect(
      CalloutBlockSchema.safeParse({
        type: 'callout',
        variant: 'definition',
        id: 'cap01-def-token',
        title: 'Definição com proof ilegal',
        blocks: [{ type: 'paragraph', text: 'Corpo.' }],
        proof: { blocks: [{ type: 'paragraph', text: 'Prova ilegal.' }] },
      }).success,
    ).toBe(false);
  });

  it('rejeita worked_example com faded: true sem prompt', () => {
    expect(
      WorkedExampleBlockSchema.safeParse({
        type: 'worked_example',
        title: 'Exemplo incompleto',
        setup: 'Dados iniciais.',
        steps: [
          {
            label: 'Passo 1',
            text: 'Resposta oculta.',
            faded: true,
          },
        ],
      }).success,
    ).toBe(false);
  });

  it('valida exercise guiding (proíbe number/hint/solution) vs regulares (exige os três)', () => {
    const basePrompt = [{ type: 'paragraph' as const, text: 'Enunciado.' }];
    const baseHint = [{ type: 'paragraph' as const, text: 'Dica.' }];
    const baseSolution = {
      strategy: 'Estratégia.',
      steps: [{ type: 'paragraph' as const, text: 'Passo.' }],
    };

    expect(
      ExerciseBlockSchema.safeParse({
        type: 'exercise',
        id: 'cap01-ex-guiding',
        level: 'guiding',
        title: 'Pergunta orientadora',
        prompt: basePrompt,
      }).success,
    ).toBe(true);

    expect(
      ExerciseBlockSchema.safeParse({
        type: 'exercise',
        id: 'cap01-ex-guiding-bad',
        level: 'guiding',
        title: 'Guiding com solution ilegal',
        prompt: basePrompt,
        solution: baseSolution,
      }).success,
    ).toBe(false);

    expect(
      ExerciseBlockSchema.safeParse({
        type: 'exercise',
        id: 'cap01-ex-guiding-num',
        number: 1,
        level: 'guiding',
        title: 'Guiding com number ilegal',
        prompt: basePrompt,
      }).success,
    ).toBe(false);

    expect(
      ExerciseBlockSchema.safeParse({
        type: 'exercise',
        id: 'cap01-ex-app',
        number: 1,
        level: 'application',
        title: 'Aplicação sem hint',
        prompt: basePrompt,
        solution: baseSolution,
      }).success,
    ).toBe(false);

    expect(
      ExerciseBlockSchema.safeParse({
        type: 'exercise',
        id: 'cap01-ex-app-ok',
        number: 1,
        level: 'application',
        title: 'Aplicação completa',
        prompt: basePrompt,
        hint: baseHint,
        solution: baseSolution,
      }).success,
    ).toBe(true);
  });

  it('valida união discriminada de animation (manim_video vs react_animation)', () => {
    expect(
      AnimationBlockSchema.safeParse({
        type: 'animation',
        title: 'Animação React',
        engine: 'react_animation',
        component: 'rope-spin-anim',
        props: { speed: 1.5 },
        steps: [{ label: 'Etapa 1', note: 'Sem time_s obrigatório.' }],
        caption: 'Rotação no plano.',
        alt: 'Descrição acessível.',
      }).success,
    ).toBe(true);

    // manim_video sem poster deve falhar
    expect(
      AnimationBlockSchema.safeParse({
        type: 'animation',
        title: 'Manim sem poster',
        engine: 'manim_video',
        src: 'assets/animations/demo.mp4',
        caption: 'Legenda.',
        alt: 'Alt.',
      }).success,
    ).toBe(false);

    // manim_video com time_s não estritamente crescente deve falhar
    expect(
      AnimationBlockSchema.safeParse({
        type: 'animation',
        title: 'Manim com passos fora de ordem',
        engine: 'manim_video',
        src: 'assets/animations/demo.mp4',
        poster: 'assets/animations/demo.png',
        steps: [
          { time_s: 3, label: 'A', note: 'Passo A' },
          { time_s: 3, label: 'B', note: 'Passo B empatado' },
        ],
        caption: 'Legenda.',
        alt: 'Alt.',
      }).success,
    ).toBe(false);

    // react_animation não aceita src (exclusivo de manim_video)
    expect(
      AnimationBlockSchema.safeParse({
        type: 'animation',
        title: 'React com src ilegal',
        engine: 'react_animation',
        component: 'my-anim',
        src: 'assets/animations/demo.mp4',
        caption: 'Legenda.',
        alt: 'Alt.',
      }).success,
    ).toBe(false);
  });

  it('valida diagram (4 engines), table, codewalk e heading sem links', () => {
    expect(
      DiagramBlockSchema.safeParse({
        type: 'diagram',
        title: 'Imagem raster',
        engine: 'image_asset',
        src: 'assets/images/foto.webp',
        theme_mode: 'frame',
        caption: 'Legenda.',
        alt: 'Descrição.',
      }).success,
    ).toBe(true);

    expect(
      DiagramBlockSchema.safeParse({
        type: 'diagram',
        title: 'Componente React',
        engine: 'react_component',
        component: 'attention-matrix-svg',
        props: { heads: 4 },
        caption: 'Legenda.',
        alt: 'Descrição.',
      }).success,
    ).toBe(true);

    expect(
      TableBlockSchema.safeParse({
        type: 'table',
        caption: 'Desalinhada',
        columns: ['A', 'B'],
        rows: [['só uma célula']],
      }).success,
    ).toBe(false);

    expect(
      CodewalkBlockSchema.safeParse({
        type: 'codewalk',
        title: 'Fora do limite de linhas',
        language: 'python',
        executable: true,
        code: 'x = 1\ny = 2',
        annotations: [{ lines: '1-5', note: 'Linha 5 não existe.' }],
      }).success,
    ).toBe(false);

    expect(
      HeadingBlockSchema.safeParse({
        type: 'heading',
        id: 'cap01-sec',
        level: 2,
        text: 'Seção com [link proibido](cap01)',
      }).success,
    ).toBe(false);
  });

  it('valida regras estruturais de ChapterDocumentSchema', () => {
    const minimalContract = {
      type: 'chapter_contract' as const,
      prerequisites: ['Álgebra linear básica.'],
      objectives: ['Compreender o mecanismo central.'],
    };

    // chapter sem chapter_contract falha
    expect(
      ChapterDocumentSchema.safeParse({
        id: 'cap01',
        kind: 'chapter',
        number: '01',
        title: 'Sem contrato',
        summary: 'Resumo.',
        status: 'rascunho',
        blocks: [{ type: 'paragraph', text: 'Começou direto.' }],
      }).success,
    ).toBe(false);

    // chapter com chapter_contract na posição 0 (legado) passa
    expect(
      ChapterDocumentSchema.safeParse({
        id: 'cap01',
        kind: 'chapter',
        number: '01',
        title: 'Contrato na posição 0',
        summary: 'Resumo.',
        status: 'rascunho',
        blocks: [
          minimalContract,
          { type: 'heading', id: 'cap01-sec', level: 2, text: 'Primeira seção' },
          { type: 'paragraph', text: 'Desenvolvimento.' },
        ],
      }).success,
    ).toBe(true);

    // chapter com chapter_contract após 1–2 blocos de Fratura Produtiva antes do primeiro heading passa
    expect(
      ChapterDocumentSchema.safeParse({
        id: 'cap01',
        kind: 'chapter',
        number: '01',
        title: 'Contrato pós-gancho',
        summary: 'Resumo.',
        status: 'rascunho',
        blocks: [
          {
            type: 'paragraph',
            lead: true,
            text: 'Fratura produtiva de abertura.',
          },
          {
            type: 'quote',
            text: 'A dúvida precede o método.',
            attribution: 'Autor clássico',
          },
          minimalContract,
          { type: 'heading', id: 'cap01-sec', level: 2, text: 'Primeira seção' },
        ],
      }).success,
    ).toBe(true);

    // chapter com chapter_contract após o primeiro heading falha
    expect(
      ChapterDocumentSchema.safeParse({
        id: 'cap01',
        kind: 'chapter',
        number: '01',
        title: 'Contrato após heading',
        summary: 'Resumo.',
        status: 'rascunho',
        blocks: [
          { type: 'heading', id: 'cap01-sec', level: 2, text: 'Primeira seção' },
          minimalContract,
        ],
      }).success,
    ).toBe(false);

    // chapter com chapter_contract duplicado falha
    expect(
      ChapterDocumentSchema.safeParse({
        id: 'cap01',
        kind: 'chapter',
        number: '01',
        title: 'Contrato duplicado',
        summary: 'Resumo.',
        status: 'rascunho',
        blocks: [
          minimalContract,
          minimalContract,
          { type: 'heading', id: 'cap01-sec', level: 2, text: 'Primeira seção' },
        ],
      }).success,
    ).toBe(false);

    // appendix sem chapter_contract com references.include_all passa
    expect(
      ChapterDocumentSchema.safeParse({
        id: 'apendice-a',
        kind: 'appendix',
        number: 'A',
        title: 'Bibliografia',
        summary: 'Todas as fontes.',
        status: 'revisado',
        blocks: [
          { type: 'paragraph', text: 'Lista completa de referências.' },
          { type: 'references', include_all: true },
        ],
      }).success,
    ).toBe(true);

    // mais de 1 paragraph.lead === true falha
    expect(
      ChapterDocumentSchema.safeParse({
        id: 'apendice-b',
        kind: 'appendix',
        number: 'B',
        title: 'Dois leads',
        summary: 'Resumo.',
        status: 'rascunho',
        blocks: [
          { type: 'paragraph', lead: true, text: 'Primeiro lead.' },
          { type: 'paragraph', lead: true, text: 'Segundo lead.' },
        ],
      }).success,
    ).toBe(false);

    // references fora da última posição falha
    expect(
      ChapterDocumentSchema.safeParse({
        id: 'apendice-c',
        kind: 'appendix',
        number: 'C',
        title: 'Referencias no meio',
        summary: 'Resumo.',
        status: 'rascunho',
        blocks: [
          { type: 'references', include_all: true },
          { type: 'paragraph', text: 'Depois de references.' },
        ],
      }).success,
    ).toBe(false);

    // texto com HTML cru ou \x07 dentro de um bloco falha no parse do documento
    expect(
      ChapterDocumentSchema.safeParse({
        id: 'apendice-d',
        kind: 'appendix',
        number: 'D',
        title: 'ASCII BEL',
        summary: 'Resumo.',
        status: 'rascunho',
        blocks: [{ type: 'paragraph', text: 'Valor \x07pprox 1.' }],
      }).success,
    ).toBe(false);
  });

  it('valida regras específicas de figure, gallery, timeline e chart (e whitelist de SubBlock)', () => {
    // figure: split sem body falha
    expect(
      FigureBlockSchema.safeParse({
        type: 'figure',
        src: 'assets/images/mapa.png',
        layout: 'split',
        caption: 'Mapa histórico.',
        alt: 'Descrição do mapa.',
      }).success,
    ).toBe(false);

    // figure: split com body e year string passa
    expect(
      FigureBlockSchema.safeParse({
        type: 'figure',
        src: 'assets/images/mapa.png',
        layout: 'split',
        body: 'Análise lateral da prancha.',
        year: 'c. 1911',
        caption: 'Mapa histórico.',
        alt: 'Descrição do mapa.',
      }).success,
    ).toBe(true);

    // figure: hotspot fora de 0..100 falha
    expect(
      FigureBlockSchema.safeParse({
        type: 'figure',
        src: 'assets/images/mapa.png',
        hotspots: [
          { x: 105, y: 50, label: 'Fora', note: 'Coordenada inválida.' },
        ],
        caption: 'Legenda.',
        alt: 'Alt.',
      }).success,
    ).toBe(false);

    expect(
      FigureBlockSchema.safeParse({
        type: 'figure',
        src: 'assets/images/mapa.png',
        hotspots: [
          { x: 20, y: -1, label: 'Negativo', note: 'Coordenada inválida.' },
        ],
        caption: 'Legenda.',
        alt: 'Alt.',
      }).success,
    ).toBe(false);

    // gallery: compare com 3 itens falha
    const sampleGalleryItem = {
      src: 'assets/images/item.png',
      caption: 'Legenda do item.',
      alt: 'Descrição do item.',
    };
    expect(
      GalleryBlockSchema.safeParse({
        type: 'gallery',
        mode: 'compare',
        items: [sampleGalleryItem, sampleGalleryItem, sampleGalleryItem],
      }).success,
    ).toBe(false);

    // gallery: grid com 3 colunas e 3 itens passa
    expect(
      GalleryBlockSchema.safeParse({
        type: 'gallery',
        mode: 'grid',
        columns: 3,
        items: [sampleGalleryItem, sampleGalleryItem, sampleGalleryItem],
      }).success,
    ).toBe(true);

    // timeline: menos de 2 eventos falha
    expect(
      TimelineBlockSchema.safeParse({
        type: 'timeline',
        events: [
          {
            date: '1911',
            title: 'Marco único',
            summary: 'Insuficiente para uma linha do tempo.',
          },
        ],
      }).success,
    ).toBe(false);

    // chart: series.values.length !== labels.length falha
    expect(
      ChartBlockSchema.safeParse({
        type: 'chart',
        title: 'Série desalinhada',
        kind: 'bar',
        labels: ['A', 'B', 'C'],
        series: [{ name: 'S1', values: [1, 2] }],
        caption: 'Legenda.',
        alt: 'Alt.',
      }).success,
    ).toBe(false);

    // chart: y_min >= y_max falha
    expect(
      ChartBlockSchema.safeParse({
        type: 'chart',
        title: 'Limites invertidos',
        kind: 'area',
        y_min: 10,
        y_max: 10,
        labels: ['A', 'B'],
        series: [{ name: 'S1', values: [5, 8] }],
        caption: 'Legenda.',
        alt: 'Alt.',
      }).success,
    ).toBe(false);

    // chart: annotation axis 'y' com at string falha
    expect(
      ChartBlockSchema.safeParse({
        type: 'chart',
        title: 'Anotação Y inválida',
        kind: 'line',
        labels: ['A', 'B'],
        series: [{ name: 'S1', values: [1, null] }],
        annotations: [{ axis: 'y', at: 'A', label: 'Errado' }],
        caption: 'Legenda.',
        alt: 'Alt.',
      }).success,
    ).toBe(false);

    // chart: annotation axis 'x' com rótulo ausente ou índice fora dos limites falha
    expect(
      ChartBlockSchema.safeParse({
        type: 'chart',
        title: 'Anotação X ausente',
        kind: 'line',
        labels: ['2020', '2021'],
        series: [{ name: 'S1', values: [1, 2] }],
        annotations: [{ axis: 'x', at: '2025', label: 'Não existe' }],
        caption: 'Legenda.',
        alt: 'Alt.',
      }).success,
    ).toBe(false);

    expect(
      ChartBlockSchema.safeParse({
        type: 'chart',
        title: 'Anotação X índice fora',
        kind: 'line',
        labels: ['2020', '2021'],
        series: [{ name: 'S1', values: [1, 2] }],
        annotations: [{ axis: 'x', at: 2, label: 'Índice inválido' }],
        caption: 'Legenda.',
        alt: 'Alt.',
      }).success,
    ).toBe(false);

    // chart: annotation axis 'x' com índice válido (0..labels.length-1) e valor null passa
    expect(
      ChartBlockSchema.safeParse({
        type: 'chart',
        title: 'Anotação X índice válido',
        kind: 'line',
        labels: ['2020', '2021', '2022'],
        series: [{ name: 'S1', values: [1, null, 3] }],
        annotations: [{ axis: 'x', at: 1, label: 'Lacuna' }],
        caption: 'Legenda.',
        alt: 'Alt.',
      }).success,
    ).toBe(true);

    // figure e chart são aceitos em SubBlockSchema (callout, exercise e worked_example.steps[].blocks)
    const sampleFigureSubBlock = {
      type: 'figure' as const,
      src: 'assets/images/mapa.png',
      caption: 'Legenda.',
      alt: 'Alt.',
    };
    const sampleChartSubBlock = {
      type: 'chart' as const,
      title: 'Curva de perda',
      kind: 'line' as const,
      labels: ['E1', 'E2'],
      series: [{ name: 'Treino', values: [1.2, 0.4] }],
      caption: 'Evolução da perda.',
      alt: 'Gráfico de linhas mostrando queda da perda.',
    };

    expect(SubBlockSchema.safeParse(sampleFigureSubBlock).success).toBe(true);
    expect(SubBlockSchema.safeParse(sampleChartSubBlock).success).toBe(true);

    expect(
      CalloutBlockSchema.safeParse({
        type: 'callout',
        variant: 'note',
        title: 'Callout com figure e chart',
        blocks: [sampleFigureSubBlock, sampleChartSubBlock],
      }).success,
    ).toBe(true);

    expect(
      ExerciseBlockSchema.safeParse({
        type: 'exercise',
        id: 'cap02-ex-subblocks',
        level: 'guiding',
        title: 'Leitura visual',
        prompt: [sampleFigureSubBlock, sampleChartSubBlock],
      }).success,
    ).toBe(true);

    expect(
      WorkedExampleBlockSchema.safeParse({
        type: 'worked_example',
        title: 'Exemplo com figure e chart no passo',
        setup: 'Analise os dados.',
        steps: [
          {
            label: 'Passo 1',
            text: 'Inspecione a figura e o gráfico.',
            blocks: [sampleFigureSubBlock, sampleChartSubBlock],
          },
        ],
      }).success,
    ).toBe(true);

    // Blocos exclusivos de nível superior continuam rejeitados em SubBlockSchema
    const forbiddenSubBlocks = [
      {
        type: 'interactive_lab',
        id: 'cap02-lab-sub',
        title: 'Lab',
        widget: 'demo-widget',
        predict_prompt: 'Preveja.',
        fallback_summary: 'Resumo.',
      },
      {
        type: 'animation',
        title: 'Animação',
        engine: 'react_animation',
        component: 'demo-anim',
        caption: 'Legenda.',
        alt: 'Alt.',
      },
      {
        type: 'timeline',
        events: [
          { date: '1900', title: 'A', summary: 'Resumo A.' },
          { date: '1950', title: 'B', summary: 'Resumo B.' },
        ],
      },
      {
        type: 'gallery',
        mode: 'grid',
        items: [sampleGalleryItem, sampleGalleryItem],
      },
      {
        type: 'chapter_contract',
        prerequisites: [],
        objectives: ['Objetivo.'],
      },
      {
        type: 'exercise',
        id: 'cap02-ex-sub',
        level: 'guiding',
        title: 'Aninhado ilegal',
        prompt: [{ type: 'paragraph', text: 'Texto.' }],
      },
    ];

    for (const forbidden of forbiddenSubBlocks) {
      expect(SubBlockSchema.safeParse(forbidden).success).toBe(false);
    }
  });

  it('valida novos campos opcionais (epistemic_mode_override, contract enxuto, proof.idea, worked_example, formula, quote, table e chart log)', () => {
    // epistemic_mode_override em ChapterDocumentSchema
    for (const override of [...EpistemicModeSchema.options, null]) {
      expect(
        ChapterDocumentSchema.safeParse({
          id: 'apendice-e',
          kind: 'appendix',
          number: 'E',
          title: 'Modo epistêmico',
          summary: 'Resumo.',
          status: 'rascunho',
          epistemic_mode_override: override,
          blocks: [{ type: 'paragraph', text: 'Conteúdo.' }],
        }).success,
      ).toBe(true);
    }
    expect(
      ChapterDocumentSchema.safeParse({
        id: 'apendice-e',
        kind: 'appendix',
        number: 'E',
        title: 'Modo inválido',
        summary: 'Resumo.',
        status: 'rascunho',
        epistemic_mode_override: 'desconhecido',
        blocks: [{ type: 'paragraph', text: 'Conteúdo.' }],
      }).success,
    ).toBe(false);

    // chapter_contract sem context e sem key_terms
    expect(
      ChapterContractBlockSchema.safeParse({
        type: 'chapter_contract',
        prerequisites: [],
        objectives: ['Resolver o problema de escala.'],
      }).success,
    ).toBe(true);

    // callout.proof.idea
    expect(
      CalloutBlockSchema.safeParse({
        type: 'callout',
        variant: 'theorem',
        id: 'cap02-thm-idea',
        title: 'Teorema com mapa da prova',
        blocks: [{ type: 'paragraph', text: 'Enunciado formal.' }],
        proof: {
          idea: 'Usamos linearidade da variância sobre parcelas independentes.',
          blocks: [{ type: 'paragraph', text: 'Demonstração detalhada.' }],
        },
      }).success,
    ).toBe(true);

    // worked_example.kind, steps[].subgoal e steps[].blocks + detecção de ID duplicado
    expect(
      WorkedExampleBlockSchema.safeParse({
        type: 'worked_example',
        id: 'cap02-we-critica',
        kind: 'design_critique',
        title: 'Crítica de interface',
        setup: 'Compare as duas hierarquias visuais.',
        steps: [
          {
            label: 'Passo 1',
            subgoal: 'Avaliar contraste tipográfico',
            text: 'Verifique a razão de contraste no cabeçalho.',
            blocks: [
              {
                type: 'formula',
                id: 'cap02-eq-contraste',
                latex: 'L_1 / L_2 \\ge 4{,}5',
              },
            ],
          },
        ],
      }).success,
    ).toBe(true);

    expect(
      ChapterDocumentSchema.safeParse({
        id: 'apendice-f',
        kind: 'appendix',
        number: 'F',
        title: 'ID duplicado em worked_example.steps[].blocks',
        summary: 'Resumo.',
        status: 'rascunho',
        blocks: [
          {
            type: 'formula',
            id: 'cap02-dup-id',
            latex: 'x = 1',
          },
          {
            type: 'worked_example',
            title: 'Exemplo com ID colidindo',
            setup: 'Setup.',
            steps: [
              {
                label: 'Passo 1',
                text: 'Subbloco repete ID.',
                blocks: [
                  {
                    type: 'formula',
                    id: 'cap02-dup-id',
                    latex: 'y = 2',
                  },
                ],
              },
            ],
          },
        ],
      }).success,
    ).toBe(false);

    // formula.intuition
    expect(
      FormulaBlockSchema.safeParse({
        type: 'formula',
        id: 'cap02-eq-int',
        latex: 'z = \\frac{q^\\top k}{\\sqrt{d_k}}',
        intuition: 'Reescala os produtos internos para variância unitária.',
      }).success,
    ).toBe(true);

    // quote com id, variant: 'primary_source', source_meta, original_text e sourcing_note
    expect(
      QuoteBlockSchema.safeParse({
        type: 'quote',
        id: 'cap02-q-fonte',
        variant: 'primary_source',
        text: 'A divisão do trabalho limita-se pela extensão do mercado.',
        attribution: 'Adam Smith, *A Riqueza das Nações* (1776)',
        cite: 'smith1776wealth',
        source_meta: {
          author: 'Adam Smith',
          date: '1776',
          place: 'Londres',
          genre: 'Tratado econômico',
          context: 'Livro I, Capítulo III.',
        },
        original_text:
          'The division of labour is limited by the extent of the market.',
        original_lang: 'en',
        sourcing_note: 'Tradução própria a partir da 1.ª edição de 1776.',
      }).success,
    ).toBe(true);

    // table com variant: 'comparison', row_headers e source
    expect(
      TableBlockSchema.safeParse({
        type: 'table',
        id: 'cap02-tab-comp',
        variant: 'comparison',
        row_headers: true,
        caption: 'Comparação entre escalas.',
        columns: ['Critério', 'Linear', 'Logarítmica'],
        rows: [
          ['Faixa', 'Estreita', 'Múltiplas décadas'],
          ['Zero', 'Permitido', 'Proibido'],
        ],
        source: 'Elaboração própria.',
      }).success,
    ).toBe(true);

    // chart com y_scale: 'log' (válido com line e valores > 0)
    const validLogChart = {
      type: 'chart' as const,
      title: 'Lei de escala',
      kind: 'line' as const,
      y_scale: 'log' as const,
      y_min: 0.01,
      y_max: 100,
      labels: ['10M', '100M', '1B'],
      series: [{ name: 'Perda', values: [10, 1, 0.1] }],
      annotations: [{ axis: 'y' as const, at: 1, label: 'Referência' }],
      caption: 'Queda em escala logarítmica.',
      alt: 'Gráfico em escala logarítmica.',
    };
    expect(ChartBlockSchema.safeParse(validLogChart).success).toBe(true);

    // y_scale: 'log' rejeitado com kind: 'bar'
    expect(
      ChartBlockSchema.safeParse({ ...validLogChart, kind: 'bar' }).success,
    ).toBe(false);

    // y_scale: 'log' rejeitado com valor 0 ou negativo
    expect(
      ChartBlockSchema.safeParse({
        ...validLogChart,
        series: [{ name: 'Perda', values: [10, 0, 0.1] }],
      }).success,
    ).toBe(false);
    expect(
      ChartBlockSchema.safeParse({
        ...validLogChart,
        series: [{ name: 'Perda', values: [10, -1, 0.1] }],
      }).success,
    ).toBe(false);

    // y_scale: 'log' rejeitado com y_min <= 0
    expect(
      ChartBlockSchema.safeParse({ ...validLogChart, y_min: 0 }).success,
    ).toBe(false);
    expect(
      ChartBlockSchema.safeParse({ ...validLogChart, y_min: -5 }).success,
    ).toBe(false);

    // y_scale: 'log' rejeitado com anotação y <= 0
    expect(
      ChartBlockSchema.safeParse({
        ...validLogChart,
        annotations: [{ axis: 'y', at: 0, label: 'Zero inválido' }],
      }).success,
    ).toBe(false);
    expect(
      ChartBlockSchema.safeParse({
        ...validLogChart,
        annotations: [{ axis: 'y', at: -2, label: 'Negativo inválido' }],
      }).success,
    ).toBe(false);
  });
});

describe('Prática Paper-First (problem_sets, archetype, difficulty, hints em camadas e solução auditável)', () => {
  const basePrompt = [{ type: 'paragraph' as const, text: 'Resolva o problema no papel.' }];
  const baseHint = [{ type: 'paragraph' as const, text: 'Pense na variância.' }];
  const baseHints = [
    {
      role: 'orientation' as const,
      blocks: [{ type: 'paragraph' as const, text: 'Observe o crescimento com $d_k$.' }],
    },
    {
      role: 'tool' as const,
      blocks: [{ type: 'paragraph' as const, text: 'Use a aditividade da variância.' }],
    },
    {
      role: 'key_idea' as const,
      blocks: [{ type: 'paragraph' as const, text: 'Divida por $\\sqrt{d_k}$ para normalizar.' }],
    },
  ];
  const baseSolution = {
    strategy: 'Aplicamos a propriedade de aditividade diretamente.',
    steps: [{ type: 'paragraph' as const, text: 'Resultado final verificado.' }],
    verified_by: 'verification/cap01_verify.py::check_ex01',
  };
  const validNumericCheck = {
    expected: 0.125,
    tol_abs: 0.001,
    tol_rel: 0.01,
    unit: 'adimensional',
    placeholder: 'Ex.: 0,125',
    traps: [
      {
        value: 8,
        tol_abs: 0.01,
        feedback: 'Você calculou $\\sqrt{64}$ em vez do inverso $1/\\sqrt{64}$.',
      },
    ],
  };

  it('valida BookMetaSchema com parts[].practice e problem_sets e ChapterDocumentSchema com kind: practice', () => {
    expect(
      BookMetaSchema.safeParse({
        slug: 'demo-pratica',
        volume: '01',
        domain: 'IA',
        title: 'Livro com Prática Paper-First',
        subtitle: 'Subtítulo',
        description: 'Descrição.',
        language: 'pt-BR',
        profile: 'academico',
        status: 'em_producao',
        version: '0.1',
        tags: ['IA'],
        prerequisites: [],
        theme: {
          cover_bg: '#102030',
          cover_ink: '#f0f0f0',
          cover_accent: '#88aacc',
          accent_light: '#102030',
          accent_dark: '#88aacc',
          cover_svg: 'assets/cover.svg',
        },
        parts: [
          {
            id: 'parte-1',
            number: 'Parte I',
            title: 'Fundamentos',
            chapters: ['cap01', 'cap02'],
            practice: 'pratica-parte-01',
          },
        ],
        problem_sets: ['problemas-sintese-final'],
      }).success,
    ).toBe(true);

    // problem_sets com ID inválido (não kebab-case) falha
    expect(
      BookMetaSchema.safeParse({
        slug: 'demo-pratica',
        volume: '01',
        domain: 'IA',
        title: 'Livro',
        subtitle: 'Sub',
        description: 'Desc.',
        language: 'pt-BR',
        profile: 'pratico',
        status: 'em_producao',
        version: '0.1',
        tags: ['IA'],
        prerequisites: [],
        theme: {
          cover_bg: '#102030',
          cover_ink: '#f0f0f0',
          cover_accent: '#88aacc',
          accent_light: '#102030',
          accent_dark: '#88aacc',
          cover_svg: 'assets/cover.svg',
        },
        parts: [
          {
            id: 'parte-1',
            number: 'Parte I',
            title: 'Fundamentos',
            chapters: ['cap01'],
          },
        ],
        problem_sets: ['Lista_Invalida'],
      }).success,
    ).toBe(false);

    // kind: practice com hints em camadas, solution auditável e alternative_approach
    expect(
      ChapterDocumentSchema.safeParse({
        id: 'pratica-parte-01',
        kind: 'practice',
        number: 'P1',
        title: 'Lista de Problemas — Parte I',
        summary: 'Consolidação em papel dos capítulos 1 e 2.',
        status: 'rascunho',
        practice_time_min: 45,
        covers_chapters: ['cap01', 'cap02'],
        blocks: [
          {
            type: 'exercise',
            id: 'p1-ex-01',
            number: 1,
            archetype: 'claim_eval',
            difficulty: 3,
            paper_time_min: 15,
            source_chapters: ['cap01', 'cap02'],
            title: 'Avaliação de afirmação sobre escala',
            prompt: basePrompt,
            hints: baseHints,
            solution: {
              verdict: '**Falso.** Dividir por $d_k$ em vez de $\\sqrt{d_k}$ comprime demais os *logits*.',
              strategy: 'Calculamos a variância resultante sob ambos os divisores.',
              steps: [
                {
                  type: 'formula',
                  id: 'p1-eq-var',
                  latex: '\\operatorname{Var}\\!\\left(\\frac{q^\\top k}{d_k}\\right) = \\frac{1}{d_k}',
                },
              ],
              audit_points: [
                'Aplicou a propriedade quadrática $\\operatorname{Var}(c X) = c^2 \\operatorname{Var}(X)$.',
                'Mostrou que o limite $d_k \\to \\infty$ colapsa a variância para $0$.',
              ],
              common_pitfall: 'Confundir desvio-padrão com variância e cancelar o fator linearmente.',
              alternative_approach: {
                title: 'Via norma esperada de vetores gaussianos',
                steps: [
                  {
                    type: 'paragraph',
                    text: 'Como $\\|q\\| \\approx \\sqrt{d_k}$, o produto escalar escala como $\\sqrt{d_k}$.',
                  },
                ],
              },
              sanity_check: 'Para $d_k = 1$, ambos os divisores coincidem em $1$.',
              insight: 'A escala $1/\\sqrt{d_k}$ é a única potência invariante à dimensão.',
            },
          },
        ],
      }).success,
    ).toBe(true);
  });

  it('detecta IDs duplicados em exercise.hints[].blocks e em solution.alternative_approach.steps', () => {
    // ID duplicado em hints[].blocks
    expect(
      ChapterDocumentSchema.safeParse({
        id: 'pratica-dup-hints',
        kind: 'practice',
        number: 'P1',
        title: 'Duplicata em hints',
        summary: 'Resumo.',
        status: 'rascunho',
        blocks: [
          {
            type: 'formula',
            id: 'eq-dup',
            latex: 'x = 1',
          },
          {
            type: 'exercise',
            id: 'p1-ex-dup',
            number: 1,
            level: 'application',
            title: 'Exercício com ID repetido em hints',
            prompt: basePrompt,
            hints: [
              {
                role: 'orientation',
                blocks: [{ type: 'formula', id: 'eq-dup', latex: 'y = 2' }],
              },
            ],
            solution: baseSolution,
          },
        ],
      }).success,
    ).toBe(false);

    // ID duplicado em solution.alternative_approach.steps
    expect(
      ChapterDocumentSchema.safeParse({
        id: 'pratica-dup-alt',
        kind: 'practice',
        number: 'P1',
        title: 'Duplicata em alternative_approach',
        summary: 'Resumo.',
        status: 'rascunho',
        blocks: [
          {
            type: 'formula',
            id: 'eq-alt-dup',
            latex: 'a = 1',
          },
          {
            type: 'exercise',
            id: 'p1-ex-alt-dup',
            number: 1,
            archetype: 'construct',
            title: 'Exercício com ID repetido em alternative_approach',
            prompt: basePrompt,
            hint: baseHint,
            solution: {
              ...baseSolution,
              alternative_approach: {
                title: 'Abordagem alternativa',
                steps: [{ type: 'formula', id: 'eq-alt-dup', latex: 'b = 2' }],
              },
            },
          },
        ],
      }).success,
    ).toBe(false);
  });

  it('valida ortogonalidade level/archetype, claim_eval exigindo verdict, hint XOR hints e warmup vs difficulty', () => {
    // Todos os 6 valores de archetype e 5 valores de difficulty são válidos
    expect(ExerciseArchetypeSchema.options).toHaveLength(6);
    expect(HintRoleSchema.options).toEqual(['orientation', 'tool', 'key_idea']);
    for (const d of [1, 2, 3, 4, 5] as const) {
      expect(ExerciseDifficultySchema.safeParse(d).success).toBe(true);
    }
    expect(ExerciseDifficultySchema.safeParse(0).success).toBe(false);
    expect(ExerciseDifficultySchema.safeParse(6).success).toBe(false);

    // Somente archetype (sem level) passa
    expect(
      ExerciseBlockSchema.safeParse({
        type: 'exercise',
        id: 'ex-only-archetype',
        number: 1,
        archetype: 'synthesis',
        difficulty: 4,
        paper_time_min: 25,
        title: 'Síntese sem level',
        prompt: basePrompt,
        hints: baseHints,
        solution: baseSolution,
      }).success,
    ).toBe(true);

    // Nem level nem archetype falha
    expect(
      ExerciseBlockSchema.safeParse({
        type: 'exercise',
        id: 'ex-neither',
        number: 1,
        title: 'Sem classificação',
        prompt: basePrompt,
        hint: baseHint,
        solution: baseSolution,
      }).success,
    ).toBe(false);

    // archetype: claim_eval sem solution.verdict falha
    expect(
      ExerciseBlockSchema.safeParse({
        type: 'exercise',
        id: 'ex-claim-no-verdict',
        number: 1,
        archetype: 'claim_eval',
        title: 'Sem veredito',
        prompt: basePrompt,
        hint: baseHint,
        solution: baseSolution,
      }).success,
    ).toBe(false);

    // archetype: claim_eval com solution.verdict passa
    expect(
      ExerciseBlockSchema.safeParse({
        type: 'exercise',
        id: 'ex-claim-ok',
        number: 1,
        archetype: 'claim_eval',
        title: 'Com veredito',
        prompt: basePrompt,
        hint: baseHint,
        solution: {
          ...baseSolution,
          verdict: '**Verdadeiro.** Segue da linearidade.',
        },
      }).success,
    ).toBe(true);

    // hint e hints simultaneamente falham (XOR estrito)
    expect(
      ExerciseBlockSchema.safeParse({
        type: 'exercise',
        id: 'ex-both-hints',
        number: 1,
        level: 'application',
        title: 'Ambos hint e hints',
        prompt: basePrompt,
        hint: baseHint,
        hints: baseHints,
        solution: baseSolution,
      }).success,
    ).toBe(false);

    // level: warmup com difficulty 1 ou 2 passa; com difficulty 3, 4 ou 5 falha
    for (const d of [1, 2] as const) {
      expect(
        ExerciseBlockSchema.safeParse({
          type: 'exercise',
          id: `ex-warmup-d${d}`,
          number: 1,
          level: 'warmup',
          difficulty: d,
          title: `Warmup d=${d}`,
          prompt: basePrompt,
          hint: baseHint,
          solution: baseSolution,
        }).success,
      ).toBe(true);
    }
    for (const d of [3, 4, 5] as const) {
      expect(
        ExerciseBlockSchema.safeParse({
          type: 'exercise',
          id: `ex-warmup-bad-d${d}`,
          number: 1,
          level: 'warmup',
          difficulty: d,
          title: `Warmup contraditório d=${d}`,
          prompt: basePrompt,
          hint: baseHint,
          solution: baseSolution,
        }).success,
      ).toBe(false);
    }

    // HintLayerSchema e ExerciseAlternativeApproachSchema rejeitam blocos vazios ou campos extras
    expect(HintLayerSchema.safeParse({ blocks: [] }).success).toBe(false);
    expect(
      HintLayerSchema.safeParse({
        role: 'orientation',
        blocks: baseHint,
        extra: true,
      }).success,
    ).toBe(false);
    expect(
      ExerciseAlternativeApproachSchema.safeParse({
        title: 'Alternativa',
        steps: [],
      }).success,
    ).toBe(false);

    // audit_points exige 2..5 itens
    expect(
      ExerciseSolutionSchema.safeParse({
        ...baseSolution,
        audit_points: ['Apenas um critério.'],
      }).success,
    ).toBe(false);
    expect(
      ExerciseSolutionSchema.safeParse({
        ...baseSolution,
        audit_points: ['1', '2', '3', '4', '5', '6'],
      }).success,
    ).toBe(false);

    // paper_time_min fora de 1..180 falha
    expect(
      ExerciseBlockSchema.safeParse({
        type: 'exercise',
        id: 'ex-time-bad',
        number: 1,
        level: 'proof',
        paper_time_min: 181,
        title: 'Tempo excessivo',
        prompt: basePrompt,
        hint: baseHint,
        solution: baseSolution,
      }).success,
    ).toBe(false);
  });

  it('valida proibições em level: guiding e rejeita campos escolares removidos', () => {
    const forbiddenFieldsInGuiding = [
      { number: 1 },
      { hint: baseHint },
      { hints: baseHints },
      { solution: baseSolution },
      { difficulty: 2 },
      { archetype: 'apply' },
      { paper_time_min: 10 },
      { source_chapters: ['cap01'] },
      { numeric_check: validNumericCheck },
    ];

    for (const [idx, extra] of forbiddenFieldsInGuiding.entries()) {
      expect(
        ExerciseBlockSchema.safeParse({
          type: 'exercise',
          id: `cap01-ex-guiding-bad-${idx}`,
          level: 'guiding',
          title: 'Guiding ilegal',
          prompt: basePrompt,
          ...extra,
        }).success,
      ).toBe(false);
    }

    // Campos escolares removidos são rejeitados por .strict() em exercise
    const removedSchoolFields = [
      { exam_block: 'A' },
      { choices: { options: [] } },
      { ordering: { items: [] } },
      { error_diagnosis: { steps: [] } },
      { self_check: { criteria: [] } },
    ];

    for (const [idx, legacy] of removedSchoolFields.entries()) {
      expect(
        ExerciseBlockSchema.safeParse({
          type: 'exercise',
          id: `cap01-ex-legacy-${idx}`,
          number: 1,
          level: 'application',
          title: 'Legado escolar',
          prompt: basePrompt,
          hint: baseHint,
          solution: baseSolution,
          ...legacy,
        }).success,
      ).toBe(false);
    }
  });

  it('valida CheckpointBlockSchema (sem choices, com numeric_check exigindo verified_by) e numeric_check em exercise', () => {
    expect(NumericCheckSchema.safeParse(validNumericCheck).success).toBe(true);

    // checkpoint com numeric_check e verified_by passa
    expect(
      CheckpointBlockSchema.safeParse({
        type: 'checkpoint',
        id: 'cap01-chk-num',
        title: 'Cálculo rápido',
        prompt: 'Qual é $1/\\sqrt{64}$?',
        answer: [{ type: 'paragraph', text: '$0{,}125$.' }],
        numeric_check: validNumericCheck,
        verified_by: 'verification/cap01_verify.py::chk_num',
      }).success,
    ).toBe(true);

    // checkpoint com numeric_check sem verified_by falha
    expect(
      CheckpointBlockSchema.safeParse({
        type: 'checkpoint',
        id: 'cap01-chk-num-nover',
        title: 'Sem verified_by',
        prompt: 'Qual é $1/\\sqrt{64}$?',
        answer: [{ type: 'paragraph', text: '$0{,}125$.' }],
        numeric_check: validNumericCheck,
      }).success,
    ).toBe(false);

    // checkpoint rejeita choices (removido)
    expect(
      CheckpointBlockSchema.safeParse({
        type: 'checkpoint',
        id: 'cap01-chk-choices',
        title: 'Com choices legado',
        prompt: 'Escolha.',
        answer: [{ type: 'paragraph', text: 'Resposta.' }],
        choices: { options: [] },
      }).success,
    ).toBe(false);

    // exercise com numeric_check sem solution.verified_by falha
    expect(
      ExerciseBlockSchema.safeParse({
        type: 'exercise',
        id: 'cap01-ex-num-nover',
        number: 1,
        archetype: 'apply',
        title: 'Numérico sem verified_by',
        prompt: basePrompt,
        hint: baseHint,
        numeric_check: validNumericCheck,
        solution: {
          strategy: 'Estratégia.',
          steps: [{ type: 'paragraph', text: 'Passo.' }],
        },
      }).success,
    ).toBe(false);

    // exercise com numeric_check e solution.verified_by passa
    expect(
      ExerciseBlockSchema.safeParse({
        type: 'exercise',
        id: 'cap01-ex-num-ok',
        number: 1,
        archetype: 'apply',
        title: 'Numérico verificado',
        prompt: basePrompt,
        hint: baseHint,
        numeric_check: validNumericCheck,
        solution: baseSolution,
      }).success,
    ).toBe(true);
  });
});

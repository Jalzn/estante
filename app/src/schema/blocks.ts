import { z } from 'zod';
import { hasAsciiControlChars, validateInlineText } from './inline';

// ============================================================================
// 1. Primitivos e Validadores Compartilhados
// ============================================================================

export const KebabIdSchema = z
  .string()
  .regex(
    /^[a-z0-9]+(?:-[a-z0-9]+)*$/,
    'ID deve estar em formato kebab-case (ex.: "cap01-eq-sdpa").',
  );

export const BookSlugSchema = z
  .string()
  .regex(
    /^_?[a-z0-9]+(?:-[a-z0-9]+)*$/,
    'Slug do livro deve estar em kebab-case (prefixo "_" permitido apenas para fixtures internos).',
  );

export const HexColorSchema = z
  .string()
  .regex(/^#[0-9a-fA-F]{6}$/, 'Cor deve estar no formato hexadecimal "#RRGGBB".');

export const BookProfileSchema = z.enum([
  'introdutorio',
  'pratico',
  'academico',
]);

export const BookStatusSchema = z.enum([
  'planejado',
  'em_producao',
  'revisado',
  'publicado',
]);

export const ChapterStatusSchema = z.enum(['rascunho', 'revisado']);

export const ChapterKindSchema = z.enum(['chapter', 'appendix']);

export const CitationKeySchema = z
  .string()
  .min(1, 'Chave de citação não pode ser vazia.')
  .regex(
    /^[A-Za-z0-9_.:-]+$/,
    'Chave de citação deve conter apenas letras, números, "_", ".", ":" ou "-".',
  );

export const EqRefSchema = z
  .string()
  .regex(
    /^(?:[a-z0-9]+(?:-[a-z0-9]+)*)?#[a-z0-9]+(?:-[a-z0-9]+)*$/,
    'eq_ref deve seguir o formato "#<id>" ou "<docId>#<id>".',
  );

export const HttpUrlSchema = z
  .string()
  .regex(
    /^https?:\/\/\S+$/,
    'URL deve iniciar com "https://" ou "http://" e não conter espaços.',
  );

export const IsoDateSchema = z
  .string()
  .regex(
    /^\d{4}-\d{2}-\d{2}$/,
    'Data deve seguir o formato ISO "YYYY-MM-DD".',
  );

export const LineSpecRegex = /^\d+(-\d+)?(,\d+(-\d+)?)*$/;

/**
 * String não vazia livre de caracteres de controle ASCII proibidos.
 */
export const SafeStringSchema = z.string().superRefine((val, ctx) => {
  if (val.trim().length === 0) {
    ctx.addIssue({
      code: z.ZodIssueCode.custom,
      message: 'Campo textual obrigatório não pode ser vazio.',
    });
    return;
  }
  if (hasAsciiControlChars(val)) {
    ctx.addIssue({
      code: z.ZodIssueCode.custom,
      message:
        'String contém caractere de controle ASCII proibido (possível escape YAML corrompido em aspas duplas).',
    });
  }
});

/**
 * String `InlineText` validada segundo `BLOCK_SCHEMA.md` Seção 4.
 */
export const InlineTextSchema = z.string().superRefine((val, ctx) => {
  if (val.trim().length === 0) {
    ctx.addIssue({
      code: z.ZodIssueCode.custom,
      message: 'InlineText não pode ser vazio.',
    });
    return;
  }
  const errors = validateInlineText(val);
  for (const message of errors) {
    ctx.addIssue({
      code: z.ZodIssueCode.custom,
      message,
    });
  }
});

/**
 * String `InlineText` que permite célula vazia (ex.: células de tabela),
 * mantendo todas as proibições de HTML, controle ASCII e Markdown de bloco.
 */
export const InlineTextAllowEmptySchema = z.string().superRefine((val, ctx) => {
  if (val.length === 0) return;
  const errors = validateInlineText(val);
  for (const message of errors) {
    ctx.addIssue({
      code: z.ZodIssueCode.custom,
      message,
    });
  }
});

/**
 * String `InlineText` para `heading.text`, que proíbe links `[texto](destino)`.
 */
export const HeadingInlineTextSchema = z.string().superRefine((val, ctx) => {
  if (val.trim().length === 0) {
    ctx.addIssue({
      code: z.ZodIssueCode.custom,
      message: 'Título de heading não pode ser vazio.',
    });
    return;
  }
  const errors = validateInlineText(val, { allowLinks: false });
  for (const message of errors) {
    ctx.addIssue({
      code: z.ZodIssueCode.custom,
      message,
    });
  }
});

// ============================================================================
// 2. Schemas de Nível de Livro (`book.yaml` e `references.yaml`)
// ============================================================================

export const BookThemeSchema = z
  .object({
    cover_bg: HexColorSchema,
    cover_ink: HexColorSchema,
    cover_accent: HexColorSchema,
    accent_light: HexColorSchema,
    accent_dark: HexColorSchema,
    cover_svg: SafeStringSchema.optional(),
    cover_image: SafeStringSchema.optional(),
  })
  .strict()
  .superRefine((theme, ctx) => {
    if (!theme.cover_svg && !theme.cover_image) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        message:
          'theme deve definir ao menos "cover_image" ou "cover_svg" para a capa do livro.',
        path: ['cover_image'],
      });
    }
  });

export const CollectionItemSchema = z
  .object({
    slug: KebabIdSchema,
    title: SafeStringSchema,
    subtitle: SafeStringSchema.optional(),
    description: SafeStringSchema,
    order: z.number().int().positive().optional(),
    accent_light: HexColorSchema.optional(),
    accent_dark: HexColorSchema.optional(),
  })
  .strict();

export const CollectionsFileSchema = z
  .object({
    collections: z.array(CollectionItemSchema),
  })
  .strict()
  .superRefine((data, ctx) => {
    const seen = new Set<string>();
    data.collections.forEach((item, index) => {
      if (seen.has(item.slug)) {
        ctx.addIssue({
          code: z.ZodIssueCode.custom,
          message: `Slug de coletânea duplicado em books/collections.yaml: "${item.slug}".`,
          path: ['collections', index, 'slug'],
        });
      }
      seen.add(item.slug);
    });
  });

export const BookPartSchema = z
  .object({
    id: KebabIdSchema,
    number: SafeStringSchema,
    title: SafeStringSchema,
    chapters: z.array(KebabIdSchema).min(1),
  })
  .strict();

export const BookMetaSchema = z
  .object({
    slug: BookSlugSchema,
    volume: SafeStringSchema,
    domain: SafeStringSchema,
    collection: KebabIdSchema.optional(),
    collection_order: z.number().int().positive().optional(),
    title: SafeStringSchema,
    subtitle: SafeStringSchema,
    description: SafeStringSchema,
    language: SafeStringSchema,
    profile: BookProfileSchema,
    status: BookStatusSchema,
    version: SafeStringSchema,
    tags: z.array(SafeStringSchema).min(1),
    prerequisites: z.array(InlineTextSchema),
    related_books: z.array(KebabIdSchema).optional(),
    theme: BookThemeSchema,
    parts: z.array(BookPartSchema).min(1),
    appendices: z.array(KebabIdSchema).optional(),
  })
  .strict();

export const ReferenceTypeSchema = z.enum([
  'paper',
  'book',
  'docs',
  'primary_source',
  'dataset',
  'web',
]);

export const ReferenceItemSchema = z
  .object({
    id: CitationKeySchema,
    type: ReferenceTypeSchema.optional(),
    authors: SafeStringSchema,
    year: z.union([z.number().int(), SafeStringSchema]),
    title: SafeStringSchema,
    venue: SafeStringSchema.optional(),
    edition: SafeStringSchema.optional(),
    url: HttpUrlSchema.optional(),
    accessed: IsoDateSchema.optional(),
    note: SafeStringSchema.optional(),
  })
  .strict();

export const ReferencesFileSchema = z
  .object({
    references: z.array(ReferenceItemSchema),
  })
  .strict()
  .superRefine((data, ctx) => {
    const seen = new Set<string>();
    data.references.forEach((entry, index) => {
      if (seen.has(entry.id)) {
        ctx.addIssue({
          code: z.ZodIssueCode.custom,
          message: `Chave de referência duplicada em references.yaml: "${entry.id}".`,
          path: ['references', index, 'id'],
        });
      }
      seen.add(entry.id);
    });
  });

// ============================================================================
// 3. Whitelist de `SubBlock` (Exatamente 7 Blocos)
// ============================================================================

export const ParagraphBlockSchema = z
  .object({
    type: z.literal('paragraph'),
    text: InlineTextSchema,
    lead: z.boolean().optional(),
  })
  .strict();

export const ParagraphSubBlockSchema = z
  .object({
    type: z.literal('paragraph'),
    text: InlineTextSchema,
    lead: z.literal(false).optional(),
  })
  .strict();

export const ListStyleSchema = z.enum(['bullet', 'numbered', 'definition']);

export const ListItemSchema = z
  .object({
    title: InlineTextSchema.optional(),
    text: InlineTextSchema,
  })
  .strict();

export const ListBlockSchema = z
  .object({
    type: z.literal('list'),
    style: ListStyleSchema,
    items: z.array(ListItemSchema).min(2),
  })
  .strict();

export const FormulaAnnotationSchema = z
  .object({
    symbol: SafeStringSchema,
    meaning: InlineTextSchema,
  })
  .strict();

export const FormulaBlockSchema = z
  .object({
    type: z.literal('formula'),
    id: KebabIdSchema.optional(),
    numbered: z.boolean().optional(),
    label: SafeStringSchema.optional(),
    latex: SafeStringSchema,
    annotations: z.array(FormulaAnnotationSchema).optional(),
  })
  .strict();

export const CodewalkAnnotationSchema = z
  .object({
    lines: z
      .string()
      .regex(
        LineSpecRegex,
        'codewalk.annotations[].lines deve seguir o formato "4-6" ou "2,8-10".',
      ),
    note: InlineTextSchema,
    shape: SafeStringSchema.optional(),
    eq_ref: EqRefSchema.optional(),
  })
  .strict();

export const CodewalkBlockSchema = z
  .object({
    type: z.literal('codewalk'),
    id: KebabIdSchema.optional(),
    title: InlineTextSchema,
    language: SafeStringSchema,
    executable: z.boolean(),
    code: SafeStringSchema,
    annotations: z.array(CodewalkAnnotationSchema).optional(),
  })
  .strict()
  .superRefine((data, ctx) => {
    if (!data.annotations || data.annotations.length === 0) return;

    const normalizedCode = data.code.endsWith('\n')
      ? data.code.slice(0, -1)
      : data.code;
    const totalLines = normalizedCode.split(/\r?\n/).length;

    data.annotations.forEach((ann, idx) => {
      const segments = ann.lines.split(',');
      for (const segment of segments) {
        const [startStr, endStr] = segment.split('-');
        const start = Number(startStr);
        const end = endStr !== undefined ? Number(endStr) : start;

        if (start < 1 || end < 1) {
          ctx.addIssue({
            code: z.ZodIssueCode.custom,
            message: `Números de linha em codewalk.annotations devem ser >= 1 (recebido "${segment}").`,
            path: ['annotations', idx, 'lines'],
          });
        } else if (start > end) {
          ctx.addIssue({
            code: z.ZodIssueCode.custom,
            message: `Intervalo de linhas inválido "${segment}": início (${start}) > fim (${end}).`,
            path: ['annotations', idx, 'lines'],
          });
        } else if (end > totalLines) {
          ctx.addIssue({
            code: z.ZodIssueCode.custom,
            message: `Linha ${end} excede o total de linhas do código (${totalLines}).`,
            path: ['annotations', idx, 'lines'],
          });
        }
      }
    });
  });

export const TableAlignSchema = z.enum(['left', 'center', 'right']);

export const TableBlockSchema = z
  .object({
    type: z.literal('table'),
    id: KebabIdSchema.optional(),
    caption: InlineTextSchema,
    columns: z.array(InlineTextSchema).min(1),
    align: z.array(TableAlignSchema).optional(),
    rows: z.array(z.array(InlineTextAllowEmptySchema)).min(1),
  })
  .strict()
  .superRefine((data, ctx) => {
    const colCount = data.columns.length;
    if (data.align !== undefined && data.align.length !== colCount) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        message: `table.align possui ${data.align.length} elementos, mas table.columns possui ${colCount}.`,
        path: ['align'],
      });
    }
    data.rows.forEach((row, rowIdx) => {
      if (row.length !== colCount) {
        ctx.addIssue({
          code: z.ZodIssueCode.custom,
          message: `Linha ${rowIdx} da tabela possui ${row.length} células, mas table.columns possui ${colCount}.`,
          path: ['rows', rowIdx],
        });
      }
    });
  });

const DiagramCommonFields = {
  type: z.literal('diagram'),
  id: KebabIdSchema.optional(),
  title: InlineTextSchema,
  credit: InlineTextSchema.optional(),
  caption: InlineTextSchema,
  alt: SafeStringSchema,
} as const;

export const DiagramMermaidBlockSchema = z
  .object({
    ...DiagramCommonFields,
    engine: z.literal('mermaid'),
    source: SafeStringSchema,
  })
  .strict();

export const DiagramSvgAssetBlockSchema = z
  .object({
    ...DiagramCommonFields,
    engine: z.literal('svg_asset'),
    src: SafeStringSchema,
    src_dark: SafeStringSchema.optional(),
  })
  .strict();

export const DiagramImageThemeModeSchema = z.enum(['frame', 'invert', 'none']);

export const DiagramImageAssetBlockSchema = z
  .object({
    ...DiagramCommonFields,
    engine: z.literal('image_asset'),
    src: SafeStringSchema,
    src_dark: SafeStringSchema.optional(),
    theme_mode: DiagramImageThemeModeSchema.optional(),
  })
  .strict();

export const DiagramReactComponentBlockSchema = z
  .object({
    ...DiagramCommonFields,
    engine: z.literal('react_component'),
    component: SafeStringSchema,
    props: z.record(z.string(), z.unknown()).optional(),
  })
  .strict();

export const DiagramBlockSchema = z.discriminatedUnion('engine', [
  DiagramMermaidBlockSchema,
  DiagramSvgAssetBlockSchema,
  DiagramImageAssetBlockSchema,
  DiagramReactComponentBlockSchema,
]);

export const QuoteBlockSchema = z
  .object({
    type: z.literal('quote'),
    text: InlineTextSchema,
    attribution: InlineTextSchema,
    cite: CitationKeySchema.optional(),
  })
  .strict();

export const SubBlockSchema = z.union([
  ParagraphSubBlockSchema,
  ListBlockSchema,
  FormulaBlockSchema,
  CodewalkBlockSchema,
  TableBlockSchema,
  DiagramBlockSchema,
  QuoteBlockSchema,
]);

// ============================================================================
// 4. Demais 14 Blocos de Topo (Total: 21 Blocos Atômicos)
// ============================================================================

export const KeyTermSchema = z
  .object({
    term: InlineTextSchema,
    role: InlineTextSchema,
  })
  .strict();

export const ChapterContractBlockSchema = z
  .object({
    type: z.literal('chapter_contract'),
    context: InlineTextSchema,
    prerequisites: z.array(InlineTextSchema),
    objectives: z.array(InlineTextSchema).min(1),
    key_terms: z.array(KeyTermSchema).optional(),
  })
  .strict();

export const HeadingBlockSchema = z
  .object({
    type: z.literal('heading'),
    id: KebabIdSchema,
    level: z.union([z.literal(2), z.literal(3)]),
    text: HeadingInlineTextSchema,
  })
  .strict();

export const DividerBlockSchema = z
  .object({
    type: z.literal('divider'),
    label: SafeStringSchema.optional(),
  })
  .strict();

export const CalloutVariantSchema = z.enum([
  'intuition',
  'pitfall',
  'note',
  'definition',
  'theorem',
  'proposition',
]);

export const CalloutProofSchema = z
  .object({
    collapsible: z.boolean().optional(),
    blocks: z.array(SubBlockSchema).min(1),
  })
  .strict();

export const CalloutBlockSchema = z
  .object({
    type: z.literal('callout'),
    variant: CalloutVariantSchema,
    id: KebabIdSchema.optional(),
    title: InlineTextSchema,
    blocks: z.array(SubBlockSchema).min(1),
    proof: CalloutProofSchema.optional(),
  })
  .strict()
  .superRefine((data, ctx) => {
    const requiresId =
      data.variant === 'definition' ||
      data.variant === 'theorem' ||
      data.variant === 'proposition';

    if (requiresId && !data.id) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        message: `callout.id é obrigatório para variant "${data.variant}".`,
        path: ['id'],
      });
    }

    const allowsProof =
      data.variant === 'theorem' || data.variant === 'proposition';

    if (data.proof !== undefined && !allowsProof) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        message: `callout.proof é permitido somente para variant "theorem" ou "proposition" (recebido "${data.variant}").`,
        path: ['proof'],
      });
    }
  });

export const WorkedExampleStepSchema = z
  .object({
    label: SafeStringSchema,
    text: InlineTextSchema,
    formula: SafeStringSchema.optional(),
    faded: z.boolean().optional(),
    prompt: InlineTextSchema.optional(),
  })
  .strict()
  .superRefine((step, ctx) => {
    if (step.faded === true && !step.prompt) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        message:
          'worked_example.steps[].prompt é obrigatório quando faded é true.',
        path: ['prompt'],
      });
    }
  });

export const WorkedExampleBlockSchema = z
  .object({
    type: z.literal('worked_example'),
    id: KebabIdSchema.optional(),
    title: InlineTextSchema,
    setup: InlineTextSchema,
    steps: z.array(WorkedExampleStepSchema).min(1),
    takeaway: InlineTextSchema.optional(),
    verified_by: SafeStringSchema.optional(),
  })
  .strict();

export const CheckpointBlockSchema = z
  .object({
    type: z.literal('checkpoint'),
    id: KebabIdSchema,
    title: InlineTextSchema,
    prompt: InlineTextSchema,
    answer: z.array(SubBlockSchema).min(1),
  })
  .strict();

export const InteractiveLabBlockSchema = z
  .object({
    type: z.literal('interactive_lab'),
    id: KebabIdSchema,
    title: InlineTextSchema,
    widget: SafeStringSchema,
    props: z.record(z.string(), z.unknown()).optional(),
    predict_prompt: InlineTextSchema,
    instructions: InlineTextSchema.optional(),
    fallback_summary: SafeStringSchema,
  })
  .strict();

const AnimationCommonFields = {
  type: z.literal('animation'),
  id: KebabIdSchema.optional(),
  title: InlineTextSchema,
  caption: InlineTextSchema,
  alt: SafeStringSchema,
} as const;

export const ManimAnimationStepSchema = z
  .object({
    time_s: z.number().nonnegative(),
    label: SafeStringSchema,
    note: InlineTextSchema,
  })
  .strict();

export const ReactAnimationStepSchema = z
  .object({
    time_s: z.number().nonnegative().optional(),
    label: SafeStringSchema,
    note: InlineTextSchema,
  })
  .strict();

export const AnimationManimVideoBlockSchema = z
  .object({
    ...AnimationCommonFields,
    engine: z.literal('manim_video'),
    src: SafeStringSchema,
    src_dark: SafeStringSchema.optional(),
    poster: SafeStringSchema,
    poster_dark: SafeStringSchema.optional(),
    steps: z.array(ManimAnimationStepSchema).optional(),
  })
  .strict();

export const AnimationReactBlockSchema = z
  .object({
    ...AnimationCommonFields,
    engine: z.literal('react_animation'),
    component: SafeStringSchema,
    props: z.record(z.string(), z.unknown()).optional(),
    poster: SafeStringSchema.optional(),
    poster_dark: SafeStringSchema.optional(),
    steps: z.array(ReactAnimationStepSchema).optional(),
  })
  .strict();

export const AnimationBlockSchema = z
  .discriminatedUnion('engine', [
    AnimationManimVideoBlockSchema,
    AnimationReactBlockSchema,
  ])
  .superRefine((data, ctx) => {
    if (data.engine !== 'manim_video' || !data.steps || data.steps.length < 2) {
      return;
    }

    for (let i = 1; i < data.steps.length; i += 1) {
      const prev = data.steps[i - 1];
      const curr = data.steps[i];
      if (prev !== undefined && curr !== undefined && curr.time_s <= prev.time_s) {
        ctx.addIssue({
          code: z.ZodIssueCode.custom,
          message: `animation.steps[${i}].time_s (${curr.time_s}) deve ser estritamente maior que o passo anterior (${prev.time_s}).`,
          path: ['steps', i, 'time_s'],
        });
      }
    }
  });

export const ExerciseLevelSchema = z.enum([
  'warmup',
  'fading',
  'application',
  'engineering',
  'diagnosis',
  'proof',
  'interleaved',
  'guiding',
]);

export const ExerciseSolutionSchema = z
  .object({
    strategy: InlineTextSchema,
    steps: z.array(SubBlockSchema).min(1),
    sanity_check: InlineTextSchema.optional(),
    insight: InlineTextSchema.optional(),
    verified_by: SafeStringSchema.optional(),
  })
  .strict();

export const ExerciseBlockSchema = z
  .object({
    type: z.literal('exercise'),
    id: KebabIdSchema,
    number: z.number().int().positive().optional(),
    level: ExerciseLevelSchema,
    title: InlineTextSchema,
    prompt: z.array(SubBlockSchema).min(1),
    hint: z.array(SubBlockSchema).min(1).optional(),
    solution: ExerciseSolutionSchema.optional(),
  })
  .strict()
  .superRefine((data, ctx) => {
    if (data.level === 'guiding') {
      if (data.number !== undefined) {
        ctx.addIssue({
          code: z.ZodIssueCode.custom,
          message: 'exercise.number é proibido quando level é "guiding".',
          path: ['number'],
        });
      }
      if (data.hint !== undefined) {
        ctx.addIssue({
          code: z.ZodIssueCode.custom,
          message: 'exercise.hint é proibido quando level é "guiding".',
          path: ['hint'],
        });
      }
      if (data.solution !== undefined) {
        ctx.addIssue({
          code: z.ZodIssueCode.custom,
          message: 'exercise.solution é proibido quando level é "guiding".',
          path: ['solution'],
        });
      }
    } else {
      if (data.number === undefined) {
        ctx.addIssue({
          code: z.ZodIssueCode.custom,
          message: `exercise.number é obrigatório para level "${data.level}".`,
          path: ['number'],
        });
      }
      if (data.hint === undefined) {
        ctx.addIssue({
          code: z.ZodIssueCode.custom,
          message: `exercise.hint é obrigatório para level "${data.level}".`,
          path: ['hint'],
        });
      }
      if (data.solution === undefined) {
        ctx.addIssue({
          code: z.ZodIssueCode.custom,
          message: `exercise.solution é obrigatório para level "${data.level}".`,
          path: ['solution'],
        });
      }
    }
  });

export const ReferenceBlockItemSchema = z
  .object({
    cite: CitationKeySchema,
    context: InlineTextSchema.optional(),
  })
  .strict();

export const ReferencesBlockSchema = z
  .object({
    type: z.literal('references'),
    title: SafeStringSchema.optional(),
    include_all: z.boolean().optional(),
    items: z.array(ReferenceBlockItemSchema).optional(),
  })
  .strict()
  .superRefine((data, ctx) => {
    if (data.include_all !== true && (!data.items || data.items.length === 0)) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        message:
          'references.items deve conter ao menos 1 item quando include_all não for true.',
        path: ['items'],
      });
    }
  });

export const FigureThemeModeSchema = z.enum(['none', 'frame', 'invert']);
export const FigureKindSchema = z.enum([
  'photo',
  'archival',
  'map',
  'illustration',
]);
export const FigureLayoutSchema = z.enum(['inline', 'wide', 'split']);

export const FigureHotspotSchema = z
  .object({
    x: z.number().min(0).max(100),
    y: z.number().min(0).max(100),
    label: InlineTextSchema,
    note: InlineTextSchema,
  })
  .strict();

export const FigureBlockSchema = z
  .object({
    type: z.literal('figure'),
    id: KebabIdSchema.optional(),
    title: InlineTextSchema.optional(),
    src: SafeStringSchema,
    src_dark: SafeStringSchema.optional(),
    theme_mode: FigureThemeModeSchema.optional(),
    kind: FigureKindSchema.optional(),
    layout: FigureLayoutSchema.optional(),
    body: InlineTextSchema.optional(),
    hotspots: z.array(FigureHotspotSchema).min(1).max(12).optional(),
    caption: InlineTextSchema,
    alt: SafeStringSchema,
    year: z.union([z.number().int(), SafeStringSchema]).optional(),
    credit: InlineTextSchema.optional(),
    license: SafeStringSchema.optional(),
  })
  .strict()
  .superRefine((data, ctx) => {
    if (data.layout === 'split' && !data.body) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        message: 'figure.body é obrigatório quando layout é "split".',
        path: ['body'],
      });
    }
  });

export const GalleryModeSchema = z.enum(['grid', 'carousel', 'compare']);

export const GalleryItemSchema = z
  .object({
    src: SafeStringSchema,
    src_dark: SafeStringSchema.optional(),
    label: InlineTextSchema.optional(),
    caption: InlineTextSchema,
    alt: SafeStringSchema,
    credit: InlineTextSchema.optional(),
  })
  .strict();

export const GalleryBlockSchema = z
  .object({
    type: z.literal('gallery'),
    id: KebabIdSchema.optional(),
    title: InlineTextSchema.optional(),
    mode: GalleryModeSchema,
    columns: z.union([z.literal(2), z.literal(3)]).optional(),
    items: z.array(GalleryItemSchema).min(2).max(12),
    caption: InlineTextSchema.optional(),
  })
  .strict()
  .superRefine((data, ctx) => {
    if (data.mode === 'compare' && data.items.length !== 2) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        message: `gallery.items deve conter exatamente 2 itens quando mode é "compare" (recebido ${data.items.length}).`,
        path: ['items'],
      });
    }
  });

export const TimelineEventSchema = z
  .object({
    date: SafeStringSchema,
    title: InlineTextSchema,
    summary: InlineTextSchema,
    details: InlineTextSchema.optional(),
    tag: SafeStringSchema.optional(),
    cite: CitationKeySchema.optional(),
  })
  .strict();

export const TimelineBlockSchema = z
  .object({
    type: z.literal('timeline'),
    id: KebabIdSchema.optional(),
    title: InlineTextSchema.optional(),
    events: z.array(TimelineEventSchema).min(2).max(30),
    caption: InlineTextSchema.optional(),
  })
  .strict();

export const ChartKindSchema = z.enum(['line', 'bar', 'area']);
export const ChartSeriesStyleSchema = z.enum(['solid', 'dashed', 'dotted']);

export const ChartSeriesSchema = z
  .object({
    name: SafeStringSchema,
    values: z.array(z.number().finite().nullable()).min(2),
    style: ChartSeriesStyleSchema.optional(),
  })
  .strict();

export const ChartAnnotationAxisSchema = z.enum(['x', 'y']);

export const ChartAnnotationSchema = z
  .object({
    axis: ChartAnnotationAxisSchema,
    at: z.union([z.number().finite(), SafeStringSchema]),
    label: SafeStringSchema,
  })
  .strict();

export const ChartBlockSchema = z
  .object({
    type: z.literal('chart'),
    id: KebabIdSchema.optional(),
    title: InlineTextSchema,
    kind: ChartKindSchema,
    x_label: SafeStringSchema.optional(),
    y_label: SafeStringSchema.optional(),
    y_unit: SafeStringSchema.optional(),
    y_min: z.number().finite().optional(),
    y_max: z.number().finite().optional(),
    labels: z.array(SafeStringSchema).min(2),
    series: z.array(ChartSeriesSchema).min(1).max(6),
    annotations: z.array(ChartAnnotationSchema).min(1).max(8).optional(),
    caption: InlineTextSchema,
    alt: SafeStringSchema,
    source: InlineTextSchema.optional(),
  })
  .strict()
  .superRefine((data, ctx) => {
    const labelCount = data.labels.length;

    data.series.forEach((s, idx) => {
      if (s.values.length !== labelCount) {
        ctx.addIssue({
          code: z.ZodIssueCode.custom,
          message: `chart.series[${idx}].values possui ${s.values.length} valores, mas chart.labels possui ${labelCount}.`,
          path: ['series', idx, 'values'],
        });
      }
    });

    if (
      data.y_min !== undefined &&
      data.y_max !== undefined &&
      data.y_min >= data.y_max
    ) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        message: `chart.y_min (${data.y_min}) deve ser estritamente menor que chart.y_max (${data.y_max}).`,
        path: ['y_min'],
      });
    }

    data.annotations?.forEach((ann, idx) => {
      if (ann.axis === 'y') {
        if (typeof ann.at !== 'number') {
          ctx.addIssue({
            code: z.ZodIssueCode.custom,
            message: `chart.annotations[${idx}].at deve ser numérico quando axis é "y".`,
            path: ['annotations', idx, 'at'],
          });
        }
      } else if (typeof ann.at === 'string') {
        if (!data.labels.includes(ann.at)) {
          ctx.addIssue({
            code: z.ZodIssueCode.custom,
            message: `chart.annotations[${idx}].at ("${ann.at}") não corresponde a nenhum rótulo em chart.labels.`,
            path: ['annotations', idx, 'at'],
          });
        }
      } else if (ann.at < 0 || ann.at > labelCount - 1) {
        ctx.addIssue({
          code: z.ZodIssueCode.custom,
          message: `chart.annotations[${idx}].at (${ann.at}) deve estar no intervalo 0..${labelCount - 1} para axis "x".`,
          path: ['annotations', idx, 'at'],
        });
      }
    });
  });

// ============================================================================
// 5. União de Todos os 21 Blocos e Documento de Capítulo/Apêndice
// ============================================================================

export const BlockSchema = z.union([
  ChapterContractBlockSchema,
  HeadingBlockSchema,
  ParagraphBlockSchema,
  ListBlockSchema,
  DividerBlockSchema,
  CalloutBlockSchema,
  QuoteBlockSchema,
  FormulaBlockSchema,
  TableBlockSchema,
  WorkedExampleBlockSchema,
  CheckpointBlockSchema,
  CodewalkBlockSchema,
  DiagramBlockSchema,
  InteractiveLabBlockSchema,
  AnimationBlockSchema,
  ExerciseBlockSchema,
  ReferencesBlockSchema,
  FigureBlockSchema,
  GalleryBlockSchema,
  TimelineBlockSchema,
  ChartBlockSchema,
]);

export const ChapterDocumentSchema = z
  .object({
    id: KebabIdSchema,
    kind: ChapterKindSchema,
    number: SafeStringSchema,
    title: InlineTextSchema,
    summary: InlineTextSchema,
    status: ChapterStatusSchema,
    reading_time_min: z.number().int().positive().optional(),
    profile_override: BookProfileSchema.nullable().optional(),
    blocks: z.array(BlockSchema).min(1),
  })
  .strict()
  .superRefine((doc, ctx) => {
    if (doc.kind === 'chapter' && doc.blocks[0]?.type !== 'chapter_contract') {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        message:
          'Documentos com kind: "chapter" devem ter "chapter_contract" como 1.º bloco.',
        path: ['blocks', 0],
      });
    }

    let leadCount = 0;
    let referencesCount = 0;
    let expectedExerciseNumber = 1;
    const seenIds = new Set<string>();

    const registerId = (id: string | undefined, path: (string | number)[]) => {
      if (!id) return;
      if (seenIds.has(id)) {
        ctx.addIssue({
          code: z.ZodIssueCode.custom,
          message: `ID de bloco duplicado no documento: "${id}".`,
          path,
        });
      }
      seenIds.add(id);
    };

    const registerSubBlocksIds = (
      subBlocks: readonly SubBlock[],
      basePath: (string | number)[],
    ) => {
      subBlocks.forEach((sub, subIdx) => {
        if ('id' in sub && typeof sub.id === 'string') {
          registerId(sub.id, [...basePath, subIdx, 'id']);
        }
      });
    };

    doc.blocks.forEach((block, idx) => {
      if (block.type === 'paragraph' && block.lead === true) {
        leadCount += 1;
        if (leadCount > 1) {
          ctx.addIssue({
            code: z.ZodIssueCode.custom,
            message:
              'Permitido no máximo 1 bloco paragraph com lead: true por documento.',
            path: ['blocks', idx, 'lead'],
          });
        }
      }

      if (block.type === 'references') {
        referencesCount += 1;
        if (referencesCount > 1) {
          ctx.addIssue({
            code: z.ZodIssueCode.custom,
            message: 'Permitido no máximo 1 bloco references por documento.',
            path: ['blocks', idx],
          });
        }
        if (idx !== doc.blocks.length - 1) {
          ctx.addIssue({
            code: z.ZodIssueCode.custom,
            message:
              'O bloco references deve ser sempre o último bloco do documento.',
            path: ['blocks', idx],
          });
        }
        if (doc.kind === 'chapter') {
          if (block.include_all === true) {
            ctx.addIssue({
              code: z.ZodIssueCode.custom,
              message:
                'references.include_all só é permitido em documentos com kind: "appendix".',
              path: ['blocks', idx, 'include_all'],
            });
          }
          block.items?.forEach((item, itemIdx) => {
            if (!item.context) {
              ctx.addIssue({
                code: z.ZodIssueCode.custom,
                message:
                  'references.items[].context é obrigatório em documentos com kind: "chapter".',
                path: ['blocks', idx, 'items', itemIdx, 'context'],
              });
            }
          });
        }
      }

      if (block.type === 'exercise' && block.level !== 'guiding') {
        if (block.number !== expectedExerciseNumber) {
          ctx.addIssue({
            code: z.ZodIssueCode.custom,
            message: `Numeração sequencial de exercícios violada: esperado ${expectedExerciseNumber}, recebido ${String(block.number)}.`,
            path: ['blocks', idx, 'number'],
          });
        }
        expectedExerciseNumber += 1;
      }

      if ('id' in block && typeof block.id === 'string') {
        registerId(block.id, ['blocks', idx, 'id']);
      }

      if (block.type === 'callout') {
        registerSubBlocksIds(block.blocks, ['blocks', idx, 'blocks']);
        if (block.proof) {
          registerSubBlocksIds(block.proof.blocks, [
            'blocks',
            idx,
            'proof',
            'blocks',
          ]);
        }
      } else if (block.type === 'checkpoint') {
        registerSubBlocksIds(block.answer, ['blocks', idx, 'answer']);
      } else if (block.type === 'exercise') {
        registerSubBlocksIds(block.prompt, ['blocks', idx, 'prompt']);
        if (block.hint) {
          registerSubBlocksIds(block.hint, ['blocks', idx, 'hint']);
        }
        if (block.solution) {
          registerSubBlocksIds(block.solution.steps, [
            'blocks',
            idx,
            'solution',
            'steps',
          ]);
        }
      }
    });
  });

// ============================================================================
// 6. Tipos TypeScript Inferidos
// ============================================================================

export type BookProfile = z.infer<typeof BookProfileSchema>;
export type BookStatus = z.infer<typeof BookStatusSchema>;
export type ChapterStatus = z.infer<typeof ChapterStatusSchema>;
export type ChapterKind = z.infer<typeof ChapterKindSchema>;

export type BookTheme = z.infer<typeof BookThemeSchema>;
export type CollectionItem = z.infer<typeof CollectionItemSchema>;
export type CollectionsFile = z.infer<typeof CollectionsFileSchema>;
export type BookPart = z.infer<typeof BookPartSchema>;
export type BookMeta = z.infer<typeof BookMetaSchema>;

export type ReferenceType = z.infer<typeof ReferenceTypeSchema>;
export type ReferenceItem = z.infer<typeof ReferenceItemSchema>;
export type ReferencesFile = z.infer<typeof ReferencesFileSchema>;

export type ParagraphBlock = z.infer<typeof ParagraphBlockSchema>;
export type ParagraphSubBlock = z.infer<typeof ParagraphSubBlockSchema>;
export type ListStyle = z.infer<typeof ListStyleSchema>;
export type ListItem = z.infer<typeof ListItemSchema>;
export type ListBlock = z.infer<typeof ListBlockSchema>;
export type FormulaAnnotation = z.infer<typeof FormulaAnnotationSchema>;
export type FormulaBlock = z.infer<typeof FormulaBlockSchema>;
export type CodewalkAnnotation = z.infer<typeof CodewalkAnnotationSchema>;
export type CodewalkBlock = z.infer<typeof CodewalkBlockSchema>;
export type TableAlign = z.infer<typeof TableAlignSchema>;
export type TableBlock = z.infer<typeof TableBlockSchema>;
export type DiagramImageThemeMode = z.infer<typeof DiagramImageThemeModeSchema>;
export type DiagramMermaidBlock = z.infer<typeof DiagramMermaidBlockSchema>;
export type DiagramSvgAssetBlock = z.infer<typeof DiagramSvgAssetBlockSchema>;
export type DiagramImageAssetBlock = z.infer<typeof DiagramImageAssetBlockSchema>;
export type DiagramReactComponentBlock = z.infer<
  typeof DiagramReactComponentBlockSchema
>;
export type DiagramBlock = z.infer<typeof DiagramBlockSchema>;
export type QuoteBlock = z.infer<typeof QuoteBlockSchema>;
export type SubBlock = z.infer<typeof SubBlockSchema>;

export type KeyTerm = z.infer<typeof KeyTermSchema>;
export type ChapterContractBlock = z.infer<typeof ChapterContractBlockSchema>;
export type HeadingBlock = z.infer<typeof HeadingBlockSchema>;
export type DividerBlock = z.infer<typeof DividerBlockSchema>;
export type CalloutVariant = z.infer<typeof CalloutVariantSchema>;
export type CalloutProof = z.infer<typeof CalloutProofSchema>;
export type CalloutBlock = z.infer<typeof CalloutBlockSchema>;
export type WorkedExampleStep = z.infer<typeof WorkedExampleStepSchema>;
export type WorkedExampleBlock = z.infer<typeof WorkedExampleBlockSchema>;
export type CheckpointBlock = z.infer<typeof CheckpointBlockSchema>;
export type InteractiveLabBlock = z.infer<typeof InteractiveLabBlockSchema>;
export type ManimAnimationStep = z.infer<typeof ManimAnimationStepSchema>;
export type ReactAnimationStep = z.infer<typeof ReactAnimationStepSchema>;
export type AnimationManimVideoBlock = z.infer<
  typeof AnimationManimVideoBlockSchema
>;
export type AnimationReactBlock = z.infer<typeof AnimationReactBlockSchema>;
export type AnimationBlock = z.infer<typeof AnimationBlockSchema>;
export type ExerciseLevel = z.infer<typeof ExerciseLevelSchema>;
export type ExerciseSolution = z.infer<typeof ExerciseSolutionSchema>;
export type ExerciseBlock = z.infer<typeof ExerciseBlockSchema>;
export type ReferenceBlockItem = z.infer<typeof ReferenceBlockItemSchema>;
export type ReferencesBlock = z.infer<typeof ReferencesBlockSchema>;
export type FigureThemeMode = z.infer<typeof FigureThemeModeSchema>;
export type FigureKind = z.infer<typeof FigureKindSchema>;
export type FigureLayout = z.infer<typeof FigureLayoutSchema>;
export type FigureHotspot = z.infer<typeof FigureHotspotSchema>;
export type FigureBlock = z.infer<typeof FigureBlockSchema>;
export type GalleryMode = z.infer<typeof GalleryModeSchema>;
export type GalleryItem = z.infer<typeof GalleryItemSchema>;
export type GalleryBlock = z.infer<typeof GalleryBlockSchema>;
export type TimelineEvent = z.infer<typeof TimelineEventSchema>;
export type TimelineBlock = z.infer<typeof TimelineBlockSchema>;
export type ChartKind = z.infer<typeof ChartKindSchema>;
export type ChartSeriesStyle = z.infer<typeof ChartSeriesStyleSchema>;
export type ChartSeries = z.infer<typeof ChartSeriesSchema>;
export type ChartAnnotationAxis = z.infer<typeof ChartAnnotationAxisSchema>;
export type ChartAnnotation = z.infer<typeof ChartAnnotationSchema>;
export type ChartBlock = z.infer<typeof ChartBlockSchema>;

export type Block = z.infer<typeof BlockSchema>;
export type ChapterDocument = z.infer<typeof ChapterDocumentSchema>;

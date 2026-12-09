import { type JSX, type KeyboardEvent, useMemo } from 'react';
import { z } from 'zod';
import {
  CHART_COLORS,
  KpiCard,
  KpiStrip,
  type KpiTone,
  type LabPresetItem,
  LabShell,
  RegimeBanner,
  type RegimeTone,
  SVG_TOKENS,
  VizPanel,
  formatIntPt,
  formatPctPt,
  useSyncedProps,
} from '../_shared';
import type { WidgetDefinition } from '../types';

export const SENTENCE_SURGERY_PRESET_IDS = [
  'memo-burocratico',
  'passiva-oculta',
  'nominalizacao-academica',
  'clausula-empilhada',
] as const;

export type SentenceSurgeryPresetId = (typeof SENTENCE_SURGERY_PRESET_IDS)[number];

export const SENTENCE_SURGERY_STAGE_IDS = [0, 1, 2, 3] as const;

export type SentenceSurgeryStage = (typeof SENTENCE_SURGERY_STAGE_IDS)[number];

export const sentenceSurgeryPresetSchema = z.enum(SENTENCE_SURGERY_PRESET_IDS);

export const sentenceSurgeryStageSchema = z.union([
  z.literal(0),
  z.literal(1),
  z.literal(2),
  z.literal(3),
]);

export const sentenceSurgeryLabPropsSchema = z
  .object({
    preset: sentenceSurgeryPresetSchema.optional(),
    stage: sentenceSurgeryStageSchema.optional(),
  })
  .strict();

export type SentenceSurgeryLabProps = z.infer<typeof sentenceSurgeryLabPropsSchema>;

export interface SentenceSurgeryState {
  preset: SentenceSurgeryPresetId;
  stage: SentenceSurgeryStage;
}

export const DEFAULT_SENTENCE_SURGERY_PROPS: SentenceSurgeryLabProps = {
  preset: 'memo-burocratico',
  stage: 0,
};

export type SegmentRole =
  | 'plain'
  | 'subject'
  | 'verb'
  | 'nominalization'
  | 'clutter';

export interface AnnotatedSegment {
  text: string;
  role: SegmentRole;
  note?: string;
}

export interface SurgeryStageDefinition {
  stage: SentenceSurgeryStage;
  segments: readonly AnnotatedSegment[];
  /** Número de palavras entre o núcleo do sujeito gramatical e o verbo principal. */
  subjectVerbDistance: number;
  /** Explicação cirúrgica de 1–2 frases do que mudou nesta passada. */
  changeSummary: string;
  /** Lista curta de operações ou cortes realizados nesta etapa (opcional). */
  removedItems: readonly string[];
  regimeTag: string;
  regimeTone: RegimeTone;
  regimeText: string;
}

export interface SentenceSurgeryPreset extends LabPresetItem {
  id: SentenceSurgeryPresetId;
  label: string;
  title: string;
  dossierContext: string;
  stages: readonly [
    SurgeryStageDefinition,
    SurgeryStageDefinition,
    SurgeryStageDefinition,
    SurgeryStageDefinition,
  ];
}

export interface SurgeryStageButtonMeta {
  id: SentenceSurgeryStage;
  label: string;
  shortLabel: string;
  description: string;
}

export const SENTENCE_SURGERY_STAGES: readonly SurgeryStageButtonMeta[] = [
  {
    id: 0,
    label: 'Original',
    shortLabel: '0. Original',
    description: 'Frase de partida com ruído sintático e carga cognitiva elevada.',
  },
  {
    id: 1,
    label: '1. Recuperar sujeito',
    shortLabel: '1. Sujeito',
    description: 'Coloca o agente concreto na posição de sujeito e aproxima o verbo.',
  },
  {
    id: 2,
    label: '2. Desnominalizar verbo',
    shortLabel: '2. Verbo',
    description: 'Converte substantivos abstratos e passivas opacas em verbos de ação.',
  },
  {
    id: 3,
    label: '3. Cortar gordura',
    shortLabel: '3. Corte',
    description: 'Elimina rodeios e enchimentos mantendo 100% da precisão informativa.',
  },
] as const;

export const SEGMENT_ROLE_META: Record<
  Exclude<SegmentRole, 'plain'>,
  {
    label: string;
    badge: string;
    color: string;
    borderStyle: 'solid' | 'dashed' | 'dotted';
    description: string;
  }
> = {
  subject: {
    label: 'Agente / Sujeito',
    badge: 'S',
    color: CHART_COLORS[0],
    borderStyle: 'solid',
    description: 'Quem executa a ação na posição de sujeito gramatical.',
  },
  verb: {
    label: 'Verbo de ação',
    badge: 'V',
    color: CHART_COLORS[2],
    borderStyle: 'solid',
    description: 'Verbo concreto que expressa a ação central sem rodeio.',
  },
  nominalization: {
    label: 'Nominalização / Passiva opaca',
    badge: 'N',
    color: CHART_COLORS[1],
    borderStyle: 'dashed',
    description: 'Ação aprisionada em substantivo abstrato ou passiva sem agente.',
  },
  clutter: {
    label: 'Gordura cortável',
    badge: '×',
    color: CHART_COLORS[3],
    borderStyle: 'dotted',
    description: 'Palavras de enchimento ou circunlóquios elimináveis sem perda de sentido.',
  },
};

export const SENTENCE_SURGERY_PRESETS: readonly SentenceSurgeryPreset[] = [
  {
    id: 'memo-burocratico',
    label: 'Memo Burocrático',
    title: 'Dossiê Trabalho Remoto — nominalizações encadeadas e agente enterrado no meio da frase',
    dossierContext: 'Dossiê 1 · Memorando de política de trabalho remoto',
    stages: [
      {
        stage: 0,
        subjectVerbDistance: 12,
        segments: [
          { text: 'A ', role: 'plain' },
          { text: 'realização', role: 'nominalization', note: 'Nominalização vazia de “realizar”.' },
          { text: ' da ', role: 'plain' },
          { text: 'implementação', role: 'nominalization', note: 'Nominalização de “implementar”.' },
          { text: ' ', role: 'plain' },
          { text: 'de uma política de', role: 'clutter', note: 'Enchimento institucional cortável.' },
          { text: ' ', role: 'plain' },
          { text: 'flexibilização', role: 'nominalization', note: 'Ação central presa em substantivo (“flexibilizar”).' },
          { text: ' do regime presencial ', role: 'plain' },
          { text: 'pela diretoria', role: 'subject', note: 'Agente real rebaixado a complemento preposicional.' },
          { text: ' depende da ', role: 'plain' },
          { text: 'efetivação', role: 'nominalization', note: 'Nominalização redundante (“efetivar”).' },
          { text: ' de uma ', role: 'plain' },
          { text: 'avaliação', role: 'nominalization', note: 'Ação presa em substantivo (“avaliar”).' },
          { text: ' ', role: 'plain' },
          { text: 'criteriosa dos indicadores de', role: 'clutter', note: 'Modificador genérico que infla a frase sem precisar métrica.' },
          { text: ' produtividade das equipes.', role: 'plain' },
        ],
        changeSummary:
          'Diagnóstico inicial: o leitor atravessa 12 palavras e três nominalizações encadeadas antes de encontrar o verbo “depende”, enquanto o agente (“a diretoria”) fica escondido na preposição.',
        removedItems: [],
        regimeTag: 'Opaco · Burocrático',
        regimeTone: 'warn',
        regimeText:
          'Cinco ações estão congeladas em substantivos abstratos e 12 palavras separam o sujeito gramatical do verbo principal.',
      },
      {
        stage: 1,
        subjectVerbDistance: 1,
        segments: [
          { text: 'A diretoria', role: 'subject', note: 'Agente promovido à posição de sujeito na abertura.' },
          { text: ' só ', role: 'plain' },
          { text: 'autorizará', role: 'verb', note: 'Verbo transitivo colado ao agente.' },
          { text: ' a ', role: 'plain' },
          { text: 'implementação', role: 'nominalization', note: 'Ainda nominalizada — será destravada na passada 2.' },
          { text: ' da ', role: 'plain' },
          { text: 'flexibilização', role: 'nominalization', note: 'Ação ainda presa em substantivo.' },
          { text: ' do regime presencial após a ', role: 'plain' },
          { text: 'efetivação', role: 'nominalization', note: 'Nominalização intermediária dispensável.' },
          { text: ' de uma ', role: 'plain' },
          { text: 'avaliação', role: 'nominalization', note: 'Ação ainda nominalizada.' },
          { text: ' ', role: 'plain' },
          { text: 'criteriosa dos indicadores de', role: 'clutter', note: 'Gordura cortável na passada 3.' },
          { text: ' produtividade das equipes.', role: 'plain' },
        ],
        changeSummary:
          'Promovemos “A diretoria” a sujeito na abertura e cortamos “A realização” e “de uma política”. A distância sujeito–verbo despenca de 12 para 1 palavra, revelando logo de saída quem decide.',
        removedItems: ['A realização', 'de uma política de', 'pela diretoria → A diretoria'],
        regimeTag: 'Agente visível',
        regimeTone: 'info',
        regimeText:
          'O sujeito concreto já abre a frase e cola no verbo, mas quatro nominalizações ainda freiam a leitura do predicado.',
      },
      {
        stage: 2,
        subjectVerbDistance: 1,
        segments: [
          { text: 'A diretoria', role: 'subject', note: 'Agente claro na abertura da oração.' },
          { text: ' só ', role: 'plain' },
          { text: 'flexibilizará', role: 'verb', note: 'Verbo direto que absorve “implementação da flexibilização”.' },
          { text: ' ', role: 'plain' },
          { text: 'uma política para', role: 'clutter', note: 'Rodeio nominal restante — alvo da passada 3.' },
          { text: ' o regime presencial depois de ', role: 'plain' },
          { text: 'avaliar', role: 'verb', note: 'Verbo de ação no lugar de “efetivação de uma avaliação”.' },
          { text: ' ', role: 'plain' },
          { text: 'criteriosamente os indicadores de', role: 'clutter', note: 'Enchimento burocrático cortável.' },
          { text: ' quanto ', role: 'plain' },
          { text: 'as equipes', role: 'subject', note: 'Segundo agente concreto recuperado.' },
          { text: ' ', role: 'plain' },
          { text: 'produzem', role: 'verb', note: 'Verbo vivo no lugar do abstrato “produtividade”.' },
          { text: '.', role: 'plain' },
        ],
        changeSummary:
          'Convertemos todas as nominalizações em verbos vivos (“flexibilizará”, “avaliar”, “produzem”) e trouxemos “as equipes” como segundo agente. Restam apenas rodeios burocráticos para aparar.',
        removedItems: ['implementação da flexibilização → flexibilizará', 'efetivação de uma avaliação → avaliar', 'produtividade → produzem'],
        regimeTag: 'Ação viva',
        regimeTone: 'accent',
        regimeText:
          'Zero nominalizações: as ações agora habitam os verbos. Resta enxugar o enchimento retórico sem perder precisão.',
      },
      {
        stage: 3,
        subjectVerbDistance: 1,
        segments: [
          { text: 'A diretoria', role: 'subject', note: 'Agente principal na abertura.' },
          { text: ' só ', role: 'plain' },
          { text: 'flexibilizará', role: 'verb', note: 'Verbo principal concreto e direto.' },
          { text: ' o regime presencial depois de ', role: 'plain' },
          { text: 'avaliar', role: 'verb', note: 'Verbo subordinado limpo.' },
          { text: ' como ', role: 'plain' },
          { text: 'as equipes', role: 'subject', note: 'Segundo sujeito concreto.' },
          { text: ' ', role: 'plain' },
          { text: 'produzem', role: 'verb', note: 'Verbo de ação fechando a frase com energia.' },
          { text: '.', role: 'plain' },
        ],
        changeSummary:
          'Cortamos os enchimentos “uma política para” e “criteriosamente os indicadores de”. A frase encolhe de 27 para 14 palavras (−48%) preservando 100% da decisão e da condição.',
        removedItems: ['uma política para', 'criteriosamente os indicadores de'],
        regimeTag: 'Prosa limpa',
        regimeTone: 'ok',
        regimeText:
          'Sujeitos concretos, três verbos de ação e quase metade das palavras eliminadas sem perda de conteúdo.',
      },
    ],
  },
  {
    id: 'passiva-oculta',
    label: 'Passiva Oculta',
    title: 'Dossiê IA na Escola — passiva sem agente escondendo quem suspendeu o sistema sem avisar',
    dossierContext: 'Dossiê 2 · Nota administrativa sobre IA em salas de aula',
    stages: [
      {
        stage: 0,
        subjectVerbDistance: 6,
        segments: [
          { text: 'Foi constatada', role: 'nominalization', note: 'Voz passiva sem agente: quem constatou?' },
          { text: ', ', role: 'plain' },
          { text: 'no decorrer do último trimestre letivo', role: 'clutter', note: 'Circunlóquio temporal intercalado entre verbo e sujeito paciente.' },
          { text: ', a ', role: 'plain' },
          { text: 'ocorrência', role: 'nominalization', note: 'Nominalização vazia (“ocorreram falhas”).' },
          { text: ' de falhas na ', role: 'plain' },
          { text: 'validação', role: 'nominalization', note: 'Nominalização de “validar”.' },
          { text: ' do corretor automático de redações, ', role: 'plain' },
          { text: 'tendo sido promovida', role: 'nominalization', note: 'Passiva gerundial opaca que oculta quem decidiu suspender.' },
          { text: ' a ', role: 'plain' },
          { text: 'suspensão', role: 'nominalization', note: 'Ação central presa em substantivo (“suspendeu”).' },
          { text: ' ', role: 'plain' },
          { text: 'temporária do seu uso', role: 'clutter', note: 'Rodeio redundante em torno da suspensão.' },
          { text: ' sem ', role: 'plain' },
          { text: 'comunicação', role: 'nominalization', note: 'Nominalização de “avisar” / “comunicar”.' },
          { text: ' ', role: 'plain' },
          { text: 'prévia', role: 'clutter', note: 'Redundante: comunicar antes da suspensão já está implícito.' },
          { text: ' aos docentes.', role: 'plain' },
        ],
        changeSummary:
          'Diagnóstico inicial: duas passivas sem agente (“Foi constatada”, “tendo sido promovida”) apagam quem tomou a decisão, enquanto um adjunto intercalado afasta verbo e sujeito paciente por 6 palavras.',
        removedItems: [],
        regimeTag: 'Opaco · Passiva evasiva',
        regimeTone: 'warn',
        regimeText:
          'Ninguém aparece como responsável pelas falhas nem pela suspensão abrupta do sistema escolar.',
      },
      {
        stage: 1,
        subjectVerbDistance: 3,
        segments: [
          { text: 'A coordenação pedagógica', role: 'subject', note: 'Agente real devolvido à posição de sujeito.' },
          { text: ', ', role: 'plain' },
          { text: 'no último trimestre', role: 'clutter', note: 'Intercalação mais curta, mas ainda separando sujeito e verbo.' },
          { text: ', ', role: 'plain' },
          { text: 'registrou', role: 'verb', note: 'Verbo ativo substitui “Foi constatada”.' },
          { text: ' a ', role: 'plain' },
          { text: 'ocorrência', role: 'nominalization', note: 'Ainda nominalizada — será convertida na passada 2.' },
          { text: ' de falhas na ', role: 'plain' },
          { text: 'validação', role: 'nominalization', note: 'Ação ainda em forma nominal.' },
          { text: ' do corretor automático de redações e ', role: 'plain' },
          { text: 'determinou', role: 'verb', note: 'Verbo ativo substitui “tendo sido promovida”.' },
          { text: ' a ', role: 'plain' },
          { text: 'suspensão', role: 'nominalization', note: 'Ação central ainda nominalizada.' },
          { text: ' ', role: 'plain' },
          { text: 'do uso', role: 'clutter', note: 'Complemento dispensável.' },
          { text: ' sem ', role: 'plain' },
          { text: 'comunicação', role: 'nominalization', note: 'Nominalização restante.' },
          { text: ' ', role: 'plain' },
          { text: 'prévia', role: 'clutter', note: 'Adjetivo redundante.' },
          { text: ' aos docentes.', role: 'plain' },
        ],
        changeSummary:
          'Nomeamos o agente responsável (“A coordenação pedagógica”) e trocamos as duas passivas evasivas por verbos ativos (“registrou”, “determinou”), cortando a distância sujeito–verbo pela metade.',
        removedItems: ['Foi constatada → registrou', 'tendo sido promovida → determinou', 'no decorrer do ... letivo'],
        regimeTag: 'Agente visível',
        regimeTone: 'info',
        regimeText:
          'Agora o leitor sabe quem agiu, mas quatro ações ainda estão presas em substantivos abstratos.',
      },
      {
        stage: 2,
        subjectVerbDistance: 0,
        segments: [
          { text: 'A coordenação pedagógica', role: 'subject', note: 'Sujeito imediatamente antes do verbo.' },
          { text: ' ', role: 'plain' },
          { text: 'constatou', role: 'verb', note: 'Verbo ativo colado ao sujeito.' },
          { text: ', ', role: 'plain' },
          { text: 'no decorrer do último trimestre letivo', role: 'clutter', note: 'Locução temporal inchada — alvo da passada 3.' },
          { text: ', que ', role: 'plain' },
          { text: 'o corretor automático', role: 'subject', note: 'Sujeito técnico explícito na subordinada.' },
          { text: ' ', role: 'plain' },
          { text: 'falhou', role: 'verb', note: 'Substitui “ocorrência de falhas”.' },
          { text: ' ao ', role: 'plain' },
          { text: 'validar', role: 'verb', note: 'Substitui “na validação”.' },
          { text: ' redações e ', role: 'plain' },
          { text: 'suspendeu', role: 'verb', note: 'Substitui “determinou a suspensão”.' },
          { text: ' ', role: 'plain' },
          { text: 'o sistema', role: 'clutter', note: 'Repetição evitável ao reorganizar a oração.' },
          { text: ' sem ', role: 'plain' },
          { text: 'avisar', role: 'verb', note: 'Verbo direto no lugar de “comunicação”.' },
          { text: ' ', role: 'plain' },
          { text: 'previamente', role: 'clutter', note: 'Advérbio redundante.' },
          { text: ' os docentes.', role: 'plain' },
        ],
        changeSummary:
          'Todas as quatro nominalizações viraram verbos diretos (“falhou”, “validar”, “suspendeu”, “avisar”) e o sujeito encostou no verbo principal (distância 0).',
        removedItems: ['ocorrência de falhas → falhou', 'validação → validar', 'suspensão → suspendeu', 'comunicação → avisar'],
        regimeTag: 'Ação viva',
        regimeTone: 'accent',
        regimeText:
          'A cadeia de responsabilidade está transparente em verbos ativos; falta enxugar circunlóquios temporais e redundâncias.',
      },
      {
        stage: 3,
        subjectVerbDistance: 0,
        segments: [
          { text: 'A coordenação pedagógica', role: 'subject', note: 'Agente principal na abertura.' },
          { text: ' ', role: 'plain' },
          { text: 'suspendeu', role: 'verb', note: 'Ação principal vai direto para a cabeça da frase.' },
          { text: ' o corretor automático que ', role: 'plain' },
          { text: 'falhou', role: 'verb', note: 'Causa expressa em verbo concreto.' },
          { text: ' ao ', role: 'plain' },
          { text: 'validar', role: 'verb', note: 'Ação técnica preservada com precisão.' },
          { text: ' redações no último trimestre, sem ', role: 'plain' },
          { text: 'avisar', role: 'verb', note: 'Fato crítico mantido no final de ênfase.' },
          { text: ' os docentes.', role: 'plain' },
        ],
        changeSummary:
          'Eliminamos o verbo-moldura (“constatou que”), o enchimento “no decorrer do ... letivo” e o redundante “previamente”. A frase cai de 33 para 19 palavras (−42%) e ganha transparência total.',
        removedItems: ['constatou que', 'no decorrer do ... letivo → no último trimestre', 'o sistema', 'previamente'],
        regimeTag: 'Prosa limpa',
        regimeTone: 'ok',
        regimeText:
          'Responsabilidade explícita, sujeito colado ao verbo principal e zero passivas evasivas.',
      },
    ],
  },
  {
    id: 'nominalizacao-academica',
    label: 'Nominalização Acadêmica',
    title: 'Dossiê Mobilidade Urbana — seis substantivos em -ção/-mento sufocando dois verbos simples',
    dossierContext: 'Dossiê 3 · Ensaio cívico sobre mobilidade urbana',
    stages: [
      {
        stage: 0,
        subjectVerbDistance: 10,
        segments: [
          { text: 'A ', role: 'plain' },
          { text: 'ampliação', role: 'nominalization', note: 'Nominalização (-ção) ocupa o sujeito.' },
          { text: ' do ', role: 'plain' },
          { text: 'estabelecimento', role: 'nominalization', note: 'Segunda nominalização (-mento) empilhada.' },
          { text: ' de ', role: 'plain' },
          { text: 'corredores exclusivos de ônibus', role: 'subject', note: 'Sujeito concreto escondido sob duas abstrações.' },
          { text: ' nas avenidas centrais promove a ', role: 'plain' },
          { text: 'diminuição', role: 'nominalization', note: 'Nominalização de “reduzir”.' },
          { text: ' do ', role: 'plain' },
          { text: 'congestionamento', role: 'nominalization', note: 'Nominalização (-mento) abstrata.' },
          { text: ' ', role: 'plain' },
          { text: 'viário', role: 'clutter', note: 'Adjetivo pleonástico junto a avenidas/trânsito.' },
          { text: ' e o ', role: 'plain' },
          { text: 'melhoramento', role: 'nominalization', note: 'Nominalização pesada de “melhorar”.' },
          { text: ' do tempo de ', role: 'plain' },
          { text: 'deslocamento', role: 'nominalization', note: 'Nominalização (-mento) para “trajeto”.' },
          { text: ' da ', role: 'plain' },
          { text: 'população trabalhadora', role: 'clutter', note: 'Perífrase acadêmica para “trabalhadores”.' },
          { text: '.', role: 'plain' },
        ],
        changeSummary:
          'Diagnóstico inicial: seis substantivos em -ção/-mento cercam um único verbo genérico (“promove”), afastando o núcleo do sujeito abstrato do verbo por 10 palavras.',
        removedItems: [],
        regimeTag: 'Opaco · Nominalizado',
        regimeTone: 'warn',
        regimeText:
          'Seis nominalizações transformam um argumento concreto de mobilidade urbana em prosa acadêmica pesada.',
      },
      {
        stage: 1,
        subjectVerbDistance: 3,
        segments: [
          { text: 'Corredores exclusivos de ônibus', role: 'subject', note: 'Sujeito concreto libertado na abertura.' },
          { text: ' nas avenidas centrais ', role: 'plain' },
          { text: 'promovem', role: 'verb', note: 'Verbo ainda genérico, porém mais próximo do sujeito.' },
          { text: ' a ', role: 'plain' },
          { text: 'diminuição', role: 'nominalization', note: 'Nominalização ainda presente no objeto.' },
          { text: ' do ', role: 'plain' },
          { text: 'congestionamento', role: 'nominalization', note: 'Nominalização (-mento) restante.' },
          { text: ' ', role: 'plain' },
          { text: 'viário', role: 'clutter', note: 'Pleonasmo cortável.' },
          { text: ' e o ', role: 'plain' },
          { text: 'melhoramento', role: 'nominalization', note: 'Ação ainda presa em -mento.' },
          { text: ' do tempo de ', role: 'plain' },
          { text: 'deslocamento', role: 'nominalization', note: 'Nominalização restante.' },
          { text: ' da ', role: 'plain' },
          { text: 'população trabalhadora', role: 'clutter', note: 'Perífrase substituível por “trabalhadores”.' },
          { text: '.', role: 'plain' },
        ],
        changeSummary:
          'Cortamos “A ampliação do estabelecimento de” e colocamos “Corredores exclusivos de ônibus” no sujeito. A distância sujeito–verbo cai de 10 para 3 palavras.',
        removedItems: ['A ampliação do estabelecimento de'],
        regimeTag: 'Agente visível',
        regimeTone: 'info',
        regimeText:
          'O sujeito concreto já comanda a frase, mas quatro nominalizações no predicado ainda drenam a força do verbo “promovem”.',
      },
      {
        stage: 2,
        subjectVerbDistance: 0,
        segments: [
          { text: 'Corredores exclusivos de ônibus', role: 'subject', note: 'Sujeito concreto colado ao verbo.' },
          { text: ' ', role: 'plain' },
          { text: 'reduzem', role: 'verb', note: 'Verbo direto no lugar de “promovem a diminuição”.' },
          { text: ' os atrasos ', role: 'plain' },
          { text: 'no tráfego', role: 'clutter', note: 'Especificação redundante junto a avenidas e ônibus.' },
          { text: ' das avenidas centrais e ', role: 'plain' },
          { text: 'melhoram', role: 'verb', note: 'Verbo direto no lugar de “melhoramento”.' },
          { text: ' o trajeto ', role: 'plain' },
          { text: 'diário de quem trabalha', role: 'clutter', note: 'Locução alongada — simplificável na passada 3.' },
          { text: '.', role: 'plain' },
        ],
        changeSummary:
          'Substituímos o verbo-muleta “promovem” e as quatro abstrações por dois verbos diretos e paralelos (“reduzem” e “melhoram”), zerando nominalizações e distância sujeito–verbo.',
        removedItems: ['promovem a diminuição do congestionamento viário → reduzem os atrasos', 'melhoramento do tempo de deslocamento → melhoram o trajeto'],
        regimeTag: 'Ação viva',
        regimeTone: 'accent',
        regimeText:
          'Os dois verbos paralelos entregam a tese urbana com clareza; falta apenas aparar excessos no final.',
      },
      {
        stage: 3,
        subjectVerbDistance: 0,
        segments: [
          { text: 'Corredores exclusivos de ônibus', role: 'subject', note: 'Sujeito concreto imediato.' },
          { text: ' ', role: 'plain' },
          { text: 'reduzem', role: 'verb', note: 'Primeiro verbo de ação direto.' },
          { text: ' os atrasos nas avenidas centrais e ', role: 'plain' },
          { text: 'melhoram', role: 'verb', note: 'Segundo verbo paralelo de impacto.' },
          { text: ' o trajeto dos trabalhadores.', role: 'plain' },
        ],
        changeSummary:
          'Aparando “no tráfego” e condensando “diário de quem trabalha” em “dos trabalhadores”, a frase cai de 28 para 16 palavras (−43%) com paralelismo nítido.',
        removedItems: ['no tráfego', 'diário de quem trabalha → dos trabalhadores'],
        regimeTag: 'Prosa limpa',
        regimeTone: 'ok',
        regimeText:
          'Sujeito concreto, dois verbos diretos paralelos e zero nominalizações: tese pronta para abrir um parágrafo.',
      },
    ],
  },
  {
    id: 'clausula-empilhada',
    label: 'Cláusulas Empilhadas',
    title: 'Dossiê Trabalho Remoto — sujeito separado do verbo por 18 palavras intercaladas',
    dossierContext: 'Dossiê 1 · Relatório técnico com oração intercalada longa',
    stages: [
      {
        stage: 0,
        subjectVerbDistance: 18,
        segments: [
          { text: 'O relatório técnico', role: 'subject', note: 'Sujeito fica suspenso na memória de trabalho do leitor.' },
          { text: ', ', role: 'plain' },
          { text: 'elaborado após a ', role: 'clutter', note: 'Início do bloco intercalado de 18 palavras.' },
          { text: 'consulta', role: 'nominalization', note: 'Nominalização deverbal de “consultar” / “ouvir”.' },
          { text: ' às gerências regionais que ainda resistem à ', role: 'clutter', note: 'Meio da intercalação mantendo o verbo principal longe.' },
          { text: 'adoção', role: 'nominalization', note: 'Nominalização de “adotar”.' },
          { text: ' do trabalho híbrido em suas equipes', role: 'clutter', note: 'Fim das 18 palavras intercaladas.' },
          { text: ', ', role: 'plain' },
          { text: 'recomenda', role: 'verb', note: 'Verbo principal só chega após 18 palavras.' },
          { text: ' a ', role: 'plain' },
          { text: 'realização', role: 'nominalization', note: 'Nominalização vazia.' },
          { text: ' de uma ', role: 'plain' },
          { text: 'revisão', role: 'nominalization', note: 'Ação real (“revisar”) escondida em substantivo.' },
          { text: ' do modelo ', role: 'plain' },
          { text: 'atual', role: 'clutter', note: 'Modificador óbvio no contexto.' },
          { text: '.', role: 'plain' },
        ],
        changeSummary:
          'Diagnóstico inicial: 18 palavras intercaladas obrigam o leitor a segurar “O relatório técnico” na memória de trabalho antes de descobrir o que ele “recomenda”.',
        removedItems: [],
        regimeTag: 'Opaco · Sobrecarga sintática',
        regimeTone: 'warn',
        regimeText:
          'Sujeito e verbo estão separados por 18 palavras intercaladas, rompendo o fôlego e a compreensão imediata.',
      },
      {
        stage: 1,
        subjectVerbDistance: 0,
        segments: [
          { text: 'O relatório técnico', role: 'subject', note: 'Sujeito imediatamente conectado ao verbo.' },
          { text: ' ', role: 'plain' },
          { text: 'recomenda', role: 'verb', note: 'Verbo principal agora a 0 palavras do sujeito.' },
          { text: ' a ', role: 'plain' },
          { text: 'realização', role: 'nominalization', note: 'Nominalização vazia — alvo da passada 2.' },
          { text: ' de uma ', role: 'plain' },
          { text: 'revisão', role: 'nominalization', note: 'Ação ainda presa em substantivo.' },
          { text: ' do modelo ', role: 'plain' },
          { text: 'atual', role: 'clutter', note: 'Adjetivo dispensável.' },
          { text: ', após ', role: 'plain' },
          { text: 'consulta', role: 'nominalization', note: 'Nominalização restante.' },
          { text: ' às gerências regionais que resistem à ', role: 'plain' },
          { text: 'adoção', role: 'nominalization', note: 'Nominalização restante.' },
          { text: ' do trabalho híbrido.', role: 'plain' },
        ],
        changeSummary:
          'Deslocamos o bloco explicativo para depois da oração principal e retiramos “elaborado” e “em suas equipes”. A distância sujeito–verbo despenca de 18 para 0 palavras.',
        removedItems: ['elaborado', 'ainda', 'em suas equipes'],
        regimeTag: 'Agente visível',
        regimeTone: 'info',
        regimeText:
          'A cláusula principal agora respira sem interrupção (distância 0), mas quatro nominalizações ainda deixam o período longo.',
      },
      {
        stage: 2,
        subjectVerbDistance: 0,
        segments: [
          { text: 'O relatório ', role: 'subject', note: 'Sujeito direto na primeira frase.' },
          { text: 'técnico', role: 'clutter', note: 'Qualificador removível se o contexto já define o documento.' },
          { text: ' ', role: 'plain' },
          { text: 'recomenda', role: 'verb', note: 'Verbo principal imediato.' },
          { text: ' ', role: 'plain' },
          { text: 'revisar', role: 'verb', note: 'Substitui “a realização de uma revisão”.' },
          { text: ' o modelo ', role: 'plain' },
          { text: 'atual', role: 'clutter', note: 'Modificador óbvio cortável.' },
          { text: '. ', role: 'plain' },
          { text: 'Os autores', role: 'subject', note: 'Agente humano recuperado na segunda frase.' },
          { text: ' ', role: 'plain' },
          { text: 'ouviram', role: 'verb', note: 'Verbo concreto no lugar de “consulta”.' },
          { text: ' as gerências ', role: 'plain' },
          { text: 'regionais', role: 'clutter', note: 'Detalhe secundário cortável na síntese.' },
          { text: ' que ', role: 'plain' },
          { text: 'ainda', role: 'clutter', note: 'Enchimento temporal.' },
          { text: ' ', role: 'plain' },
          { text: 'resistem', role: 'verb', note: 'Verbo claro.' },
          { text: ' a ', role: 'plain' },
          { text: 'adotar', role: 'verb', note: 'Verbo no lugar de “adoção”.' },
          { text: ' o trabalho híbrido.', role: 'plain' },
        ],
        changeSummary:
          'Dividimos o período em duas frases e trocamos todas as nominalizações por verbos diretos (“revisar”, “ouviram”, “adotar”), recuperando “Os autores” como agente humano.',
        removedItems: ['a realização de uma revisão → revisar', 'após consulta → Os autores ouviram', 'à adoção → a adotar'],
        regimeTag: 'Ação viva',
        regimeTone: 'accent',
        regimeText:
          'Duas frases autônomas com sujeitos colados aos verbos e zero nominalizações; falta apenas o polimento final.',
      },
      {
        stage: 3,
        subjectVerbDistance: 0,
        segments: [
          { text: 'O relatório', role: 'subject', note: 'Sujeito conciso na frase 1.' },
          { text: ' ', role: 'plain' },
          { text: 'recomenda', role: 'verb', note: 'Verbo principal imediato.' },
          { text: ' ', role: 'plain' },
          { text: 'revisar', role: 'verb', note: 'Ação recomendada sem rodeio.' },
          { text: ' o modelo. Antes, ', role: 'plain' },
          { text: 'os autores', role: 'subject', note: 'Agente humano na frase 2.' },
          { text: ' ', role: 'plain' },
          { text: 'ouviram', role: 'verb', note: 'Verbo de ação concreto.' },
          { text: ' as gerências que ', role: 'plain' },
          { text: 'resistem', role: 'verb', note: 'Verbo direto fechando a tensão.' },
          { text: ' ao trabalho híbrido.', role: 'plain' },
        ],
        changeSummary:
          'Cortamos “técnico”, “atual”, “regionais”, “ainda” e “a adotar” (já implícito em “resistem ao trabalho híbrido”). De 30 palavras em um bloco sufocante para 17 palavras em duas frases cristalinas (−43%).',
        removedItems: ['técnico', 'atual', 'regionais', 'ainda', 'a adotar → ao'],
        regimeTag: 'Prosa limpa',
        regimeTone: 'ok',
        regimeText:
          'Período desempilhado em duas frases nítidas: distância sujeito–verbo zerada e corte de 43% das palavras.',
      },
    ],
  },
] as const;

export interface SurgeryStageMetrics {
  preset: SentenceSurgeryPresetId;
  stage: SentenceSurgeryStage;
  plainText: string;
  wordCount: number;
  baselineWordCount: number;
  wordsRemoved: number;
  reductionRatio: number;
  nominalizations: number;
  baselineNominalizations: number;
  subjectVerbDistance: number;
  baselineSubjectVerbDistance: number;
}

export function joinSegments(segments: readonly AnnotatedSegment[]): string {
  return segments.map((segment) => segment.text).join('');
}

export function countWords(text: string): number {
  const cleaned = text.trim();
  if (!cleaned) return 0;
  return cleaned.split(/\s+/).filter(Boolean).length;
}

export function countNominalizations(segments: readonly AnnotatedSegment[]): number {
  return segments.filter((segment) => segment.role === 'nominalization').length;
}

export function getSurgeryPreset(
  presetId: SentenceSurgeryPresetId,
): SentenceSurgeryPreset {
  return (
    SENTENCE_SURGERY_PRESETS.find((item) => item.id === presetId) ??
    SENTENCE_SURGERY_PRESETS[0]
  );
}

export function resolveInitialState(
  props: SentenceSurgeryLabProps,
): SentenceSurgeryState {
  const preset: SentenceSurgeryPresetId =
    props.preset ?? DEFAULT_SENTENCE_SURGERY_PROPS.preset ?? 'memo-burocratico';
  const stage: SentenceSurgeryStage =
    props.stage ?? DEFAULT_SENTENCE_SURGERY_PROPS.stage ?? 0;

  return { preset, stage };
}

export function computeSurgeryMetrics(
  presetId: SentenceSurgeryPresetId,
  stage: SentenceSurgeryStage,
): SurgeryStageMetrics {
  const presetDef = getSurgeryPreset(presetId);
  const baselineStage = presetDef.stages[0];
  const currentStage = presetDef.stages[stage] ?? baselineStage;

  const baselineText = joinSegments(baselineStage.segments);
  const plainText = joinSegments(currentStage.segments);

  const baselineWordCount = countWords(baselineText);
  const wordCount = countWords(plainText);
  const wordsRemoved = Math.max(0, baselineWordCount - wordCount);
  const reductionRatio =
    baselineWordCount > 0 ? wordsRemoved / baselineWordCount : 0;

  const baselineNominalizations = countNominalizations(baselineStage.segments);
  const nominalizations = countNominalizations(currentStage.segments);

  return {
    preset: presetDef.id,
    stage: currentStage.stage,
    plainText,
    wordCount,
    baselineWordCount,
    wordsRemoved,
    reductionRatio,
    nominalizations,
    baselineNominalizations,
    subjectVerbDistance: currentStage.subjectVerbDistance,
    baselineSubjectVerbDistance: baselineStage.subjectVerbDistance,
  };
}

export function computeAllStageMetrics(
  presetId: SentenceSurgeryPresetId,
): readonly SurgeryStageMetrics[] {
  return SENTENCE_SURGERY_STAGE_IDS.map((stage) =>
    computeSurgeryMetrics(presetId, stage),
  );
}

function statesEqual(a: SentenceSurgeryState, b: SentenceSurgeryState): boolean {
  return a.preset === b.preset && a.stage === b.stage;
}

function SemanticLegend(): JSX.Element {
  const roles: readonly Exclude<SegmentRole, 'plain'>[] = [
    'subject',
    'verb',
    'nominalization',
    'clutter',
  ];

  return (
    <div
      style={{
        display: 'flex',
        flexWrap: 'wrap',
        alignItems: 'center',
        gap: '8px 14px',
      }}
      aria-label="Legenda da marcação sintática"
    >
      {roles.map((role) => {
        const meta = SEGMENT_ROLE_META[role];
        return (
          <span
            key={role}
            style={{
              display: 'inline-flex',
              alignItems: 'center',
              gap: '6px',
              fontSize: '0.74rem',
              color: 'var(--ink)',
            }}
          >
            <span
              aria-hidden="true"
              style={{
                display: 'inline-flex',
                alignItems: 'center',
                justifyContent: 'center',
                minWidth: '18px',
                height: '18px',
                padding: '0 4px',
                borderRadius: 'var(--radius-xs)',
                fontFamily: 'var(--font-mono)',
                fontSize: '0.68rem',
                fontWeight: 700,
                color: meta.color,
                backgroundColor: `color-mix(in srgb, ${meta.color} 14%, var(--paper))`,
                borderBottom: `2px ${meta.borderStyle} ${meta.color}`,
                textDecoration: role === 'clutter' ? 'line-through' : 'none',
              }}
            >
              {meta.badge}
            </span>
            <span style={{ color: 'var(--muted)' }}>{meta.label}</span>
          </span>
        );
      })}
    </div>
  );
}

function AnnotatedSentence({
  segments,
}: {
  segments: readonly AnnotatedSegment[];
}): JSX.Element {
  return (
    <p
      style={{
        margin: 0,
        fontFamily: 'var(--font-serif)',
        fontSize: '1.1rem',
        lineHeight: 1.9,
        color: 'var(--ink)',
        letterSpacing: '0.004em',
      }}
    >
      {segments.map((segment, index) => {
        if (segment.role === 'plain') {
          return <span key={index}>{segment.text}</span>;
        }

        const meta = SEGMENT_ROLE_META[segment.role];
        const isClutter = segment.role === 'clutter';
        const isVerb = segment.role === 'verb';
        const isSubject = segment.role === 'subject';

        return (
          <span
            key={index}
            title={segment.note ? `${meta.label}: ${segment.note}` : meta.label}
            style={{
              display: 'inline',
              padding: '1px 4px',
              borderRadius: 'var(--radius-xs)',
              backgroundColor: `color-mix(in srgb, ${meta.color} 13%, transparent)`,
              borderBottom: `2px ${meta.borderStyle} ${meta.color}`,
              fontWeight: isVerb || isSubject ? 600 : 500,
              textDecoration: isClutter ? 'line-through' : 'none',
              textDecorationColor: isClutter ? meta.color : undefined,
              textDecorationThickness: isClutter ? '1.5px' : undefined,
              boxDecorationBreak: 'clone',
              WebkitBoxDecorationBreak: 'clone',
            }}
          >
            <span>{segment.text}</span>
            <sup
              aria-hidden="true"
              style={{
                marginLeft: '2px',
                fontFamily: 'var(--font-mono)',
                fontSize: '0.62rem',
                fontWeight: 700,
                color: meta.color,
                textDecoration: 'none',
                display: 'inline-block',
              }}
            >
              {meta.badge}
            </sup>
          </span>
        );
      })}
    </p>
  );
}

interface SurgeryProgressionSvgProps {
  allMetrics: readonly SurgeryStageMetrics[];
  activeStage: SentenceSurgeryStage;
  onSelectStage: (stage: SentenceSurgeryStage) => void;
}

function SurgeryProgressionSvg({
  allMetrics,
  activeStage,
  onSelectStage,
}: SurgeryProgressionSvgProps): JSX.Element {
  const width = 480;
  const height = 224;
  const padLeft = 36;
  const padRight = 14;
  const padTop = 36;
  const padBottom = 42;

  const plotW = width - padLeft - padRight;
  const plotH = height - padTop - padBottom;
  const baselineY = padTop + plotH;

  const baseline = allMetrics[0];
  const maxWords = Math.max(1, baseline.baselineWordCount);
  const maxNoms = Math.max(1, baseline.baselineNominalizations);
  const maxDist = Math.max(1, baseline.baselineSubjectVerbDistance);

  const groupWidth = plotW / allMetrics.length;
  const barWidth = 22;
  const barGap = 5;
  const groupBarsTotalW = barWidth * 3 + barGap * 2;

  const handleGroupKeyDown = (
    event: KeyboardEvent<SVGGElement>,
    stage: SentenceSurgeryStage,
  ): void => {
    if (event.key === 'Enter' || event.key === ' ') {
      event.preventDefault();
      onSelectStage(stage);
    }
  };

  return (
    <svg
      viewBox={`0 0 ${width} ${height}`}
      className="wlab-viz-svg"
      role="img"
      aria-label="Comparação progressiva de palavras, nominalizações e distância sujeito-verbo do estágio 0 ao estágio 3"
    >
      {/* Legenda integrada no topo do gráfico (codificação redundante: cor + padrão) */}
      <g aria-hidden="true" transform={`translate(${padLeft}, 14)`}>
        <rect
          x={0}
          y={-8}
          width={12}
          height={10}
          rx={2}
          fill={CHART_COLORS[0]}
        />
        <text
          x={16}
          y={1}
          fill={SVG_TOKENS.ink}
          fontSize={11}
          fontWeight={600}
          fontFamily={SVG_TOKENS.fontSans}
        >
          Palavras
        </text>

        <rect
          x={96}
          y={-8}
          width={12}
          height={10}
          rx={2}
          fill={SVG_TOKENS.paper}
          stroke={CHART_COLORS[1]}
          strokeWidth={1.6}
          strokeDasharray="3 2"
        />
        <text
          x={113}
          y={1}
          fill={SVG_TOKENS.ink}
          fontSize={11}
          fontWeight={600}
          fontFamily={SVG_TOKENS.fontSans}
        >
          Nominalizações
        </text>

        <rect
          x={236}
          y={-8}
          width={12}
          height={10}
          rx={2}
          fill={CHART_COLORS[2]}
          fillOpacity={0.22}
          stroke={CHART_COLORS[2]}
          strokeWidth={1.6}
        />
        <circle cx={242} cy={-3} r={2.2} fill={CHART_COLORS[2]} />
        <text
          x={253}
          y={1}
          fill={SVG_TOKENS.ink}
          fontSize={11}
          fontWeight={600}
          fontFamily={SVG_TOKENS.fontSans}
        >
          Dist. Sujeito–Verbo
        </text>
      </g>

      {/* Linhas de grade percentuais relativas ao Estágio 0 (0%, 50%, 100%) */}
      <g aria-hidden="true">
        {[0, 0.5, 1].map((ratio) => {
          const y = baselineY - ratio * plotH;
          return (
            <g key={ratio}>
              <line
                x1={padLeft}
                x2={width - padRight}
                y1={y}
                y2={y}
                stroke={ratio === 0 ? SVG_TOKENS.borderStrong : SVG_TOKENS.line}
                strokeWidth={ratio === 0 ? 1.25 : 1}
                strokeDasharray={ratio === 0 ? undefined : '4 3'}
              />
              <text
                x={padLeft - 6}
                y={y + 3.5}
                textAnchor="end"
                fill={SVG_TOKENS.muted}
                fontSize={10.5}
                fontFamily={SVG_TOKENS.fontMono}
              >
                {ratio === 1 ? '100%' : ratio === 0.5 ? '50%' : '0%'}
              </text>
            </g>
          );
        })}
      </g>

      {/* Colunas clicáveis por estágio */}
      {allMetrics.map((m, idx) => {
        const isActive = m.stage === activeStage;
        const gx = padLeft + idx * groupWidth;
        const barsStartX = gx + (groupWidth - groupBarsTotalW) / 2;
        const stageMeta = SENTENCE_SURGERY_STAGES[idx];

        const wordRatio = m.wordCount / maxWords;
        const nomRatio = m.nominalizations / maxNoms;
        const distRatio = m.subjectVerbDistance / maxDist;

        const wordH = Math.max(4, wordRatio * plotH);
        const nomH = m.nominalizations === 0 ? 3 : Math.max(8, nomRatio * plotH);
        const distH =
          m.subjectVerbDistance === 0 ? 3 : Math.max(8, distRatio * plotH);

        const bars = [
          {
            key: 'words',
            x: barsStartX,
            h: wordH,
            value: m.wordCount,
            color: CHART_COLORS[0],
            isZero: m.wordCount === 0,
            kind: 'solid' as const,
          },
          {
            key: 'noms',
            x: barsStartX + barWidth + barGap,
            h: nomH,
            value: m.nominalizations,
            color: CHART_COLORS[1],
            isZero: m.nominalizations === 0,
            kind: 'dashed' as const,
          },
          {
            key: 'dist',
            x: barsStartX + (barWidth + barGap) * 2,
            h: distH,
            value: m.subjectVerbDistance,
            color: CHART_COLORS[2],
            isZero: m.subjectVerbDistance === 0,
            kind: 'dotted-marker' as const,
          },
        ];

        return (
          <g
            key={m.stage}
            role="button"
            tabIndex={0}
            aria-pressed={isActive}
            aria-label={`Selecionar ${stageMeta.label}: ${m.wordCount} palavras, ${m.nominalizations} nominalizações, distância sujeito-verbo ${m.subjectVerbDistance}`}
            onClick={() => onSelectStage(m.stage)}
            onKeyDown={(e) => handleGroupKeyDown(e, m.stage)}
            style={{ cursor: 'pointer' }}
          >
            {/* Fundo sutil para o estágio ativo */}
            <rect
              x={gx + 4}
              y={padTop - 4}
              width={groupWidth - 8}
              height={plotH + 38}
              rx={6}
              fill={isActive ? SVG_TOKENS.accentSoft : 'transparent'}
              stroke={isActive ? SVG_TOKENS.accent : 'transparent'}
              strokeWidth={1.25}
            />

            {bars.map((bar) => {
              const y = baselineY - bar.h;
              const isSolid = bar.kind === 'solid';
              const fillOpacity = bar.isZero
                ? 0.9
                : isSolid
                  ? isActive
                    ? 0.95
                    : 0.72
                  : isActive
                    ? 0.24
                    : 0.16;

              return (
                <g key={bar.key}>
                  <rect
                    x={bar.x}
                    y={y}
                    width={barWidth}
                    height={bar.h}
                    rx={2.5}
                    fill={bar.isZero ? SVG_TOKENS.ok : bar.color}
                    fillOpacity={fillOpacity}
                    stroke={bar.isZero ? SVG_TOKENS.ok : bar.color}
                    strokeWidth={isSolid ? 0 : 1.5}
                    strokeDasharray={
                      bar.kind === 'dashed' && !bar.isZero ? '4 2.5' : undefined
                    }
                  />
                  {bar.kind === 'dotted-marker' && !bar.isZero && (
                    <circle
                      cx={bar.x + barWidth / 2}
                      cy={y + Math.min(8, bar.h / 2)}
                      r={2.5}
                      fill={bar.color}
                    />
                  )}
                  <text
                    x={bar.x + barWidth / 2}
                    y={y - 5}
                    textAnchor="middle"
                    fill={bar.isZero ? SVG_TOKENS.ok : SVG_TOKENS.ink}
                    fontSize={10.5}
                    fontWeight={isActive || bar.isZero ? 700 : 600}
                    fontFamily={SVG_TOKENS.fontMono}
                  >
                    {bar.value}
                  </text>
                </g>
              );
            })}

            {/* Rótulo do estágio */}
            <text
              x={gx + groupWidth / 2}
              y={baselineY + 17}
              textAnchor="middle"
              fill={isActive ? SVG_TOKENS.accent : SVG_TOKENS.ink}
              fontSize={11}
              fontWeight={isActive ? 700 : 600}
              fontFamily={SVG_TOKENS.fontSans}
            >
              {stageMeta.shortLabel}
            </text>
            <text
              x={gx + groupWidth / 2}
              y={baselineY + 30}
              textAnchor="middle"
              fill={isActive ? SVG_TOKENS.accent : SVG_TOKENS.muted}
              fontSize={10}
              fontFamily={SVG_TOKENS.fontMono}
            >
              {m.wordsRemoved === 0 ? 'base' : formatPctPt(-m.reductionRatio, 0)}
            </text>
          </g>
        );
      })}
    </svg>
  );
}

function SentenceSurgeryLab(props: SentenceSurgeryLabProps): JSX.Element {
  const initialState = useMemo(
    () => resolveInitialState(props),
    [props.preset, props.stage],
  );

  const [state, setState, resetState] = useSyncedProps(initialState);

  const presetDef = useMemo(() => getSurgeryPreset(state.preset), [state.preset]);
  const allMetrics = useMemo(
    () => computeAllStageMetrics(state.preset),
    [state.preset],
  );
  const currentMetrics = allMetrics[state.stage];
  const currentStageDef = presetDef.stages[state.stage];
  const originalText = allMetrics[0].plainText;

  const isDefault = statesEqual(state, initialState);

  const handleSelectPreset = (presetId: string): void => {
    const parsed = sentenceSurgeryPresetSchema.safeParse(presetId);
    if (!parsed.success) return;
    setState({ preset: parsed.data, stage: 0 });
  };

  const handleSelectStage = (stage: SentenceSurgeryStage): void => {
    setState((prev) => ({ ...prev, stage }));
  };

  const nominalizationTone: KpiTone =
    currentMetrics.nominalizations === 0
      ? 'ok'
      : currentMetrics.nominalizations <= 2
        ? 'info'
        : 'warn';

  const distanceTone: KpiTone =
    currentMetrics.subjectVerbDistance <= 1
      ? 'ok'
      : currentMetrics.subjectVerbDistance <= 4
        ? 'info'
        : 'warn';

  const reductionTone: KpiTone =
    currentMetrics.wordsRemoved === 0
      ? 'neutral'
      : state.stage === 3
        ? 'ok'
        : 'accent';

  const reductionDisplay =
    currentMetrics.wordsRemoved === 0
      ? '0%'
      : formatPctPt(-currentMetrics.reductionRatio, 0);

  return (
    <LabShell
      ariaLabel="Laboratório de Cirurgia da Frase"
      title="Cirurgia da Frase em Três Passadas"
      subtitle={`${presetDef.dossierContext} — aplique cada operação isoladamente e compare o ganho de clareza`}
      presets={SENTENCE_SURGERY_PRESETS}
      activePresetId={state.preset}
      onSelectPreset={handleSelectPreset}
      onReset={resetState}
      resetLabel="Restaurar padrão"
      resetDisabled={isDefault}
      footer="A redução percentual mede palavras cortadas em relação ao estágio Original; as barras do gráfico são normalizadas à base de partida (100%) com os valores absolutos exibidos no topo."
    >
      {/* Seletor de estágios (4 botões táteis >= 44px) */}
      <div
        role="group"
        aria-label="Estágios da cirurgia da frase"
        style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fit, minmax(148px, 1fr))',
          gap: '8px',
        }}
      >
        {SENTENCE_SURGERY_STAGES.map((stageItem) => {
          const isActive = state.stage === stageItem.id;
          return (
            <button
              key={stageItem.id}
              type="button"
              className="wlab-preset-btn"
              aria-pressed={isActive}
              title={stageItem.description}
              onClick={() => handleSelectStage(stageItem.id)}
              style={{
                minHeight: '44px',
                padding: '8px 12px',
                width: '100%',
                justifyContent: 'center',
                textAlign: 'center',
              }}
            >
              {stageItem.label}
            </button>
          );
        })}
      </div>

      {/* Banner de regime contextualizando o estado atual da prosa */}
      <RegimeBanner
        tone={currentStageDef.regimeTone}
        tag={currentStageDef.regimeTag}
        meta={`Estágio ${state.stage} / 3 · ${reductionDisplay} palavras`}
      >
        {currentStageDef.regimeText}
      </RegimeBanner>

      {/* KpiStrip sem prop columns={4} para colapsar em 2x2 no mobile 390px */}
      <KpiStrip ariaLabel="Métricas de clareza da frase">
        <KpiCard
          label="Palavras"
          value={formatIntPt(currentMetrics.wordCount)}
          sublabel={
            currentMetrics.wordsRemoved === 0
              ? 'frase de partida'
              : `−${formatIntPt(currentMetrics.wordsRemoved)} de ${formatIntPt(currentMetrics.baselineWordCount)}`
          }
          tone={state.stage === 3 ? 'ok' : 'accent'}
        />
        <KpiCard
          label="Nominalizações"
          value={formatIntPt(currentMetrics.nominalizations)}
          sublabel={
            currentMetrics.nominalizations === 0
              ? `zeradas (eram ${formatIntPt(currentMetrics.baselineNominalizations)})`
              : 'ou passivas opacas'
          }
          tone={nominalizationTone}
        />
        <KpiCard
          label="Dist. Sujeito–Verbo"
          value={`${formatIntPt(currentMetrics.subjectVerbDistance)} pal.`}
          sublabel={
            currentMetrics.subjectVerbDistance === 0
              ? 'sujeito colado ao verbo'
              : `base: ${formatIntPt(currentMetrics.baselineSubjectVerbDistance)} pal.`
          }
          tone={distanceTone}
        />
        <KpiCard
          label="Redução"
          value={reductionDisplay}
          sublabel={
            currentMetrics.wordsRemoved === 0
              ? 'selecione uma passada'
              : 'mantendo 100% do sentido'
          }
          tone={reductionTone}
        />
      </KpiStrip>

      {/* Palco de Cirurgia Textual */}
      <VizPanel
        title={`Palco de Cirurgia Textual — ${SENTENCE_SURGERY_STAGES[state.stage].label}`}
        subtitle="Passe o cursor sobre os trechos marcados para ler o papel sintático de cada peça"
        legend={<SemanticLegend />}
      >
        <div
          style={{
            display: 'flex',
            flexDirection: 'column',
            gap: '14px',
          }}
        >
          {/* Frase anotada do estágio ativo */}
          <div
            style={{
              padding: '14px 16px',
              borderLeft: `3px solid ${
                state.stage === 3
                  ? 'var(--ok)'
                  : state.stage === 0
                    ? 'var(--warn)'
                    : 'var(--accent)'
              }`,
              backgroundColor: 'var(--surface)',
              borderRadius: 'var(--radius-sm)',
            }}
          >
            <AnnotatedSentence segments={currentStageDef.segments} />
          </div>

          {/* Painel "O que mudou nesta passada" */}
          <div
            style={{
              display: 'flex',
              flexDirection: 'column',
              gap: '8px',
              paddingTop: '10px',
              borderTop: '1px solid var(--line)',
            }}
          >
            <div
              style={{
                display: 'flex',
                flexWrap: 'wrap',
                alignItems: 'baseline',
                justifyContent: 'space-between',
                gap: '6px 12px',
              }}
            >
              <strong
                style={{
                  fontSize: '0.82rem',
                  color: 'var(--ink)',
                  letterSpacing: '0.01em',
                }}
              >
                O que mudou nesta passada
              </strong>
              {state.stage > 0 && (
                <span
                  style={{
                    fontFamily: 'var(--font-mono)',
                    fontSize: '0.74rem',
                    color: 'var(--muted)',
                    fontVariantNumeric: 'tabular-nums',
                  }}
                >
                  {formatIntPt(currentMetrics.baselineWordCount)} →{' '}
                  {formatIntPt(currentMetrics.wordCount)} palavras ({reductionDisplay})
                </span>
              )}
            </div>

            <p
              style={{
                margin: 0,
                fontSize: '0.85rem',
                lineHeight: 1.55,
                color: 'var(--ink)',
              }}
            >
              {currentStageDef.changeSummary}
            </p>

            {currentStageDef.removedItems.length > 0 && (
              <div
                style={{
                  display: 'flex',
                  flexWrap: 'wrap',
                  alignItems: 'center',
                  gap: '6px',
                }}
                aria-label="Operações executadas nesta etapa"
              >
                <span
                  style={{
                    fontSize: '0.74rem',
                    fontWeight: 600,
                    color: 'var(--muted)',
                  }}
                >
                  Ajustes:
                </span>
                {currentStageDef.removedItems.map((item) => (
                  <span
                    key={item}
                    style={{
                      display: 'inline-flex',
                      alignItems: 'center',
                      padding: '2px 8px',
                      borderRadius: 'var(--radius-pill)',
                      fontFamily: 'var(--font-mono)',
                      fontSize: '0.72rem',
                      color: 'var(--ink)',
                      backgroundColor: 'var(--surface)',
                      border: '1px solid var(--line)',
                    }}
                  >
                    {item}
                  </span>
                ))}
              </div>
            )}

            {state.stage > 0 && (
              <div
                style={{
                  paddingTop: '8px',
                  borderTop: '1px dashed var(--line)',
                  fontSize: '0.78rem',
                  color: 'var(--muted)',
                  lineHeight: 1.5,
                }}
              >
                <strong style={{ color: 'var(--ink)' }}>Original (base): </strong>
                <span>{originalText}</span>
              </div>
            )}
          </div>
        </div>
      </VizPanel>

      {/* Comparador Visual SVG dos 4 estágios */}
      <VizPanel
        title="Queda de Carga Cognitiva do Estágio 0 ao Estágio 3"
        subtitle="Clique em qualquer estágio no gráfico para saltar diretamente para aquela versão"
        caption="Cada barra mostra a fração restante em relação ao Original (100%); os números no topo indicam a contagem exata de palavras, nominalizações e palavras entre sujeito e verbo."
      >
        <SurgeryProgressionSvg
          allMetrics={allMetrics}
          activeStage={state.stage}
          onSelectStage={handleSelectStage}
        />
      </VizPanel>
    </LabShell>
  );
}

export const sentenceSurgeryLabWidget: WidgetDefinition<SentenceSurgeryLabProps> = {
  id: 'sentence-surgery-lab',
  bookSlug: 'escrita-argumentacao',
  kind: 'interactive_lab',
  title: 'Laboratório de Cirurgia da Frase',
  propsSchema: sentenceSurgeryLabPropsSchema,
  defaultProps: DEFAULT_SENTENCE_SURGERY_PROPS,
  Component: SentenceSurgeryLab,
};

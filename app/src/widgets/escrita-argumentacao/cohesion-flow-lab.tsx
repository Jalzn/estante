import { type JSX, type KeyboardEvent, useMemo, useState } from 'react';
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
  useSyncedProps,
} from '../_shared';
import type { WidgetDefinition } from '../types';

export const COHESION_PRESET_IDS = [
  'trabalho-remoto',
  'ia-sala-aula',
  'transporte-urbano',
] as const;

export type CohesionPresetId = (typeof COHESION_PRESET_IDS)[number];

export const COHESION_MODE_IDS = [
  'travado',
  'conhecido-novo',
  'enfase-final',
] as const;

export type CohesionModeId = (typeof COHESION_MODE_IDS)[number];

export const cohesionFlowLabPropsSchema = z
  .object({
    preset: z.enum(COHESION_PRESET_IDS).optional(),
    mode: z.enum(COHESION_MODE_IDS).optional(),
  })
  .strict();

export type CohesionFlowLabProps = z.infer<typeof cohesionFlowLabPropsSchema>;

export interface CohesionFlowLabState {
  preset: CohesionPresetId;
  mode: CohesionModeId;
}

export const DEFAULT_COHESION_FLOW_PROPS: CohesionFlowLabProps = {
  preset: 'trabalho-remoto',
  mode: 'travado',
};

export type SentenceLinkStatus = 'start' | 'continuous' | 'broken';

export interface CohesionSentence {
  id: 'F1' | 'F2' | 'F3' | 'F4';
  label: 'F₁' | 'F₂' | 'F₃' | 'F₄';
  /** Bloco inicial da frase (posição de tópico / informação dada). */
  known: string;
  /** Miolo da frase (ação e contexto intermediário). */
  middle: string;
  /** Bloco final da frase (posição de ênfase / informação nova). */
  ending: string;
  /** Rótulo conciso do tópico inicial para o diagrama SVG. */
  svgTopic: string;
  /** Rótulo conciso do fecho/informação nova para o diagrama SVG. */
  svgEnding: string;
  /** Qualidade da conexão com a frase anterior. */
  linkFromPrev: SentenceLinkStatus;
  /** Síntese da ponte ou ruptura com a frase anterior. */
  bridgeSummary: string;
  /** Indica se a posição de ênfase final abriga a ideia mais forte da frase. */
  strongEnding: boolean;
  /** Indica uso legítimo da voz passiva para preservar a cadeia conhecido → novo. */
  passiveVoiceLegit: boolean;
  /** Diagnóstico pedagógico exibido ao inspecionar a frase. */
  diagnosis: string;
}

export interface CohesionModeVariant {
  mode: CohesionModeId;
  sentences: readonly [
    CohesionSentence,
    CohesionSentence,
    CohesionSentence,
    CohesionSentence,
  ];
  passiveHighlight: string;
}

export interface CohesionPresetDefinition extends LabPresetItem {
  id: CohesionPresetId;
  dossierContext: string;
  variants: Record<CohesionModeId, CohesionModeVariant>;
}

export interface CohesionModeMeta {
  id: CohesionModeId;
  label: string;
  shortHint: string;
}

export const COHESION_MODES: readonly CohesionModeMeta[] = [
  {
    id: 'travado',
    label: 'Parágrafo travado',
    shortHint: 'Frases corretas, mas com saltos de tópico e ideia central enterrada no meio',
  },
  {
    id: 'conhecido-novo',
    label: 'Cadeia conhecido → novo',
    shortHint: 'Final de cada frase alimenta o início da seguinte (com passiva legítima em F₂)',
  },
  {
    id: 'enfase-final',
    label: 'Ênfase no final',
    shortHint: 'Fluxo contínuo preservado, corte de gordura verbal e 4 fechos de alto impacto',
  },
] as const;

export const COHESION_PRESETS: readonly CohesionPresetDefinition[] = [
  {
    id: 'trabalho-remoto',
    label: 'Política de Trabalho Remoto',
    title: 'Dossiê 1 — Memorando de engenharia sobre retorno presencial vs. foco técnico',
    dossierContext: 'Dossiê 1 · Memorando de engenharia sobre trabalho remoto e foco técnico',
    variants: {
      travado: {
        mode: 'travado',
        passiveHighlight:
          'Sem encadeamento: o leitor precisa reiniciar o assunto a cada ponto final.',
        sentences: [
          {
            id: 'F1',
            label: 'F₁',
            known: 'A diretoria de engenharia',
            middle: 'determinou o retorno presencial de três dias por semana',
            ending: 'por meio de um comunicado interno enviado no início do semestre.',
            svgTopic: 'Diretoria de engenharia',
            svgEnding: 'Comunicado no semestre',
            linkFromPrev: 'start',
            bridgeSummary: 'Abertura do parágrafo',
            strongEnding: false,
            passiveVoiceLegit: false,
            diagnosis:
              'A decisão central (“retorno presencial de três dias”) fica enterrada no meio; a posição de ênfase final é desperdiçada com “comunicado interno enviado no início do semestre”.',
          },
          {
            id: 'F2',
            label: 'F₂',
            known: 'Longos blocos de programação ininterrupta',
            middle: 'passaram a ser fragmentados por reuniões presenciais improvisadas',
            ending: 'em diversas equipes de produto ao longo dos últimos meses.',
            svgTopic: 'Blocos de programação',
            svgEnding: 'Últimos meses nas equipes',
            linkFromPrev: 'broken',
            bridgeSummary: 'Comunicado interno ✕ Blocos de programação',
            strongEnding: false,
            passiveVoiceLegit: false,
            diagnosis:
              'Salto de tópico: F₁ terminou falando de um comunicado no início do semestre, mas F₂ abre abruptamente com “blocos de programação”, obrigando o leitor a adivinhar a relação causal.',
          },
          {
            id: 'F3',
            label: 'F₃',
            known: 'Os relatórios trimestrais de incidentes em produção',
            middle: 'registraram um aumento expressivo de falhas após a entrega de código revisado às pressas',
            ending: 'de acordo com os registros operacionais analisados pela gerência.',
            svgTopic: 'Relatórios de incidentes',
            svgEnding: 'Registros da gerência',
            linkFromPrev: 'broken',
            bridgeSummary: 'Últimos meses ✕ Relatórios de incidentes',
            strongEnding: false,
            passiveVoiceLegit: false,
            diagnosis:
              'Novo salto de tópico: sem retomar a perda de foco de F₂, F₃ abre com “relatórios trimestrais” e ainda desperdiça o final com a cauda burocrática “analisados pela gerência”.',
          },
          {
            id: 'F4',
            label: 'F₄',
            known: 'Uma política híbrida com dois dias síncronos fixos',
            middle: 'preservaria a coordenação entre equipes sem destruir o foco técnico profundo',
            ending: 'em comparação com o modelo atual adotado pela empresa.',
            svgTopic: 'Política híbrida (2 dias)',
            svgEnding: 'Modelo atual da empresa',
            linkFromPrev: 'broken',
            bridgeSummary: 'Registros da gerência ✕ Política híbrida',
            strongEnding: false,
            passiveVoiceLegit: false,
            diagnosis:
              'Terceira ruptura: a recomendação surge solta após “gerência” e termina numa comparação morna (“modelo atual adotado pela empresa”) em vez de destacar o benefício concreto.',
          },
        ],
      },
      'conhecido-novo': {
        mode: 'conhecido-novo',
        passiveHighlight:
          'Em F₂, a voz passiva legítima (“Esse retorno presencial foi acompanhado...”) mantém o tema recém-introduzido no início da frase e costura F₁ → F₂ sem tranco.',
        sentences: [
          {
            id: 'F1',
            label: 'F₁',
            known: 'A diretoria de engenharia',
            middle: 'instituiu, no início do semestre,',
            ending: 'o retorno presencial obrigatório de três dias por semana.',
            svgTopic: 'Diretoria de engenharia',
            svgEnding: 'Retorno presencial (3 dias)',
            linkFromPrev: 'start',
            bridgeSummary: 'Abertura com informação nova no fim',
            strongEnding: true,
            passiveVoiceLegit: false,
            diagnosis:
              'A circunstância temporal (“no início do semestre”) saiu do final, deixando “retorno presencial obrigatório” na posição de ênfase pronto para abrir F₂.',
          },
          {
            id: 'F2',
            label: 'F₂',
            known: 'Esse retorno presencial',
            middle: 'foi acompanhado, em diversas equipes de produto, pela interrupção constante dos',
            ending: 'blocos de programação sem distrações no expediente.',
            svgTopic: 'Esse retorno presencial',
            svgEnding: 'Blocos de programação',
            linkFromPrev: 'continuous',
            bridgeSummary: 'Retorno presencial → Esse retorno presencial',
            strongEnding: false,
            passiveVoiceLegit: true,
            diagnosis:
              'Uso legítimo da voz passiva: manter “Esse retorno presencial” como sujeito paciente preserva o elo conhecido → novo com F₁. Contudo, a cauda “no expediente” ainda amortece o fecho.',
          },
          {
            id: 'F3',
            label: 'F₃',
            known: 'Sem esses blocos de programação,',
            middle: 'os desenvolvedores passaram a revisar código às pressas, o que elevou bastante os',
            ending: 'incidentes críticos em produção registrados no período.',
            svgTopic: 'Sem esses blocos',
            svgEnding: 'Incidentes críticos',
            linkFromPrev: 'continuous',
            bridgeSummary: 'Blocos de programação → Sem esses blocos',
            strongEnding: false,
            passiveVoiceLegit: false,
            diagnosis:
              'Elo contínuo sólido (F₂ → F₃): o leitor percorre causa e efeito sem esforço. Ainda há gordura verbal (“passaram a”, “o que elevou bastante”) e cauda burocrática (“registrados no período”).',
          },
          {
            id: 'F4',
            label: 'F₄',
            known: 'Para conter esses incidentes em produção,',
            middle: 'um modelo híbrido com dois dias síncronos fixos preserva a coordenação entre times e devolve',
            ending: 'o foco técnico profundo que o produto exige atualmente.',
            svgTopic: 'Conter esses incidentes',
            svgEnding: 'Foco técnico atualmente',
            linkFromPrev: 'continuous',
            bridgeSummary: 'Incidentes críticos → Conter esses incidentes',
            strongEnding: false,
            passiveVoiceLegit: false,
            diagnosis:
              'O elo F₃ → F₄ fecha o raciocínio de forma coesa, mas o advérbio frouxo “atualmente” rouba a posição de ênfase final da recomendação.',
          },
        ],
      },
      'enfase-final': {
        mode: 'enfase-final',
        passiveHighlight:
          'Cadeia 100% preservada (inclusive a passiva legítima enxuta em F₂), gordura verbal cortada e as 4 ideias centrais ancoradas exatamente antes de cada ponto final.',
        sentences: [
          {
            id: 'F1',
            label: 'F₁',
            known: 'A diretoria de engenharia',
            middle: 'determinou em março',
            ending: 'três dias presenciais obrigatórios.',
            svgTopic: 'Diretoria de engenharia',
            svgEnding: '3 dias presenciais',
            linkFromPrev: 'start',
            bridgeSummary: 'Abertura enxuta com fecho forte',
            strongEnding: true,
            passiveVoiceLegit: false,
            diagnosis:
              'Frase direta e limpa: corta o rodeio “por meio de um comunicado interno” e pousa exatamente na medida que desencadeia o problema.',
          },
          {
            id: 'F2',
            label: 'F₂',
            known: 'Essa rotina presencial',
            middle: 'foi seguida por reuniões improvisadas que fragmentaram',
            ending: 'os blocos de foco técnico.',
            svgTopic: 'Essa rotina presencial',
            svgEnding: 'Blocos de foco técnico',
            linkFromPrev: 'continuous',
            bridgeSummary: '3 dias presenciais → Essa rotina presencial',
            strongEnding: true,
            passiveVoiceLegit: true,
            diagnosis:
              'Passiva legítima em serviço da fluência: preserva o elo F₁ → F₂ e, sem a cauda “no expediente”, entrega “os blocos de foco técnico” no pico de ênfase.',
          },
          {
            id: 'F3',
            label: 'F₃',
            known: 'Sem foco técnico contínuo,',
            middle: 'as revisões de código ficaram apressadas e multiplicaram',
            ending: 'os incidentes críticos em produção.',
            svgTopic: 'Sem foco técnico',
            svgEnding: 'Incidentes em produção',
            linkFromPrev: 'continuous',
            bridgeSummary: 'Blocos de foco técnico → Sem foco técnico',
            strongEnding: true,
            passiveVoiceLegit: false,
            diagnosis:
              'Cadeia intacta e corte de clutter: elimina “registrados no período” e termina no impacto operacional mais grave (“os incidentes críticos em produção”).',
          },
          {
            id: 'F4',
            label: 'F₄',
            known: 'Para estancar esses incidentes,',
            middle: 'basta adotar dois dias síncronos fixos e blindar',
            ending: 'três dias de trabalho profundo.',
            svgTopic: 'Estancar esses incidentes',
            svgEnding: '3 dias de foco profundo',
            linkFromPrev: 'continuous',
            bridgeSummary: 'Incidentes em produção → Estancar esses incidentes',
            strongEnding: true,
            passiveVoiceLegit: false,
            diagnosis:
              'Fecho memorável: retoma “incidentes” e entrega o núcleo da proposta (“três dias de trabalho profundo”) na última posição do parágrafo.',
          },
        ],
      },
    },
  },
  {
    id: 'ia-sala-aula',
    label: 'IA em Sala de Aula',
    title: 'Dossiê 2 — Artigo sobre detectores de IA e avaliação de processo na escrita',
    dossierContext: 'Dossiê 2 · Artigo explicativo sobre uso de IA e autoria em sala de aula',
    variants: {
      travado: {
        mode: 'travado',
        passiveHighlight:
          'Cada frase introduz um sujeito desconectado do final da frase anterior, travando a progressão argumentativa.',
        sentences: [
          {
            id: 'F1',
            label: 'F₁',
            known: 'Muitas escolas e universidades',
            middle: 'adotaram detectores automáticos de Inteligência Artificial (IA) para punir redações suspeitas',
            ending: 'no decorrer do último ano letivo em todo o país.',
            svgTopic: 'Escolas e universidades',
            svgEnding: 'Último ano no país',
            linkFromPrev: 'start',
            bridgeSummary: 'Abertura do parágrafo',
            strongEnding: false,
            passiveVoiceLegit: false,
            diagnosis:
              'O elemento decisivo (“detectores automáticos de IA”) fica no meio da frase; o final se dissipa no preenchimento genérico “no decorrer do último ano letivo em todo o país”.',
          },
          {
            id: 'F2',
            label: 'F₂',
            known: 'Altas taxas de falsos positivos contra estudantes não nativos',
            middle: 'tornaram esses algoritmos de detecção estatística tecnicamente pouco confiáveis',
            ending: 'segundo auditorias independentes publicadas recentemente na área.',
            svgTopic: 'Falsos positivos',
            svgEnding: 'Auditorias recentes',
            linkFromPrev: 'broken',
            bridgeSummary: 'Último ano no país ✕ Falsos positivos',
            strongEnding: false,
            passiveVoiceLegit: false,
            diagnosis:
              'Salto de tópico: F₁ terminou em “todo o país” e F₂ entra direto em “falsos positivos”, obrigando o leitor a recuar mentalmente para conectar o sujeito aos detectores.',
          },
          {
            id: 'F3',
            label: 'F₃',
            known: 'Um clima de desconfiança permanente entre docentes e alunos',
            middle: 'substituiu a orientação pedagógica genuína sobre como pensar e revisar um texto',
            ending: 'em grande parte das disciplinas de leitura e escrita.',
            svgTopic: 'Clima de desconfiança',
            svgEnding: 'Disciplinas de escrita',
            linkFromPrev: 'broken',
            bridgeSummary: 'Auditorias recentes ✕ Clima de desconfiança',
            strongEnding: false,
            passiveVoiceLegit: false,
            diagnosis:
              'Quebra de elo: após “auditorias independentes”, surge “clima de desconfiança” sem ponte explícita, e a frase encerra num cenário periférico (“disciplinas de leitura e escrita”).',
          },
          {
            id: 'F4',
            label: 'F₄',
            known: 'A avaliação de rascunhos intermediários e defesas orais curtas',
            middle: 'verifica a autoria real com muito mais justiça e valor educativo',
            ending: 'do que qualquer ferramenta automática de fiscalização atualmente.',
            svgTopic: 'Rascunhos e defesas orais',
            svgEnding: 'Fiscalização atualmente',
            linkFromPrev: 'broken',
            bridgeSummary: 'Disciplinas de escrita ✕ Rascunhos intermediários',
            strongEnding: false,
            passiveVoiceLegit: false,
            diagnosis:
              'Salto na solução: F₄ pula para “avaliação de rascunhos” sem retomar a desconfiança de F₃ e desperdiça o fecho com o advérbio gasto “atualmente”.',
          },
        ],
      },
      'conhecido-novo': {
        mode: 'conhecido-novo',
        passiveHighlight:
          'Em F₂, a voz passiva legítima (“Esses detectores automáticos foram reprovados...”) evita saltar para “auditorias” e mantém a cadeia conhecido → novo contínua.',
        sentences: [
          {
            id: 'F1',
            label: 'F₁',
            known: 'No último ano letivo,',
            middle: 'muitas escolas passaram a punir redações suspeitas por meio de',
            ending: 'detectores automáticos de Inteligência Artificial (IA).',
            svgTopic: 'Último ano letivo',
            svgEnding: 'Detectores de IA',
            linkFromPrev: 'start',
            bridgeSummary: 'Abertura preparando o gancho de F₂',
            strongEnding: true,
            passiveVoiceLegit: false,
            diagnosis:
              'Ao deslocar o marcador temporal para o início, “detectores automáticos de Inteligência Artificial (IA)” ocupa a posição de ênfase e serve de ponte para F₂.',
          },
          {
            id: 'F2',
            label: 'F₂',
            known: 'Esses detectores automáticos',
            middle: 'foram reprovados por auditorias independentes em razão de suas altas taxas de',
            ending: 'falsos positivos em textos legítimos de estudantes.',
            svgTopic: 'Esses detectores',
            svgEnding: 'Falsos positivos',
            linkFromPrev: 'continuous',
            bridgeSummary: 'Detectores de IA → Esses detectores',
            strongEnding: false,
            passiveVoiceLegit: true,
            diagnosis:
              'Voz passiva legítima: se a frase começasse na ativa (“Auditorias independentes reprovaram...”), quebraria a ponte com F₁. A passiva mantém “Esses detectores” como tópico, embora o fecho ainda seja longo.',
          },
          {
            id: 'F3',
            label: 'F₃',
            known: 'Tais falsos positivos',
            middle: 'minam a relação pedagógica e instalam, nas disciplinas de escrita, um clima constante de',
            ending: 'desconfiança mútua entre professores e alunos no semestre.',
            svgTopic: 'Tais falsos positivos',
            svgEnding: 'Desconfiança no semestre',
            linkFromPrev: 'continuous',
            bridgeSummary: 'Falsos positivos → Tais falsos positivos',
            strongEnding: false,
            passiveVoiceLegit: false,
            diagnosis:
              'Transição limpa F₂ → F₃: o efeito decorre imediatamente da causa. Contudo, a expressão “no semestre” amortece o impacto final da palavra-chave “desconfiança”.',
          },
          {
            id: 'F4',
            label: 'F₄',
            known: 'Para superar essa desconfiança,',
            middle: 'os docentes podem trocar a fiscalização automática pela avaliação transparente de',
            ending: 'rascunhos intermediários e breves defesas orais.',
            svgTopic: 'Superar essa desconfiança',
            svgEnding: 'Rascunhos e defesas orais',
            linkFromPrev: 'continuous',
            bridgeSummary: 'Desconfiança → Superar essa desconfiança',
            strongEnding: true,
            passiveVoiceLegit: false,
            diagnosis:
              'Elo F₃ → F₄ contínuo e fecho forte com a alternativa pedagógica concreta na posição de ênfase.',
          },
        ],
      },
      'enfase-final': {
        mode: 'enfase-final',
        passiveHighlight:
          'Fluxo conhecido → novo intacto (com a passiva legítima em F₂), corte rigoroso de gordura verbal e todas as 4 frases pousando no conceito decisivo.',
        sentences: [
          {
            id: 'F1',
            label: 'F₁',
            known: 'Muitas escolas',
            middle: 'passaram a vigiar redações com',
            ending: 'detectores automáticos de Inteligência Artificial (IA).',
            svgTopic: 'Muitas escolas',
            svgEnding: 'Detectores de IA',
            linkFromPrev: 'start',
            bridgeSummary: 'Abertura direta com sujeito concreto',
            strongEnding: true,
            passiveVoiceLegit: false,
            diagnosis:
              'Sujeito concreto, verbo ativo (“vigiar”) e informação nova (“detectores automáticos de IA”) ancorada no final.',
          },
          {
            id: 'F2',
            label: 'F₂',
            known: 'Esses detectores',
            middle: 'foram desacreditados por auditorias devido aos frequentes',
            ending: 'falsos positivos contra alunos legítimos.',
            svgTopic: 'Esses detectores',
            svgEnding: 'Falsos positivos',
            linkFromPrev: 'continuous',
            bridgeSummary: 'Detectores de IA → Esses detectores',
            strongEnding: true,
            passiveVoiceLegit: true,
            diagnosis:
              'Passiva legítima enxuta: mantém o elo com F₁ e corta “em razão de suas altas taxas de”, deixando “falsos positivos contra alunos legítimos” em plena ênfase.',
          },
          {
            id: 'F3',
            label: 'F₃',
            known: 'Acusações falsas',
            middle: 'substituem a orientação de escrita por',
            ending: 'desconfiança mútua na sala.',
            svgTopic: 'Acusações falsas',
            svgEnding: 'Desconfiança mútua',
            linkFromPrev: 'continuous',
            bridgeSummary: 'Falsos positivos → Acusações falsas',
            strongEnding: true,
            passiveVoiceLegit: false,
            diagnosis:
              'Apenas 11 palavras: retoma “falsos positivos” como “Acusações falsas” e encerra com ritmo firme em “desconfiança mútua na sala”.',
          },
          {
            id: 'F4',
            label: 'F₄',
            known: 'Para reconstruir essa confiança,',
            middle: 'o caminho mais seguro é avaliar rascunhos intermediários e',
            ending: 'defesas orais curtas.',
            svgTopic: 'Reconstruir essa confiança',
            svgEnding: 'Defesas orais curtas',
            linkFromPrev: 'continuous',
            bridgeSummary: 'Desconfiança mútua → Reconstruir essa confiança',
            strongEnding: true,
            passiveVoiceLegit: false,
            diagnosis:
              'Fecha a cadeia sem excessos: retoma a confiança abalada em F₃ e termina na prática concreta que garante autoria real.',
          },
        ],
      },
    },
  },
  {
    id: 'transporte-urbano',
    label: 'Corredor de Transporte Urbano',
    title: 'Dossiê 3 — Ensaio cívico sobre ampliação de pistas vs. corredores exclusivos de ônibus',
    dossierContext: 'Dossiê 3 · Ensaio cívico sobre mobilidade urbana e espaço público',
    variants: {
      travado: {
        mode: 'travado',
        passiveHighlight:
          'Note o contraste: F₃ → F₄ até se conecta, mas os 2 saltos anteriores (F₁ → F₂ e F₂ → F₃) já quebraram o fio do argumento.',
        sentences: [
          {
            id: 'F1',
            label: 'F₁',
            known: 'A prefeitura',
            middle: 'alargou duas avenidas centrais para reduzir o congestionamento nos horários de pico',
            ending: 'com um investimento expressivo do orçamento municipal no ano passado.',
            svgTopic: 'A prefeitura',
            svgEnding: 'Orçamento no ano passado',
            linkFromPrev: 'start',
            bridgeSummary: 'Abertura do parágrafo',
            strongEnding: false,
            passiveVoiceLegit: false,
            diagnosis:
              'O ponto crítico (alargar avenidas para automóveis) fica no meio; o fecho dispersa a atenção no detalhe financeiro “orçamento municipal no ano passado”.',
          },
          {
            id: 'F2',
            label: 'F₂',
            known: 'Mais motoristas que antes evitavam o centro',
            middle: 'voltaram a circular de carro e esgotaram rapidamente a nova capacidade viária',
            ending: 'em menos de seis meses após a inauguração da obra.',
            svgTopic: 'Mais motoristas',
            svgEnding: 'Inauguração da obra',
            linkFromPrev: 'broken',
            bridgeSummary: 'Orçamento municipal ✕ Mais motoristas',
            strongEnding: false,
            passiveVoiceLegit: false,
            diagnosis:
              'Salto de tópico: F₁ terminou em “orçamento municipal”, mas F₂ pula para “Mais motoristas” sem retomar as novas pistas abertas.',
          },
          {
            id: 'F3',
            label: 'F₃',
            known: 'Os passageiros de ônibus coletivo',
            middle: 'continuaram presos no mesmo engarrafamento diário sem nenhum ganho real de velocidade',
            ending: 'apesar de responderem pela maioria absoluta das viagens na região.',
            svgTopic: 'Passageiros de ônibus',
            svgEnding: 'Maioria das viagens',
            linkFromPrev: 'broken',
            bridgeSummary: 'Inauguração da obra ✕ Passageiros de ônibus',
            strongEnding: false,
            passiveVoiceLegit: false,
            diagnosis:
              'Segundo salto de tópico: após “inauguração da obra”, o parágrafo muda de personagem para “passageiros de ônibus” sem costurar com o congestionamento renovado.',
          },
          {
            id: 'F4',
            label: 'F₄',
            known: 'Para atender essa maioria de passageiros,',
            middle: 'um corredor exclusivo de ônibus move muito mais pessoas por faixa',
            ending: 'do que qualquer ampliação adicional de pistas no centro.',
            svgTopic: 'Essa maioria de passageiros',
            svgEnding: 'Pistas no centro',
            linkFromPrev: 'continuous',
            bridgeSummary: 'Maioria das viagens → Essa maioria',
            strongEnding: false,
            passiveVoiceLegit: false,
            diagnosis:
              'Aqui há um elo contínuo isolado (F₃ → F₄ retoma “maioria”), mas a proposta forte (“corredor exclusivo”) ficou no meio e o final repete “pistas no centro”.',
          },
        ],
      },
      'conhecido-novo': {
        mode: 'conhecido-novo',
        passiveHighlight:
          'Em F₂, a voz passiva legítima (“Essas novas faixas foram ocupadas...”) mantém o foco na infraestrutura criada em F₁ e costura o efeito de demanda induzida.',
        sentences: [
          {
            id: 'F1',
            label: 'F₁',
            known: 'No ano passado,',
            middle: 'a prefeitura investiu o orçamento municipal para ampliar as avenidas centrais e criar',
            ending: 'novas faixas exclusivas para automóveis.',
            svgTopic: 'No ano passado',
            svgEnding: 'Novas faixas p/ carros',
            linkFromPrev: 'start',
            bridgeSummary: 'Abertura colocando a ação no fecho',
            strongEnding: true,
            passiveVoiceLegit: false,
            diagnosis:
              'Move “No ano passado” para a abertura e coloca “novas faixas exclusivas para automóveis” na ponta direita, pronta para engatar F₂.',
          },
          {
            id: 'F2',
            label: 'F₂',
            known: 'Essas novas faixas',
            middle: 'foram ocupadas em poucos meses por motoristas adicionais, o que restabeleceu rapidamente o',
            ending: 'congestionamento severo nos horários de pico.',
            svgTopic: 'Essas novas faixas',
            svgEnding: 'Congestionamento nos picos',
            linkFromPrev: 'continuous',
            bridgeSummary: 'Novas faixas → Essas novas faixas',
            strongEnding: false,
            passiveVoiceLegit: true,
            diagnosis:
              'Uso legítimo da voz passiva: manter “Essas novas faixas” no início cria uma ponte imediata com F₁. A cauda “nos horários de pico” ainda alonga o final.',
          },
          {
            id: 'F3',
            label: 'F₃',
            known: 'Nesse congestionamento renovado,',
            middle: 'os ônibus que transportam a maioria dos moradores continuaram parados, sofrendo',
            ending: 'atrasos diários em todo o trajeto central.',
            svgTopic: 'Nesse congestionamento',
            svgEnding: 'Atrasos no trajeto central',
            linkFromPrev: 'continuous',
            bridgeSummary: 'Congestionamento → Nesse congestionamento',
            strongEnding: false,
            passiveVoiceLegit: false,
            diagnosis:
              'Cadeia F₂ → F₃ fluida e clara; entretanto, o complemento “em todo o trajeto central” suaviza o impacto da ideia principal (“atrasos diários”).',
          },
          {
            id: 'F4',
            label: 'F₄',
            known: 'Para eliminar esses atrasos diários,',
            middle: 'a cidade precisa dedicar o espaço viário já existente à implantação de',
            ending: 'corredores exclusivos de transporte coletivo.',
            svgTopic: 'Eliminar esses atrasos',
            svgEnding: 'Corredores exclusivos',
            linkFromPrev: 'continuous',
            bridgeSummary: 'Atrasos diários → Eliminar esses atrasos',
            strongEnding: true,
            passiveVoiceLegit: false,
            diagnosis:
              'Elo contínuo F₃ → F₄ com a tese cívica ancorada no fecho, embora “à implantação de” ainda carregue nominalização enxugável.',
          },
        ],
      },
      'enfase-final': {
        mode: 'enfase-final',
        passiveHighlight:
          'Todos os 3 elos contínuos preservados (com a passiva legítima enxuta em F₂), corte de nominalizações e ênfase cirúrgica no final de cada frase.',
        sentences: [
          {
            id: 'F1',
            label: 'F₁',
            known: 'A prefeitura',
            middle: 'alargou duas avenidas centrais para abrir',
            ending: 'mais faixas para automóveis.',
            svgTopic: 'A prefeitura',
            svgEnding: 'Mais faixas p/ carros',
            linkFromPrev: 'start',
            bridgeSummary: 'Abertura enxuta e concreta',
            strongEnding: true,
            passiveVoiceLegit: false,
            diagnosis:
              'Onze palavras diretas: sujeito concreto, verbo de ação e a escolha criticada na posição de ênfase final.',
          },
          {
            id: 'F2',
            label: 'F₂',
            known: 'Essas faixas extras',
            middle: 'foram lotadas por novos motoristas e devolveram o',
            ending: 'congestionamento original.',
            svgTopic: 'Essas faixas extras',
            svgEnding: 'Congestionamento original',
            linkFromPrev: 'continuous',
            bridgeSummary: 'Mais faixas → Essas faixas extras',
            strongEnding: true,
            passiveVoiceLegit: true,
            diagnosis:
              'Voz passiva legítima enxuta: costura F₁ → F₂ sem esforço e termina com impacto seco em “congestionamento original”.',
          },
          {
            id: 'F3',
            label: 'F₃',
            known: 'Presos nesse congestionamento,',
            middle: 'os ônibus que levam a maioria da cidade acumularam',
            ending: 'atrasos diários.',
            svgTopic: 'Nesse congestionamento',
            svgEnding: 'Atrasos diários',
            linkFromPrev: 'continuous',
            bridgeSummary: 'Congestionamento → Nesse congestionamento',
            strongEnding: true,
            passiveVoiceLegit: false,
            diagnosis:
              'Corta a cauda “em todo o trajeto central” e concentra a força retórica em duas palavras finais: “atrasos diários”.',
          },
          {
            id: 'F4',
            label: 'F₄',
            known: 'Para cortar esses atrasos,',
            middle: 'a solução não é ampliar pistas, mas criar',
            ending: 'corredores exclusivos de ônibus.',
            svgTopic: 'Cortar esses atrasos',
            svgEnding: 'Corredores de ônibus',
            linkFromPrev: 'continuous',
            bridgeSummary: 'Atrasos diários → Cortar esses atrasos',
            strongEnding: true,
            passiveVoiceLegit: false,
            diagnosis:
              'Elimina a nominalização “implantação de” e fecha o parágrafo em contraste paralelo, reservando o último golpe a “corredores exclusivos de ônibus”.',
          },
        ],
      },
    },
  },
] as const;

export function countWords(text: string): number {
  const matches = text.match(/[\p{L}\p{N}]+(?:-[\p{L}\p{N}]+)*/gu);
  return matches ? matches.length : 0;
}

export function getSentenceFullText(sentence: CohesionSentence): string {
  return `${sentence.known} ${sentence.middle} ${sentence.ending}`;
}

export function getCohesionPreset(id: CohesionPresetId): CohesionPresetDefinition {
  return COHESION_PRESETS.find((item) => item.id === id) ?? COHESION_PRESETS[0];
}

export function resolveInitialState(props: CohesionFlowLabProps): CohesionFlowLabState {
  return {
    preset: props.preset ?? DEFAULT_COHESION_FLOW_PROPS.preset ?? 'trabalho-remoto',
    mode: props.mode ?? DEFAULT_COHESION_FLOW_PROPS.mode ?? 'travado',
  };
}

export interface CohesionTransitionSummary {
  fromId: 'F1' | 'F2' | 'F3';
  toId: 'F2' | 'F3' | 'F4';
  fromLabel: 'F₁' | 'F₂' | 'F₃';
  toLabel: 'F₂' | 'F₃' | 'F₄';
  status: 'continuous' | 'broken';
  bridgeSummary: string;
}

export interface CohesionAnalysis {
  presetDef: CohesionPresetDefinition;
  modeMeta: CohesionModeMeta;
  variant: CohesionModeVariant;
  sentences: readonly [
    CohesionSentence,
    CohesionSentence,
    CohesionSentence,
    CohesionSentence,
  ];
  transitions: readonly [
    CohesionTransitionSummary,
    CohesionTransitionSummary,
    CohesionTransitionSummary,
  ];
  continuousLinks: number;
  brokenLinks: number;
  totalLinks: number;
  wordCount: number;
  baselineWordCount: number;
  wordDelta: number;
  reductionPct: number;
  strongEndings: number;
  totalSentences: number;
  passiveLegitCount: number;
  regime: {
    tone: RegimeTone;
    tag: string;
    text: string;
    meta: string;
  };
}

function countVariantWords(variant: CohesionModeVariant): number {
  return variant.sentences.reduce(
    (sum, sentence) => sum + countWords(getSentenceFullText(sentence)),
    0,
  );
}

export function analyzeCohesionState(state: CohesionFlowLabState): CohesionAnalysis {
  const presetDef = getCohesionPreset(state.preset);
  const modeMeta =
    COHESION_MODES.find((item) => item.id === state.mode) ?? COHESION_MODES[0];
  const variant = presetDef.variants[state.mode];
  const baselineVariant = presetDef.variants.travado;

  const sentences = variant.sentences;
  const transitions: [
    CohesionTransitionSummary,
    CohesionTransitionSummary,
    CohesionTransitionSummary,
  ] = [
    {
      fromId: 'F1',
      toId: 'F2',
      fromLabel: 'F₁',
      toLabel: 'F₂',
      status: sentences[1].linkFromPrev === 'continuous' ? 'continuous' : 'broken',
      bridgeSummary: sentences[1].bridgeSummary,
    },
    {
      fromId: 'F2',
      toId: 'F3',
      fromLabel: 'F₂',
      toLabel: 'F₃',
      status: sentences[2].linkFromPrev === 'continuous' ? 'continuous' : 'broken',
      bridgeSummary: sentences[2].bridgeSummary,
    },
    {
      fromId: 'F3',
      toId: 'F4',
      fromLabel: 'F₃',
      toLabel: 'F₄',
      status: sentences[3].linkFromPrev === 'continuous' ? 'continuous' : 'broken',
      bridgeSummary: sentences[3].bridgeSummary,
    },
  ];

  const continuousLinks = transitions.filter((t) => t.status === 'continuous').length;
  const brokenLinks = transitions.filter((t) => t.status === 'broken').length;
  const wordCount = countVariantWords(variant);
  const baselineWordCount = countVariantWords(baselineVariant);
  const wordDelta = wordCount - baselineWordCount;
  const reductionPct =
    baselineWordCount > 0
      ? Math.round(((baselineWordCount - wordCount) / baselineWordCount) * 100)
      : 0;
  const strongEndings = sentences.filter((s) => s.strongEnding).length;
  const passiveLegitCount = sentences.filter((s) => s.passiveVoiceLegit).length;

  let regime: CohesionAnalysis['regime'];
  if (state.mode === 'travado') {
    regime = {
      tone: 'warn',
      tag: 'Parágrafo travado · Quebra conhecido → novo',
      text: `As 4 frases estão gramaticalmente corretas, mas ${brokenLinks} saltos bruscos de tópico forçam o leitor a reiniciar o contexto a cada ponto final, enquanto a ideia principal fica enterrada no meio.`,
      meta: `${continuousLinks} / 3 elos ✓ · ${brokenLinks} saltos ✕ · ${wordCount} palavras`,
    };
  } else if (state.mode === 'conhecido-novo') {
    regime = {
      tone: 'info',
      tag: 'Cadeia contínua · Voz passiva legítima em F₂',
      text: `${variant.passiveHighlight} Agora todos os 3 elos fluem sem tranco, mas ainda restam palavras de enchimento e fechos amortecidos (${strongEndings} / 4 com ênfase forte).`,
      meta: `3 / 3 elos ✓ · passiva legítima em F₂ · ${wordCount} palavras`,
    };
  } else {
    regime = {
      tone: 'ok',
      tag: 'Fluxo contínuo + Ênfase final',
      text: `${variant.passiveHighlight} O texto encolheu ${Math.abs(wordDelta)} palavras (−${reductionPct}%) mantendo 100% da cadeia conhecido → novo e 4 / 4 finais de alto impacto.`,
      meta: `3 / 3 elos ✓ · 4 / 4 ênfases · −${Math.abs(wordDelta)} palavras`,
    };
  }

  return {
    presetDef,
    modeMeta,
    variant,
    sentences,
    transitions,
    continuousLinks,
    brokenLinks,
    totalLinks: 3,
    wordCount,
    baselineWordCount,
    wordDelta,
    reductionPct,
    strongEndings,
    totalSentences: 4,
    passiveLegitCount,
    regime,
  };
}

function LegendSwatch({
  color,
  dashed = false,
  label,
}: {
  color: string;
  dashed?: boolean;
  label: string;
}): JSX.Element {
  return (
    <span
      style={{
        display: 'inline-flex',
        alignItems: 'center',
        gap: '5px',
      }}
    >
      <svg width={18} height={10} viewBox="0 0 18 10" aria-hidden="true">
        <line
          x1={1}
          y1={5}
          x2={17}
          y2={5}
          stroke={color}
          strokeWidth={2.5}
          strokeDasharray={dashed ? '4 2.5' : undefined}
          strokeLinecap="round"
        />
      </svg>
      <span>{label}</span>
    </span>
  );
}

interface CohesionChainDiagramSvgProps {
  sentences: readonly [
    CohesionSentence,
    CohesionSentence,
    CohesionSentence,
    CohesionSentence,
  ];
  transitions: readonly [
    CohesionTransitionSummary,
    CohesionTransitionSummary,
    CohesionTransitionSummary,
  ];
  selectedIndex: number;
  onSelectSentence: (index: number) => void;
}

function CohesionChainDiagramSvg({
  sentences,
  transitions,
  selectedIndex,
  onSelectSentence,
}: CohesionChainDiagramSvgProps): JSX.Element {
  const width = 540;
  const height = 318;

  const rowY = [24, 102, 180, 258] as const;
  const rowHeight = 46;
  const idX = 12;
  const knownX = 48;
  const knownW = 212;
  const midArrowX1 = 266;
  const midArrowX2 = 286;
  const endingX = 294;
  const endingW = 232;

  const handleKeyDown = (event: KeyboardEvent<SVGGElement>, idx: number): void => {
    if (event.key === 'Enter' || event.key === ' ') {
      event.preventDefault();
      onSelectSentence(idx);
    } else if (event.key === 'ArrowDown') {
      event.preventDefault();
      onSelectSentence((idx + 1) % 4);
    } else if (event.key === 'ArrowUp') {
      event.preventDefault();
      onSelectSentence((idx + 3) % 4);
    }
  };

  return (
    <svg
      viewBox={`0 0 ${width} ${height}`}
      className="wlab-viz-svg"
      role="img"
      aria-label="Diagrama da cadeia de coesão entre as quatro frases F1 a F4 mostrando elos contínuos em verde sólido e saltos de tópico em laranja tracejado"
    >
      <defs>
        <marker
          id="cohesion-arrow-ok"
          viewBox="0 0 10 10"
          refX="8"
          refY="5"
          markerWidth="6"
          markerHeight="6"
          orient="auto-start-reverse"
        >
          <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill={CHART_COLORS[2]} />
        </marker>
        <marker
          id="cohesion-arrow-broken"
          viewBox="0 0 10 10"
          refX="8"
          refY="5"
          markerWidth="6"
          markerHeight="6"
          orient="auto-start-reverse"
        >
          <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill={CHART_COLORS[1]} />
        </marker>
        <marker
          id="cohesion-arrow-internal"
          viewBox="0 0 10 10"
          refX="8"
          refY="5"
          markerWidth="5"
          markerHeight="5"
          orient="auto"
        >
          <path d="M 1 2 L 8.5 5 L 1 8 z" fill={SVG_TOKENS.muted} />
        </marker>
      </defs>

      {/* Cabeçalhos de coluna integrados (zero split-attention) */}
      <text
        x={knownX + knownW / 2}
        y={12}
        textAnchor="middle"
        fill={CHART_COLORS[0]}
        fontSize={10}
        fontWeight={700}
        fontFamily={SVG_TOKENS.fontMono}
      >
        INÍCIO · TÓPICO [CONHECIDO]
      </text>
      <text
        x={endingX + endingW / 2}
        y={12}
        textAnchor="middle"
        fill={CHART_COLORS[2]}
        fontSize={10}
        fontWeight={700}
        fontFamily={SVG_TOKENS.fontMono}
      >
        FINAL · ÊNFASE [NOVO]
      </text>

      {/* Setas de transição em Z entre Final de Fᵢ e Início de Fᵢ₊₁ */}
      {transitions.map((transition, tIdx) => {
        const startX = endingX + endingW * 0.5;
        const startY = rowY[tIdx] + rowHeight + 1;
        const endX = knownX + knownW * 0.5;
        const endY = rowY[tIdx + 1] - 2;
        const midY = (startY + endY) / 2;
        const isOk = transition.status === 'continuous';
        const strokeColor = isOk ? CHART_COLORS[2] : CHART_COLORS[1];
        const pathD = `M ${startX} ${startY} L ${startX} ${midY} L ${endX} ${midY} L ${endX} ${endY}`;
        const pillX = (startX + endX) / 2;
        const pillText = isOk ? '✓ elo contínuo' : '✕ salto de tópico';

        return (
          <g key={`${transition.fromId}-${transition.toId}`}>
            <path
              d={pathD}
              fill="none"
              stroke={strokeColor}
              strokeWidth={2.2}
              strokeDasharray={isOk ? undefined : '6 4'}
              strokeLinejoin="round"
              markerEnd={
                isOk ? 'url(#cohesion-arrow-ok)' : 'url(#cohesion-arrow-broken)'
              }
            />
            <rect
              x={pillX - 65}
              y={midY - 9.5}
              width={130}
              height={19}
              rx={9.5}
              fill={SVG_TOKENS.paper}
              stroke={strokeColor}
              strokeWidth={1.25}
              strokeDasharray={isOk ? undefined : '4 2.5'}
            />
            <text
              x={pillX}
              y={midY + 3.5}
              textAnchor="middle"
              fill={strokeColor}
              fontSize={10}
              fontWeight={700}
              fontFamily={SVG_TOKENS.fontMono}
            >
              {pillText}
            </text>
          </g>
        );
      })}

      {/* 4 nós interativos (F₁..F₄) */}
      {sentences.map((sentence, idx) => {
        const y = rowY[idx];
        const isSelected = idx === selectedIndex;
        const isBroken = sentence.linkFromPrev === 'broken';
        const topicStroke = isBroken ? CHART_COLORS[1] : CHART_COLORS[0];
        const endingStroke = sentence.strongEnding
          ? CHART_COLORS[2]
          : SVG_TOKENS.borderStrong;

        return (
          <g
            key={sentence.id}
            role="button"
            tabIndex={0}
            aria-label={`Inspecionar frase ${sentence.label}: tópico ${sentence.svgTopic}, final ${sentence.svgEnding}`}
            aria-pressed={isSelected}
            onClick={() => onSelectSentence(idx)}
            onKeyDown={(event) => handleKeyDown(event, idx)}
            style={{ cursor: 'pointer' }}
          >
            {/* Moldura de seleção sutil ao redor da linha ativa */}
            <rect
              x={6}
              y={y - 3}
              width={width - 12}
              height={rowHeight + 6}
              rx={8}
              fill={isSelected ? SVG_TOKENS.accentSoft : 'transparent'}
              stroke={isSelected ? SVG_TOKENS.accent : 'transparent'}
              strokeWidth={isSelected ? 1.5 : 0}
            />

            {/* Etiqueta F₁..F₄ */}
            <rect
              x={idX}
              y={y + 10}
              width={28}
              height={26}
              rx={6}
              fill={isSelected ? SVG_TOKENS.accent : SVG_TOKENS.surface}
              stroke={isSelected ? SVG_TOKENS.accent : SVG_TOKENS.borderStrong}
              strokeWidth={1.2}
            />
            <text
              x={idX + 14}
              y={y + 27}
              textAnchor="middle"
              fill={isSelected ? SVG_TOKENS.accentInk : SVG_TOKENS.ink}
              fontSize={11.5}
              fontWeight={700}
              fontFamily={SVG_TOKENS.fontMono}
            >
              {sentence.label}
            </text>

            {/* Bloco Esquerdo: Tópico / Conhecido */}
            <rect
              x={knownX}
              y={y + 3}
              width={knownW}
              height={rowHeight - 6}
              rx={6}
              fill={SVG_TOKENS.paper}
              stroke={topicStroke}
              strokeWidth={isSelected ? 2 : 1.5}
              strokeDasharray={isBroken ? '5 3' : undefined}
            />
            <text
              x={knownX + 10}
              y={y + 18}
              fill={topicStroke}
              fontSize={10}
              fontWeight={700}
              fontFamily={SVG_TOKENS.fontMono}
            >
              {isBroken
                ? '✕ TÓPICO ISOLADO'
                : sentence.passiveVoiceLegit
                  ? 'CONHECIDO · PASSIVA ✓'
                  : 'CONHECIDO'}
            </text>
            <text
              x={knownX + 10}
              y={y + 34}
              fill={SVG_TOKENS.ink}
              fontSize={11}
              fontWeight={600}
              fontFamily={SVG_TOKENS.fontSans}
            >
              {sentence.svgTopic}
            </text>

            {/* Seta interna da frase (Tópico -> Ênfase) */}
            <line
              x1={midArrowX1}
              y1={y + rowHeight / 2}
              x2={midArrowX2}
              y2={y + rowHeight / 2}
              stroke={SVG_TOKENS.muted}
              strokeWidth={1.6}
              markerEnd="url(#cohesion-arrow-internal)"
            />

            {/* Bloco Direito: Ênfase / Novo */}
            <rect
              x={endingX}
              y={y + 3}
              width={endingW}
              height={rowHeight - 6}
              rx={6}
              fill={SVG_TOKENS.paper}
              stroke={endingStroke}
              strokeWidth={isSelected ? 2 : 1.5}
              strokeDasharray={sentence.strongEnding ? undefined : '4 3'}
            />
            <text
              x={endingX + 10}
              y={y + 18}
              fill={sentence.strongEnding ? CHART_COLORS[2] : SVG_TOKENS.muted}
              fontSize={10}
              fontWeight={700}
              fontFamily={SVG_TOKENS.fontMono}
            >
              {sentence.strongEnding ? 'NOVO · ÊNFASE FORTE ✓' : 'FINAL AMORTECIDO'}
            </text>
            <text
              x={endingX + 10}
              y={y + 34}
              fill={SVG_TOKENS.ink}
              fontSize={11}
              fontWeight={600}
              fontFamily={SVG_TOKENS.fontSans}
            >
              {sentence.svgEnding}
            </text>
          </g>
        );
      })}
    </svg>
  );
}

export function CohesionFlowLab(props: CohesionFlowLabProps): JSX.Element {
  const initialState = useMemo(() => resolveInitialState(props), [props]);
  const [state, setState, resetToExternal] = useSyncedProps<CohesionFlowLabState>(initialState);
  const [selectedIndex, setSelectedIndex] = useState<number>(1);

  const analysis = useMemo(() => analyzeCohesionState(state), [state]);
  const activeSentence = analysis.sentences[selectedIndex] ?? analysis.sentences[0];

  const isAtDefault =
    state.preset === initialState.preset && state.mode === initialState.mode;

  const handleSelectPreset = (presetId: string): void => {
    const parsed = z.enum(COHESION_PRESET_IDS).safeParse(presetId);
    if (!parsed.success) return;
    setState((prev) => ({ ...prev, preset: parsed.data }));
  };

  const handleSelectMode = (modeId: CohesionModeId): void => {
    setState((prev) => ({ ...prev, mode: modeId }));
  };

  const handleReset = (): void => {
    resetToExternal();
    setSelectedIndex(1);
  };

  const linksTone: KpiTone =
    analysis.continuousLinks === 3
      ? 'ok'
      : analysis.continuousLinks === 0
        ? 'warn'
        : 'info';
  const brokenTone: KpiTone = analysis.brokenLinks === 0 ? 'ok' : 'warn';
  const wordsTone: KpiTone =
    analysis.wordDelta < 0 ? 'ok' : analysis.wordDelta === 0 ? 'neutral' : 'warn';
  const endingTone: KpiTone =
    analysis.strongEndings === 4
      ? 'ok'
      : analysis.strongEndings >= 2
        ? 'accent'
        : 'warn';

  return (
    <LabShell
      ariaLabel="Laboratório de Cadeia Conhecido para Novo e Posição de Ênfase"
      title="Cadeia Conhecido → Novo e Posição de Ênfase"
      subtitle={analysis.presetDef.dossierContext}
      presets={COHESION_PRESETS}
      activePresetId={state.preset}
      onSelectPreset={handleSelectPreset}
      onReset={handleReset}
      resetLabel="Restaurar padrão"
      resetDisabled={isAtDefault}
      footer="Clique em qualquer frase (F₁–F₄) no parágrafo ou no diagrama para inspecionar a transição com a frase anterior e o papel da voz passiva legítima em F₂."
    >
      {/* Seletor de 3 modos em 1 clique (>= 44px de alvo tátil) */}
      <div
        style={{
          display: 'flex',
          flexDirection: 'column',
          gap: '8px',
          paddingBottom: '12px',
          borderBottom: '1px solid var(--line)',
        }}
      >
        <div
          style={{
            display: 'flex',
            flexWrap: 'wrap',
            alignItems: 'baseline',
            justifyContent: 'space-between',
            gap: '4px 12px',
          }}
        >
          <span
            style={{
              fontSize: '0.78rem',
              fontWeight: 700,
              letterSpacing: '0.02em',
              textTransform: 'uppercase',
              color: 'var(--muted)',
            }}
          >
            Modo de reescrita e visualização
          </span>
          <span style={{ fontSize: '0.78rem', color: 'var(--muted)' }}>
            {analysis.modeMeta.shortHint}
          </span>
        </div>

        <div
          role="group"
          aria-label="Modos de organização do parágrafo"
          style={{
            display: 'grid',
            gridTemplateColumns: 'repeat(auto-fit, minmax(170px, 1fr))',
            gap: '8px',
          }}
        >
          {COHESION_MODES.map((modeItem) => {
            const isActive = state.mode === modeItem.id;
            return (
              <button
                key={modeItem.id}
                type="button"
                className="wlab-preset-btn"
                aria-pressed={isActive}
                onClick={() => handleSelectMode(modeItem.id)}
                style={{
                  minHeight: '44px',
                  padding: '8px 12px',
                  width: '100%',
                }}
              >
                {modeItem.label}
              </button>
            );
          })}
        </div>
      </div>

      {/* Faixa de KPIs sem columns={4} para colapsar 2x2 em 390px */}
      <KpiStrip ariaLabel="Métricas de coesão, concisão e ênfase do parágrafo">
        <KpiCard
          label="Elos contínuos"
          value={`${analysis.continuousLinks} / ${analysis.totalLinks}`}
          sublabel="transições conhecido → novo"
          tone={linksTone}
        />
        <KpiCard
          label="Saltos de tópico"
          value={formatIntPt(analysis.brokenLinks)}
          sublabel={analysis.brokenLinks === 0 ? 'fluxo sem rupturas' : 'quebras de assunto'}
          tone={brokenTone}
        />
        <KpiCard
          label="Palavras"
          value={formatIntPt(analysis.wordCount)}
          sublabel={
            analysis.wordDelta < 0
              ? `${formatIntPt(analysis.wordDelta)} vs. travado (−${analysis.reductionPct}%)`
              : 'base do rascunho travado'
          }
          tone={wordsTone}
        />
        <KpiCard
          label="Ênfase no fim"
          value={`${analysis.strongEndings} / ${analysis.totalSentences}`}
          sublabel="frases com fecho forte"
          tone={endingTone}
        />
      </KpiStrip>

      {/* Banner de regime destacando a diferença estrutural e a passiva legítima */}
      <RegimeBanner
        tone={analysis.regime.tone}
        tag={analysis.regime.tag}
        meta={analysis.regime.meta}
      >
        {analysis.regime.text}
      </RegimeBanner>

      {/* Visualização 1 — Parágrafo Interativo Frase a Frase (F₁..F₄) */}
      <VizPanel
        title="Parágrafo Interativo Frase a Frase (F₁–F₄)"
        subtitle="Clique em qualquer frase para inspecionar sua costura com a frase anterior"
        legend={
          <>
            <LegendSwatch color={CHART_COLORS[0]} label="Tópico [Conhecido]" />
            <LegendSwatch color={CHART_COLORS[2]} label="Ênfase [Novo]" />
            <LegendSwatch color={CHART_COLORS[1]} dashed label="Quebra de elo" />
          </>
        }
      >
        <div
          style={{
            display: 'flex',
            flexDirection: 'column',
            gap: '8px',
          }}
        >
          {analysis.sentences.map((sentence, idx) => {
            const isSelected = idx === selectedIndex;
            const isBroken = sentence.linkFromPrev === 'broken';
            const isContinuous = sentence.linkFromPrev === 'continuous';
            const leftBarColor = isBroken
              ? CHART_COLORS[1]
              : isContinuous
                ? CHART_COLORS[2]
                : CHART_COLORS[0];

            return (
              <button
                key={sentence.id}
                type="button"
                aria-pressed={isSelected}
                onClick={() => setSelectedIndex(idx)}
                style={{
                  display: 'flex',
                  flexDirection: 'column',
                  alignItems: 'stretch',
                  gap: '6px',
                  width: '100%',
                  minHeight: '44px',
                  padding: '10px 12px',
                  textAlign: 'left',
                  cursor: 'pointer',
                  borderRadius: 'var(--radius-sm)',
                  border: `1px solid ${isSelected ? 'var(--accent)' : 'var(--line)'}`,
                  borderLeft: `3px solid ${leftBarColor}`,
                  backgroundColor: isSelected
                    ? 'color-mix(in srgb, var(--accent-soft) 55%, var(--paper))'
                    : 'var(--paper)',
                  color: 'var(--ink)',
                  fontFamily: 'inherit',
                  transition:
                    'background-color var(--transition-fast), border-color var(--transition-fast)',
                }}
              >
                {/* Cabeçalho compacto da frase */}
                <div
                  style={{
                    display: 'flex',
                    flexWrap: 'wrap',
                    alignItems: 'center',
                    justifyContent: 'space-between',
                    gap: '6px 10px',
                  }}
                >
                  <span
                    style={{
                      display: 'inline-flex',
                      flexWrap: 'wrap',
                      alignItems: 'center',
                      gap: '6px',
                      fontFamily: 'var(--font-mono)',
                      fontSize: '0.74rem',
                      fontWeight: 700,
                    }}
                  >
                    <span
                      style={{
                        padding: '1px 7px',
                        borderRadius: 'var(--radius-xs)',
                        backgroundColor: isSelected ? 'var(--accent)' : 'var(--surface)',
                        color: isSelected ? 'var(--accent-ink)' : 'var(--ink)',
                      }}
                    >
                      {sentence.label}
                    </span>

                    <span
                      style={{
                        color: isBroken
                          ? CHART_COLORS[1]
                          : isContinuous
                            ? CHART_COLORS[2]
                            : 'var(--muted)',
                      }}
                    >
                      {sentence.linkFromPrev === 'start'
                        ? 'Abertura'
                        : isContinuous
                          ? '✓ elo contínuo'
                          : '✕ salto de tópico'}
                    </span>

                    {sentence.passiveVoiceLegit && (
                      <span
                        style={{
                          padding: '1px 7px',
                          borderRadius: 'var(--radius-pill)',
                          backgroundColor: 'var(--info-soft)',
                          color: 'var(--info)',
                          border: '1px solid var(--info)',
                          fontSize: '0.7rem',
                        }}
                      >
                        Passiva legítima
                      </span>
                    )}
                  </span>

                  <span
                    style={{
                      fontFamily: 'var(--font-mono)',
                      fontSize: '0.72rem',
                      fontVariantNumeric: 'tabular-nums',
                      color: sentence.strongEnding ? CHART_COLORS[2] : 'var(--muted)',
                    }}
                  >
                    {sentence.strongEnding ? 'ênfase no fim ✓' : 'final amortecido'} ·{' '}
                    {countWords(getSentenceFullText(sentence))} pal.
                  </span>
                </div>

                {/* Corpo da frase com marcação dupla (cor + sublinhado + rótulo) */}
                <p
                  style={{
                    margin: 0,
                    fontFamily: 'var(--font-serif)',
                    fontSize: '0.98rem',
                    lineHeight: 1.62,
                    color: 'var(--ink)',
                  }}
                >
                  <span
                    style={{
                      padding: '1px 4px',
                      borderRadius: 'var(--radius-xs)',
                      backgroundColor: isBroken
                        ? 'color-mix(in srgb, var(--chart-2) 14%, transparent)'
                        : 'color-mix(in srgb, var(--chart-1) 14%, transparent)',
                      borderBottom: isBroken
                        ? `2px dashed ${CHART_COLORS[1]}`
                        : `2px solid ${CHART_COLORS[0]}`,
                    }}
                  >
                    {sentence.known}
                  </span>{' '}
                  <span>{sentence.middle}</span>{' '}
                  <span
                    style={{
                      padding: '1px 4px',
                      borderRadius: 'var(--radius-xs)',
                      backgroundColor: sentence.strongEnding
                        ? 'color-mix(in srgb, var(--chart-3) 14%, transparent)'
                        : 'color-mix(in srgb, var(--surface) 75%, transparent)',
                      borderBottom: sentence.strongEnding
                        ? `2px solid ${CHART_COLORS[2]}`
                        : `2px dotted ${SVG_TOKENS.borderStrong}`,
                    }}
                  >
                    {sentence.ending}
                  </span>
                </p>
              </button>
            );
          })}

          {/* Inspetor sincronizado da frase ativa */}
          <div
            role="status"
            aria-live="polite"
            style={{
              marginTop: '4px',
              padding: '10px 12px',
              borderTop: '1px solid var(--line)',
              backgroundColor: 'color-mix(in srgb, var(--surface) 55%, transparent)',
              borderRadius: 'var(--radius-sm)',
              display: 'flex',
              flexDirection: 'column',
              gap: '4px',
            }}
          >
            <div
              style={{
                display: 'flex',
                flexWrap: 'wrap',
                alignItems: 'center',
                justifyContent: 'space-between',
                gap: '4px 10px',
              }}
            >
              <strong
                style={{
                  fontFamily: 'var(--font-mono)',
                  fontSize: '0.78rem',
                  color: 'var(--accent)',
                }}
              >
                Inspeção de {activeSentence.label} · {activeSentence.bridgeSummary}
              </strong>
              <span
                style={{
                  fontFamily: 'var(--font-mono)',
                  fontSize: '0.74rem',
                  color:
                    activeSentence.linkFromPrev === 'broken'
                      ? CHART_COLORS[1]
                      : activeSentence.linkFromPrev === 'continuous'
                        ? CHART_COLORS[2]
                        : 'var(--muted)',
                }}
              >
                {activeSentence.linkFromPrev === 'start'
                  ? 'Início da cadeia'
                  : activeSentence.linkFromPrev === 'continuous'
                    ? 'Elo conhecido → novo preservado ✓'
                    : 'Quebra de tópico ✕'}
              </span>
            </div>
            <p
              style={{
                margin: 0,
                fontSize: '0.84rem',
                lineHeight: 1.5,
                color: 'var(--ink)',
              }}
            >
              {activeSentence.diagnosis}
            </p>
          </div>
        </div>
      </VizPanel>

      {/* Visualização 2 — Diagrama SVG da Cadeia de Coesão */}
      <VizPanel
        title="Diagrama da Cadeia de Coesão (Final de Fᵢ → Início de Fᵢ₊₁)"
        subtitle="Cada seta liga a informação nova no fim de uma frase ao tópico de abertura da seguinte"
        legend={
          <>
            <LegendSwatch color={CHART_COLORS[2]} label="✓ elo contínuo (sólida)" />
            <LegendSwatch color={CHART_COLORS[1]} dashed label="✕ salto de tópico (tracejada)" />
          </>
        }
        caption="No fluxo coeso, o leitor nunca encontra um tópico estranho na abertura de uma frase: o final de Fᵢ entrega exatamente o gancho que Fᵢ₊₁ retoma."
      >
        <CohesionChainDiagramSvg
          sentences={analysis.sentences}
          transitions={analysis.transitions}
          selectedIndex={selectedIndex}
          onSelectSentence={setSelectedIndex}
        />
      </VizPanel>
    </LabShell>
  );
}

export const cohesionFlowLabWidget: WidgetDefinition<CohesionFlowLabProps> = {
  id: 'cohesion-flow-lab',
  bookSlug: 'escrita-argumentacao',
  kind: 'interactive_lab',
  title: 'Cadeia Conhecido → Novo e Posição de Ênfase',
  propsSchema: cohesionFlowLabPropsSchema,
  defaultProps: DEFAULT_COHESION_FLOW_PROPS,
  Component: CohesionFlowLab,
};

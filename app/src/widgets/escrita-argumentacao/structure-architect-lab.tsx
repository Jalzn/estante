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

export const STRUCTURE_PRESET_IDS = [
  'memo-remoto',
  'ensaio-ia',
  'proposta-urbana',
] as const;

export type StructurePresetId = (typeof STRUCTURE_PRESET_IDS)[number];

export const STRUCTURE_BLUEPRINT_IDS = [
  'caotico',
  'piramide-scqa',
  'arco-ensaio',
] as const;

export type StructureBlueprintId = (typeof STRUCTURE_BLUEPRINT_IDS)[number];

export const ARGUMENT_BLOCK_IDS = ['A', 'B', 'C', 'D', 'E', 'F'] as const;

export type ArgumentBlockId = (typeof ARGUMENT_BLOCK_IDS)[number];

export const THESIS_BLOCK_ID: ArgumentBlockId = 'C';

export const structureArchitectLabPropsSchema = z
  .object({
    preset: z.enum(STRUCTURE_PRESET_IDS).default('memo-remoto'),
    blueprint: z.enum(STRUCTURE_BLUEPRINT_IDS).default('caotico'),
  })
  .strict();

export type StructureArchitectLabProps = z.infer<
  typeof structureArchitectLabPropsSchema
>;

export interface StructureArchitectState {
  preset: StructurePresetId;
  blueprint: StructureBlueprintId;
}

export const DEFAULT_STRUCTURE_ARCHITECT_PROPS: StructureArchitectLabProps = {
  preset: 'memo-remoto',
  blueprint: 'caotico',
};

export interface ArgumentBlockMeta {
  id: ArgumentBlockId;
  roleLabel: string;
  shortRole: string;
  color: string;
  dashPattern?: string;
}

export const ARGUMENT_BLOCK_META: Record<ArgumentBlockId, ArgumentBlockMeta> = {
  A: {
    id: 'A',
    roleLabel: 'Situação / Contexto',
    shortRole: 'Contexto',
    color: CHART_COLORS[5],
  },
  B: {
    id: 'B',
    roleLabel: 'Complicação / Tensão',
    shortRole: 'Tensão',
    color: CHART_COLORS[1],
  },
  C: {
    id: 'C',
    roleLabel: 'Recomendação / Tese',
    shortRole: 'Tese',
    color: CHART_COLORS[2],
  },
  D: {
    id: 'D',
    roleLabel: 'Pilar de Evidência 1',
    shortRole: 'Evidência 1',
    color: CHART_COLORS[0],
  },
  E: {
    id: 'E',
    roleLabel: 'Pilar de Evidência 2',
    shortRole: 'Evidência 2',
    color: CHART_COLORS[4],
  },
  F: {
    id: 'F',
    roleLabel: 'Objeção & Limite',
    shortRole: 'Objeção',
    color: CHART_COLORS[3],
  },
};

export interface BlueprintMeta {
  id: StructureBlueprintId;
  label: string;
  shortLabel: string;
  tagline: string;
  order: readonly [
    ArgumentBlockId,
    ArgumentBlockId,
    ArgumentBlockId,
    ArgumentBlockId,
    ArgumentBlockId,
    ArgumentBlockId,
  ];
  positionNotes: Record<
    ArgumentBlockId,
    {
      slotTag: string;
      effect: string;
    }
  >;
}

export const STRUCTURE_BLUEPRINTS: readonly BlueprintMeta[] = [
  {
    id: 'caotico',
    label: 'Ordem cronológica (rascunho)',
    shortLabel: 'Cronológica',
    tagline: 'Segue a ordem de descoberta do autor e enterra a tese no fim',
    order: ['A', 'D', 'F', 'E', 'B', 'C'],
    positionNotes: {
      A: {
        slotTag: 'Histórico inicial',
        effect:
          'Abre narrando antecedentes gerais sem anunciar qual decisão ou pergunta está em jogo.',
      },
      D: {
        slotTag: 'Evidência sem âncora',
        effect:
          'Despeja números cedo demais: sem tese nem problema explícito, o leitor não sabe o que esse dado prova.',
      },
      F: {
        slotTag: 'Defesa prematura',
        effect:
          'Responde a uma objeção antes mesmo de o leitor saber qual proposta está sendo defendida.',
      },
      E: {
        slotTag: 'Dado paralelo solto',
        effect:
          'Soma mais uma camada empírica sem fio condutor, ampliando a sobrecarga de memória de trabalho.',
      },
      B: {
        slotTag: 'Tensão tardia',
        effect:
          'Só no quinto parágrafo o conflito real aparece — tarde demais para quem lê com pressa.',
      },
      C: {
        slotTag: 'Tese enterrada',
        effect:
          'A conclusão surge apenas no último parágrafo; o leitor precisa reler o texto para encaixar as peças.',
      },
    },
  },
  {
    id: 'piramide-scqa',
    label: 'Pirâmide SCQA (conclusão primeiro)',
    shortLabel: 'Pirâmide SCQA',
    tagline:
      'Variante Resposta-primeiro de Minto ([C] → [A] → [B] → [D] → [E] → [F]), complementar à abertura S → C → Q → A',
    order: ['C', 'A', 'B', 'D', 'E', 'F'],
    positionNotes: {
      C: {
        slotTag: 'Ápice · Resposta (A)',
        effect:
          'Entrega a recomendação governante já no primeiro parágrafo, dando foco imediato a toda a leitura.',
      },
      A: {
        slotTag: 'Enquadramento · Situação (S)',
        effect:
          'Ancora o terreno factual compartilhado logo abaixo da decisão, sem desperdiçar a abertura.',
      },
      B: {
        slotTag: 'Urgência · Complicação (C)',
        effect:
          'Explicita por que manter o cenário atual falha e por que a decisão se impõe agora.',
      },
      D: {
        slotTag: 'Base MECE · Pilar 1',
        effect:
          'Sustenta o primeiro eixo independente da recomendação com evidência empírica verificável.',
      },
      E: {
        slotTag: 'Base MECE · Pilar 2',
        effect:
          'Complementa o segundo eixo sem sobreposição, fechando o custo e a viabilidade operacional.',
      },
      F: {
        slotTag: 'Fronteira & mitigação',
        effect:
          'Delimita a exceção mais séria e mostra que o plano já prevê salvaguarda prática.',
      },
    },
  },
  {
    id: 'arco-ensaio',
    label: 'Arco ensaístico (tensão → virada)',
    shortLabel: 'Arco ensaístico',
    tagline: 'Abre na fricção, enfrenta a objeção forte e conquista a tese na virada',
    order: ['B', 'A', 'D', 'F', 'C', 'E'],
    positionNotes: {
      B: {
        slotTag: 'Abertura · Tensão viva',
        effect:
          'Captura o leitor reflexivo pelo conflito concreto, instalando uma pergunta que pede investigação.',
      },
      A: {
        slotTag: 'Plano de fundo',
        effect:
          'Situa a origem da controvérsia depois que o leitor já se importa com o dilema em cena.',
      },
      D: {
        slotTag: 'Exploração empírica',
        effect:
          'Examina a evidência que abala as respostas apressadas e prepara o terreno analítico.',
      },
      F: {
        slotTag: 'Confronto · Steelman',
        effect:
          'Acolhe o argumento rival mais forte antes da tese, elevando credibilidade e tensão intelectual.',
      },
      C: {
        slotTag: 'Virada · Tese conquistada',
        effect:
          'A tese emerge no quinto parágrafo como resposta amadurecida — e não como veredito imposto.',
      },
      E: {
        slotTag: 'Síntese & desdobramento',
        effect:
          'Fecha o arco mostrando consequências práticas que ampliam o alcance da virada.',
      },
    },
  },
] as const;

export interface ArgumentBlockContent {
  headline: string;
  excerpt: string;
}

export type ClarityCurve6 = readonly [number, number, number, number, number, number];

export interface BlueprintGenreAssessment {
  executiveCurve: ClarityCurve6;
  reflectiveCurve: ClarityCurve6;
  genreFitScore: number;
  fitLabel: string;
  fitSublabel: string;
  fitTone: KpiTone;
  regimeTone: RegimeTone;
  regimeTag: string;
  regimeSummary: string;
  whyItWorksOrFails: string;
  executiveImpact: string;
  reflectiveImpact: string;
  editorialVerdict: string;
}

export interface StructurePresetDefinition extends LabPresetItem {
  id: StructurePresetId;
  label: string;
  title: string;
  dossierContext: string;
  genreLabel: string;
  targetAudience: string;
  recommendedBlueprint: StructureBlueprintId | 'trade-off';
  blocks: Record<ArgumentBlockId, ArgumentBlockContent>;
  assessments: Record<StructureBlueprintId, BlueprintGenreAssessment>;
}

export const STRUCTURE_PRESETS: readonly StructurePresetDefinition[] = [
  {
    id: 'memo-remoto',
    label: 'Memo sobre Trabalho Remoto',
    title: 'Dossiê 1 — Memorando decisório de engenharia sobre regime híbrido vs. retorno presencial',
    dossierContext: 'Dossiê 1 · Memorando de engenharia sobre trabalho remoto',
    genreLabel: 'Memorando de decisão executiva',
    targetAudience: 'Diretoria técnica e lideranças de produto com agenda apertada',
    recommendedBlueprint: 'piramide-scqa',
    blocks: {
      A: {
        headline: 'Contexto operacional da engenharia',
        excerpt:
          '“Nos últimos dezoito meses, nossas seis equipes de produto operaram em regimes variados de presença no escritório, enquanto o volume de entregas trimestrais cresceu 22%.”',
      },
      B: {
        headline: 'Conflito entre foco técnico e coordenação',
        excerpt:
          '“A diretoria discute impor retorno presencial integral de cinco dias, mas engenheiros seniores relatam fragmentação de foco no escritório aberto e aumento no retrabalho.”',
      },
      C: {
        headline: 'Recomendação governante: modelo híbrido 3/2',
        excerpt:
          '“Recomendamos institucionalizar o regime híbrido com dois dias presenciais sincronizados (terça e quinta) e três dias remotos protegidos para trabalho técnico profundo.”',
      },
      D: {
        headline: 'Evidência 1 — Qualidade e incidentes em produção',
        excerpt:
          '“Nos dois trimestres medidos, as equipes que adotaram dois dias presenciais fixos reduziram em 19% os incidentes críticos em produção e mantiveram a cadência de entregas.”',
      },
      E: {
        headline: 'Evidência 2 — Retenção e rituais de arquitetura',
        excerpt:
          '“Concentrar revisões de arquitetura e pareamentos nas terças e quintas preservou a taxa de revisão cruzada entre times e evitou a perda estimada de 14% em retenção sênior.”',
      },
      F: {
        headline: 'Exceção prevista — Integração de juniores e crises',
        excerpt:
          '“O padrão 3/2 não cobre ciclos intensivos de integração de recém-contratados nem salas de guerra operacionais: nessas janelas, times operam até quatro dias presenciais por 60 dias.”',
      },
    },
    assessments: {
      caotico: {
        executiveCurve: [14, 22, 26, 32, 46, 62],
        reflectiveCurve: [16, 26, 31, 40, 55, 68],
        genreFitScore: 28,
        fitLabel: 'Baixa',
        fitSublabel: 'memo enterra a decisão no fim',
        fitTone: 'danger',
        regimeTone: 'danger',
        regimeTag: 'Rascunho disperso · Tese enterrada',
        regimeSummary:
          'Em um memorando decisório, esconder a recomendação no §6 obriga a diretoria a percorrer cinco parágrafos de dados soltos e exceções sem saber o que precisa aprovar.',
        whyItWorksOrFails:
          'O texto reproduz a ordem em que o autor coletou notas — histórico, um dado de incidentes, uma defesa sobre juniores, outro número e só então o problema e a recomendação. Quem decide em reuniões curtas abandona o memorando no segundo parágrafo ou lê com irritação crescente.',
        executiveImpact:
          'No 1.º minuto (§1–§2), o leitor executivo tem apenas 22% de clareza: sabe que houve regimes variados e uma queda de 19% em incidentes, mas não sabe qual política está na mesa.',
        reflectiveImpact:
          'Mesmo um leitor paciente precisa fazer esforço extra de memória para reconectar os pilares (D, E) e a exceção (F) a uma tese (C) que só é revelada no encerramento.',
        editorialVerdict:
          'Para este gênero, migre imediatamente para a Pirâmide SCQA: coloque a recomendação (C) no §1 e agrupe os pilares de evidência logo abaixo.',
      },
      'piramide-scqa': {
        executiveCurve: [74, 88, 92, 95, 97, 98],
        reflectiveCurve: [56, 70, 78, 85, 89, 91],
        genreFitScore: 96,
        fitLabel: 'Alta (ideal)',
        fitSublabel: 'decisão clara no 1.º minuto',
        fitTone: 'ok',
        regimeTone: 'ok',
        regimeTag: 'Pirâmide SCQA ideal · Foco decisório',
        regimeSummary:
          'O memorando entrega a recomendação 3/2 no §1, ancora o contexto e a tensão logo em seguida e comprova a escolha com dois pilares MECE antes de delimitar a exceção.',
        whyItWorksOrFails:
          'Memorandos de engenharia existem para acelerar decisões coletivas auditáveis. Ao abrir com a recomendação governante (C), cada dado posterior (D e E) encontra imediatamente sua prateleira mental e a cláusula de juniores (F) demonstra maturidade operacional.',
        executiveImpact:
          'Com 88% de clareza já no 1.º minuto (§2), a diretoria entende a decisão pedida e o contexto essencial mesmo que só escaneie o início antes da reunião.',
        reflectiveImpact:
          'O leitor analítico percorre uma descendência limpa: da tese aos dois eixos independentes (qualidade técnica e coordenação/retenção) e, por fim, às fronteiras de exceção.',
        editorialVerdict:
          'Arquitetura vencedora para o Dossiê 1: preserva rigor argumentativo sem desperdiçar um segundo da atenção executiva.',
      },
      'arco-ensaio': {
        executiveCurve: [30, 42, 50, 56, 78, 82],
        reflectiveCurve: [40, 56, 68, 79, 90, 92],
        genreFitScore: 68,
        fitLabel: 'Média',
        fitSublabel: 'atrasa a decisão executiva',
        fitTone: 'warn',
        regimeTone: 'warn',
        regimeTag: 'Arco lento para memo · Suspense indevido',
        regimeSummary:
          'A progressão narrativa envolve o leitor reflexivo, mas adia a recomendação até o §5 — gerando atrito em um memorando criado para orientar decisão rápida.',
        whyItWorksOrFails:
          'Embora o arco organize bem o dilema entre foco e coordenação e enfrente honestamente a questão dos juniores (F) antes da virada (C), a diretoria técnica raramente deseja suspense estrutural em um documento de política interna.',
        executiveImpact:
          'No 1.º minuto (§1–§2), a clareza executiva estaciona em 42%: o gestor enxerga a controvérsia, mas passa quatro parágrafos se perguntando “afinal, o que vocês propõem?”.',
        reflectiveImpact:
          'O leitor reflexivo aprecia a honestidade de enfrentar o limite dos juniores antes da proposta, atingindo 92% de compreensão integrada ao fim da leitura.',
        editorialVerdict:
          'Boa estrutura para um artigo público sobre cultura de trabalho; no memorando interno, porém, inverta a pirâmide e antecipe C para o §1.',
      },
    },
  },
  {
    id: 'ensaio-ia',
    label: 'Ensaio sobre IA na Escola',
    title: 'Dossiê 2 — Ensaio crítico sobre Inteligência Artificial (IA), detectores automáticos e autoria escolar',
    dossierContext: 'Dossiê 2 · Ensaio sobre Inteligência Artificial (IA) em salas de aula',
    genreLabel: 'Ensaio crítico de ideias',
    targetAudience: 'Docentes, estudantes e leitores céticos divididos sobre tecnologia educacional',
    recommendedBlueprint: 'arco-ensaio',
    blocks: {
      A: {
        headline: 'Cenário escolar após a popularização da IA',
        excerpt:
          '“Desde a difusão de modelos de Inteligência Artificial (IA) generativa, escolas e universidades passaram a receber redações gramaticalmente polidas cuja autoria intelectual se tornou difícil de verificar.”',
      },
      B: {
        headline: 'O paradoxo da vigilância algorítmica na escrita',
        excerpt:
          '“Na tentativa de defender a honestidade acadêmica, muitas instituições adotaram detectores automáticos de IA — mas o remédio começou a punir justamente estudantes honestos e a transformar a aula de escrita em tribunal.”',
      },
      C: {
        headline: 'Tese central: avaliar o processo, não o detector',
        excerpt:
          '“Em vez de terceirizar a suspeita a classificadores probabilísticos opacos, disciplinas de leitura e escrita devem avaliar rascunhos comentados e breves defesas orais que observam o pensamento em movimento.”',
      },
      D: {
        headline: 'Evidência 1 — Falsos positivos e fragilidade estatística',
        excerpt:
          '“Auditorias independentes documentam taxas elevadas de falsos positivos contra alunos não nativos e mostram que paráfrases simples derrubam a precisão desses detectores.”',
      },
      E: {
        headline: 'Evidência 2 — Valor formativo da autoria rastreável',
        excerpt:
          '“Acompanhar o salto do rascunho para a revisão revela onde o estudante estruturou argumentos, transformando a verificação de autoria em instrumento real de ensino.”',
      },
      F: {
        headline: 'Objeção forte — O custo real em turmas numerosas',
        excerpt:
          '“A objeção mais séria dos professores é concreta: em turmas de 120 alunos sem monitoria, exigir defesas orais individuais é inviável — o que obriga a combinar redação presencial e amostragem oral sorteada.”',
      },
    },
    assessments: {
      caotico: {
        executiveCurve: [12, 20, 25, 31, 44, 58],
        reflectiveCurve: [15, 24, 30, 38, 52, 64],
        genreFitScore: 26,
        fitLabel: 'Baixa',
        fitSublabel: 'dilema surge tarde e sem arco',
        fitTone: 'danger',
        regimeTone: 'danger',
        regimeTag: 'Rascunho disperso · Tensão diluída',
        regimeSummary:
          'O ensaio despeja estatísticas de detectores e limitações de turmas grandes antes de formular o paradoxo pedagógico que dá sentido à discussão.',
        whyItWorksOrFails:
          'Sem abrir pela fricção humana (B) nem pela tese (C), a sequência soa como colagem de fichamentos. O leitor não entende por que a objeção das turmas massivas (F) aparece no §3 se nenhuma proposta de avaliação oral foi apresentada ainda.',
        executiveImpact:
          'A clareza no 1.º minuto fica em 20%: o leitor ocupado vê um diagnóstico vago seguido de uma crítica a detectores sem rumo explícito.',
        reflectiveImpact:
          'O leitor reflexivo sente rupturas bruscas entre dados, exceções e só no §5 encontra o paradoxo central, chegando ao fim com compreensão fragmentada (64%).',
        editorialVerdict:
          'Reorganize o material no Arco Ensaístico para que o leitor atravesse o paradoxo dos detectores antes de colher a virada pedagógica.',
      },
      'piramide-scqa': {
        executiveCurve: [70, 84, 88, 91, 93, 94],
        reflectiveCurve: [46, 56, 64, 72, 77, 80],
        genreFitScore: 70,
        fitLabel: 'Média',
        fitSublabel: 'claro, mas soa prescritivo cedo',
        fitTone: 'info',
        regimeTone: 'info',
        regimeTag: 'SCQA em ensaio · Veredito prematuro',
        regimeSummary:
          'Comunica a proposta com máxima velocidade, mas entrega a conclusão antes de o leitor cético sentir o dilema dos detectores — podendo soar professoral.',
        whyItWorksOrFails:
          'Em temas culturalmente polarizados como IA na escola, abrir com uma prescrição direta (C) aciona resistências imediatas em professores sobrecarregados. A clareza literal é alta, mas a persuasão reflexiva perde profundidade por pular a construção da pergunta.',
        executiveImpact:
          'Para um gestor educacional com pressa, o ganho imediato é real: 84% de clareza no 1.º minuto, com recomendação e contexto explícitos.',
        reflectiveImpact:
          'O leitor cético estaciona em 80% ao final: entende o que o autor defende, mas sente que a conclusão veio pronta antes de suas dúvidas reais serem examinadas.',
        editorialVerdict:
          'Use SCQA se o texto for uma nota técnica para a reitoria; para um ensaio crítico destinado a convencer docentes céticos, o Arco Ensaístico brilha muito mais.',
      },
      'arco-ensaio': {
        executiveCurve: [34, 44, 52, 60, 82, 86],
        reflectiveCurve: [44, 58, 72, 84, 94, 97],
        genreFitScore: 96,
        fitLabel: 'Alta (ideal)',
        fitSublabel: 'virada conquista leitor cético',
        fitTone: 'ok',
        regimeTone: 'ok',
        regimeTag: 'Arco ensaístico ideal · Tese conquistada',
        regimeSummary:
          'O texto abre no paradoxo dos detectores, aprofunda a evidência, acolhe o gargalo real das turmas grandes (steelman) e faz a tese emergir com força máxima na virada do §5.',
        whyItWorksOrFails:
          'O ensaio de ideias persuade convidando o leitor a pensar junto. Ao enfrentar a objeção mais dura dos professores (F) antes de formular a tese (C), o autor dissolve a desconfiança e transforma a proposta em síntese quase inevitável.',
        executiveImpact:
          'A clareza no 1.º minuto é moderada (44%) porque o veredito é adiado de propósito, mas o salto no §5 (60% → 82%) fecha o texto com alta nitidez operacional.',
        reflectiveImpact:
          'O leitor reflexivo percorre uma curva ascendente contínua até 97%: cada parágrafo aprofunda a pergunta e faz a virada em §5 parecer descoberta compartilhada.',
        editorialVerdict:
          'Arquitetura ideal para o Dossiê 2: transforma um debate polarizado em reflexão honesta e persuasiva.',
      },
    },
  },
  {
    id: 'proposta-urbana',
    label: 'Proposta de Mobilidade Urbana',
    title: 'Dossiê 3 — Proposta cívica e técnica sobre conversão de faixa viária em corredor exclusivo de ônibus',
    dossierContext: 'Dossiê 3 · Proposta de mobilidade urbana e espaço público',
    genreLabel: 'Proposta de política pública (híbrida)',
    targetAudience: 'Dupla audiência: comitê técnico/orçamentário e moradores/comerciantes céticos',
    recommendedBlueprint: 'trade-off',
    blocks: {
      A: {
        headline: 'Radiografia da avenida arterial saturada',
        excerpt:
          '“Nos horários de pico, a avenida central opera acima da capacidade projetada, acumulando congestionamentos que atrasam tanto linhas troncais de ônibus quanto o tráfego local.”',
      },
      B: {
        headline: 'Disputa visível por um espaço viário finito',
        excerpt:
          '“Cada metro quadrado de asfalto só pode servir a um modo por vez: manter todas as faixas mistas preserva a ilusão de fluidez para carros, mas aprisiona a maioria dos passageiros no engarrafamento.”',
      },
      C: {
        headline: 'Proposta central: corredor exclusivo com fiscalização',
        excerpt:
          '“Propomos converter uma faixa de automóveis por sentido em corredor exclusivo de ônibus nos trechos com três ou mais faixas, acoplado a fiscalização contínua e logística de carga nas transversais.”',
      },
      D: {
        headline: 'Evidência 1 — Eficiência de passageiros por faixa',
        excerpt:
          '“Contagens volumétricas mostram que os ônibus ocupam menos de 15% do espaço viário da avenida, mas transportam cerca de 65% das pessoas que cruzam o eixo nos horários de pico.”',
      },
      E: {
        headline: 'Evidência 2 — Tempo de viagem e movimento a pé',
        excerpt:
          '“Corredores semelhantes implantados com calçadas acessíveis reduziram em até 28% o tempo médio de viagem coletiva e ampliaram o fluxo diário de pedestres diante do comércio local.”',
      },
      F: {
        headline: 'Objeção legítima — Comércio, carga e trechos estreitos',
        excerpt:
          '“Lojistas e hospitais têm razão ao temer bloqueios de entrega e acesso de emergência: por isso, trechos estreitos com duas faixas ficam fora da exclusividade integral e recebem baias dedicadas nas transversais.”',
      },
    },
    assessments: {
      caotico: {
        executiveCurve: [14, 22, 27, 33, 46, 60],
        reflectiveCurve: [16, 25, 31, 39, 53, 66],
        genreFitScore: 27,
        fitLabel: 'Baixa',
        fitSublabel: 'frustra técnicos e moradores',
        fitTone: 'danger',
        regimeTone: 'danger',
        regimeTag: 'Rascunho disperso · Duplo fracasso',
        regimeSummary:
          'Sem decidir quem lê primeiro nem onde colocar a proposta, o rascunho não entrega síntese para gestores nem constrói terreno comum com moradores.',
        whyItWorksOrFails:
          'Ao jogar a exceção de lojistas (F) no §3 antes de enunciar a proposta do corredor (C), o texto parece defensivo sem causa aparente. Tanto o secretário de transportes quanto o comerciante saem desorientados.',
        executiveImpact:
          'Com apenas 22% de clareza no 1.º minuto, o tomador de decisão não consegue extrair escopo, custo nem desenho operacional da intervenção.',
        reflectiveImpact:
          'O cidadão cético encontra estatísticas e justificativas desalinhadas antes de enxergar o conflito de espaço público, chegando a apenas 66% ao fim.',
        editorialVerdict:
          'A ordem cronológica falha nos dois públicos. A escolha real aqui é estratégica: Pirâmide SCQA para o comitê técnico ou Arco Ensaístico para o debate público.',
      },
      'piramide-scqa': {
        executiveCurve: [72, 86, 90, 93, 95, 96],
        reflectiveCurve: [50, 62, 70, 78, 83, 86],
        genreFitScore: 86,
        fitLabel: 'Alta (técnico)',
        fitSublabel: 'vence no comitê; arrisca atrito cívico',
        fitTone: 'info',
        regimeTone: 'info',
        regimeTag: 'Trade-off · Ideal para decisão técnica',
        regimeSummary:
          'Brilha na mesa da secretaria e do comitê orçamentário (86% de clareza no 1.º minuto), mas anunciar a retirada da faixa já no §1 pode acionar rejeição imediata em moradores e lojistas.',
        whyItWorksOrFails:
          'Aqui surge o trade-off genuíno da macroestrutura: a Pirâmide SCQA maximiza eficiência decisória para gestores que já compartilham o objetivo de mobilidade, mas cobra um preço retórico junto a públicos que precisam primeiro ver suas preocupações acolhidas.',
        executiveImpact:
          'Excelente desempenho imediato (86% até §2 e 96% no final): o gestor visualiza na hora o escopo (trechos de 3+ faixas), os ganhos de capacidade e a mitigação de gargalos.',
        reflectiveImpact:
          'Para leitores afetados localmente (lojistas e motoristas), abrir pela medida pronta gera cautela inicial (50% em §1), encerrando em 86% — nove pontos abaixo do Arco Ensaístico.',
        editorialVerdict:
          'Escolha SCQA quando o destinatário for a diretoria de planejamento ou um dossiê executivo; migre para o Arco Ensaístico se o texto for a uma audiência pública ou coluna de jornal.',
      },
      'arco-ensaio': {
        executiveCurve: [32, 42, 50, 58, 80, 85],
        reflectiveCurve: [42, 56, 70, 82, 92, 95],
        genreFitScore: 88,
        fitLabel: 'Alta (cívico)',
        fitSublabel: 'vence no debate público; lento p/ gestão',
        fitTone: 'info',
        regimeTone: 'info',
        regimeTag: 'Trade-off · Ideal para persuasão cívica',
        regimeSummary:
          'Constrói terreno comum sobre a escassez da via e acolhe lojistas e hospitais antes da proposta (§5), elevando a adesão cívica a 95% — ao custo de menor clareza executiva no 1.º minuto (42%).',
        whyItWorksOrFails:
          'Em debates urbanos polarizados, começar pela dor compartilhada do congestionamento (B) e legitimar as preocupações do comércio (F) desarma a caricatura “guerra ao carro”. O preço desse cuidado é atrasar o pedido concreto para quem só quer o resumo decisório.',
        executiveImpact:
          'O gestor apressado tem apenas 42% de clareza no 1.º minuto e precisa esperar até o §5 para ler a recomendação operacional completa.',
        reflectiveImpact:
          'O leitor cívico e o comerciante cético acompanham a lógica passo a passo, alcançando 95% de clareza persuasiva quando a proposta (C) se conecta ao ganho de pedestres (E).',
        editorialVerdict:
          'Trade-off explícito do Dossiê 3: use o Arco Ensaístico para conquistar legitimidade pública — ou combine um resumo executivo SCQA de capa com corpo ensaístico.',
      },
    },
  },
] as const;

export interface OrderedArgumentBlock {
  position: 1 | 2 | 3 | 4 | 5 | 6;
  id: ArgumentBlockId;
  meta: ArgumentBlockMeta;
  content: ArgumentBlockContent;
  slotTag: string;
  positionEffect: string;
  isThesis: boolean;
  executiveClarity: number;
  reflectiveClarity: number;
}

export interface StructureEvaluation {
  presetDef: StructurePresetDefinition;
  blueprintMeta: BlueprintMeta;
  assessment: BlueprintGenreAssessment;
  orderedBlocks: readonly OrderedArgumentBlock[];
  thesisPosition: 1 | 2 | 3 | 4 | 5 | 6;
  thesisPositionLabel: string;
  thesisPositionSublabel: string;
  thesisPositionTone: KpiTone;
  firstMinuteExecutiveClarity: number;
  firstMinuteDeltaVsCaotico: number;
  firstMinuteTone: KpiTone;
  finalExecutiveClarity: number;
  finalReflectiveClarity: number;
}

export function getStructurePreset(
  presetId: StructurePresetId,
): StructurePresetDefinition {
  return (
    STRUCTURE_PRESETS.find((item) => item.id === presetId) ?? STRUCTURE_PRESETS[0]
  );
}

export function getBlueprintMeta(
  blueprintId: StructureBlueprintId,
): BlueprintMeta {
  return (
    STRUCTURE_BLUEPRINTS.find((item) => item.id === blueprintId) ??
    STRUCTURE_BLUEPRINTS[0]
  );
}

export function resolveInitialState(
  props: Partial<StructureArchitectLabProps>,
): StructureArchitectState {
  return {
    preset: props.preset ?? DEFAULT_STRUCTURE_ARCHITECT_PROPS.preset,
    blueprint: props.blueprint ?? DEFAULT_STRUCTURE_ARCHITECT_PROPS.blueprint,
  };
}

export function getThesisPosition(
  blueprintId: StructureBlueprintId,
): 1 | 2 | 3 | 4 | 5 | 6 {
  const meta = getBlueprintMeta(blueprintId);
  const idx = meta.order.indexOf(THESIS_BLOCK_ID);
  return (idx + 1) as 1 | 2 | 3 | 4 | 5 | 6;
}

export function buildOrderedBlocks(
  presetId: StructurePresetId,
  blueprintId: StructureBlueprintId,
): readonly OrderedArgumentBlock[] {
  const presetDef = getStructurePreset(presetId);
  const blueprintMeta = getBlueprintMeta(blueprintId);
  const assessment = presetDef.assessments[blueprintId];

  return blueprintMeta.order.map((blockId, idx) => {
    const position = (idx + 1) as 1 | 2 | 3 | 4 | 5 | 6;
    const posNote = blueprintMeta.positionNotes[blockId];
    return {
      position,
      id: blockId,
      meta: ARGUMENT_BLOCK_META[blockId],
      content: presetDef.blocks[blockId],
      slotTag: posNote.slotTag,
      positionEffect: posNote.effect,
      isThesis: blockId === THESIS_BLOCK_ID,
      executiveClarity: assessment.executiveCurve[idx],
      reflectiveClarity: assessment.reflectiveCurve[idx],
    };
  });
}

function clarityToTone(value: number): KpiTone {
  if (value >= 75) return 'ok';
  if (value >= 38) return 'info';
  return 'danger';
}

function thesisToneForState(
  presetId: StructurePresetId,
  blueprintId: StructureBlueprintId,
): { sublabel: string; tone: KpiTone } {
  if (blueprintId === 'caotico') {
    return { sublabel: 'enterrada no fim', tone: 'danger' };
  }
  if (blueprintId === 'piramide-scqa') {
    return {
      sublabel: 'ápice da pirâmide',
      tone: presetId === 'ensaio-ia' ? 'info' : 'ok',
    };
  }
  return {
    sublabel: 'virada conquistada',
    tone: presetId === 'memo-remoto' ? 'warn' : 'ok',
  };
}

export function evaluateStructureState(
  state: StructureArchitectState,
): StructureEvaluation {
  const presetDef = getStructurePreset(state.preset);
  const blueprintMeta = getBlueprintMeta(state.blueprint);
  const assessment = presetDef.assessments[state.blueprint];
  const caoticoBaseline = presetDef.assessments.caotico;
  const orderedBlocks = buildOrderedBlocks(state.preset, state.blueprint);
  const thesisPosition = getThesisPosition(state.blueprint);
  const thesisMeta = thesisToneForState(state.preset, state.blueprint);

  const firstMinuteExecutiveClarity = assessment.executiveCurve[1];
  const firstMinuteDeltaVsCaotico =
    firstMinuteExecutiveClarity - caoticoBaseline.executiveCurve[1];

  return {
    presetDef,
    blueprintMeta,
    assessment,
    orderedBlocks,
    thesisPosition,
    thesisPositionLabel: `§${thesisPosition} de 6`,
    thesisPositionSublabel: thesisMeta.sublabel,
    thesisPositionTone: thesisMeta.tone,
    firstMinuteExecutiveClarity,
    firstMinuteDeltaVsCaotico,
    firstMinuteTone: clarityToTone(firstMinuteExecutiveClarity),
    finalExecutiveClarity: assessment.executiveCurve[5],
    finalReflectiveClarity: assessment.reflectiveCurve[5],
  };
}

interface ClarityCurveSvgProps {
  evaluation: StructureEvaluation;
  selectedBlockId: ArgumentBlockId;
  onSelectBlock: (blockId: ArgumentBlockId) => void;
}

function ClarityCurveSvg({
  evaluation,
  selectedBlockId,
  onSelectBlock,
}: ClarityCurveSvgProps): JSX.Element {
  const width = 540;
  const height = 282;
  const padLeft = 48;
  const padRight = 36;
  const padTop = 66;
  const padBottom = 50;

  const plotW = width - padLeft - padRight;
  const plotH = height - padTop - padBottom;
  const baselineY = padTop + plotH;

  const xForIndex = (idx: number): number => padLeft + (idx / 5) * plotW;
  const yForPct = (pct: number): number => baselineY - (pct / 100) * plotH;

  const { orderedBlocks, thesisPosition } = evaluation;

  const execPoints = orderedBlocks.map((b, idx) => ({
    x: xForIndex(idx),
    y: yForPct(b.executiveClarity),
    value: b.executiveClarity,
    block: b,
  }));

  const reflPoints = orderedBlocks.map((b, idx) => ({
    x: xForIndex(idx),
    y: yForPct(b.reflectiveClarity),
    value: b.reflectiveClarity,
    block: b,
  }));

  const execPath = execPoints
    .map((p, idx) => `${idx === 0 ? 'M' : 'L'} ${p.x.toFixed(1)} ${p.y.toFixed(1)}`)
    .join(' ');

  const reflPath = reflPoints
    .map((p, idx) => `${idx === 0 ? 'M' : 'L'} ${p.x.toFixed(1)} ${p.y.toFixed(1)}`)
    .join(' ');

  const firstMinuteLeftX = padLeft;
  const firstMinuteRightX = xForIndex(1) + 24;
  const thesisX = xForIndex(thesisPosition - 1);
  const thesisPillX = Math.min(
    Math.max(thesisX - 44, padLeft),
    width - padRight - 88,
  );

  const handlePointKeyDown = (
    event: KeyboardEvent<SVGGElement>,
    blockId: ArgumentBlockId,
  ): void => {
    if (event.key === 'Enter' || event.key === ' ') {
      event.preventDefault();
      onSelectBlock(blockId);
    }
  };

  return (
    <svg
      viewBox={`0 0 ${width} ${height}`}
      className="wlab-viz-svg"
      role="img"
      aria-label={`Curva de clareza acumulada de §1 a §6 na arquitetura ${evaluation.blueprintMeta.label}: leitor executivo atinge ${evaluation.firstMinuteExecutiveClarity}% no primeiro minuto e ${evaluation.finalExecutiveClarity}% no final; leitor reflexivo atinge ${evaluation.finalReflectiveClarity}% no final.`}
    >
      {/* Faixa do 1.º minuto (§1–§2) */}
      <g aria-hidden="true">
        <rect
          x={firstMinuteLeftX}
          y={padTop}
          width={firstMinuteRightX - firstMinuteLeftX}
          height={plotH}
          rx={4}
          fill={SVG_TOKENS.accentSoft}
          fillOpacity={0.62}
        />
        <text
          x={(firstMinuteLeftX + firstMinuteRightX) / 2}
          y={42}
          textAnchor="middle"
          fill={SVG_TOKENS.accent}
          fontSize={10}
          fontWeight={700}
          fontFamily={SVG_TOKENS.fontSans}
        >
          1.º minuto (§1–§2)
        </text>
      </g>

      {/* Grade horizontal 0%, 25%, 50%, 75%, 100% */}
      <g aria-hidden="true">
        {[0, 25, 50, 75, 100].map((tick) => {
          const y = yForPct(tick);
          return (
            <g key={tick}>
              <line
                x1={padLeft}
                x2={width - padRight}
                y1={y}
                y2={y}
                stroke={tick === 0 ? SVG_TOKENS.borderStrong : SVG_TOKENS.line}
                strokeWidth={tick === 0 ? 1.25 : 1}
                strokeDasharray={tick === 0 ? undefined : '3 3'}
              />
              <text
                x={padLeft - 7}
                y={y + 3.5}
                textAnchor="end"
                fill={SVG_TOKENS.muted}
                fontSize={10}
                fontFamily={SVG_TOKENS.fontMono}
              >
                {tick}%
              </text>
            </g>
          );
        })}

        {/* Eixo Y */}
        <line
          x1={padLeft}
          x2={padLeft}
          y1={padTop}
          y2={baselineY}
          stroke={SVG_TOKENS.borderStrong}
          strokeWidth={1.25}
        />

        {/* Rótulo vertical do eixo Y */}
        <text
          transform={`translate(12, ${padTop + plotH / 2}) rotate(-90)`}
          textAnchor="middle"
          fill={SVG_TOKENS.muted}
          fontSize={10}
          fontWeight={600}
          fontFamily={SVG_TOKENS.fontSans}
        >
          Clareza acumulada
        </text>
      </g>

      {/* Marcador vertical da posição da Tese (C) */}
      <g aria-hidden="true">
        <line
          x1={thesisX}
          x2={thesisX}
          y1={23}
          y2={baselineY}
          stroke={CHART_COLORS[2]}
          strokeWidth={1.6}
          strokeDasharray="3 3"
        />
        <rect
          x={thesisPillX}
          y={4}
          width={88}
          height={18}
          rx={9}
          fill={SVG_TOKENS.okSoft}
          stroke={CHART_COLORS[2]}
          strokeWidth={1.1}
        />
        <text
          x={thesisPillX + 44}
          y={16.5}
          textAnchor="middle"
          fill={CHART_COLORS[2]}
          fontSize={10}
          fontWeight={700}
          fontFamily={SVG_TOKENS.fontMono}
        >
          Tese [C] §{thesisPosition}
        </text>
      </g>

      {/* Curva 2: Leitor reflexivo (tracejada + marcador losango, Okabe-Ito laranja) */}
      <path
        d={reflPath}
        fill="none"
        stroke={CHART_COLORS[1]}
        strokeWidth={2.4}
        strokeDasharray="7 4"
        strokeLinecap="round"
        strokeLinejoin="round"
      />

      {/* Curva 1: Leitor executivo apressado (contínua + marcador circular, Okabe-Ito azul) */}
      <path
        d={execPath}
        fill="none"
        stroke={CHART_COLORS[0]}
        strokeWidth={2.7}
        strokeLinecap="round"
        strokeLinejoin="round"
      />

      {/* Colunas clicáveis §1..§6 + pontos + rótulos diretos */}
      {orderedBlocks.map((block, idx) => {
        const cx = xForIndex(idx);
        const execPt = execPoints[idx];
        const reflPt = reflPoints[idx];
        const isSelected = block.id === selectedBlockId;
        const colW = plotW / 5;
        const hitX = idx === 0 ? padLeft : cx - colW / 2;
        const hitW =
          idx === 0 ? colW / 2 : idx === 5 ? colW / 2 + 12 : colW;

        const execHigher = execPt.y <= reflPt.y;
        const execLabelY = execHigher
          ? execPt.y - 11
          : Math.min(baselineY - 3, execPt.y + 17);
        const reflLabelY = execHigher
          ? Math.min(baselineY - 3, reflPt.y + 17)
          : reflPt.y - 11;

        const showValues = isSelected || idx === 1 || idx === 5 || block.isThesis;

        return (
          <g
            key={block.id}
            role="button"
            tabIndex={0}
            aria-pressed={isSelected}
            aria-label={`Parágrafo ${block.position}, bloco ${block.id} (${block.meta.roleLabel}): clareza executiva ${block.executiveClarity}%, clareza reflexiva ${block.reflectiveClarity}%`}
            onClick={() => onSelectBlock(block.id)}
            onKeyDown={(e) => handlePointKeyDown(e, block.id)}
            style={{ cursor: 'pointer' }}
          >
            {/* Área de clique / destaque sutil da coluna selecionada */}
            <rect
              x={hitX}
              y={padTop}
              width={hitW}
              height={plotH + 38}
              rx={4}
              fill={isSelected ? SVG_TOKENS.surface : 'transparent'}
              fillOpacity={isSelected ? 0.5 : 0}
            />

            {isSelected && (
              <line
                x1={cx}
                x2={cx}
                y1={padTop}
                y2={baselineY}
                stroke={SVG_TOKENS.borderStrong}
                strokeWidth={1.1}
                strokeDasharray="2 2"
                aria-hidden="true"
              />
            )}

            {/* Marcador losango — Leitor reflexivo */}
            <polygon
              points={`${reflPt.x},${reflPt.y - 5.2} ${reflPt.x + 5.2},${reflPt.y} ${reflPt.x},${reflPt.y + 5.2} ${reflPt.x - 5.2},${reflPt.y}`}
              fill={SVG_TOKENS.paper}
              stroke={CHART_COLORS[1]}
              strokeWidth={isSelected ? 2.5 : 2}
            />

            {/* Marcador circular — Leitor executivo */}
            <circle
              cx={execPt.x}
              cy={execPt.y}
              r={isSelected ? 5.2 : 4.2}
              fill={CHART_COLORS[0]}
              stroke={SVG_TOKENS.paper}
              strokeWidth={1.6}
            />

            {/* Rótulos numéricos diretos nos pontos-chave ou selecionado */}
            {showValues && (
              <g aria-hidden="true">
                <text
                  x={execPt.x}
                  y={execLabelY}
                  textAnchor="middle"
                  fill={CHART_COLORS[0]}
                  fontSize={10}
                  fontWeight={700}
                  fontFamily={SVG_TOKENS.fontMono}
                >
                  {block.executiveClarity}%
                </text>
                <text
                  x={reflPt.x}
                  y={reflLabelY}
                  textAnchor="middle"
                  fill={CHART_COLORS[1]}
                  fontSize={10}
                  fontWeight={700}
                  fontFamily={SVG_TOKENS.fontMono}
                >
                  {block.reflectiveClarity}%
                </text>
              </g>
            )}

            {/* Ticks do eixo X: §k + [Letra] sem split-attention */}
            <line
              x1={cx}
              x2={cx}
              y1={baselineY}
              y2={baselineY + 4}
              stroke={SVG_TOKENS.borderStrong}
              strokeWidth={1}
              aria-hidden="true"
            />
            <text
              x={cx}
              y={baselineY + 17}
              textAnchor="middle"
              fill={isSelected ? SVG_TOKENS.accent : SVG_TOKENS.ink}
              fontSize={10.5}
              fontWeight={isSelected || block.isThesis ? 700 : 600}
              fontFamily={SVG_TOKENS.fontMono}
            >
              §{block.position} [{block.id}]
            </text>
            <text
              x={cx}
              y={baselineY + 31}
              textAnchor="middle"
              fill={block.isThesis ? CHART_COLORS[2] : SVG_TOKENS.muted}
              fontSize={10}
              fontWeight={block.isThesis ? 700 : 500}
              fontFamily={SVG_TOKENS.fontSans}
            >
              {block.meta.shortRole}
            </text>
          </g>
        );
      })}
    </svg>
  );
}

export function StructureArchitectLab(
  props: StructureArchitectLabProps,
): JSX.Element {
  const initialState = useMemo(
    () => resolveInitialState(props),
    [props.preset, props.blueprint],
  );
  const [state, setState, resetState] =
    useSyncedProps<StructureArchitectState>(initialState);
  const [selectedBlockId, setSelectedBlockId] =
    useState<ArgumentBlockId>(THESIS_BLOCK_ID);

  const evaluation = useMemo(() => evaluateStructureState(state), [state]);
  const { presetDef, blueprintMeta, assessment, orderedBlocks } = evaluation;

  const selectedBlock =
    orderedBlocks.find((item) => item.id === selectedBlockId) ??
    orderedBlocks[0];

  const isAtDefault =
    state.preset === initialState.preset &&
    state.blueprint === initialState.blueprint &&
    selectedBlockId === THESIS_BLOCK_ID;

  const handleSelectPreset = (presetId: string): void => {
    const parsed = z.enum(STRUCTURE_PRESET_IDS).safeParse(presetId);
    if (!parsed.success) return;
    setState((prev) => ({ ...prev, preset: parsed.data }));
  };

  const handleSelectBlueprint = (blueprint: StructureBlueprintId): void => {
    setState((prev) => ({ ...prev, blueprint }));
  };

  const handleReset = (): void => {
    resetState();
    setSelectedBlockId(THESIS_BLOCK_ID);
  };

  return (
    <LabShell
      ariaLabel="Laboratório de Macroestrutura: Pirâmide SCQA vs. Arco Ensaístico"
      title="Arquiteto de Macroestrutura: Pirâmide SCQA vs. Arco Ensaístico"
      subtitle={`${presetDef.dossierContext} — os mesmos 6 blocos reordenados para comparar impacto imediato vs. leitura reflexiva`}
      presets={STRUCTURE_PRESETS}
      activePresetId={state.preset}
      onSelectPreset={handleSelectPreset}
      onReset={handleReset}
      resetLabel="Restaurar padrão"
      resetDisabled={isAtDefault}
      footer="A macroestrutura não muda as evidências — muda a ordem cognitiva em que o leitor constrói sentido. Use a Pirâmide SCQA (Situação–Complicação–Questão–Resposta) quando a decisão precisa vir no topo, e o Arco Ensaístico quando o leitor cético precisa atravessar a tensão antes de aceitar a virada."
    >
      {/* Seletor das 3 macroestruturas (botões táteis >= 44px) */}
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
            Macroestrutura ativa
          </span>
          <span style={{ fontSize: '0.78rem', color: 'var(--muted)' }}>
            {blueprintMeta.tagline}
          </span>
        </div>

        <div
          role="group"
          aria-label="Escolher macroestrutura"
          style={{
            display: 'grid',
            gridTemplateColumns: 'repeat(auto-fit, minmax(190px, 1fr))',
            gap: '8px',
          }}
        >
          {STRUCTURE_BLUEPRINTS.map((item) => {
            const isActive = state.blueprint === item.id;
            return (
              <button
                key={item.id}
                type="button"
                className="wlab-preset-btn"
                aria-pressed={isActive}
                onClick={() => handleSelectBlueprint(item.id)}
                style={{
                  minHeight: '44px',
                  padding: '8px 12px',
                  width: '100%',
                  textAlign: 'center',
                }}
              >
                {item.label}
              </button>
            );
          })}
        </div>
      </div>

      {/* RegimeBanner explicando o efeito da arquitetura no gênero escolhido */}
      <RegimeBanner
        tone={assessment.regimeTone}
        tag={assessment.regimeTag}
        meta={`Gênero: ${presetDef.genreLabel} · Tese em §${evaluation.thesisPosition}`}
      >
        {assessment.regimeSummary}
      </RegimeBanner>

      {/* KpiStrip responsivo com 3 itens */}
      <KpiStrip ariaLabel="Indicadores de desempenho da macroestrutura selecionada">
        <KpiCard
          label="Posição da tese"
          value={evaluation.thesisPositionLabel}
          sublabel={evaluation.thesisPositionSublabel}
          tone={evaluation.thesisPositionTone}
        />
        <KpiCard
          label="Clareza no 1.º minuto"
          value={`${formatIntPt(evaluation.firstMinuteExecutiveClarity)}%`}
          sublabel={
            evaluation.firstMinuteDeltaVsCaotico > 0
              ? `+${formatIntPt(evaluation.firstMinuteDeltaVsCaotico)} p.p. vs. rascunho`
              : 'leitor executivo até §2'
          }
          tone={evaluation.firstMinuteTone}
        />
        <KpiCard
          label="Aderência ao gênero"
          value={assessment.fitLabel}
          sublabel={assessment.fitSublabel}
          tone={assessment.fitTone}
        />
      </KpiStrip>

      {/* Painel 1: Os 6 blocos argumentativos (A..F) reordenados dinamicamente */}
      <VizPanel
        title="1. Os Mesmos 6 Blocos (A–F) na Ordem da Macroestrutura"
        subtitle="Clique em qualquer bloco para acompanhar seu efeito nesta posição e destacá-lo na curva de leitura"
        legend={
          <span
            style={{
              fontFamily: 'var(--font-mono)',
              fontSize: '0.74rem',
              color: 'var(--muted)',
            }}
          >
            Ordem: {orderedBlocks.map((b) => b.id).join(' → ')}
          </span>
        }
      >
        <div
          style={{
            display: 'flex',
            flexDirection: 'column',
            gap: '6px',
          }}
        >
          {orderedBlocks.map((block) => {
            const isSelected = block.id === selectedBlock.id;
            return (
              <button
                key={block.id}
                type="button"
                aria-pressed={isSelected}
                onClick={() => setSelectedBlockId(block.id)}
                style={{
                  display: 'flex',
                  flexDirection: 'column',
                  gap: '5px',
                  width: '100%',
                  minHeight: '44px',
                  padding: '10px 12px',
                  textAlign: 'left',
                  cursor: 'pointer',
                  border: 'none',
                  borderLeft: `3px solid ${block.meta.color}`,
                  borderBottom: '1px solid var(--line)',
                  borderRadius: 'var(--radius-xs)',
                  backgroundColor: isSelected
                    ? 'var(--accent-soft)'
                    : block.isThesis
                      ? 'var(--ok-soft)'
                      : 'var(--surface)',
                  color: 'var(--ink)',
                  fontFamily: 'var(--font-sans)',
                  transition: 'background-color var(--transition-fast)',
                }}
              >
                <div
                  style={{
                    display: 'flex',
                    flexWrap: 'wrap',
                    alignItems: 'center',
                    justifyContent: 'space-between',
                    gap: '6px 10px',
                    width: '100%',
                  }}
                >
                  <div
                    style={{
                      display: 'inline-flex',
                      flexWrap: 'wrap',
                      alignItems: 'center',
                      gap: '6px',
                    }}
                  >
                    <span
                      style={{
                        fontFamily: 'var(--font-mono)',
                        fontSize: '0.76rem',
                        fontWeight: 700,
                        fontVariantNumeric: 'tabular-nums',
                        color: 'var(--muted)',
                      }}
                    >
                      §{block.position}
                    </span>
                    <span
                      style={{
                        display: 'inline-flex',
                        alignItems: 'center',
                        justifyContent: 'center',
                        minWidth: '22px',
                        padding: '1px 6px',
                        borderRadius: 'var(--radius-xs)',
                        fontFamily: 'var(--font-mono)',
                        fontSize: '0.74rem',
                        fontWeight: 700,
                        color: block.meta.color,
                        border: `1px solid ${block.meta.color}`,
                        backgroundColor: 'var(--paper)',
                      }}
                    >
                      {block.id}
                    </span>
                    <strong
                      style={{
                        fontSize: '0.84rem',
                        color: 'var(--ink)',
                      }}
                    >
                      {block.meta.roleLabel}
                    </strong>
                    <span
                      style={{
                        fontSize: '0.78rem',
                        color: 'var(--muted)',
                      }}
                    >
                      — {block.content.headline}
                    </span>
                  </div>

                  <span
                    style={{
                      fontFamily: 'var(--font-mono)',
                      fontSize: '0.7rem',
                      fontWeight: 700,
                      textTransform: 'uppercase',
                      letterSpacing: '0.02em',
                      padding: '2px 7px',
                      borderRadius: 'var(--radius-pill)',
                      color: block.isThesis ? 'var(--ok)' : 'var(--muted)',
                      border: `1px solid ${block.isThesis ? 'var(--ok)' : 'var(--line)'}`,
                      backgroundColor: 'var(--paper)',
                    }}
                  >
                    {block.slotTag}
                  </span>
                </div>

                <p
                  style={{
                    margin: 0,
                    fontFamily: 'var(--font-serif)',
                    fontSize: '0.94rem',
                    lineHeight: 1.55,
                    color: 'var(--ink)',
                  }}
                >
                  {block.content.excerpt}
                </p>
              </button>
            );
          })}

          {/* Nota contextual do bloco focado (sem caixa aninhada pesada) */}
          <div
            style={{
              marginTop: '4px',
              padding: '8px 12px',
              borderLeft: `2px solid ${selectedBlock.meta.color}`,
              backgroundColor: 'var(--surface-elevated)',
              borderRadius: 'var(--radius-xs)',
              fontSize: '0.82rem',
              lineHeight: 1.5,
              color: 'var(--ink)',
            }}
          >
            <strong style={{ color: selectedBlock.meta.color }}>
              Bloco [{selectedBlock.id}] em §{selectedBlock.position} ({selectedBlock.slotTag}):{' '}
            </strong>
            <span>{selectedBlock.positionEffect}</span>
            <span
              style={{
                display: 'inline-block',
                marginLeft: '8px',
                fontFamily: 'var(--font-mono)',
                fontSize: '0.74rem',
                color: 'var(--muted)',
              }}
            >
              (Executivo: {selectedBlock.executiveClarity}% · Reflexivo:{' '}
              {selectedBlock.reflectiveClarity}%)
            </span>
          </div>
        </div>
      </VizPanel>

      {/* Painel 2: Gráfico SVG da Curva de Clareza Acumulada (§1 -> §6) */}
      <VizPanel
        title="2. Curva de Clareza Acumulada ao Longo da Leitura (§1 → §6)"
        subtitle="Contraste entre leitor executivo apressado e leitor reflexivo; clique nos parágrafos para inspecionar"
        legend={
          <>
            <span style={{ display: 'inline-flex', alignItems: 'center', gap: '6px' }}>
              <svg width={24} height={10} viewBox="0 0 24 10" aria-hidden="true">
                <line
                  x1={1}
                  y1={5}
                  x2={23}
                  y2={5}
                  stroke={CHART_COLORS[0]}
                  strokeWidth={2.5}
                />
                <circle cx={12} cy={5} r={3.2} fill={CHART_COLORS[0]} />
              </svg>
              <span>Leitor executivo apressado</span>
            </span>
            <span style={{ display: 'inline-flex', alignItems: 'center', gap: '6px' }}>
              <svg width={24} height={10} viewBox="0 0 24 10" aria-hidden="true">
                <line
                  x1={1}
                  y1={5}
                  x2={23}
                  y2={5}
                  stroke={CHART_COLORS[1]}
                  strokeWidth={2.4}
                  strokeDasharray="5 3"
                />
                <polygon
                  points="12,1.5 15.5,5 12,8.5 8.5,5"
                  fill={SVG_TOKENS.paper}
                  stroke={CHART_COLORS[1]}
                  strokeWidth={1.8}
                />
              </svg>
              <span>Leitor reflexivo</span>
            </span>
          </>
        }
        caption="Na Pirâmide SCQA, a clareza executiva dispara já em §1–§2 (1.º minuto). No Arco Ensaístico, o leitor reflexivo acumula tensão e ganha salto decisivo na virada de §5. Na ordem cronológica, ambos avançam no escuro até o parágrafo final."
      >
        <ClarityCurveSvg
          evaluation={evaluation}
          selectedBlockId={selectedBlock.id}
          onSelectBlock={setSelectedBlockId}
        />
      </VizPanel>

      {/* Painel 3: Diagnóstico editorial específico para o gênero */}
      <VizPanel
        title={`3. Diagnóstico Editorial — ${presetDef.genreLabel}`}
        subtitle={`Público-alvo: ${presetDef.targetAudience}`}
      >
        <div
          style={{
            display: 'flex',
            flexDirection: 'column',
            gap: '12px',
          }}
        >
          <p
            style={{
              margin: 0,
              fontSize: '0.86rem',
              lineHeight: 1.6,
              color: 'var(--ink)',
            }}
          >
            {assessment.whyItWorksOrFails}
          </p>

          <div
            style={{
              display: 'grid',
              gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))',
              gap: '12px 18px',
              paddingTop: '10px',
              borderTop: '1px solid var(--line)',
            }}
          >
            <div
              style={{
                display: 'flex',
                flexDirection: 'column',
                gap: '4px',
                paddingLeft: '10px',
                borderLeft: `2px solid ${CHART_COLORS[0]}`,
              }}
            >
              <span
                style={{
                  fontFamily: 'var(--font-mono)',
                  fontSize: '0.72rem',
                  fontWeight: 700,
                  textTransform: 'uppercase',
                  letterSpacing: '0.02em',
                  color: CHART_COLORS[0],
                }}
              >
                Leitor executivo apressado
              </span>
              <p
                style={{
                  margin: 0,
                  fontSize: '0.82rem',
                  lineHeight: 1.5,
                  color: 'var(--ink)',
                }}
              >
                {assessment.executiveImpact}
              </p>
            </div>

            <div
              style={{
                display: 'flex',
                flexDirection: 'column',
                gap: '4px',
                paddingLeft: '10px',
                borderLeft: `2px solid ${CHART_COLORS[1]}`,
              }}
            >
              <span
                style={{
                  fontFamily: 'var(--font-mono)',
                  fontSize: '0.72rem',
                  fontWeight: 700,
                  textTransform: 'uppercase',
                  letterSpacing: '0.02em',
                  color: CHART_COLORS[1],
                }}
              >
                Leitor reflexivo / cético
              </span>
              <p
                style={{
                  margin: 0,
                  fontSize: '0.82rem',
                  lineHeight: 1.5,
                  color: 'var(--ink)',
                }}
              >
                {assessment.reflectiveImpact}
              </p>
            </div>
          </div>

          <div
            style={{
              paddingTop: '10px',
              borderTop: '1px dashed var(--line)',
              fontSize: '0.82rem',
              lineHeight: 1.5,
              color: 'var(--muted)',
            }}
          >
            <strong style={{ color: 'var(--ink)' }}>Veredito editorial: </strong>
            <span>{assessment.editorialVerdict}</span>
          </div>

          {state.blueprint === 'piramide-scqa' && (
            <div
              style={{
                padding: '8px 12px',
                borderLeft: '2px solid var(--info)',
                backgroundColor: 'var(--info-soft)',
                borderRadius: 'var(--radius-xs)',
                fontSize: '0.8rem',
                lineHeight: 1.5,
                color: 'var(--ink)',
              }}
            >
              <strong style={{ color: 'var(--info)' }}>
                Nota sobre a Pirâmide de Minto:{' '}
              </strong>
              <span>
                este modo ilustra a variante <em>Resposta-primeiro</em> (
                <code style={{ fontFamily: 'var(--font-mono)', fontSize: '0.76rem' }}>
                  [C] → [A] → [B] → [D] → [E] → [F]
                </code>
                ), que antecipa a recomendação no §1 antes do contexto — complementar à
                abertura canônica{' '}
                <code style={{ fontFamily: 'var(--font-mono)', fontSize: '0.76rem' }}>
                  S → C → Q → A
                </code>{' '}
                apresentada no Capítulo 09.
              </span>
            </div>
          )}
        </div>
      </VizPanel>
    </LabShell>
  );
}

export const structureArchitectLabWidget: WidgetDefinition<StructureArchitectLabProps> =
  {
    id: 'structure-architect-lab',
    bookSlug: 'escrita-argumentacao',
    kind: 'interactive_lab',
    title: 'Arquiteto de Macroestrutura: Pirâmide SCQA vs. Arco Ensaístico',
    propsSchema: structureArchitectLabPropsSchema,
    defaultProps: DEFAULT_STRUCTURE_ARCHITECT_PROPS,
    Component: StructureArchitectLab,
  };

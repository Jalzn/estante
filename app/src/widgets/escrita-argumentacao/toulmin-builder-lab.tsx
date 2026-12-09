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
  useSyncedProps,
} from '../_shared';
import type { WidgetDefinition } from '../types';

export const TOULMIN_PRESET_IDS = [
  'trabalho-remoto',
  'ia-ensino',
  'faixa-onibus',
  'salario-minimo',
] as const;

export type ToulminPresetId = (typeof TOULMIN_PRESET_IDS)[number];

export const TOULMIN_STRESS_TEST_IDS = [
  'none',
  'atacar-garantia',
  'enfraquecer-dado',
  'ativar-excecao',
] as const;

export type ToulminStressTestId = (typeof TOULMIN_STRESS_TEST_IDS)[number];

export const TOULMIN_COMPONENT_IDS = [
  'data',
  'qualifier',
  'claim',
  'warrant',
  'backing',
  'rebuttal',
] as const;

export type ToulminComponentId = (typeof TOULMIN_COMPONENT_IDS)[number];

export type ToulminNodeStatus = 'intact' | 'broken' | 'strained' | 'triggered';

export const toulminBuilderLabPropsSchema = z
  .object({
    preset: z.enum(TOULMIN_PRESET_IDS).default('trabalho-remoto'),
    stressTest: z.enum(TOULMIN_STRESS_TEST_IDS).default('none'),
  })
  .strict();

export type ToulminBuilderLabProps = z.infer<typeof toulminBuilderLabPropsSchema>;

export interface ToulminBuilderLabState {
  preset: ToulminPresetId;
  stressTest: ToulminStressTestId;
}

export const DEFAULT_TOULMIN_BUILDER_PROPS: ToulminBuilderLabProps = {
  preset: 'trabalho-remoto',
  stressTest: 'none',
};

export interface ToulminComponentMeta {
  id: ToulminComponentId;
  code: 'D' | 'Q' | 'C' | 'W' | 'B' | 'R';
  stepNumber: '1' | '2' | '3' | '4' | '5' | '6';
  label: string;
  shortLabel: string;
  englishTerm: string;
  question: string;
  roleSummary: string;
  baseColor: string;
}

export const TOULMIN_COMPONENT_META: Record<ToulminComponentId, ToulminComponentMeta> = {
  data: {
    id: 'data',
    code: 'D',
    stepNumber: '1',
    label: 'Evidência (Dados)',
    shortLabel: 'Evidência',
    englishTerm: 'Data',
    question: 'Em quais fatos ou medições você se apoia?',
    roleSummary: 'Fatos observáveis, séries empíricas ou casos verificáveis que ancoram o raciocínio.',
    baseColor: CHART_COLORS[0],
  },
  qualifier: {
    id: 'qualifier',
    code: 'Q',
    stepNumber: '2',
    label: 'Qualificador',
    shortLabel: 'Qualificador',
    englishTerm: 'Qualifier',
    question: 'Com que grau de força e escopo a tese vale?',
    roleSummary: 'Delimita explicitamente o alcance e o grau de certeza, evitando absolutos indefensáveis.',
    baseColor: CHART_COLORS[4],
  },
  claim: {
    id: 'claim',
    code: 'C',
    stepNumber: '3',
    label: 'Tese (Afirmação)',
    shortLabel: 'Tese',
    englishTerm: 'Claim',
    question: 'O que exatamente o texto pede que o leitor aceite?',
    roleSummary: 'Proposição específica, discutível e verificável que o argumento busca sustentar.',
    baseColor: CHART_COLORS[2],
  },
  warrant: {
    id: 'warrant',
    code: 'W',
    stepNumber: '4',
    label: 'Garantia Implícita',
    shortLabel: 'Garantia',
    englishTerm: 'Warrant',
    question: 'Por que essa evidência autoriza saltar até essa tese?',
    roleSummary: 'Ponte inferencial — muitas vezes tácita — que legitima a passagem dos dados à afirmação.',
    baseColor: CHART_COLORS[1],
  },
  backing: {
    id: 'backing',
    code: 'B',
    stepNumber: '5',
    label: 'Sustento',
    shortLabel: 'Sustento',
    englishTerm: 'Backing',
    question: 'O que legitima a própria garantia quando contestada?',
    roleSummary: 'Lastro empírico, teórico ou institucional que dá credibilidade à regra da garantia.',
    baseColor: CHART_COLORS[5],
  },
  rebuttal: {
    id: 'rebuttal',
    code: 'R',
    stepNumber: '6',
    label: 'Condição de Exceção (Refutação)',
    shortLabel: 'Exceção',
    englishTerm: 'Rebuttal',
    question: 'Em qual cenário concreto a tese deixa de valer?',
    roleSummary: 'Fronteira honesta onde a conclusão precisa ser suspensa, adaptada ou restringida.',
    baseColor: CHART_COLORS[3],
  },
};

export interface ToulminStressTestMeta {
  id: ToulminStressTestId;
  label: string;
  shortHint: string;
  primaryTarget: ToulminComponentId | null;
}

export const TOULMIN_STRESS_TESTS: readonly ToulminStressTestMeta[] = [
  {
    id: 'none',
    label: 'Argumento íntegro',
    shortHint: 'Todos os seis elos articulados: evidência, ponte inferencial e limites explícitos',
    primaryTarget: null,
  },
  {
    id: 'atacar-garantia',
    label: 'Atacar a garantia',
    shortHint: 'O leitor aceita o dado, mas contesta o salto lógico até a tese',
    primaryTarget: 'warrant',
  },
  {
    id: 'enfraquecer-dado',
    label: 'Enfraquecer a evidência',
    shortHint: 'O leitor questiona a qualidade, a atualidade ou o viés da base empírica',
    primaryTarget: 'data',
  },
  {
    id: 'ativar-excecao',
    label: 'Ativar exceção (refutação)',
    shortHint: 'Um caso-limite real aciona a refutação e exige calibrar o qualificador',
    primaryTarget: 'rebuttal',
  },
] as const;

export interface ToulminComponentContent {
  fullText: string;
  svgLines: readonly [string, string];
}

export interface ToulminStressScenario {
  objectionTitle: string;
  skepticObjection: string;
  diagnosis: string;
  repairStrategy: string;
  repairSteps: readonly [string, string, string];
  repairedFormulation: string;
}

export interface ToulminPresetDefinition extends LabPresetItem {
  id: ToulminPresetId;
  label: string;
  title: string;
  dossierContext: string;
  integratedProse: string;
  components: Record<ToulminComponentId, ToulminComponentContent>;
  stressScenarios: Record<Exclude<ToulminStressTestId, 'none'>, ToulminStressScenario>;
}

export const TOULMIN_PRESETS: readonly ToulminPresetDefinition[] = [
  {
    id: 'trabalho-remoto',
    label: 'Trabalho Remoto Híbrido',
    title: 'Dossiê 1 — Memorando de engenharia sobre regime híbrido vs. retorno presencial integral',
    dossierContext: 'Dossiê 1 · Memorando de engenharia sobre política de trabalho remoto',
    integratedProse:
      'Na maioria das equipes de engenharia com processos documentados, a empresa deve adotar o regime híbrido com dois dias presenciais fixos, pois times nesse modelo reduziram em 19% os incidentes críticos sem perder ritmo de entrega — preservando blocos de foco profundo com alinhamento síncrono —, salvo em fases de integração intensiva de juniores ou crises operacionais.',
    components: {
      data: {
        fullText:
          'Equipes de produto que passaram a trabalhar 3 dias remotos e 2 presenciais fixos reduziram em 19% os incidentes críticos em produção e mantiveram o ritmo de entregas por dois trimestres.',
        svgLines: ['−19% incidentes em', 'regime 3 rem. / 2 pres.'],
      },
      qualifier: {
        fullText: 'Na maioria das equipes de engenharia com processos documentados,',
        svgLines: ['Na maioria das', 'equipes maduras'],
      },
      claim: {
        fullText:
          'a empresa deve adotar o modelo híbrido com dois dias presenciais sincronizados em vez do retorno presencial integral.',
        svgLines: ['Adotar modelo híbrido', '(2 dias síncronos)'],
      },
      warrant: {
        fullText:
          'Políticas de trabalho que preservam blocos longos de foco técnico reduzem erros de revisão de código sem comprometer a coordenação entre times.',
        svgLines: ['Blocos de foco reduzem erros sem', 'destruir a coordenação síncrona'],
      },
      backing: {
        fullText:
          'Pesquisas empíricas em engenharia de software mostram que interrupções em escritórios abertos elevam o retrabalho, enquanto rituais concentrados em dois dias cobrem o alinhamento de arquitetura.',
        svgLines: ['Estudos de engenharia: menos', 'interrupção e rituais concentrados'],
      },
      rebuttal: {
        fullText:
          'salvo em equipes recém-formadas com alta proporção de juniores em integração inicial ou durante crises operacionais que exijam sala de guerra física.',
        svgLines: ['Salvo integração de juniores', 'ou crise operacional aguda'],
      },
    },
    stressScenarios: {
      'atacar-garantia': {
        objectionTitle: 'Objeção contra a ponte inferencial (Garantia)',
        skepticObjection:
          '“Aceito que os incidentes caíram 19% nesses dois trimestres, mas isso não prova que dois dias presenciais bastem para a coordenação de longo prazo: ganhos imediatos de foco podem mascarar perda gradual de mentoria e de alinhamento entre áreas.”',
        diagnosis:
          'O leitor aceitou a Evidência (D) como verdadeira, mas rompeu a Garantia Implícita (W). Enquanto o autor não defender que rituais concentrados preservam a coordenação duradoura, o Sustento (B) fica insuficiente e a Tese (C) perde conexão com os dados.',
        repairStrategy: 'Explicitar a garantia e reforçar o sustento sobre coordenação',
        repairSteps: [
          'Explicitar a Garantia de que coordenação eficaz depende de rituais síncronos planejados, não de presença passiva.',
          'Adicionar Sustento (B) com métricas de mentoria, tempo de revisão cruzada e dependências entre áreas.',
          'Amarrar o Qualificador à existência de rituais de arquitetura nos dois dias presenciais.',
        ],
        repairedFormulation:
          '“Em equipes que concentram mentoria e revisões de arquitetura nos dois dias presenciais, o modelo híbrido reduz incidentes sem degradar o alinhamento entre áreas — como confirmam as taxas estáveis de revisão cruzada no semestre.”',
      },
      'enfraquecer-dado': {
        objectionTitle: 'Objeção contra a base empírica (Evidência)',
        skepticObjection:
          '“Esses dois trimestres coincidiram com a implantação de testes automatizados e o congelamento de grandes lançamentos; a queda de 19% nos incidentes pode decorrer da automação, e não do trabalho híbrido.”',
        diagnosis:
          'A Garantia (W) sobre foco técnico continua plausível em tese, mas a Evidência (D) cede por variável de confusão. Sem isolar o efeito da automação, o Qualificador (Q) fica superestimado e a Tese (C) perde lastro empírico.',
        repairStrategy: 'Substituir dado confundido por comparação controlada e recalibrar o qualificador',
        repairSteps: [
          'Comparar equipes híbridas e presenciais submetidas à mesma suíte de testes automatizados.',
          'Incluir indicadores diretos de foco (horas contínuas sem reuniões) além da taxa de incidentes.',
          'Reduzir o Qualificador para “evidências preliminares indicam” até concluir o piloto controlado.',
        ],
        repairedFormulation:
          '“Os dados preliminares sugerem ganho de qualidade no regime híbrido; para isolar o efeito dos testes automatizados, propomos um piloto controlado de um trimestre comparando equipes equivalentes.”',
      },
      'ativar-excecao': {
        objectionTitle: 'Caso real aciona a Condição de Exceção (Refutação)',
        skepticObjection:
          '“Nossa área de plataforma acabou de contratar oito desenvolvedores juniores sem familiaridade com a base de código; deixá-los remotos três dias por semana trava o aprendizado prático e sobrecarrega os seniores.”',
        diagnosis:
          'Evidência (D), Garantia (W) e Sustento (B) permanecem válidos para o regime geral, mas a Condição de Exceção (R) foi ativada. O argumento não desaba: ele exige restringir o Qualificador (Q) e incorporar a exceção na própria Tese (C).',
        repairStrategy: 'Estreitar o qualificador e incorporar cláusula explícita de integração',
        repairSteps: [
          'Reconhecer abertamente que integração intensiva de juniores sai do regime padrão.',
          'Restringir o Qualificador a equipes estáveis com processos já assimilados.',
          'Incorporar regra operacional temporária para ciclos de contratação de juniores.',
        ],
        repairedFormulation:
          '“Para equipes consolidadas, adotaremos dois dias presenciais fixos; times em ciclo de integração de juniores operarão com três a quatro dias presenciais nos primeiros 60 dias.”',
      },
    },
  },
  {
    id: 'ia-ensino',
    label: 'IA em Sala de Aula',
    title: 'Dossiê 2 — Artigo argumentativo sobre detectores de Inteligência Artificial (IA) e avaliação de escrita',
    dossierContext: 'Dossiê 2 · Artigo explicativo sobre uso de IA em salas de aula',
    integratedProse:
      'Na avaliação de disciplinas de leitura e escrita, as universidades devem substituir detectores automáticos de Inteligência Artificial (IA) por avaliações de processo com rascunhos comentados e breves defesas orais, pois os detectores geram falsos positivos injustos e métodos de processo observam o raciocínio real — salvo em turmas massivas sem estrutura de monitoria.',
    components: {
      data: {
        fullText:
          'Auditorias independentes mostram que detectores automáticos de Inteligência Artificial (IA) produzem altas taxas de falsos positivos contra estudantes não nativos e falham diante de pequenas edições manuais.',
        svgLines: ['Detectores de IA geram', 'falsos positivos frequentes'],
      },
      qualifier: {
        fullText: 'Na avaliação de disciplinas de leitura e escrita,',
        svgLines: ['Em disciplinas de', 'leitura e escrita'],
      },
      claim: {
        fullText:
          'as universidades devem substituir detectores automáticos de IA por avaliações de processo com rascunhos comentados e breves defesas orais.',
        svgLines: ['Trocar detectores por', 'rascunhos e defesa oral'],
      },
      warrant: {
        fullText:
          'Um instrumento avaliativo com taxa elevada de erro injusto mina a confiança pedagógica e deve ceder lugar a métodos que observem diretamente o raciocínio do estudante.',
        svgLines: ['Erro injusto mina confiança;', 'avaliar processo verifica autoria'],
      },
      backing: {
        fullText:
          'Princípios consolidados de avaliação formativa e diretrizes de integridade acadêmica exigem prova auditável de autoria e desaconselham sanções baseadas em classificadores probabilísticos opacos.',
        svgLines: ['Diretrizes de avaliação formativa', 'e integridade acadêmica auditável'],
      },
      rebuttal: {
        fullText:
          'a menos que a turma seja numerosa demais para defesas orais individuais sem monitoria ou suporte docente dedicado.',
        svgLines: ['Salvo turmas massivas sem', 'monitoria ou suporte'],
      },
    },
    stressScenarios: {
      'atacar-garantia': {
        objectionTitle: 'Objeção contra a ponte inferencial (Garantia)',
        skepticObjection:
          '“Mesmo com falsos positivos, detectores poderiam servir apenas como triagem inicial de baixo custo; abandonar a ferramenta não prova que rascunhos comentados e defesas curtas sejam mais eficazes contra fraude sofisticada.”',
        diagnosis:
          'As auditorias sobre falsos positivos (D) não são negadas, mas o leitor ataca a Garantia (W): questiona se o defeito do detector realmente obriga a migrar para avaliação de processo em vez de usá-lo como filtro preliminar.',
        repairStrategy: 'Defender por que a triagem enviesada falha e sustentar a eficácia do processo',
        repairSteps: [
          'Explicitar na Garantia que mesmo a “triagem” concentra suspeitas injustas em grupos específicos de alunos.',
          'Fortalecer o Sustento (B) mostrando como histórico de versões e perguntas curtas revelam domínio conceitual real.',
          'Alinhar a Tese ao duplo objetivo: verificação auditável e aprendizagem de escrita.',
        ],
        repairedFormulation:
          '“Mesmo restritos à triagem, detectores probabilísticos concentram acusações errôneas sobre alunos não nativos; por isso, avaliar rascunhos datados e uma arguição oral de três minutos entrega critério auditável e formativo.”',
      },
      'enfraquecer-dado': {
        objectionTitle: 'Objeção contra a base empírica (Evidência)',
        skepticObjection:
          '“As auditorias citadas avaliaram detectores antigos em ensaios curtos escritos em inglês; não há medição equivalente para versões atuais calibradas em português universitário.”',
        diagnosis:
          'O princípio ético da Garantia (W) segue sólido, mas a Evidência (D) perde aderência temporal e linguística. Sem medição no idioma-alvo, o Qualificador (Q) precisa recuar até haver validação empírica local.',
        repairStrategy: 'Ancorar o argumento em validação local em português e no limite estrutural da detecção',
        repairSteps: [
          'Realizar teste cego interno com redações autênticas em português antes de adotar qualquer detector.',
          'Somar à Evidência o limite estrutural conhecido: paráfrases simples derrubam a acurácia estatística.',
          'Recalibrar o Qualificador com cláusula condicional de auditoria prévia.',
        ],
        repairedFormulation:
          '“Enquanto não houver auditoria independente demonstrando taxa residual mínima de falso positivo em português acadêmico, nenhuma instituição deve usar detectores automáticos como base disciplinar.”',
      },
      'ativar-excecao': {
        objectionTitle: 'Caso real aciona a Condição de Exceção (Refutação)',
        skepticObjection:
          '“Numa disciplina obrigatória do primeiro semestre com 180 alunos e um único docente sem monitores, exigir rascunhos comentados e defesas orais individuais é operacionalmente impossível.”',
        diagnosis:
          'A crítica aos detectores (D) e o princípio formativo (W) permanecem íntegros, mas a Condição de Exceção (R) expõe um limite real de escala. O reparo preserva a proibição de detectores opacos e adapta a Tese para turmas grandes.',
        repairStrategy: 'Modular o qualificador por tamanho de turma e oferecer protocolo escalável',
        repairSteps: [
          'Reconhecer o teto operacional da defesa oral individual sem reabilitar detectores falhos.',
          'Delimitar no Qualificador a aplicação direta a turmas pequenas ou com equipe de monitoria.',
          'Acrescentar alternativa escalável para turmas massivas (escrita presencial + amostragem oral).',
        ],
        repairedFormulation:
          '“Em turmas de até 40 estudantes ou com monitoria, adota-se avaliação de processo com defesa oral; em turmas massivas, a alternativa viável combina redação presencial supervisionada e amostragem oral sorteada.”',
      },
    },
  },
  {
    id: 'faixa-onibus',
    label: 'Corredor de Ônibus',
    title: 'Dossiê 3 — Ensaio cívico sobre alocação do espaço viário e corredores exclusivos de ônibus',
    dossierContext: 'Dossiê 3 · Ensaio cívico sobre mobilidade urbana e espaço público',
    integratedProse:
      'Em avenidas arteriais saturadas com alta frequência de linhas, a prefeitura deve converter uma faixa de automóveis em corredor exclusivo de ônibus com fiscalização contínua, já que os ônibus transportam cerca de 65% dos passageiros em menos de 15% da via e o espaço público escasso deve priorizar o deslocamento humano — exceto em vias estreitas sem rota alternativa para serviços essenciais.',
    components: {
      data: {
        fullText:
          'Nos horários de pico nas avenidas arteriais, os ônibus ocupam menos de 15% do espaço viário, mas transportam cerca de 65% dos passageiros que cruzam o corredor.',
        svgLines: ['Ônibus: <15% da via', 'e ~65% dos passageiros'],
      },
      qualifier: {
        fullText: 'Em avenidas arteriais saturadas com alta frequência de linhas,',
        svgLines: ['Em arteriais saturadas', 'de alta frequência'],
      },
      claim: {
        fullText:
          'a prefeitura deve converter uma faixa de automóveis em corredor exclusivo de ônibus com fiscalização contínua.',
        svgLines: ['Converter 1 faixa em', 'corredor de ônibus'],
      },
      warrant: {
        fullText:
          'O espaço viário público escasso deve priorizar o modo de transporte que desloca mais pessoas por metro quadrado com menor custo coletivo de tempo.',
        svgLines: ['Via escassa deve priorizar quem', 'move mais pessoas por m²'],
      },
      backing: {
        fullText:
          'A engenharia de tráfego urbana demonstra que uma faixa exclusiva de ônibus move até cinco vezes mais pessoas por hora do que uma faixa de carros particulares e estabiliza o tempo de viagem.',
        svgLines: ['Engenharia de tráfego: até 5×', 'mais pessoas/hora por faixa'],
      },
      rebuttal: {
        fullText:
          'exceto em vias locais de pista única sem rota alternativa para serviços de emergência, carga essencial ou comércio de bairro.',
        svgLines: ['Salvo via estreita sem rota', 'de emergência ou carga'],
      },
    },
    stressScenarios: {
      'atacar-garantia': {
        objectionTitle: 'Objeção contra a ponte inferencial (Garantia)',
        skepticObjection:
          '“Não nego que o ônibus carregue 65% das pessoas na avenida, mas escolher apenas o critério de pessoas por metro quadrado ignora o custo econômico imposto a entregadores, técnicos de campo e motoristas sem opção coletiva.”',
        diagnosis:
          'O dado de ocupação (D) permanece incontestado, mas o leitor ataca a Garantia (W): disputa o critério normativo que transforma maior densidade de passageiros em prioridade automática de faixa.',
        repairStrategy: 'Explicitar o balanço agregado de tempo e o efeito de migração modal',
        repairSteps: [
          'Explicitar na Garantia que a economia agregada de tempo da maioria supera o custo marginal sobre o tráfego individual.',
          'Reforçar o Sustento (B) com dados de migração modal que aliviam faixas restantes para serviços essenciais.',
          'Distinguir deslocamento pendular individual de logística comercial e atendimento técnico.',
        ],
        repairedFormulation:
          '“Mesmo considerando a logística urbana, corredores rápidos reduzem o tempo total perdido na avenida e atraem parte dos motoristas para o ônibus — liberando espaço viário para entregas e serviços técnicos.”',
      },
      'enfraquecer-dado': {
        objectionTitle: 'Objeção contra a base empírica (Evidência)',
        skepticObjection:
          '“Essa taxa de 65% vem de uma contagem anterior à expansão do trabalho remoto e das motocicletas por aplicativo; hoje a participação dos ônibus nesse eixo específico pode ter caído bastante.”',
        diagnosis:
          'O princípio de prioridade coletiva (Garantia W) continua coerente, mas a Evidência (D) perde atualidade para a avenida em debate. Sem contagem atualizada, o escopo da Tese (C) fica vulnerável.',
        repairStrategy: 'Atualizar a evidência por faixa horária e calibrar a operação do corredor',
        repairSteps: [
          'Incorporar dados recentes de bilhetagem eletrônica e contagem volumétrica em dia útil típico.',
          'Separar o volume de passageiros entre horários de pico e horários de vale.',
          'Calibrar o Qualificador para operação em faixa horária de pico caso o vale tenha baixa demanda.',
        ],
        repairedFormulation:
          '“Segundo a bilhetagem do último trimestre, os ônibus mantêm maioria nítida nos horários de pico (6h–9h e 17h–20h); portanto, a faixa exclusiva deve vigorar integralmente nesses intervalos.”',
      },
      'ativar-excecao': {
        objectionTitle: 'Caso real aciona a Condição de Exceção (Refutação)',
        skepticObjection:
          '“No trecho central histórico da avenida existem apenas duas faixas por sentido e acesso direto a um pronto-socorro; bloquear uma faixa inteira ali trava ambulâncias e abastecimento hospitalar.”',
        diagnosis:
          'Evidência (D), Garantia (W) e Sustento (B) continuam válidos para o eixo arterial amplo, mas a Condição de Exceção (R) foi acionada nesse gargalo físico. O argumento sobrevive ao diferenciar o desenho viário por segmento.',
        repairStrategy: 'Incorporar a restrição geométrica no qualificador e adaptar o trecho crítico',
        repairSteps: [
          'Confirmar a exceção no gargalo histórico sem abandonar o corredor nos trechos largos.',
          'Restringir o Qualificador de faixa exclusiva integral a segmentos com três ou mais faixas por sentido.',
          'Definir faixa preferencial com passagem livre para emergência e janelas noturnas de carga no gargalo.',
        ],
        repairedFormulation:
          '“Nos trechos arteriais com três ou mais faixas por sentido, implanta-se corredor exclusivo integral; no segmento estreito junto ao hospital, adota-se faixa preferencial com livre circulação de ambulâncias.”',
      },
    },
  },
  {
    id: 'salario-minimo',
    label: 'Reajuste do Piso Salarial',
    title: 'Debate Econômico — Valorização gradual do piso salarial e seus limites empíricos',
    dossierContext: 'Caso complementar · Argumentação em políticas públicas e economia do trabalho',
    integratedProse:
      'Quando o reajuste é gradual e mantém o piso em patamar moderado frente ao salário mediano local, a política de valorização do piso salarial eleva a renda da base sem provocar desemprego expressivo no conjunto da economia, pois estudos regionais indicam efeito próximo de zero no emprego formal agregado graças à queda de rotatividade — exceto em choques bruscos ou regiões onde o piso descola da produtividade local.',
    components: {
      data: {
        fullText:
          'Séries econométricas de experiências regionais com aumentos graduais do piso salarial registraram ganho real de renda para trabalhadores de baixa remuneração com variação próxima de zero no emprego formal agregado.',
        svgLines: ['Reajustes graduais: mais', 'renda e emprego estável'],
      },
      qualifier: {
        fullText:
          'Quando o reajuste é gradual e mantém o piso em patamar moderado frente ao salário mediano local,',
        svgLines: ['Sob reajuste gradual', 'e patamar moderado'],
      },
      claim: {
        fullText:
          'a política de valorização do piso salarial eleva a renda da base sem provocar desemprego expressivo no conjunto da economia.',
        svgLines: ['Valorizar o piso eleva', 'renda sem forte desemprego'],
      },
      warrant: {
        fullText:
          'Em mercados de trabalho com fricções e poder de barganha desigual, aumentos moderados do piso são absorvidos por menor rotatividade, ganhos de produtividade e compressão de margens, em vez de demissões em massa.',
        svgLines: ['Mercados com fricções absorvem', 'reajustes via menor rotatividade'],
      },
      backing: {
        fullText:
          'Estudos comparativos de diferenças-em-diferenças em mercados locais e modelos de poder de monopsônio trabalhista documentam queda relevante de custos de reposição de pessoal após reajustes moderados.',
        svgLines: ['Estudos comparativos e modelos', 'de fricção e menor rotatividade'],
      },
      rebuttal: {
        fullText:
          'exceto quando o piso é fixado muito acima do salário mediano regional ou aplicado em choques bruscos sobre microempresas de margem estreita.',
        svgLines: ['Salvo choque brusco ou piso', 'muito acima da mediana local'],
      },
    },
    stressScenarios: {
      'atacar-garantia': {
        objectionTitle: 'Objeção contra a ponte inferencial (Garantia)',
        skepticObjection:
          '“Mesmo que o total de empregos não tenha caído nessas experiências, isso não prova que o ajuste ocorra sem perdas via menor rotatividade: em setores muito competitivos, o empregador pode cortar horas trabalhadas ou repassar custos aos preços.”',
        diagnosis:
          'Os resultados de emprego agregado (D) permanecem de pé, mas o cético rompe a Garantia (W) ao contestar o mecanismo de absorção. Sem explicitar onde o efeito de rotatividade domina e qual é o repasse de preços, a inferência perde rigor.',
        repairStrategy: 'Delimitar o mecanismo causal na garantia e ampliar o sustento empírico',
        repairSteps: [
          'Explicitar na Garantia que a absorção via menor rotatividade predomina em setores de alta troca de pessoal.',
          'Reforçar o Sustento (B) com medições de horas trabalhadas e repasse de preços ao consumidor.',
          'Qualificar a Tese reconhecendo ajustes moderados de preços em serviços intensivos em mão de obra.',
        ],
        repairedFormulation:
          '“Em setores com alta rotatividade, parte relevante do reajuste é compensada por menor custo de reposição; ainda que ocorra leve repasse de preços em serviços locais, o ganho líquido de renda real da base se mantém positivo.”',
      },
      'enfraquecer-dado': {
        objectionTitle: 'Objeção contra a base empírica (Evidência)',
        skepticObjection:
          '“As séries econométricas citadas analisaram economias com baixa informalidade; num mercado onde quase 40% dos ocupados são informais, o impacto sobre pequenos empregadores pode migrar empregos para a informalidade.”',
        diagnosis:
          'O mecanismo teórico da Garantia (W) continua consistente em abstrato, mas a Evidência (D) sofre perda de validade externa. Sem dados que capturem o setor informal, a Tese (C) extrapola além da base observada.',
        repairStrategy: 'Trocar séries externas por evidência nacional cobrindo formalidade e informalidade',
        repairSteps: [
          'Apresentar séries nacionais de emprego formal e informal desagregadas por porte de empresa.',
          'Avaliar explicitamente transições de vínculos formais para a informalidade após reajustes anteriores.',
          'Recuar o Qualificador até validar o efeito líquido sobre a ocupação total no país.',
        ],
        repairedFormulation:
          '“Para sustentar o ritmo de reajuste no contexto brasileiro, a evidência precisa combinar séries nacionais de emprego formal e informal, verificando se pequenas empresas conseguem absorver o custo sem perder formalização.”',
      },
      'ativar-excecao': {
        objectionTitle: 'Caso real aciona a Condição de Exceção (Refutação)',
        skepticObjection:
          '“Em municípios de baixa produtividade, o piso nacional já ultrapassa 80% do salário mediano local; um aumento real acelerado ali aciona exatamente a exceção de margem estreita em microempresas.”',
        diagnosis:
          'A Evidência (D) e a Garantia (W) seguem válidas para regiões onde o piso guarda relação moderada com a mediana, mas a Condição de Exceção (R) foi acionada nos municípios menos produtivos. O reparo exige calibrar o Qualificador (Q) e diferenciar a política.',
        repairStrategy: 'Vincular o qualificador à razão piso/mediana e prever tratamento regional',
        repairSteps: [
          'Reconhecer a heterogeneidade regional sem invalidar o argumento nas economias locais mais produtivas.',
          'Atrelar o Qualificador explicitamente à razão entre piso e salário mediano regional.',
          'Incorporar na Tese regras graduais ou compensações focalizadas para microempresas em áreas de baixa produtividade.',
        ],
        repairedFormulation:
          '“A valorização real contínua do piso é sustentável nas regiões onde permanece moderado frente à mediana salarial; nos municípios de baixa produtividade, recomenda-se trajetória mais gradual aliada a desoneração focalizada para microempresas.”',
      },
    },
  },
] as const;

export interface ToulminKpiItem {
  value: string;
  sublabel: string;
  tone: KpiTone;
}

export interface ToulminEvaluation {
  presetDef: ToulminPresetDefinition;
  stressMeta: ToulminStressTestMeta;
  activeScenario: ToulminStressScenario | null;
  componentStatuses: Record<ToulminComponentId, ToulminNodeStatus>;
  primaryTarget: ToulminComponentId | null;
  affectedComponents: readonly ToulminComponentId[];
  intactComponents: readonly ToulminComponentId[];
  intactCount: number;
  kpis: {
    solidity: ToulminKpiItem;
    tensionLink: ToulminKpiItem;
    claimScope: ToulminKpiItem;
  };
  regime: {
    tone: RegimeTone;
    tag: string;
    text: string;
    meta: string;
  };
}

export function getToulminPreset(presetId: ToulminPresetId): ToulminPresetDefinition {
  return TOULMIN_PRESETS.find((item) => item.id === presetId) ?? TOULMIN_PRESETS[0];
}

export function getStressTestMeta(
  stressTestId: ToulminStressTestId,
): ToulminStressTestMeta {
  return (
    TOULMIN_STRESS_TESTS.find((item) => item.id === stressTestId) ??
    TOULMIN_STRESS_TESTS[0]
  );
}

export function resolveInitialState(
  props: Partial<ToulminBuilderLabProps>,
): ToulminBuilderLabState {
  return {
    preset: props.preset ?? DEFAULT_TOULMIN_BUILDER_PROPS.preset,
    stressTest: props.stressTest ?? DEFAULT_TOULMIN_BUILDER_PROPS.stressTest,
  };
}

export function computeComponentStatuses(
  stressTest: ToulminStressTestId,
): Record<ToulminComponentId, ToulminNodeStatus> {
  if (stressTest === 'atacar-garantia') {
    return {
      data: 'intact',
      qualifier: 'intact',
      claim: 'strained',
      warrant: 'broken',
      backing: 'strained',
      rebuttal: 'intact',
    };
  }

  if (stressTest === 'enfraquecer-dado') {
    return {
      data: 'broken',
      qualifier: 'strained',
      claim: 'strained',
      warrant: 'intact',
      backing: 'intact',
      rebuttal: 'intact',
    };
  }

  if (stressTest === 'ativar-excecao') {
    return {
      data: 'intact',
      qualifier: 'strained',
      claim: 'strained',
      warrant: 'intact',
      backing: 'intact',
      rebuttal: 'triggered',
    };
  }

  return {
    data: 'intact',
    qualifier: 'intact',
    claim: 'intact',
    warrant: 'intact',
    backing: 'intact',
    rebuttal: 'intact',
  };
}

export function evaluateToulminState(state: ToulminBuilderLabState): ToulminEvaluation {
  const presetDef = getToulminPreset(state.preset);
  const stressMeta = getStressTestMeta(state.stressTest);
  const componentStatuses = computeComponentStatuses(state.stressTest);
  const activeScenario =
    state.stressTest === 'none' ? null : presetDef.stressScenarios[state.stressTest];

  const affectedComponents = TOULMIN_COMPONENT_IDS.filter(
    (id) => componentStatuses[id] !== 'intact',
  );
  const intactComponents = TOULMIN_COMPONENT_IDS.filter(
    (id) => componentStatuses[id] === 'intact',
  );
  const intactCount = intactComponents.length;

  if (state.stressTest === 'atacar-garantia') {
    return {
      presetDef,
      stressMeta,
      activeScenario,
      componentStatuses,
      primaryTarget: 'warrant',
      affectedComponents,
      intactComponents,
      intactCount,
      kpis: {
        solidity: {
          value: 'Rompida',
          sublabel: `${intactCount}/6 elos íntegros`,
          tone: 'danger',
        },
        tensionLink: {
          value: 'Garantia (W)',
          sublabel: 'salto lógico contestado',
          tone: 'danger',
        },
        claimScope: {
          value: 'Sem ponte',
          sublabel: 'tese solta do dado',
          tone: 'warn',
        },
      },
      regime: {
        tone: 'danger',
        tag: 'Garantia rompida · Salto lógico',
        text: 'Mesmo com a Evidência (D) aceita, atacar a Garantia Implícita (W) desconecta o tabuleiro da ponte. Empilhar mais dados não resolve: é preciso explicitar a garantia e reforçar o Sustento (B).',
        meta: 'Alvo: Garantia (W) · Efeito: Sustento + Tese',
      },
    };
  }

  if (state.stressTest === 'enfraquecer-dado') {
    return {
      presetDef,
      stressMeta,
      activeScenario,
      componentStatuses,
      primaryTarget: 'data',
      affectedComponents,
      intactComponents,
      intactCount,
      kpis: {
        solidity: {
          value: 'Fragilizada',
          sublabel: `${intactCount}/6 elos íntegros`,
          tone: 'warn',
        },
        tensionLink: {
          value: 'Evidência (D)',
          sublabel: 'base empírica sob dúvida',
          tone: 'warn',
        },
        claimScope: {
          value: 'Sem lastro',
          sublabel: 'exige qualificador cauteloso',
          tone: 'warn',
        },
      },
      regime: {
        tone: 'warn',
        tag: 'Evidência enfraquecida · Base sob suspeita',
        text: 'A regra da Garantia (W) continua plausível em abstrato, mas o pilar empírico (D) cedeu por viés ou confusão. O reparo exige dados mais rigorosos e recuo imediato do Qualificador (Q).',
        meta: 'Alvo: Evidência (D) · Efeito: Qualificador + Tese',
      },
    };
  }

  if (state.stressTest === 'ativar-excecao') {
    return {
      presetDef,
      stressMeta,
      activeScenario,
      componentStatuses,
      primaryTarget: 'rebuttal',
      affectedComponents,
      intactComponents,
      intactCount,
      kpis: {
        solidity: {
          value: 'Condicional',
          sublabel: `${intactCount}/6 elos no núcleo`,
          tone: 'info',
        },
        tensionLink: {
          value: 'Exceção (R)',
          sublabel: 'caso-limite acionado',
          tone: 'info',
        },
        claimScope: {
          value: 'Restringido',
          sublabel: 'ajustar qualificador',
          tone: 'info',
        },
      },
      regime: {
        tone: 'info',
        tag: 'Exceção ativada · Fronteira da tese',
        text: 'Diferente do ataque à garantia, ativar uma Refutação (R) não derruba Evidência (D) nem Garantia (W) no caso geral: ela obriga a estreitar o Qualificador (Q) e incorporar a condição de exceção na Tese (C).',
        meta: 'Alvo: Exceção (R) · Reparo: calibrar Qualificador',
      },
    };
  }

  return {
    presetDef,
    stressMeta,
    activeScenario: null,
    componentStatuses,
    primaryTarget: null,
    affectedComponents,
    intactComponents,
    intactCount,
    kpis: {
      solidity: {
        value: 'Sólida (6/6)',
        sublabel: 'todos os elos sustentados',
        tone: 'ok',
      },
      tensionLink: {
        value: 'Nenhum',
        sublabel: 'ponte sem fraturas',
        tone: 'ok',
      },
      claimScope: {
        value: 'Delimitado',
        sublabel: 'qualificador e exceção ativos',
        tone: 'accent',
      },
    },
    regime: {
      tone: 'ok',
      tag: 'Arquitetura íntegra · 6 elos articulados',
      text: 'A Evidência (D) ancora a Tese (C) por meio de uma Garantia (W) com Sustento (B), enquanto o Qualificador (Q) e a Exceção (R) impedem exageros. Acione um teste de estresse acima para ver qual elo cede primeiro.',
      meta: '6 / 6 componentes íntegros',
    },
  };
}

interface StatusVisualStyle {
  badgeText: string;
  symbol: string;
  strokeColor: string;
  softBg: string;
  dashArray?: string;
  borderStyle: 'solid' | 'dashed' | 'dotted';
}

function getStatusVisualStyle(
  status: ToulminNodeStatus,
  baseColor: string,
): StatusVisualStyle {
  if (status === 'broken') {
    return {
      badgeText: '✕ CEDEU',
      symbol: '✕',
      strokeColor: SVG_TOKENS.danger,
      softBg: SVG_TOKENS.dangerSoft,
      dashArray: '6 3',
      borderStyle: 'dashed',
    };
  }

  if (status === 'triggered') {
    return {
      badgeText: '⊘ ATIVADA',
      symbol: '⊘',
      strokeColor: SVG_TOKENS.info,
      softBg: SVG_TOKENS.infoSoft,
      dashArray: '8 3 2 3',
      borderStyle: 'dashed',
    };
  }

  if (status === 'strained') {
    return {
      badgeText: '! TENSÃO',
      symbol: '!',
      strokeColor: SVG_TOKENS.warn,
      softBg: SVG_TOKENS.warnSoft,
      dashArray: '3 3',
      borderStyle: 'dotted',
    };
  }

  return {
    badgeText: '✓ ÍNTEGRO',
    symbol: '✓',
    strokeColor: baseColor,
    softBg: SVG_TOKENS.paper,
    dashArray: undefined,
    borderStyle: 'solid',
  };
}

interface ToulminDiagramSvgProps {
  evaluation: ToulminEvaluation;
  selectedComponent: ToulminComponentId;
  onSelectComponent: (componentId: ToulminComponentId) => void;
}

interface NodeBoxLayout {
  id: ToulminComponentId;
  x: number;
  y: number;
  w: number;
  h: number;
}

const NODE_LAYOUTS: readonly NodeBoxLayout[] = [
  { id: 'data', x: 12, y: 18, w: 148, h: 70 },
  { id: 'qualifier', x: 214, y: 22, w: 112, h: 62 },
  { id: 'claim', x: 362, y: 18, w: 166, h: 70 },
  { id: 'warrant', x: 58, y: 124, w: 256, h: 70 },
  { id: 'rebuttal', x: 334, y: 124, w: 194, h: 70 },
  { id: 'backing', x: 58, y: 230, w: 256, h: 70 },
] as const;

function ToulminDiagramSvg({
  evaluation,
  selectedComponent,
  onSelectComponent,
}: ToulminDiagramSvgProps): JSX.Element {
  const width = 540;
  const height = 314;

  const { componentStatuses, presetDef, stressMeta } = evaluation;

  const warrantBroken = componentStatuses.warrant === 'broken';
  const dataBroken = componentStatuses.data === 'broken';
  const rebuttalTriggered = componentStatuses.rebuttal === 'triggered';

  const mainBridgeColor = warrantBroken
    ? SVG_TOKENS.danger
    : dataBroken
      ? SVG_TOKENS.warn
      : SVG_TOKENS.ok;
  const warrantLinkColor = warrantBroken ? SVG_TOKENS.danger : CHART_COLORS[1];
  const backingLinkColor =
    componentStatuses.backing === 'strained' ? SVG_TOKENS.warn : CHART_COLORS[5];
  const rebuttalLinkColor = rebuttalTriggered ? SVG_TOKENS.info : CHART_COLORS[3];

  const handleNodeKeyDown = (
    event: KeyboardEvent<SVGGElement>,
    componentId: ToulminComponentId,
  ): void => {
    if (event.key === 'Enter' || event.key === ' ') {
      event.preventDefault();
      onSelectComponent(componentId);
    }
  };

  return (
    <svg
      viewBox={`0 0 ${width} ${height}`}
      className="wlab-viz-svg"
      role="img"
      aria-label={`Diagrama estrutural de Toulmin para ${presetDef.label} no cenário ${stressMeta.label}`}
    >
      <defs>
        <marker
          id="toulmin-arrow-bridge"
          viewBox="0 0 10 10"
          refX="8"
          refY="5"
          markerWidth="6"
          markerHeight="6"
          orient="auto"
        >
          <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill={mainBridgeColor} />
        </marker>
        <marker
          id="toulmin-arrow-warrant"
          viewBox="0 0 10 10"
          refX="8"
          refY="5"
          markerWidth="6"
          markerHeight="6"
          orient="auto"
        >
          <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill={warrantLinkColor} />
        </marker>
        <marker
          id="toulmin-arrow-backing"
          viewBox="0 0 10 10"
          refX="8"
          refY="5"
          markerWidth="6"
          markerHeight="6"
          orient="auto"
        >
          <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill={backingLinkColor} />
        </marker>
        <marker
          id="toulmin-arrow-rebuttal"
          viewBox="0 0 10 10"
          refX="8"
          refY="5"
          markerWidth="6"
          markerHeight="6"
          orient="auto"
        >
          <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill={rebuttalLinkColor} />
        </marker>
      </defs>

      {/* Seta principal D -> Q (ponte inferencial) */}
      <line
        x1={160}
        y1={53}
        x2={210}
        y2={53}
        stroke={mainBridgeColor}
        strokeWidth={warrantBroken || dataBroken ? 2.4 : 2.1}
        strokeDasharray={warrantBroken || dataBroken ? '5 3' : undefined}
        markerEnd="url(#toulmin-arrow-bridge)"
      />

      {/* Seta Q -> C */}
      <line
        x1={326}
        y1={53}
        x2={358}
        y2={53}
        stroke={
          componentStatuses.claim === 'strained'
            ? rebuttalTriggered
              ? SVG_TOKENS.info
              : SVG_TOKENS.warn
            : SVG_TOKENS.ok
        }
        strokeWidth={2.1}
        strokeDasharray={componentStatuses.claim === 'strained' ? '4 3' : undefined}
        markerEnd="url(#toulmin-arrow-bridge)"
      />

      {/* Pilar da Garantia (W) -> eixo da ponte D -> Q */}
      <line
        x1={186}
        y1={124}
        x2={186}
        y2={57}
        stroke={warrantLinkColor}
        strokeWidth={warrantBroken ? 2.4 : 2}
        strokeDasharray={warrantBroken ? '5 3' : undefined}
        markerEnd="url(#toulmin-arrow-warrant)"
      />
      <text
        x={178}
        y={107}
        textAnchor="end"
        fill={warrantBroken ? SVG_TOKENS.danger : SVG_TOKENS.muted}
        fontSize={10}
        fontWeight={700}
        fontFamily={SVG_TOKENS.fontMono}
      >
        {warrantBroken ? '✕ ponte rompida' : 'já que'}
      </text>

      {/* Marcação explícita de ruptura na junção quando Garantia cede */}
      {warrantBroken && (
        <g aria-hidden="true">
          <circle
            cx={186}
            cy={53}
            r={9}
            fill={SVG_TOKENS.dangerSoft}
            stroke={SVG_TOKENS.danger}
            strokeWidth={1.8}
          />
          <text
            x={186}
            y={56.5}
            textAnchor="middle"
            fill={SVG_TOKENS.danger}
            fontSize={11}
            fontWeight={700}
            fontFamily={SVG_TOKENS.fontMono}
          >
            ✕
          </text>
        </g>
      )}

      {/* Seta Sustento (B) -> Garantia (W) */}
      <line
        x1={186}
        y1={230}
        x2={186}
        y2={198}
        stroke={backingLinkColor}
        strokeWidth={1.9}
        strokeDasharray={componentStatuses.backing === 'strained' ? '4 3' : undefined}
        markerEnd="url(#toulmin-arrow-backing)"
      />
      <text
        x={195}
        y={217}
        textAnchor="start"
        fill={
          componentStatuses.backing === 'strained'
            ? SVG_TOKENS.warn
            : SVG_TOKENS.muted
        }
        fontSize={10}
        fontWeight={600}
        fontFamily={SVG_TOKENS.fontMono}
      >
        com base em
      </text>

      {/* Seta Exceção/Refutação (R) -> Qualificador (Q) */}
      <path
        d="M 431 124 L 431 104 L 270 104 L 270 88"
        fill="none"
        stroke={rebuttalLinkColor}
        strokeWidth={rebuttalTriggered ? 2.4 : 1.7}
        strokeDasharray={rebuttalTriggered ? '7 3' : '4 3'}
        strokeLinejoin="round"
        markerEnd="url(#toulmin-arrow-rebuttal)"
      />
      <rect
        x={306}
        y={94}
        width={96}
        height={18}
        rx={9}
        fill={rebuttalTriggered ? SVG_TOKENS.infoSoft : SVG_TOKENS.paper}
        stroke={rebuttalLinkColor}
        strokeWidth={1.2}
      />
      <text
        x={354}
        y={106.5}
        textAnchor="middle"
        fill={rebuttalLinkColor}
        fontSize={10}
        fontWeight={700}
        fontFamily={SVG_TOKENS.fontMono}
      >
        {rebuttalTriggered ? '⊘ exceção ativa' : 'a menos que'}
      </text>

      {/* Os 6 nós interativos do modelo de Toulmin */}
      {NODE_LAYOUTS.map((layout) => {
        const meta = TOULMIN_COMPONENT_META[layout.id];
        const content = presetDef.components[layout.id];
        const status = componentStatuses[layout.id];
        const visual = getStatusVisualStyle(status, meta.baseColor);
        const isSelected = selectedComponent === layout.id;
        const isPrimary = evaluation.primaryTarget === layout.id;

        const strokeWidth = isPrimary ? 2.4 : isSelected ? 2.1 : 1.5;
        const fillBg =
          status === 'intact'
            ? isSelected
              ? SVG_TOKENS.accentSoft
              : SVG_TOKENS.paper
            : visual.softBg;

        return (
          <g
            key={layout.id}
            role="button"
            tabIndex={0}
            aria-pressed={isSelected}
            aria-label={`${meta.label} (${meta.code}): ${visual.badgeText}. ${content.fullText}`}
            onClick={() => onSelectComponent(layout.id)}
            onKeyDown={(event) => handleNodeKeyDown(event, layout.id)}
            style={{ cursor: 'pointer' }}
          >
            {/* Anel discreto de seleção */}
            {isSelected && (
              <rect
                x={layout.x - 3}
                y={layout.y - 3}
                width={layout.w + 6}
                height={layout.h + 6}
                rx={9}
                fill="none"
                stroke={SVG_TOKENS.accent}
                strokeWidth={1.5}
              />
            )}

            {/* Corpo do nó */}
            <rect
              x={layout.x}
              y={layout.y}
              width={layout.w}
              height={layout.h}
              rx={7}
              fill={fillBg}
              stroke={visual.strokeColor}
              strokeWidth={strokeWidth}
              strokeDasharray={visual.dashArray}
            />

            {/* Faixa superior: código + nome + badge de estado (codificação redundante) */}
            <rect
              x={layout.x + 8}
              y={layout.y + 8}
              width={18}
              height={16}
              rx={4}
              fill={visual.strokeColor}
            />
            <text
              x={layout.x + 17}
              y={layout.y + 19.5}
              textAnchor="middle"
              fill={SVG_TOKENS.accentInk}
              fontSize={10}
              fontWeight={700}
              fontFamily={SVG_TOKENS.fontMono}
            >
              {meta.code}
            </text>

            <text
              x={layout.x + 31}
              y={layout.y + 19.5}
              fill={visual.strokeColor}
              fontSize={10}
              fontWeight={700}
              fontFamily={SVG_TOKENS.fontMono}
            >
              {meta.shortLabel.toUpperCase()}
            </text>

            {layout.w >= 145 && (
              <text
                x={layout.x + layout.w - 8}
                y={layout.y + 19.5}
                textAnchor="end"
                fill={visual.strokeColor}
                fontSize={10}
                fontWeight={700}
                fontFamily={SVG_TOKENS.fontMono}
              >
                {visual.symbol}
              </text>
            )}

            {/* Duas linhas curtas do conteúdo do caso */}
            <text
              x={layout.x + 9}
              y={layout.y + 39}
              fill={SVG_TOKENS.ink}
              fontSize={10.5}
              fontWeight={600}
              fontFamily={SVG_TOKENS.fontSans}
            >
              {content.svgLines[0]}
            </text>
            <text
              x={layout.x + 9}
              y={layout.y + 54}
              fill={SVG_TOKENS.ink}
              fontSize={10.5}
              fontWeight={500}
              fontFamily={SVG_TOKENS.fontSans}
            >
              {content.svgLines[1]}
            </text>
          </g>
        );
      })}

      {/* Legenda integrada no canto inferior direito (equilibra a geometria em L) */}
      <g aria-hidden="true" transform="translate(334, 230)">
        <rect
          x={0}
          y={0}
          width={194}
          height={70}
          rx={7}
          fill={SVG_TOKENS.surface}
          stroke={SVG_TOKENS.line}
          strokeWidth={1}
        />
        <text
          x={10}
          y={16}
          fill={SVG_TOKENS.muted}
          fontSize={10}
          fontWeight={700}
          fontFamily={SVG_TOKENS.fontMono}
        >
          LEGENDA DOS ELOS
        </text>

        <line
          x1={10}
          y1={32}
          x2={26}
          y2={32}
          stroke={SVG_TOKENS.ok}
          strokeWidth={2.2}
        />
        <text
          x={32}
          y={35.5}
          fill={SVG_TOKENS.ink}
          fontSize={10}
          fontFamily={SVG_TOKENS.fontSans}
        >
          ✓ Íntegro
        </text>

        <line
          x1={102}
          y1={32}
          x2={118}
          y2={32}
          stroke={SVG_TOKENS.warn}
          strokeWidth={2.2}
          strokeDasharray="3 3"
        />
        <text
          x={124}
          y={35.5}
          fill={SVG_TOKENS.ink}
          fontSize={10}
          fontFamily={SVG_TOKENS.fontSans}
        >
          ! Tensão
        </text>

        <line
          x1={10}
          y1={53}
          x2={26}
          y2={53}
          stroke={SVG_TOKENS.danger}
          strokeWidth={2.2}
          strokeDasharray="6 3"
        />
        <text
          x={32}
          y={56.5}
          fill={SVG_TOKENS.ink}
          fontSize={10}
          fontFamily={SVG_TOKENS.fontSans}
        >
          ✕ Cedeu
        </text>

        <line
          x1={102}
          y1={53}
          x2={118}
          y2={53}
          stroke={SVG_TOKENS.info}
          strokeWidth={2.2}
          strokeDasharray="8 3 2 3"
        />
        <text
          x={124}
          y={56.5}
          fill={SVG_TOKENS.ink}
          fontSize={10}
          fontFamily={SVG_TOKENS.fontSans}
        >
          ⊘ Exceção
        </text>
      </g>
    </svg>
  );
}

export function ToulminBuilderLab(props: ToulminBuilderLabProps): JSX.Element {
  const initialState = useMemo(
    () => resolveInitialState(props),
    [props.preset, props.stressTest],
  );
  const [state, setState, resetExternal] = useSyncedProps<ToulminBuilderLabState>(
    initialState,
  );
  const [selectedComponent, setSelectedComponent] =
    useState<ToulminComponentId>('warrant');

  const evaluation = useMemo(() => evaluateToulminState(state), [state]);
  const isAtDefault =
    state.preset === initialState.preset &&
    state.stressTest === initialState.stressTest;

  const handleSelectPreset = (presetId: string): void => {
    const parsed = z.enum(TOULMIN_PRESET_IDS).safeParse(presetId);
    if (!parsed.success) return;
    setState((prev) => ({ ...prev, preset: parsed.data }));
  };

  const handleSelectStressTest = (stressTestId: ToulminStressTestId): void => {
    setState((prev) => ({ ...prev, stressTest: stressTestId }));
    const meta = getStressTestMeta(stressTestId);
    if (meta.primaryTarget) {
      setSelectedComponent(meta.primaryTarget);
    } else {
      setSelectedComponent('warrant');
    }
  };

  const handleReset = (): void => {
    resetExternal();
    const defaultMeta = getStressTestMeta(initialState.stressTest);
    setSelectedComponent(defaultMeta.primaryTarget ?? 'warrant');
  };

  const inspectedMeta = TOULMIN_COMPONENT_META[selectedComponent];
  const inspectedContent = evaluation.presetDef.components[selectedComponent];
  const inspectedStatus = evaluation.componentStatuses[selectedComponent];
  const inspectedVisual = getStatusVisualStyle(
    inspectedStatus,
    inspectedMeta.baseColor,
  );

  return (
    <LabShell
      ariaLabel="Laboratório Interativo do Modelo de Toulmin"
      title="Anatomia e Teste de Estresse de Toulmin (6 Componentes)"
      subtitle={evaluation.presetDef.dossierContext}
      presets={TOULMIN_PRESETS}
      activePresetId={state.preset}
      onSelectPreset={handleSelectPreset}
      onReset={handleReset}
      resetLabel="Restaurar padrão"
      resetDisabled={isAtDefault}
      footer="Clique em qualquer um dos seis componentes no diagrama ou nas fichas abaixo para inspecionar sua função inferencial. Alterne os testes de estresse para observar qual elo cede primeiro."
    >
      {/* Seletor dos 4 testes de estresse (alvos táteis >= 44px) */}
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
            Teste de estresse do leitor cético
          </span>
          <span style={{ fontSize: '0.78rem', color: 'var(--muted)' }}>
            {evaluation.stressMeta.shortHint}
          </span>
        </div>

        <div
          role="group"
          aria-label="Testes de estresse sobre o argumento"
          style={{
            display: 'grid',
            gridTemplateColumns: 'repeat(auto-fit, minmax(158px, 1fr))',
            gap: '8px',
          }}
        >
          {TOULMIN_STRESS_TESTS.map((stressItem) => {
            const isActive = state.stressTest === stressItem.id;
            return (
              <button
                key={stressItem.id}
                type="button"
                className="wlab-preset-btn"
                aria-pressed={isActive}
                title={stressItem.shortHint}
                onClick={() => handleSelectStressTest(stressItem.id)}
                style={{
                  minHeight: '44px',
                  padding: '8px 12px',
                  width: '100%',
                  textAlign: 'center',
                }}
              >
                {stressItem.label}
              </button>
            );
          })}
        </div>
      </div>

      {/* Faixa de KPIs com exatamente 3 itens */}
      <KpiStrip columns={3} ariaLabel="Indicadores de solidez do argumento">
        <KpiCard
          label="Solidez inferencial"
          value={evaluation.kpis.solidity.value}
          sublabel={evaluation.kpis.solidity.sublabel}
          tone={evaluation.kpis.solidity.tone}
        />
        <KpiCard
          label="Elo sob tensão"
          value={evaluation.kpis.tensionLink.value}
          sublabel={evaluation.kpis.tensionLink.sublabel}
          tone={evaluation.kpis.tensionLink.tone}
        />
        <KpiCard
          label="Escopo da tese"
          value={evaluation.kpis.claimScope.value}
          sublabel={evaluation.kpis.claimScope.sublabel}
          tone={evaluation.kpis.claimScope.tone}
        />
      </KpiStrip>

      {/* Banner de regime argumentativo */}
      <RegimeBanner
        tone={evaluation.regime.tone}
        tag={evaluation.regime.tag}
        meta={evaluation.regime.meta}
      >
        {evaluation.regime.text}
      </RegimeBanner>

      {/* Diagrama Estrutural de Toulmin (SVG responsivo + leitura completa dos 6 elos) */}
      <VizPanel
        title="Arquitetura de Toulmin — Mapa dos 6 Componentes"
        subtitle="Clique em qualquer bloco para inspecionar seu papel e sua vulnerabilidade"
      >
        <div
          style={{
            display: 'flex',
            flexDirection: 'column',
            gap: '14px',
          }}
        >
          <ToulminDiagramSvg
            evaluation={evaluation}
            selectedComponent={selectedComponent}
            onSelectComponent={setSelectedComponent}
          />

          {/* Inspetor sincronizado do elo selecionado */}
          <div
            style={{
              display: 'flex',
              flexDirection: 'column',
              gap: '6px',
              padding: '10px 12px',
              borderRadius: 'var(--radius-sm)',
              backgroundColor: 'var(--surface)',
              borderLeft: `3px solid ${inspectedVisual.strokeColor}`,
            }}
          >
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
                  fontSize: '0.82rem',
                  fontWeight: 700,
                  color: 'var(--ink)',
                }}
              >
                {inspectedMeta.stepNumber}. {inspectedMeta.label} ({inspectedMeta.code} ·{' '}
                <em>{inspectedMeta.englishTerm}</em>)
              </span>
              <span
                style={{
                  fontFamily: 'var(--font-mono)',
                  fontSize: '0.72rem',
                  fontWeight: 700,
                  padding: '2px 8px',
                  borderRadius: 'var(--radius-pill)',
                  color: inspectedVisual.strokeColor,
                  backgroundColor: 'var(--paper)',
                  border: `1px ${inspectedVisual.borderStyle} ${inspectedVisual.strokeColor}`,
                }}
              >
                {inspectedVisual.badgeText}
              </span>
            </div>

            <p
              style={{
                margin: 0,
                fontFamily: 'var(--font-serif)',
                fontSize: '0.96rem',
                lineHeight: 1.55,
                color: 'var(--ink)',
              }}
            >
              “{inspectedContent.fullText}”
            </p>
            <p
              style={{
                margin: 0,
                fontSize: '0.78rem',
                color: 'var(--muted)',
                lineHeight: 1.45,
              }}
            >
              <strong style={{ color: 'var(--ink)' }}>Pergunta de auditoria: </strong>
              {inspectedMeta.question} — {inspectedMeta.roleSummary}
            </p>
          </div>

          {/* Grade de leitura integral dos 6 elos */}
          <div
            role="group"
            aria-label="Os seis componentes completos do argumento"
            style={{
              display: 'grid',
              gridTemplateColumns: 'repeat(auto-fit, minmax(210px, 1fr))',
              gap: '8px',
            }}
          >
            {TOULMIN_COMPONENT_IDS.map((componentId) => {
              const meta = TOULMIN_COMPONENT_META[componentId];
              const content = evaluation.presetDef.components[componentId];
              const status = evaluation.componentStatuses[componentId];
              const visual = getStatusVisualStyle(status, meta.baseColor);
              const isSelected = selectedComponent === componentId;

              return (
                <button
                  key={componentId}
                  type="button"
                  aria-pressed={isSelected}
                  onClick={() => setSelectedComponent(componentId)}
                  style={{
                    display: 'flex',
                    flexDirection: 'column',
                    alignItems: 'stretch',
                    gap: '6px',
                    minHeight: '44px',
                    padding: '10px 12px',
                    textAlign: 'left',
                    cursor: 'pointer',
                    borderRadius: 'var(--radius-sm)',
                    border: `1px ${visual.borderStyle} ${
                      isSelected ? 'var(--accent)' : 'var(--line)'
                    }`,
                    borderLeft: `3px solid ${visual.strokeColor}`,
                    backgroundColor:
                      status !== 'intact'
                        ? visual.softBg
                        : isSelected
                          ? 'var(--accent-soft)'
                          : 'var(--paper)',
                    color: 'var(--ink)',
                    fontFamily: 'inherit',
                  }}
                >
                  <div
                    style={{
                      display: 'flex',
                      flexWrap: 'wrap',
                      alignItems: 'center',
                      justifyContent: 'space-between',
                      gap: '4px 8px',
                    }}
                  >
                    <span
                      style={{
                        fontFamily: 'var(--font-mono)',
                        fontSize: '0.73rem',
                        fontWeight: 700,
                        color: visual.strokeColor,
                      }}
                    >
                      [{meta.code}] {meta.label}
                    </span>
                    <span
                      style={{
                        fontFamily: 'var(--font-mono)',
                        fontSize: '0.68rem',
                        fontWeight: 700,
                        color: visual.strokeColor,
                      }}
                    >
                      {visual.badgeText}
                    </span>
                  </div>
                  <span
                    style={{
                      fontSize: '0.82rem',
                      lineHeight: 1.48,
                      color: 'var(--ink)',
                    }}
                  >
                    {content.fullText}
                  </span>
                </button>
              );
            })}
          </div>
        </div>
      </VizPanel>

      {/* Painel de Objeção do Leitor Cético e Reparo Estrutural */}
      <VizPanel
        title={
          evaluation.activeScenario
            ? `Diagnóstico & Reparo — ${evaluation.activeScenario.objectionTitle}`
            : 'Argumento Integrado em Prosa (Estado Íntegro)'
        }
        subtitle={
          evaluation.activeScenario
            ? `Estratégia recomendada: ${evaluation.activeScenario.repairStrategy}`
            : 'Como os seis componentes de Toulmin se articulam num período coeso antes de sofrer objeções'
        }
      >
        {evaluation.activeScenario ? (
          <div
            style={{
              display: 'flex',
              flexDirection: 'column',
              gap: '12px',
            }}
          >
            {/* 1. Objeção concreta do leitor cético */}
            <div
              style={{
                padding: '10px 12px',
                borderRadius: 'var(--radius-sm)',
                backgroundColor:
                  state.stressTest === 'atacar-garantia'
                    ? 'var(--danger-soft)'
                    : state.stressTest === 'enfraquecer-dado'
                      ? 'var(--warn-soft)'
                      : 'var(--info-soft)',
                borderLeft: `3px solid ${
                  state.stressTest === 'atacar-garantia'
                    ? 'var(--danger)'
                    : state.stressTest === 'enfraquecer-dado'
                      ? 'var(--warn)'
                      : 'var(--info)'
                }`,
              }}
            >
              <div
                style={{
                  fontFamily: 'var(--font-mono)',
                  fontSize: '0.72rem',
                  fontWeight: 700,
                  textTransform: 'uppercase',
                  letterSpacing: '0.02em',
                  color:
                    state.stressTest === 'atacar-garantia'
                      ? 'var(--danger)'
                      : state.stressTest === 'enfraquecer-dado'
                        ? 'var(--warn)'
                        : 'var(--info)',
                  marginBottom: '4px',
                }}
              >
                Objeção do leitor cético
              </div>
              <p
                style={{
                  margin: 0,
                  fontFamily: 'var(--font-serif)',
                  fontSize: '0.96rem',
                  lineHeight: 1.58,
                  color: 'var(--ink)',
                }}
              >
                {evaluation.activeScenario.skepticObjection}
              </p>
            </div>

            {/* 2. Diagnóstico do impacto na arquitetura */}
            <div
              style={{
                display: 'flex',
                flexDirection: 'column',
                gap: '4px',
                paddingTop: '4px',
              }}
            >
              <strong style={{ fontSize: '0.82rem', color: 'var(--ink)' }}>
                O que cedeu na estrutura
              </strong>
              <p
                style={{
                  margin: 0,
                  fontSize: '0.84rem',
                  lineHeight: 1.55,
                  color: 'var(--ink)',
                }}
              >
                {evaluation.activeScenario.diagnosis}
              </p>
            </div>

            {/* 3. Reparo estrutural recomendado */}
            <div
              style={{
                display: 'flex',
                flexDirection: 'column',
                gap: '8px',
                paddingTop: '10px',
                borderTop: '1px solid var(--line)',
              }}
            >
              <strong style={{ fontSize: '0.82rem', color: 'var(--ok)' }}>
                Reparo estrutural recomendado
              </strong>
              <ol
                style={{
                  margin: 0,
                  paddingLeft: '18px',
                  display: 'flex',
                  flexDirection: 'column',
                  gap: '4px',
                  fontSize: '0.83rem',
                  lineHeight: 1.5,
                  color: 'var(--ink)',
                }}
              >
                {evaluation.activeScenario.repairSteps.map((step) => (
                  <li key={step}>{step}</li>
                ))}
              </ol>

              <div
                style={{
                  marginTop: '4px',
                  padding: '10px 12px',
                  borderRadius: 'var(--radius-sm)',
                  backgroundColor: 'var(--ok-soft)',
                  borderLeft: '3px solid var(--ok)',
                }}
              >
                <div
                  style={{
                    fontFamily: 'var(--font-mono)',
                    fontSize: '0.72rem',
                    fontWeight: 700,
                    textTransform: 'uppercase',
                    color: 'var(--ok)',
                    marginBottom: '4px',
                  }}
                >
                  ✓ Formulação reparada
                </div>
                <p
                  style={{
                    margin: 0,
                    fontFamily: 'var(--font-serif)',
                    fontSize: '0.95rem',
                    lineHeight: 1.58,
                    color: 'var(--ink)',
                  }}
                >
                  {evaluation.activeScenario.repairedFormulation}
                </p>
              </div>
            </div>
          </div>
        ) : (
          <div
            style={{
              display: 'flex',
              flexDirection: 'column',
              gap: '10px',
            }}
          >
            <div
              style={{
                padding: '12px 14px',
                borderRadius: 'var(--radius-sm)',
                backgroundColor: 'var(--surface)',
                borderLeft: '3px solid var(--ok)',
              }}
            >
              <p
                style={{
                  margin: 0,
                  fontFamily: 'var(--font-serif)',
                  fontSize: '0.98rem',
                  lineHeight: 1.65,
                  color: 'var(--ink)',
                }}
              >
                {evaluation.presetDef.integratedProse}
              </p>
            </div>
            <p
              style={{
                margin: 0,
                fontSize: '0.8rem',
                color: 'var(--muted)',
                lineHeight: 1.5,
              }}
            >
              <strong style={{ color: 'var(--ink)' }}>Próximo experimento: </strong>
              compare “Atacar a garantia” com “Ativar exceção (refutação)” nos botões acima e observe a diferença entre derrubar a ponte lógica inteira e estreitar honestamente o escopo da tese.
            </p>
          </div>
        )}
      </VizPanel>
    </LabShell>
  );
}

export const toulminBuilderLabWidget: WidgetDefinition<ToulminBuilderLabProps> = {
  id: 'toulmin-builder-lab',
  bookSlug: 'escrita-argumentacao',
  kind: 'interactive_lab',
  title: 'Laboratório do Modelo de Toulmin',
  propsSchema: toulminBuilderLabPropsSchema,
  defaultProps: DEFAULT_TOULMIN_BUILDER_PROPS,
  Component: ToulminBuilderLab,
};

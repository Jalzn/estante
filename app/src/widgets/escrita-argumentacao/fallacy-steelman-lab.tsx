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
  useSyncedProps,
} from '../_shared';
import type { WidgetDefinition } from '../types';

export const FALLACY_PRESET_IDS = [
  'motte-bailey',
  'falso-dilema',
  'espantalho',
  'correlacao-causal',
] as const;

export type FallacyPresetId = (typeof FALLACY_PRESET_IDS)[number];

export const RESPONSE_MODE_IDS = ['fraca', 'tecnica', 'steelman'] as const;

export type ResponseModeId = (typeof RESPONSE_MODE_IDS)[number];

export const fallacySteelmanLabPropsSchema = z
  .object({
    preset: z.enum(FALLACY_PRESET_IDS).default('motte-bailey'),
    responseMode: z.enum(RESPONSE_MODE_IDS).default('fraca'),
  })
  .strict();

export type FallacySteelmanLabProps = z.infer<typeof fallacySteelmanLabPropsSchema>;

export interface FallacySteelmanState {
  preset: FallacyPresetId;
  responseMode: ResponseModeId;
}

export const DEFAULT_FALLACY_STEELMAN_PROPS: FallacySteelmanLabProps = {
  preset: 'motte-bailey',
  responseMode: 'fraca',
};

export interface ResponseModeMeta {
  id: ResponseModeId;
  label: string;
  shortLabel: string;
  tagline: string;
  tone: RegimeTone;
}

export const RESPONSE_MODES: readonly ResponseModeMeta[] = [
  {
    id: 'fraca',
    label: 'Rótulo rápido (em latim)',
    shortLabel: 'Rótulo rápido',
    tagline: 'Encerra o debate com jargão latino sem examinar o mérito real',
    tone: 'warn',
  },
  {
    id: 'tecnica',
    label: 'Desmontagem lógica',
    shortLabel: 'Desmontagem',
    tagline: 'Expõe o salto inferencial e devolve o ônus da prova com clareza',
    tone: 'info',
  },
  {
    id: 'steelman',
    label: 'Reconstrução steelman + refutação',
    shortLabel: 'Steelman + refut.',
    tagline: 'Formula a versão mais forte da objeção rival antes de refutá-la no mérito',
    tone: 'ok',
  },
] as const;

export type StatementSegmentRole = 'plain' | 'distortion' | 'retreat';

export interface StatementSegment {
  text: string;
  role: StatementSegmentRole;
  note?: string;
}

export interface ResponseVariant {
  mode: ResponseModeId;
  moveBadge: string;
  /** Reconstrução caridosa explícita (preenchida no modo steelman). */
  steelmanStep?: string;
  /** Resposta principal ou etapa de refutação calibrada. */
  replyText: string;
  /** Análise do efeito cognitivo e retórico sobre um leitor cético. */
  skepticEffect: string;
  /** Pergunta operacional que devolve o ônus da prova ao interlocutor. */
  burdenQuestion: string;
  /** Escala 0–100: rigor e produtividade da troca argumentativa. */
  dialogicStrength: number;
  /** Escala 0–100: capacidade de persuadir um leitor inicialmente cético. */
  skepticPersuasion: number;
  /** Escala 0–100: risco de o próprio crítico cometer espantalho ou parecer enviesado. */
  strawmanRisk: number;
  regimeTag: string;
  regimeText: string;
}

export interface FallacyPresetDefinition extends LabPresetItem {
  id: FallacyPresetId;
  label: string;
  title: string;
  dossierContext: string;
  speakerRole: string;
  mechanismName: string;
  mechanismSummary: string;
  burdenShift: string;
  charitableCore: string;
  statementSegments: readonly StatementSegment[];
  responses: Record<ResponseModeId, ResponseVariant>;
}

export const FALLACY_PRESETS: readonly FallacyPresetDefinition[] = [
  {
    id: 'motte-bailey',
    label: 'Motte-and-Bailey (IA na Escola)',
    title: 'Dossiê 2 — Tese radical sobre Inteligência Artificial (IA) seguida de recuo para uma platitude',
    dossierContext: 'Dossiê 2 · Artigo sobre Inteligência Artificial (IA) em salas de aula',
    speakerRole: 'Comentarista defensor da liberação irrestrita de IA nas redações',
    mechanismName: 'Motte-and-Bailey (tese ousada + recuo estratégico)',
    mechanismSummary:
      'O interlocutor lança uma tese radical e polêmica (bailey: proibir IA nas redações causa analfabetismo funcional), mas, ao ser contestado, recua para uma platitude quase consensual (motte: alunos precisam aprender ferramentas digitais). Passada a crítica, age como se a tese radical continuasse provada.',
    burdenShift:
      'Transfere ao crítico o ônus de provar que não é contra a modernização escolar, escapando da obrigação de apresentar evidências para a alegação forte sobre analfabetismo funcional.',
    charitableCore:
      'Há um risco genuíno de que proibir a IA sem ensinar leitura crítica deixe estudantes despreparados para auditar textos gerados por modelos fora da escola.',
    statementSegments: [
      { text: '“Escolas que restringem modelos de Inteligência Artificial (IA) nas redações estão ', role: 'plain' },
      {
        text: 'condenando uma geração inteira ao analfabetismo funcional',
        role: 'distortion',
        note: 'Bailey (tese ousada): afirmação causal extrema sem evidência proporcional.',
      },
      { text: '.” — Ao ser questionado, recua: “Calma, ', role: 'plain' },
      {
        text: 'eu só disse que estudantes precisam aprender a usar ferramentas digitais modernas',
        role: 'retreat',
        note: 'Motte (refúgio trivial): platitude fácil de defender que substitui a tese original.',
      },
      { text: '.”', role: 'plain' },
    ],
    responses: {
      fraca: {
        mode: 'fraca',
        moveBadge: 'Rótulo em latim sem exame do mérito',
        replyText:
          '“Isso é um motte-and-bailey clássico combinado com ignoratio elenchi e equívoco retórico. Como você trocou de tese no meio do debate, o seu argumento é falacioso e está desqualificado.”',
        skepticEffect:
          'O leitor cético enxerga jargão de manual usado como carta de trunfo para fugir da substância. Ao desqualificar a fala com latim (ignoratio elenchi) sem tocar no dilema pedagógico real, o crítico soa pedante e deixa o público suspeitando que não sabe como preparar alunos para ferramentas de IA.',
        burdenQuestion:
          'Nenhuma pergunta construtiva: o rótulo tenta encerrar o diálogo por decreto em vez de fixar o que precisa ser provado.',
        dialogicStrength: 24,
        skepticPersuasion: 18,
        strawmanRisk: 76,
        regimeTag: 'Rótulo defensivo · Baixa persuasão',
        regimeText:
          'Nomear a falácia em latim identifica o truque, mas não convence o leitor indeciso e soa como evasiva técnica.',
      },
      tecnica: {
        mode: 'tecnica',
        moveBadge: 'Separação das duas teses e devolução do ônus',
        replyText:
          '“Há duas afirmações distintas aqui. Quase ninguém contesta que estudantes devam desenvolver letramento digital (tese modesta). O que exige prova empírica é a tese forte: que restringir o uso de IA durante os rascunhos escolares produza analfabetismo funcional. Quais estudos sustentam essa segunda alegação?”',
        skepticEffect:
          'O leitor cético compreende imediatamente o deslize entre as duas teses sem depender de jargão e vê o ônus da prova devolvido ao ponto exato. A desmontagem é clara e respeitosa, embora ainda possa soar fria para quem teme uma proibição escolar puramente punitiva.',
        burdenQuestion:
          '“Quais evidências sustentam que escrever rascunhos sem IA prejudica a alfabetização, para além do consenso óbvio sobre letramento digital?”',
        dialogicStrength: 74,
        skepticPersuasion: 68,
        strawmanRisk: 32,
        regimeTag: 'Desmontagem lógica · Ônus devolvido',
        regimeText:
          'Separa claramente a platitude da tese ousada e cobra evidência específica, mas ainda não enfrenta a melhor versão da preocupação rival.',
      },
      steelman: {
        mode: 'steelman',
        moveBadge: 'Caridade interpretativa + refutação no mérito',
        steelmanStep:
          '“Na versão mais forte da sua preocupação, há um ponto legítimo: escolas que apenas proíbem a IA sem ensinar quando ela erra formam alunos sem critério para revisar textos automáticos na universidade ou no trabalho.”',
        replyText:
          '“Mesmo reconhecendo esse risco, a tese do ‘analfabetismo funcional’ não se sustenta: construir argumentos no papel antes de delegar rascunhos à máquina é justamente o treino cognitivo que permite detectar erros e editar a saída de um modelo. O desenho defensável não é liberar o rascunho automático nem bani-lo no escuro, mas separar etapas de escrita autoral e oficinas guiadas de revisão crítica.”',
        skepticEffect:
          'O leitor cético eleva a confiança no crítico ao ver a preocupação tecnológica formulada com rigor antes de ser delimitada. O recuo estratégico perde qualquer utilidade, a acusação de elitismo ou atraso evapora e a discussão converge para uma política escolar verificável.',
        burdenQuestion:
          '“Se a escrita autoral prévia é o que treina o senso crítico para auditar a IA, em qual etapa específica a liberação irrestrita traria ganho comprovado?”',
        dialogicStrength: 95,
        skepticPersuasion: 92,
        strawmanRisk: 8,
        regimeTag: 'Steelman + refutação · Máxima credibilidade',
        regimeText:
          'Reconhece o núcleo legítimo sobre letramento digital, bloqueia o recuo estratégico e refuta a tese forte com alternativa concreta.',
      },
    },
  },
  {
    id: 'falso-dilema',
    label: 'Falso Dilema (Trabalho Remoto)',
    title: 'Dossiê 1 — Bifurcação artificial entre presencial diário e desagregação total da equipe',
    dossierContext: 'Dossiê 1 · Memorando de engenharia sobre política de trabalho remoto',
    speakerRole: 'Diretor defendendo retorno presencial de cinco dias por semana',
    mechanismName: 'Falso dilema (bifurcação artificial)',
    mechanismSummary:
      'Reduz um espectro amplo de arranjos de trabalho a apenas dois polos caricatos — presença diária obrigatória ou isolamento sem compromisso — apagando modelos híbridos com dias síncronos fixos, rituais estruturados e metas claras de entrega.',
    burdenShift:
      'Obriga quem defende flexibilidade a justificar um cenário extremo que ninguém propôs (“prestadores isolados sem compromisso”), poupando o autor de provar por que cinco dias presenciais superam um modelo híbrido bem desenhado.',
    charitableCore:
      'Equipes de engenharia realmente perdem mentoria informal, alinhamento rápido e integração de novatos quando o trabalho remoto opera sem rituais síncronos definidos.',
    statementSegments: [
      { text: '“', role: 'plain' },
      {
        text: 'Ou exigimos presença diária no escritório',
        role: 'distortion',
        note: 'Primeiro extremo apresentado como única salvaguarda da cultura.',
      },
      { text: ' para preservar a cultura e a colaboração da equipe, ', role: 'plain' },
      {
        text: 'ou aceitamos virar um conjunto desconexo de prestadores isolados sem compromisso',
        role: 'retreat',
        note: 'Segundo extremo caricato que oculta alternativas híbridas viáveis.',
      },
      { text: '.”', role: 'plain' },
    ],
    responses: {
      fraca: {
        mode: 'fraca',
        moveBadge: 'Rótulo em latim sem resposta operacional',
        replyText:
          '“Isso é a falácia do tertium non datur — um falso dilema clássico. Como a sua disjunção lógica é inválida, essa proposta de retorno presencial não merece sequer ser debatida.”',
        skepticEffect:
          'Um leitor cético (como uma liderança preocupada com integração de juniores) interpreta o latim como fuga da realidade operacional. Em vez de considerar o modelo híbrido, sente que o risco de perda de coesão foi ignorado e endurece a defesa do presencial integral.',
        burdenQuestion:
          'Nenhuma pergunta útil: o rótulo ridiculariza a forma da frase sem propor critério de comparação entre regimes de trabalho.',
        dialogicStrength: 22,
        skepticPersuasion: 16,
        strawmanRisk: 78,
        regimeTag: 'Rótulo defensivo · Baixa persuasão',
        regimeText:
          'Atacar o erro com latim (tertium non datur) desconsidera a dor real de coordenação e polariza o memorando.',
      },
      tecnica: {
        mode: 'tecnica',
        moveBadge: 'Exposição das opções omitidas e reajuste do ônus',
        replyText:
          '“Essa alternativa exclui modelos intermediários que já funcionam em engenharia. Entre cinco dias presenciais e isolamento completo há regimes híbridos com dois dias síncronos fixos, revisões técnicas programadas e metas compartilhadas. Para sustentar a presença diária, precisamos compará-la a um híbrido bem estruturado — não ao caos.”',
        skepticEffect:
          'O leitor cético percebe logo o viés da comparação e concorda que o ônus da prova exige contrastar alternativas realistas. Porém, se a réplica não explicitar como preservar mentoria e alinhamento no híbrido, a resistência gerencial ainda sobrevive.',
        burdenQuestion:
          '“Qual ganho mensurável de colaboração os cinco dias presenciais entregam em relação a um híbrido com dois dias síncronos dedicados?”',
        dialogicStrength: 76,
        skepticPersuasion: 70,
        strawmanRisk: 28,
        regimeTag: 'Desmontagem lógica · Ônus devolvido',
        regimeText:
          'Restaura o espectro real de escolhas e exige comparação justa, embora ainda sem acolher a melhor objeção presencial.',
      },
      steelman: {
        mode: 'steelman',
        moveBadge: 'Caridade interpretativa + síntese decisória',
        steelmanStep:
          '“O argumento mais forte a favor do escritório é concreto: na integração de pessoas novas e em decisões de arquitetura com alta ambiguidade, encontros presenciais frequentes aceleram confiança e reduzem ruídos.”',
        replyText:
          '“Justamente por isso a escolha não é entre ‘presença diária’ e ‘desagregação’: dois dias síncronos fixos dedicados a desenho técnico e mentoria, somados a três dias remotos protegidos para programação profunda, capturam o ganho de coesão sem sacrificar o foco que o escritório aberto costuma fragmentar. Exigir cinco dias inteiros depende de demonstrar que os três dias adicionais geram colaboração superior à perda de concentração.”',
        skepticEffect:
          'O leitor cético vê que a crítica enfrenta o caso mais forte do presencial — integração e arquitetura complexa — em vez de reduzi-lo a controle arbitrário. A proposta híbrida emerge como decisão de engenharia equilibrada e persuasiva.',
        burdenQuestion:
          '“Quais atividades específicas de arquitetura ou mentoria não cabem em dois dias síncronos planejados e exigiriam sacrificar os outros três dias de foco?”',
        dialogicStrength: 96,
        skepticPersuasion: 93,
        strawmanRisk: 7,
        regimeTag: 'Steelman + refutação · Máxima credibilidade',
        regimeText:
          'Enfrenta o melhor argumento pelo presencial, desfaz a bifurcação artificial e ancora o ônus da prova em ganho marginal real.',
      },
    },
  },
  {
    id: 'espantalho',
    label: 'Espantalho (Mobilidade Urbana)',
    title: 'Dossiê 3 — Caricatura ideológica no lugar da discussão sobre alocação de espaço viário',
    dossierContext: 'Dossiê 3 · Ensaio cívico sobre mobilidade urbana e espaço público',
    speakerRole: 'Colunista crítico da implantação de corredores exclusivos de ônibus',
    mechanismName: 'Espantalho (caricatura da posição rival)',
    mechanismSummary:
      'Substitui uma proposta concreta de gestão viária (reservar faixas para transporte coletivo em corredores saturados) por uma versão extrema e facilmente atacável (“proibir o cidadão de ter carro” e “destruir o comércio por ideologia”).',
    burdenShift:
      'Desvia o foco dos dados de capacidade de passageiros e movimento comercial, obrigando os defensores do corredor a se defenderem de intenções inventadas em vez de debater evidências urbanas.',
    charitableCore:
      'Pequenos comerciantes e moradores de trechos mal conectados têm motivos legítimos para temer perda de vagas de carga e descarga ou queda de movimento se o corredor for implantado sem planejamento local.',
    statementSegments: [
      { text: '“Os defensores de corredores exclusivos de ônibus ', role: 'plain' },
      {
        text: 'querem proibir o cidadão comum de ter automóvel e destruir o comércio de bairro',
        role: 'distortion',
        note: 'Caricatura extrema que substitui a proposta real de repartição de faixas.',
      },
      { text: ' apenas por ', role: 'plain' },
      {
        text: 'ideologia contra o carro',
        role: 'retreat',
        note: 'Atribuição de motivo simplista que dispensa examinar dados de fluxo e acesso.',
      },
      { text: '.”', role: 'plain' },
    ],
    responses: {
      fraca: {
        mode: 'fraca',
        moveBadge: 'Rótulo técnico + desqualificação do interlocutor',
        replyText:
          '“Você cometeu uma falácia do espantalho (strawman) somada a um ad hominem circunstancial. Pare de inventar intenções alheias e volte quando trouxer um argumento válido.”',
        skepticEffect:
          'Moradores e lojistas céticos — que de fato temem dificuldades com entregas e estacionamento — veem apenas hostilidade e jargão (strawman, ad hominem). Como sua preocupação concreta não foi abordada, o ataque original continua parecendo plausível.',
        burdenQuestion:
          'Nenhuma pergunta produtiva: a resposta devolve a ofensa com rótulos sem recolocar o debate sobre dados urbanos.',
        dialogicStrength: 20,
        skepticPersuasion: 15,
        strawmanRisk: 82,
        regimeTag: 'Rótulo defensivo · Baixa persuasão',
        regimeText:
          'Acusar “espantalho” e “ad hominem” sem responder às preocupações locais reforça a polarização do debate cívico.',
      },
      tecnica: {
        mode: 'tecnica',
        moveBadge: 'Correção da distorção e retorno aos critérios empíricos',
        replyText:
          '“Nenhuma proposta de corredor exclusivo proíbe a posse de automóveis; o debate é sobre como alocar uma avenida finita entre modos com capacidades muito distintas. O que precisa ser avaliado com dados não é a intenção de ninguém, mas quantas pessoas a faixa transporta por hora e o que ocorreu com o comércio em corredores equivalentes.”',
        skepticEffect:
          'O leitor cético vê a caricatura desfeita com calma e o debate reconduzido a métricas verificáveis (capacidade de transporte e impacto comercial). Ainda assim, quem depende de carga, descarga ou clientes de carro pode sentir que os custos de transição ficaram minimizados.',
        burdenQuestion:
          '“Em avenidas já saturadas, que evidência mostra que manter todos os modos misturados move mais clientes ao comércio do que priorizar o transporte coletivo?”',
        dialogicStrength: 75,
        skepticPersuasion: 69,
        strawmanRisk: 26,
        regimeTag: 'Desmontagem lógica · Ônus devolvido',
        regimeText:
          'Recoloca a proposta real no centro e exige métricas verificáveis, mas ainda pode ganhar força acolhendo os impactos locais.',
      },
      steelman: {
        mode: 'steelman',
        moveBadge: 'Caridade interpretativa + refutação com desenho concreto',
        steelmanStep:
          '“Deixando de lado a caricatura sobre proibir automóveis, existe uma objeção séria que precisa entrar no projeto: retirar vagas na avenida sem criar baias de carga e descarga nas transversais nem melhorar a frequência dos ônibus pode sufocar pequenos comércios durante a transição.”',
        replyText:
          '“Esse risco real, porém, cobra qualidade de projeto — não o abandono do corredor. Quando a faixa exclusiva é implantada com logística de carga planejada, calçadas acessíveis e ônibus regulares, medições de fluxo mostram mais consumidores circulando a pé e entrando nas lojas do que numa via travada por automóveis estacionados por horas. O debate sério não é ‘proibir carros’, mas desenhar o corredor para ampliar o acesso total ao bairro.”',
        skepticEffect:
          'O leitor cético — inclusive o lojista apreensivo — percebe que sua objeção foi articulada com mais precisão do que no ataque original e respondida com soluções concretas e evidência de fluxo. A caricatura perde força e a tese cívica conquista adesão ampla.',
        burdenQuestion:
          '“Garantidas baias de carga nas transversais e regularidade nos ônibus, qual evidência sustentaria que o tráfego misto traz mais consumidores ao comércio local?”',
        dialogicStrength: 97,
        skepticPersuasion: 94,
        strawmanRisk: 6,
        regimeTag: 'Steelman + refutação · Máxima credibilidade',
        regimeText:
          'Desmonta a caricatura ao enfrentar a objeção econômica mais forte, elevando autoridade editorial e clareza cívica.',
      },
    },
  },
  {
    id: 'correlacao-causal',
    label: 'Correlação vs. Causa',
    title: 'Dossiê Integrado — Salto causal a partir de coincidência temporal sem isolar fatores de confusão',
    dossierContext: 'Dossiê 2 · Avaliação empírica de tecnologia educacional e inferência causal',
    speakerRole: 'Fornecedor apresentando relatório comercial de adoção escolar',
    mechanismName: 'Correlação confundida com causa (post hoc / fatores de confusão)',
    mechanismSummary:
      'Assume que a sequência no calendário prova causalidade direta (post hoc ergo propter hoc), ignorando variáveis de confusão óbvias: alteração na régua de avaliação, reforço docente paralelo, seleção das turmas ou tarefas feitas com auxílio da própria IA.',
    burdenShift:
      'Apresenta uma coincidência temporal como “prova concluída” e empurra ao leitor cético o ônus de refutar o benefício, quando o dever de isolar o mecanismo causal cabe a quem afirma o efeito.',
    charitableCore:
      'Uma elevação de 14% nas médias em seis meses é um sinal empírico relevante que merece auditoria séria — algum elemento da nova rotina (como retorno mais rápido nos exercícios ou maior assiduidade) pode ter contribuído.',
    statementSegments: [
      { text: '“Nos seis meses ', role: 'plain' },
      {
        text: 'após a escola instalar câmeras com reconhecimento facial e adotar plataformas de IA',
        role: 'distortion',
        note: 'Antecedência temporal tratada automaticamente como causa suficiente.',
      },
      { text: ', a média de notas subiu 14%. Portanto, ', role: 'plain' },
      {
        text: 'está provado que essa tecnologia melhora o aprendizado',
        role: 'retreat',
        note: 'Conclusão causal absoluta sem grupo de controle nem isolamento de confundidores.',
      },
      { text: '.”', role: 'plain' },
    ],
    responses: {
      fraca: {
        mode: 'fraca',
        moveBadge: 'Chavão + fórmula latina sem diagnóstico',
        replyText:
          '“Correlação não implica causalidade — isso é um post hoc ergo propter hoc elementar. A sua conclusão está logicamente inválida.”',
        skepticEffect:
          'O leitor cético reconhece a frase pronta repetida em qualquer rede social, mas continua sem saber quais explicações alternativas poderiam gerar os 14%. Sem apontar confundidores concretos, o rótulo latino parece ceticismo mecânico.',
        burdenQuestion:
          'Nenhuma pergunta diagnóstica: citar o provérbio metodológico não mostra qual teste distinguiria causa real de coincidência.',
        dialogicStrength: 26,
        skepticPersuasion: 21,
        strawmanRisk: 72,
        regimeTag: 'Rótulo defensivo · Baixa persuasão',
        regimeText:
          'Repetir “post hoc ergo propter hoc” sem apontar confundidores reais deixa o dado de 14% intacto na mente do leitor.',
      },
      tecnica: {
        mode: 'tecnica',
        moveBadge: 'Identificação de confundidores e critério de controle',
        replyText:
          '“A coincidência no período mostra que as notas subiram no mesmo semestre, mas não isola o que produziu o aumento. Antes de atribuir os 14% às câmeras e à plataforma de IA, é preciso comparar com turmas de controle e verificar se houve mudança nos critérios de prova, reforço escolar simultâneo ou apoio de IA nas tarefas de casa.”',
        skepticEffect:
          'O leitor cético adquire critério metodológico concreto: entende exatamente quais variáveis podem ter inflado a nota e por que o ônus da prova causal permanece aberto. Falta apenas reconhecer o valor exploratório do dado para evitar soar hostil a qualquer inovação.',
        burdenQuestion:
          '“Em provas presenciais padronizadas, como essa turma se comparou a turmas equivalentes que não receberam câmeras nem a plataforma?”',
        dialogicStrength: 78,
        skepticPersuasion: 72,
        strawmanRisk: 24,
        regimeTag: 'Desmontagem lógica · Ônus devolvido',
        regimeText:
          'Aponta variáveis de confusão plausíveis e exige grupo de controle, mas ainda sem extrair a hipótese mais forte do dado.',
      },
      steelman: {
        mode: 'steelman',
        moveBadge: 'Caridade interpretativa + teste causal calibrado',
        steelmanStep:
          '“A leitura mais forte desse número não é que a tecnologia já ‘provou’ eficácia, mas que uma alta de 14% em um semestre é expressiva demais para ser descartada sem investigação: se a plataforma acelerou a devolução de exercícios ou aumentou a frequência, vale isolar o que funcionou.”',
        replyText:
          '“Contudo, transformar um sinal promissor em prova causal exige descartar explicações rivais imediatas — sobretudo inflação de notas em tarefas feitas com IA, mudança na dificuldade das avaliações ou reforço docente paralelo. Sem comparar turmas equivalentes em exames presenciais padronizados, o dado justifica um piloto controlado, não a afirmação de que câmeras e IA causaram aprendizado.”',
        skepticEffect:
          'O leitor cético vê equilíbrio intelectual raro: o crítico nem descarta um dado relevante por reflexo nem aceita propaganda causal. A distinção clara entre “sinal que merece piloto” e “prova causal” convence ambos os lados e define o próximo passo racional.',
        burdenQuestion:
          '“Se separarmos o efeito da devolutiva rápida nas tarefas em um piloto com avaliações presenciais cegas, qual parte dos 14% permanece atribuível à ferramenta?”',
        dialogicStrength: 96,
        skepticPersuasion: 93,
        strawmanRisk: 7,
        regimeTag: 'Steelman + refutação · Máxima credibilidade',
        regimeText:
          'Valoriza o dado como sinal investigável, isola os confundidores críticos e delimita exatamente o que o ônus da prova exige.',
      },
    },
  },
] as const;

export interface FallacyAnalysis {
  presetDef: FallacyPresetDefinition;
  modeMeta: ResponseModeMeta;
  response: ResponseVariant;
  originalPlainText: string;
  allModes: readonly {
    meta: ResponseModeMeta;
    variant: ResponseVariant;
  }[];
  dialogicGainVsFraca: number;
  persuasionGainVsFraca: number;
  strawmanReductionVsFraca: number;
}

export function joinStatementSegments(
  segments: readonly StatementSegment[],
): string {
  return segments.map((seg) => seg.text).join('');
}

export function getFallacyPreset(id: FallacyPresetId): FallacyPresetDefinition {
  return FALLACY_PRESETS.find((item) => item.id === id) ?? FALLACY_PRESETS[0];
}

export function getResponseModeMeta(id: ResponseModeId): ResponseModeMeta {
  return RESPONSE_MODES.find((item) => item.id === id) ?? RESPONSE_MODES[0];
}

export function resolveInitialState(
  props: Partial<FallacySteelmanLabProps>,
): FallacySteelmanState {
  return {
    preset: props.preset ?? DEFAULT_FALLACY_STEELMAN_PROPS.preset,
    responseMode: props.responseMode ?? DEFAULT_FALLACY_STEELMAN_PROPS.responseMode,
  };
}

export function analyzeFallacyState(state: FallacySteelmanState): FallacyAnalysis {
  const presetDef = getFallacyPreset(state.preset);
  const modeMeta = getResponseModeMeta(state.responseMode);
  const response = presetDef.responses[state.responseMode];
  const baseline = presetDef.responses.fraca;

  const allModes = RESPONSE_MODES.map((meta) => ({
    meta,
    variant: presetDef.responses[meta.id],
  }));

  return {
    presetDef,
    modeMeta,
    response,
    originalPlainText: joinStatementSegments(presetDef.statementSegments),
    allModes,
    dialogicGainVsFraca: response.dialogicStrength - baseline.dialogicStrength,
    persuasionGainVsFraca: response.skepticPersuasion - baseline.skepticPersuasion,
    strawmanReductionVsFraca: baseline.strawmanRisk - response.strawmanRisk,
  };
}

export function getStrawmanRiskLevel(risk: number): string {
  if (risk >= 60) return 'risco elevado';
  if (risk >= 20) return 'risco moderado';
  return 'risco mínimo';
}

function scoreToTone(score: number): KpiTone {
  if (score >= 85) return 'ok';
  if (score >= 55) return 'info';
  return 'warn';
}

function riskToTone(risk: number): KpiTone {
  if (risk <= 15) return 'ok';
  if (risk <= 40) return 'info';
  return 'warn';
}

function StatementHighlight({
  segments,
}: {
  segments: readonly StatementSegment[];
}): JSX.Element {
  return (
    <p
      style={{
        margin: 0,
        fontFamily: 'var(--font-serif)',
        fontSize: '1.04rem',
        lineHeight: 1.75,
        color: 'var(--ink)',
      }}
    >
      {segments.map((seg, idx) => {
        if (seg.role === 'plain') {
          return <span key={idx}>{seg.text}</span>;
        }
        const isDistortion = seg.role === 'distortion';
        const highlightColor = isDistortion ? CHART_COLORS[1] : CHART_COLORS[3];
        const badgeText = isDistortion ? '!' : '↪';
        return (
          <span
            key={idx}
            title={seg.note}
            style={{
              display: 'inline',
              padding: '1px 4px',
              borderRadius: 'var(--radius-xs)',
              backgroundColor: `color-mix(in srgb, ${highlightColor} 14%, transparent)`,
              borderBottom: isDistortion
                ? `2px dashed ${highlightColor}`
                : `2px dotted ${highlightColor}`,
              fontWeight: 500,
              boxDecorationBreak: 'clone',
              WebkitBoxDecorationBreak: 'clone',
            }}
          >
            <span>{seg.text}</span>
            <sup
              aria-hidden="true"
              style={{
                marginLeft: '2px',
                fontFamily: 'var(--font-mono)',
                fontSize: '0.64rem',
                fontWeight: 700,
                color: highlightColor,
              }}
            >
              {badgeText}
            </sup>
          </span>
        );
      })}
    </p>
  );
}

interface ModeComparisonSvgProps {
  analysis: FallacyAnalysis;
  activeMode: ResponseModeId;
  onSelectMode: (mode: ResponseModeId) => void;
}

function ModeComparisonSvg({
  analysis,
  activeMode,
  onSelectMode,
}: ModeComparisonSvgProps): JSX.Element {
  const width = 520;
  const height = 210;
  const padLeft = 38;
  const padRight = 14;
  const padTop = 36;
  const padBottom = 36;

  const plotW = width - padLeft - padRight;
  const plotH = height - padTop - padBottom;
  const baselineY = padTop + plotH;

  const groupWidth = plotW / analysis.allModes.length;
  const barWidth = 26;
  const barGap = 8;
  const groupBarsTotalW = barWidth * 3 + barGap * 2;

  const handleGroupKeyDown = (
    event: KeyboardEvent<SVGGElement>,
    mode: ResponseModeId,
  ): void => {
    if (event.key === 'Enter' || event.key === ' ') {
      event.preventDefault();
      onSelectMode(mode);
    }
  };

  return (
    <svg
      viewBox={`0 0 ${width} ${height}`}
      className="wlab-viz-svg"
      role="img"
      aria-label="Comparação entre os três modos de resposta quanto à força dialógica, persuasão de leitor cético e risco de espantalho"
    >
      {/* Legenda integrada no topo (codificação redundante: cor + padrão/marcador) */}
      <g aria-hidden="true" transform={`translate(${padLeft}, 14)`}>
        <rect x={0} y={-8} width={12} height={10} rx={2} fill={CHART_COLORS[0]} />
        <text
          x={16}
          y={1}
          fill={SVG_TOKENS.ink}
          fontSize={10.5}
          fontWeight={600}
          fontFamily={SVG_TOKENS.fontSans}
        >
          Força dialógica
        </text>

        <rect
          x={130}
          y={-8}
          width={12}
          height={10}
          rx={2}
          fill={CHART_COLORS[2]}
          fillOpacity={0.25}
          stroke={CHART_COLORS[2]}
          strokeWidth={1.6}
        />
        <circle cx={136} cy={-3} r={2.3} fill={CHART_COLORS[2]} />
        <text
          x={147}
          y={1}
          fill={SVG_TOKENS.ink}
          fontSize={10.5}
          fontWeight={600}
          fontFamily={SVG_TOKENS.fontSans}
        >
          Persuasão cética
        </text>

        <rect
          x={276}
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
          x={293}
          y={1}
          fill={SVG_TOKENS.ink}
          fontSize={10.5}
          fontWeight={600}
          fontFamily={SVG_TOKENS.fontSans}
        >
          Risco de espantalho
        </text>
      </g>

      {/* Grade horizontal 0, 50, 100 */}
      <g aria-hidden="true">
        {[0, 50, 100].map((tick) => {
          const y = baselineY - (tick / 100) * plotH;
          return (
            <g key={tick}>
              <line
                x1={padLeft}
                x2={width - padRight}
                y1={y}
                y2={y}
                stroke={tick === 0 ? SVG_TOKENS.borderStrong : SVG_TOKENS.line}
                strokeWidth={tick === 0 ? 1.25 : 1}
                strokeDasharray={tick === 0 ? undefined : '4 3'}
              />
              <text
                x={padLeft - 6}
                y={y + 3.5}
                textAnchor="end"
                fill={SVG_TOKENS.muted}
                fontSize={10}
                fontFamily={SVG_TOKENS.fontMono}
              >
                {tick}
              </text>
            </g>
          );
        })}
      </g>

      {/* Três grupos clicáveis correspondentes aos modos */}
      {analysis.allModes.map(({ meta, variant }, idx) => {
        const isActive = meta.id === activeMode;
        const gx = padLeft + idx * groupWidth;
        const barsStartX = gx + (groupWidth - groupBarsTotalW) / 2;

        const bars = [
          {
            key: 'dialogic',
            x: barsStartX,
            value: variant.dialogicStrength,
            color: CHART_COLORS[0],
            style: 'solid' as const,
            display: String(variant.dialogicStrength),
          },
          {
            key: 'persuasion',
            x: barsStartX + barWidth + barGap,
            value: variant.skepticPersuasion,
            color: CHART_COLORS[2],
            style: 'dot' as const,
            display: String(variant.skepticPersuasion),
          },
          {
            key: 'risk',
            x: barsStartX + (barWidth + barGap) * 2,
            value: variant.strawmanRisk,
            color: CHART_COLORS[1],
            style: 'dashed' as const,
            display: `${variant.strawmanRisk}%`,
          },
        ];

        return (
          <g
            key={meta.id}
            role="button"
            tabIndex={0}
            aria-pressed={isActive}
            aria-label={`Selecionar modo ${meta.label}: força dialógica ${variant.dialogicStrength}, persuasão cética ${variant.skepticPersuasion}, risco de espantalho ${variant.strawmanRisk}%`}
            onClick={() => onSelectMode(meta.id)}
            onKeyDown={(e) => handleGroupKeyDown(e, meta.id)}
            style={{ cursor: 'pointer' }}
          >
            <rect
              x={gx + 5}
              y={padTop - 4}
              width={groupWidth - 10}
              height={plotH + 34}
              rx={6}
              fill={isActive ? SVG_TOKENS.accentSoft : 'transparent'}
              stroke={isActive ? SVG_TOKENS.accent : 'transparent'}
              strokeWidth={1.25}
            />

            {bars.map((bar) => {
              const barH = Math.max(6, (bar.value / 100) * plotH);
              const y = baselineY - barH;
              const isSolid = bar.style === 'solid';
              const isDot = bar.style === 'dot';
              const fillOpacity = isSolid
                ? isActive
                  ? 0.94
                  : 0.72
                : isDot
                  ? isActive
                    ? 0.28
                    : 0.18
                  : isActive
                    ? 0.16
                    : 0.1;

              return (
                <g key={bar.key}>
                  <rect
                    x={bar.x}
                    y={y}
                    width={barWidth}
                    height={barH}
                    rx={3}
                    fill={bar.color}
                    fillOpacity={fillOpacity}
                    stroke={bar.color}
                    strokeWidth={isSolid ? 0 : 1.6}
                    strokeDasharray={bar.style === 'dashed' ? '4 2.5' : undefined}
                  />
                  {isDot && (
                    <circle
                      cx={bar.x + barWidth / 2}
                      cy={y + Math.min(9, barH / 2)}
                      r={2.6}
                      fill={bar.color}
                    />
                  )}
                  <text
                    x={bar.x + barWidth / 2}
                    y={y - 5}
                    textAnchor="middle"
                    fill={SVG_TOKENS.ink}
                    fontSize={10.5}
                    fontWeight={isActive ? 700 : 600}
                    fontFamily={SVG_TOKENS.fontMono}
                  >
                    {bar.display}
                  </text>
                </g>
              );
            })}

            <text
              x={gx + groupWidth / 2}
              y={baselineY + 19}
              textAnchor="middle"
              fill={isActive ? SVG_TOKENS.accent : SVG_TOKENS.ink}
              fontSize={11}
              fontWeight={isActive ? 700 : 600}
              fontFamily={SVG_TOKENS.fontSans}
            >
              {meta.shortLabel}
            </text>
          </g>
        );
      })}
    </svg>
  );
}

export function FallacySteelmanLab(props: FallacySteelmanLabProps): JSX.Element {
  const initialState = useMemo(
    () => resolveInitialState(props),
    [props.preset, props.responseMode],
  );
  const [state, setState, resetState] = useSyncedProps<FallacySteelmanState>(initialState);

  const analysis = useMemo(() => analyzeFallacyState(state), [state]);
  const { presetDef, modeMeta, response } = analysis;

  const isAtDefault =
    state.preset === initialState.preset &&
    state.responseMode === initialState.responseMode;

  const handleSelectPreset = (presetId: string): void => {
    const parsed = z.enum(FALLACY_PRESET_IDS).safeParse(presetId);
    if (!parsed.success) return;
    setState((prev) => ({ ...prev, preset: parsed.data }));
  };

  const handleSelectMode = (responseMode: ResponseModeId): void => {
    setState((prev) => ({ ...prev, responseMode }));
  };

  return (
    <LabShell
      ariaLabel="Laboratório de Falácias, Ônus da Prova e Steelmanning"
      title="Falácias em Contexto, Ônus da Prova e Steelmanning"
      subtitle={`${presetDef.dossierContext} — compare três estratégias de resposta à mesma fala distorcida`}
      presets={FALLACY_PRESETS}
      activePresetId={state.preset}
      onSelectPreset={handleSelectPreset}
      onReset={resetState}
      resetLabel="Restaurar padrão"
      resetDisabled={isAtDefault}
      footer="Na lógica informal pragmática, diagnosticar a distorção é apenas o primeiro passo: persuadir um leitor cético exige reconstruir a versão mais forte da preocupação rival (steelman) antes de refutá-la no mérito."
    >
      {/* Seletor de modo de resposta (3 botões táteis >= 44px) */}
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
            Modo de resposta ao argumento
          </span>
          <span style={{ fontSize: '0.78rem', color: 'var(--muted)' }}>
            {modeMeta.tagline}
          </span>
        </div>

        <div
          role="group"
          aria-label="Modo de resposta ao argumento"
          style={{
            display: 'grid',
            gridTemplateColumns: 'repeat(auto-fit, minmax(185px, 1fr))',
            gap: '8px',
          }}
        >
          {RESPONSE_MODES.map((item) => {
            const isActive = state.responseMode === item.id;
            return (
              <button
                key={item.id}
                type="button"
                className="wlab-preset-btn"
                aria-pressed={isActive}
                onClick={() => handleSelectMode(item.id)}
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

      {/* Banner de regime qualificando a estratégia selecionada */}
      <RegimeBanner
        tone={modeMeta.tone}
        tag={response.regimeTag}
        meta={
          state.responseMode === 'fraca'
            ? 'referência: rótulo rápido'
            : `+${formatIntPt(analysis.persuasionGainVsFraca)} pts persuasão · −${formatIntPt(analysis.strawmanReductionVsFraca)} p.p. risco`
        }
      >
        {response.regimeText}
      </RegimeBanner>

      {/* KpiStrip estritamente com 3 itens */}
      <KpiStrip ariaLabel="Indicadores dialógicos da resposta selecionada" columns={3}>
        <KpiCard
          label="Força dialógica"
          value={`${formatIntPt(response.dialogicStrength)} / 100`}
          sublabel={
            analysis.dialogicGainVsFraca > 0
              ? `+${formatIntPt(analysis.dialogicGainVsFraca)} vs. rótulo`
              : 'rigor da réplica'
          }
          tone={scoreToTone(response.dialogicStrength)}
        />
        <KpiCard
          label="Persuasão de leitor cético"
          value={`${formatIntPt(response.skepticPersuasion)} / 100`}
          sublabel={
            analysis.persuasionGainVsFraca > 0
              ? `+${formatIntPt(analysis.persuasionGainVsFraca)} vs. rótulo`
              : 'aderência cética'
          }
          tone={scoreToTone(response.skepticPersuasion)}
        />
        <KpiCard
          label="Risco de espantalho"
          value={`${formatIntPt(response.strawmanRisk)}%`}
          sublabel={getStrawmanRiskLevel(response.strawmanRisk)}
          tone={riskToTone(response.strawmanRisk)}
        />
      </KpiStrip>

      {/* Painel 1: Fala original problemática + Mecanismo de distorção e ônus da prova */}
      <VizPanel
        title="1. Fala Original e Diagnóstico da Distorção"
        subtitle={`Papel do interlocutor: ${presetDef.speakerRole}`}
        legend={
          <>
            <span style={{ display: 'inline-flex', alignItems: 'center', gap: '5px' }}>
              <span
                aria-hidden="true"
                style={{
                  fontFamily: 'var(--font-mono)',
                  fontWeight: 700,
                  fontSize: '0.72rem',
                  color: CHART_COLORS[1],
                  borderBottom: `2px dashed ${CHART_COLORS[1]}`,
                }}
              >
                !
              </span>
              <span>Ponto de distorção</span>
            </span>
            <span style={{ display: 'inline-flex', alignItems: 'center', gap: '5px' }}>
              <span
                aria-hidden="true"
                style={{
                  fontFamily: 'var(--font-mono)',
                  fontWeight: 700,
                  fontSize: '0.72rem',
                  color: CHART_COLORS[3],
                  borderBottom: `2px dotted ${CHART_COLORS[3]}`,
                }}
              >
                ↪
              </span>
              <span>Recuo / extremo</span>
            </span>
          </>
        }
      >
        <div
          style={{
            display: 'flex',
            flexDirection: 'column',
            gap: '12px',
          }}
        >
          {/* Fala original */}
          <div
            style={{
              padding: '12px 14px',
              borderRadius: 'var(--radius-sm)',
              borderLeft: '3px solid var(--warn)',
              backgroundColor: 'var(--surface)',
            }}
          >
            <StatementHighlight segments={presetDef.statementSegments} />
          </div>

          {/* Diagnóstico estruturado (separadores limpos, sem cartões com sombra) */}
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
                Mecanismo de distorção
              </span>
              <strong style={{ fontSize: '0.84rem', color: 'var(--ink)' }}>
                {presetDef.mechanismName}
              </strong>
              <p
                style={{
                  margin: 0,
                  fontSize: '0.82rem',
                  lineHeight: 1.5,
                  color: 'var(--muted)',
                }}
              >
                {presetDef.mechanismSummary}
              </p>
            </div>

            <div
              style={{
                display: 'flex',
                flexDirection: 'column',
                gap: '4px',
                paddingLeft: '10px',
                borderLeft: `2px solid ${CHART_COLORS[3]}`,
              }}
            >
              <span
                style={{
                  fontFamily: 'var(--font-mono)',
                  fontSize: '0.72rem',
                  fontWeight: 700,
                  textTransform: 'uppercase',
                  letterSpacing: '0.02em',
                  color: CHART_COLORS[3],
                }}
              >
                Desvio do ônus da prova
              </span>
              <p
                style={{
                  margin: 0,
                  fontSize: '0.82rem',
                  lineHeight: 1.5,
                  color: 'var(--ink)',
                }}
              >
                {presetDef.burdenShift}
              </p>
              <p
                style={{
                  margin: '4px 0 0',
                  fontSize: '0.78rem',
                  lineHeight: 1.45,
                  color: 'var(--muted)',
                }}
              >
                <strong style={{ color: 'var(--ink)' }}>Núcleo legítimo: </strong>
                {presetDef.charitableCore}
              </p>
            </div>
          </div>
        </div>
      </VizPanel>

      {/* Painel 2: Resposta construída no modo ativo + Efeito no leitor cético */}
      <VizPanel
        title={`2. Resposta Construída — ${modeMeta.label}`}
        subtitle={response.moveBadge}
      >
        <div
          style={{
            display: 'flex',
            flexDirection: 'column',
            gap: '12px',
          }}
        >
          {response.steelmanStep && (
            <div
              style={{
                padding: '10px 14px',
                borderRadius: 'var(--radius-sm)',
                borderLeft: `3px solid ${CHART_COLORS[0]}`,
                backgroundColor: 'var(--info-soft)',
              }}
            >
              <span
                style={{
                  display: 'inline-block',
                  marginBottom: '4px',
                  fontFamily: 'var(--font-mono)',
                  fontSize: '0.7rem',
                  fontWeight: 700,
                  textTransform: 'uppercase',
                  letterSpacing: '0.02em',
                  color: CHART_COLORS[0],
                }}
              >
                Passo A · Reconstrução caridosa (steelman)
              </span>
              <p
                style={{
                  margin: 0,
                  fontFamily: 'var(--font-serif)',
                  fontSize: '0.98rem',
                  lineHeight: 1.65,
                  color: 'var(--ink)',
                }}
              >
                {response.steelmanStep}
              </p>
            </div>
          )}

          <div
            style={{
              padding: '12px 14px',
              borderRadius: 'var(--radius-sm)',
              borderLeft: `3px solid ${
                state.responseMode === 'steelman'
                  ? 'var(--ok)'
                  : state.responseMode === 'tecnica'
                    ? 'var(--info)'
                    : 'var(--warn)'
              }`,
              backgroundColor:
                state.responseMode === 'steelman'
                  ? 'var(--ok-soft)'
                  : state.responseMode === 'tecnica'
                    ? 'var(--surface)'
                    : 'var(--warn-soft)',
            }}
          >
            {response.steelmanStep && (
              <span
                style={{
                  display: 'inline-block',
                  marginBottom: '4px',
                  fontFamily: 'var(--font-mono)',
                  fontSize: '0.7rem',
                  fontWeight: 700,
                  textTransform: 'uppercase',
                  letterSpacing: '0.02em',
                  color: 'var(--ok)',
                }}
              >
                Passo B · Refutação calibrada no mérito
              </span>
            )}
            <p
              style={{
                margin: 0,
                fontFamily: 'var(--font-serif)',
                fontSize: '1.01rem',
                lineHeight: 1.68,
                color: 'var(--ink)',
              }}
            >
              {response.replyText}
            </p>
          </div>

          {/* Análise do efeito no leitor cético */}
          <div
            style={{
              display: 'flex',
              flexDirection: 'column',
              gap: '8px',
              paddingTop: '10px',
              borderTop: '1px solid var(--line)',
            }}
          >
            <strong
              style={{
                fontSize: '0.82rem',
                color: 'var(--ink)',
                letterSpacing: '0.01em',
              }}
            >
              Efeito no leitor cético
            </strong>
            <p
              style={{
                margin: 0,
                fontSize: '0.84rem',
                lineHeight: 1.55,
                color: 'var(--ink)',
              }}
            >
              {response.skepticEffect}
            </p>
            <div
              style={{
                paddingTop: '8px',
                borderTop: '1px dashed var(--line)',
                fontSize: '0.8rem',
                lineHeight: 1.5,
                color: 'var(--muted)',
              }}
            >
              <strong style={{ color: 'var(--ink)' }}>
                Devolução do ônus da prova:{' '}
              </strong>
              <span>{response.burdenQuestion}</span>
            </div>
          </div>
        </div>
      </VizPanel>

      {/* Painel 3: Comparador SVG dos 3 modos de resposta */}
      <VizPanel
        title="3. Comparador das Três Estratégias de Resposta"
        subtitle="Clique em qualquer estratégia no gráfico para alternar diretamente o modo ativo"
        caption="Força dialógica e persuasão de leitor cético crescem quando saímos do rótulo em latim para o steelman + refutação, enquanto o risco de espantalho cai drasticamente."
      >
        <ModeComparisonSvg
          analysis={analysis}
          activeMode={state.responseMode}
          onSelectMode={handleSelectMode}
        />
      </VizPanel>
    </LabShell>
  );
}

export const fallacySteelmanLabWidget: WidgetDefinition<FallacySteelmanLabProps> = {
  id: 'fallacy-steelman-lab',
  bookSlug: 'escrita-argumentacao',
  kind: 'interactive_lab',
  title: 'Laboratório de Falácias, Ônus da Prova e Steelmanning',
  propsSchema: fallacySteelmanLabPropsSchema,
  defaultProps: DEFAULT_FALLACY_STEELMAN_PROPS,
  Component: FallacySteelmanLab,
};

# Documentação do Projeto — Decisões, Achados e Reflexões

Este documento registra o caminho percorrido para construir o pipeline de
classificação de discurso de ódio sobre o HateBR, com ênfase em **por que**
cada decisão foi tomada, **quais alternativas foram descartadas** e **o que
os números revelaram**. O objetivo é servir como referência pessoal para
projetos futuros de PLN — não apenas registrar o que foi feito, mas o
raciocínio por trás.

> **Convenção de leitura.** Cada seção é estruturada como
> _contexto → alternativas → decisão → consequência observada_. Ao final
> de cada fase há uma seção **"o que isso ensina"** com o princípio
> generalizável.

---

## Sumário

1. [Exploração inicial dos dados](#1-exploração-inicial-dos-dados)
2. [Decisão sobre o split treino/validação/teste](#2-decisão-sobre-o-splittreinovalidaçãoteste)
3. [Arquitetura do projeto](#3-arquitetura-do-projeto)
4. [Parte 1 — Preprocessor](#4-parte-1--preprocessor)
5. [Parte 2 — Vectorizer](#5-parte-2--vectorizer)
6. [Parte 3 — Classifier](#6-parte-3--classifier)
7. [Fase 1 — Ablation study do pré-processamento](#7-fase-1--ablation-study-do-pré-processamento)
8. [Fase 1.5 — Combinação dos achados](#8-fase-15--combinação-dos-achados)
9. [Fase 2 — Comparação de vetorizadores](#9-fase-2--comparação-de-vetorizadores)
10. [Fase 3 — Comparação de classificadores](#10-fase-3--comparação-de-classificadores)
11. [Fase 4 — Tuning fino](#11-fase-4--tuning-fino)
12. [Fase 5 — Avaliação final no teste](#12-fase-5--avaliação-final-no-teste)
13. [Análise de erros qualitativa](#13-análise-de-erros-qualitativa)
14. [Limitações e próximos passos](#14-limitações-e-próximos-passos)
15. [Princípios generalizáveis para projetos de PLN](#15-princípios-generalizáveis-para-projetos-de-pln)

---

## 1. Exploração inicial dos dados

### Contexto

O HateBR contém 7.000 comentários do Instagram coletados de seis perfis
políticos brasileiros, anotados como ódio ou não-ódio.

### EDA dirigida

Em vez de explorar genericamente (linhas, colunas, nulos), a exploração
foi feita com **perguntas que informariam decisões de pré-processamento**.
Cada pergunta tinha uma decisão ligada:

| Pergunta                         | Achado                                            | Decisão impactada                                         |
| -------------------------------- | ------------------------------------------------- | --------------------------------------------------------- |
| URLs no corpus?                  | Apenas 2 ocorrências                              | Manter `remove_urls` por princípio de generalidade        |
| Emojis frequentes?               | 1.385 comentários com emoji; 7.098 emojis ao todo | Investir em `normalize_emojis` (foi escolhido `demojize`) |
| Diferença de CAPS entre classes? | Ódio tem 60% mais maiúsculas (6.4 vs 4.0 médias)  | Testar `lowercase=False` (acabou sendo crítico)           |
| Pontuação discrimina classes?    | Diferença mínima (0.367 vs 0.343)                 | Pontuação trazia pouco sinal; testar remover              |

### O que isso ensina

EDA genérica é desperdício. **Cada exploração deve estar amarrada a uma
decisão técnica que ela pode informar**. Em projetos de PLN, isso
significa explorar características do texto que mapeiam para etapas do
pipeline (case, pontuação, emojis, URLs, comprimento, vocabulário por
classe).

---

## 2. Decisão sobre o split treino/validação/teste

### Contexto

O dataset tem 7.000 exemplos de seis contas distintas. Distribuição de
ódio por conta varia de 23% (Haddad) a 67% (Carla Zambelli).

### Alternativas

**Opção A — Split estratificado por classe (escolhido):** mantém proporção
50/50 em cada split. Simples, alinhado com o enunciado.

**Opção B — Split por conta (group split):** garante que contas em treino
não aparecem em teste. Mais realista, mas é uma divergência do enunciado.

### Decisão e raciocínio

Foi adotado o **split estratificado simples (70/15/15)**, conforme o
enunciado. Mas com uma ressalva crítica registrada: como o dataset tem só
6 contas, há risco de **topic leakage** — comentários do mesmo post
compartilham vocabulário (nomes próprios, gírias da bolha política), e o
modelo pode aprender "vocabulário do tópico" em vez de "sinal de ódio
geral".

### Consequência observada

O F1 final no teste (0.8531) ficou apenas 0.6 ponto abaixo da validação
(0.8587). Isso sugere que o leakage, se presente, é moderado. Mas o número
real de generalização para um perfil novo (digamos, Lula em 2026)
provavelmente seria mais baixo.

### O que isso ensina

Em projetos com **estrutura de grupos** (clientes, autores, instituições),
um split aleatório pode contaminar a avaliação. A regra é: **se há uma
unidade natural de agrupamento que não pode aparecer em treino e teste
simultaneamente, use group split**. No HateBR, a unidade natural seria a
conta. Por aderência ao enunciado, isso virou ressalva, não decisão.

---

## 3. Arquitetura do projeto

### Decisões de design

**1. Cada componente é uma classe que recebe um config dict.**
Alternativa rejeitada: kwargs explícitos no construtor. Razão: configs
serializáveis (JSON, CSV) facilitam logging dos experimentos e
reprodutibilidade.

**2. `Experiment` orquestra prep → vec → clf, recebendo splits prontos.**
Alternativa rejeitada: a `Experiment` faz o split internamente. Razão:
splits pré-gerados garantem comparação justa entre múltiplas
configurações (mesmos dados, mesma seed) e evitam custo computacional
repetido.

**3. Output do `Preprocessor` é lista de tokens (não strings).**
Alternativa rejeitada: retornar strings. Razão: o consumidor é o
`Vectorizer`, e tokens já tokenizados garantem que **a tokenização
aconteça uma vez só, no Preprocessor** — sem inconsistência entre
componentes. Para usar com `CountVectorizer`/`TfidfVectorizer`, passa-se
`tokenizer=lambda x: x` para desativar a tokenização interna do sklearn.

### O que isso ensina

A arquitetura de um projeto de ML não é trivial. Decisões de **interface**
entre componentes (que tipo de dado um produz e o outro consome) impactam
mais que escolhas de modelo. O princípio guia: **cada artefato passa pela
fronteira de cada componente uma única vez**, sem retransformações
implícitas.

---

## 4. Parte 1 — Preprocessor

### Etapas implementadas

| Etapa                    | Parâmetro            | Valores possíveis                         |
| ------------------------ | -------------------- | ----------------------------------------- |
| Remover URLs             | `remove_urls`        | `True` / `False`                          |
| Normalizar emojis        | `normalize_emojis`   | `"demojize"` / `False`                    |
| Lowercase                | `lowercase`          | `True` / `False`                          |
| Remover pontuação        | `remove_punctuation` | `True` / `False`                          |
| Marcar negações          | `handle_negations`   | `True` / `False`                          |
| Remover stopwords        | `remove_stopwords`   | `False` / `True` / `"keep_negations"`     |
| Normalização morfológica | `normalization`      | `"stemming"` / `"lemmatization"` / `None` |

### Decisões críticas

**Demojize vs caractere literal.** Três estratégias foram consideradas
para emojis:

1. **Manter literal** (`🤢`): cada emoji é uma feature distinta. Simples,
   mas tokenização ingênua junta múltiplos emojis colados.
2. **Demojize** (`🤢` → `:nauseated_face:`): integra emoji ao pipeline de
   tokens normais, permite stemming/lemmatization, sobrevive à
   tokenização.
3. **Categoria semântica** (`🤢` → `EMOJI_NEG`): máxima generalização,
   mas injeta hipótese de polaridade (acoplamento com domínio).

**Decisão: demojize, com prefixo customizado.** O delimitador padrão da
biblioteca `emoji` (`:nome:`) quebra ao passar por `word_tokenize` (os
`:` são separados). A solução foi usar delimitadores `(" EMOJI_", " ")`,
que produzem tokens como `emoji_red_heart` — sem caracteres especiais.

**Janela fixa para `handle_negations`.** A alternativa era usar pontuação
como fronteira ("até o próximo `.`"), mas com `text.split()` ingênuo, a
pontuação fica grudada nos tokens. A janela fixa de **3 tokens** é o
padrão da literatura (Pang & Lee, 2002), funciona em texto natural onde
negações raramente afetam mais que 3-4 palavras, e simplifica a
implementação. Cada nova negação reseta o contador.

**Tokenização inteligente vs `split()`.** Inicialmente o split simples era
usado, mas exemplos reais revelaram pontuação grudada (`presidente,`,
`mas...`). Migrou-se para `nltk.word_tokenize`, que separa pontuação
corretamente. **Custo:** quebrava emojis no formato `:nome:` (os `:` viam
como tokens separados). **Solução:** mudar o formato dos emojis para
prefixo `emoji_` antes de tokenizar.

**Ordem das etapas.** A ordem é crítica e não-comutativa:

```
remove_urls → normalize_emojis → lowercase → tokenize →
remove_punctuation → handle_negations → remove_stopwords → normalization
```

Por quê?

- `handle_negations` precisa rodar **antes** de `remove_stopwords`, porque
  "não" é stopword. Se removida, não sobra marcador.
- `remove_stopwords` precisa rodar **antes** de `normalization`, porque
  a lista de stopwords está em forma original (`fomos`, não `fom`).
- `lowercase` precisa rodar **antes** de `remove_stopwords`, porque
  stopwords estão em minúsculas no NLTK.

### O que isso ensina

Em pipelines de pré-processamento, **a ordem das etapas é parte do design,
não detalhe**. Sempre desenhar o fluxo antes de codar, e testar quando a
ordem importa (input + saída esperada).

---

## 5. Parte 2 — Vectorizer

### Estratégias implementadas

| Strategy    | Hipótese de "significado"                                                                        |
| ----------- | ------------------------------------------------------------------------------------------------ |
| `bow`       | palavras são átomos independentes; significado = frequência                                      |
| `tfidf`     | mesmo que BoW, mas pondera por raridade no corpus                                                |
| `tfidf_svd` | TF-IDF + redução dimensional via SVD; significado = posição em espaço de tópicos                 |
| `w2v`       | palavras com contextos parecidos são parecidas; significado = vizinhança no espaço de embeddings |

### Decisão: treinar Word2Vec no corpus vs pré-treinado

**Pré-treinado (NILC):** vetores treinados em corpus enorme, mas pode não
conhecer tokens específicos do pipeline (`gostei_NEG`, `emoji_red_heart`).

**Treinar no corpus:** rápido, sem download, **conhece os tokens
customizados**. Custo: corpus pequeno (4.900 documentos no treino) limita
a qualidade dos vetores.

**Decisão: treinar no corpus.** A justificativa final foi a especificidade
dos tokens — pré-treinados nunca veriam `gostei_NEG`, e isso tornaria
inútil todo o investimento em `handle_negations`.

### Decisão: como integrar com sklearn

`CountVectorizer` e `TfidfVectorizer` esperam strings e tokenizam
internamente. Como o `Preprocessor` já produz tokens, há duas opções:

- **A.** Reconstruir strings (`" ".join(tokens)`) antes de passar.
- **B.** Desativar a tokenização interna via
  `tokenizer=lambda x: x, preprocessor=lambda x: x, token_pattern=None`.

**Decisão: opção B.** O tokenizer padrão do sklearn (regex `\b\w\w+\b`)
**descartaria** tokens com sublinhado (`gostei_NEG`, `emoji_red_heart`),
destruindo a feature engineering.

### O que isso ensina

Bibliotecas têm assumptions implícitas sobre seus inputs. Desativar
tokenização do sklearn parece "exótico", mas é o jeito correto quando você
controla o pipeline. **Sempre verificar se a biblioteca faz operações
silenciosas que você não quer.**

---

## 6. Parte 3 — Classifier

### Modelos suportados

| Nome             | Quando usar                                        |
| ---------------- | -------------------------------------------------- |
| `logreg`         | baseline forte para texto; rápido e estável        |
| `multinomial_nb` | rápido; funciona com BoW e TF-IDF                  |
| `bernoulli_nb`   | para BoW binário                                   |
| `svc`            | LinearSVC; competitivo com LogReg em alta dimensão |
| `rf`             | tree-based; útil com features densas (SVD, W2V)    |
| `lgbm`           | gradient boosting; estado da arte em ML tabular    |

### Decisão crítica: NB precisa de tratamento especial

`MultinomialNB` e `BernoulliNB` **não aceitam valores negativos**. Isso
exclui combinações com:

- TF-IDF + SVD (gera valores negativos)
- Word2Vec (vetores densos com componentes negativos)

A solução adotada foi fazer o config explicitar qual NB usar
(`multinomial_nb` ou `bernoulli_nb`), e o usuário ser responsável por
escolher uma combinação compatível.

### Modos de seleção de hiperparâmetros

- **`manual`**: hiperparâmetros explícitos no config (`{"C": 1.0}`).
- **`grid`**: GridSearchCV sobre `param_grid`, com cv interno.
- **`random`**: RandomizedSearchCV sobre `param_dist`, com `n_iter`.

A métrica primária para todos os modos é `f1_macro` (configurável via
`scoring`).

---

## 7. Fase 1 — Ablation study do pré-processamento

### Pergunta

Quais etapas de pré-processamento mais impactam o F1?

### Desenho experimental

- Baseline com **todas as etapas ativadas** (config "completo").
- Cada experimento desliga **uma etapa** e mede o delta.
- Vetorizador e classificador fixos: TF-IDF unigrams + LogReg(C=1.0).

### Resultados ordenados

| label                  | F1 macro   | Δ vs baseline |
| ---------------------- | ---------- | ------------- |
| sem lowercase          | 0.8504     | +0.0076       |
| sem remove_punctuation | 0.8485     | +0.0057       |
| sem handle_negations   | 0.8447     | +0.0019       |
| stopwords True         | 0.8437     | +0.0009       |
| **baseline**           | **0.8428** | —             |
| sem remove_urls        | 0.8428     | 0             |
| sem remove_stopwords   | 0.8399     | -0.0029       |
| sem demojize           | 0.8390     | -0.0038       |
| lemmatization          | 0.8360     | -0.0068       |
| minimalista            | 0.8323     | -0.0105       |
| sem normalization      | 0.8205     | -0.0223       |

### Insights

**1. Lowercase destruía sinal.** A EDA havia mostrado que ódio tem mais
maiúsculas. O resultado confirmou: deixar maiúsculas adicionou +0.8 ponto.
**A intuição da EDA bateu com o resultado experimental.**

**2. Stemming é a etapa MAIS importante** (-2.2 pontos sem ele). Agrega
variações morfológicas (`gostei`, `gostou`, `gostamos` → `gost`),
reduzindo vocabulário e melhorando generalização.

**3. Lemmatization piora vs stemming** (0.8360 vs 0.8428). Em corpus
pequeno e textos curtos, a "agressividade" do stemming junta mais features
relacionadas. Lemmatization também é **57x mais lenta** (87s vs 1.5s).

**4. Handle_negations sozinho foi marginal** (-0.002). Em textos curtos,
a janela de 3 tokens é redundante porque a frase inteira está perto da
negação.

**5. Remove_punctuation piorou ao ser ativada.** Pequeno sinal sutil que
estávamos descartando.

### O que isso ensina

**Intuições de domínio (EDA) precisam ser testadas empiricamente.** A
intuição "lowercase ajuda" é universal, mas no HateBR estava errada.
Sempre verificar.

**Stemming agressivo > lemmatization conservadora em corpus pequeno.** A
sabedoria popular ("lemmatization é melhor") só vale com dados
suficientes. Em projetos com 5.000 documentos ou menos, stemming costuma
ganhar.

---

## 8. Fase 1.5 — Combinação dos achados

### Pergunta

Os ganhos das ablações se somam quando combinados?

### Resultado

```
só sem_lowercase             0.8504  ← VENCEDOR
candidata + handle_negations 0.8485
candidata combinada          0.8466
candidata sem demojize       0.8429
baseline_fase1               0.8428
candidata sem stemming       0.8043
```

### Insight

**Os achados não se somaram.** A configuração "candidata combinada" (que
removia lowercase, remove_punctuation e handle_negations simultaneamente)
ficou pior que apenas "sem lowercase". Isso confirma o **limite do
ablation study**: os efeitos das etapas se sobrepõem, e remover múltiplas
não traz ganho linear.

### Decisão

Adotada como vencedora a config **"sem lowercase"** sozinha — uma única
mudança vs o baseline original.

### O que isso ensina

**Ablation study mede efeitos isolados, não interações.** Para capturar
interações, seria necessário grid completo (caro). Em projetos reais, fazer
ablation simples + 1-2 rodadas de combinação focada é o trade-off
pragmático.

---

## 9. Fase 2 — Comparação de vetorizadores

### Pergunta

Dada a melhor config de pré-processamento, qual vetorização performa melhor?

### Resultados ordenados

| label              | F1 macro   | n_features |
| ------------------ | ---------- | ---------- |
| **tfidf_unigrams** | **0.8504** | 6.808      |
| bow_binary         | 0.8447     | 6.808      |
| tfidf_bigrams      | 0.8437     | 10.000     |
| bow_basic          | 0.8409     | 6.808      |
| tfidf_trigrams     | 0.8379     | 20.000     |
| tfidf_no_sublinear | 0.8342     | 10.000     |
| tfidf_svd_300      | 0.8160     | 300        |
| tfidf_svd_100      | 0.7970     | 100        |
| tfidf_svd_50       | 0.7895     | 50         |
| w2v_skipgram_100   | 0.7872     | 100        |
| w2v_cbow_100       | 0.7032     | 100        |

### Insights

**1. Unigramas venceram bigramas no HateBR.** Contraintuitivo: a
literatura diz que bigramas ajudam em sentiment analysis. A explicação:
o `handle_negations` da config vencedora **já cria pseudo-bigramas**
(`gostei_NEG`). Adicionar bigramas reais (`não gostei`) é redundante e
infla o vocabulário com features raras (ruído). **Investimento em feature
engineering customizada substituiu efetivamente os bigramas.**

**2. BoW binary surpreendentemente competitivo.** Em textos curtos,
palavras raramente se repetem. A diferença entre "filme aparece 1x" e "2x"
é irrelevante. Binarizar (presença/ausência) já captura tudo. TF-IDF é
overkill no HateBR.

**3. SVD destruiu performance** (todas as variantes piores que TF-IDF
puro). SVD comprime informação, e em texto **as features importantes são
esparsas** — palavras-chave aparecem em poucos documentos mas são
discriminativas. A compressão dilui esse sinal.

**4. Word2Vec foi o pior** (CBOW: 0.703, perda de 15 pontos). Três
razões: (a) corpus pequeno demais para aprender embeddings de qualidade;
(b) média de tokens dilui o sinal; (c) tokens customizados (`gostei_NEG`,
`emoji_red_heart`) viram ruído sem dados suficientes.

### O que isso ensina

**Em sentiment analysis com classificadores clássicos, TF-IDF/BoW dominam
embeddings agregados.** Word2Vec só faz sentido em deep learning (que usa
contexto sequencial) ou com pré-treinados em corpus grande.

**Mais features ≠ mais informação.** Trigramas pioraram apesar de mais
features. Bigramas pioraram apesar de mais features. **A qualidade da
feature importa mais que a quantidade.**

---

## 10. Fase 3 — Comparação de classificadores

### Pergunta

Qual classificador performa melhor com a melhor combinação prep + vec?

### Desenho

Foram testados os 5 modelos do enunciado em **dois grupos**:

- Grupo A: todos com TF-IDF unigrams (vencedor da Fase 2)
- Grupo B: modelos exceto NB com TF-IDF + SVD (300 dims)

A hipótese era que tree-based (RF, LGBM) melhorariam com SVD (matriz
densa, baixa dimensão).

### Resultados

| label                     | F1 macro   |
| ------------------------- | ---------- |
| **TFIDF + MultinomialNB** | **0.8587** |
| TFIDF + LinearSVC         | 0.8505     |
| TFIDF + LogReg            | 0.8504     |
| TFIDF + RandomForest      | 0.8276     |
| SVD + LogReg              | 0.8189     |
| SVD + LinearSVC           | 0.8181     |
| SVD + LightGBM            | 0.8123     |
| SVD + RandomForest        | 0.7990     |
| TFIDF + LightGBM          | 0.7980     |

### Insights

**1. Naive Bayes liderou.** Não foi acidente — venceu com margem
confortável (0.8 ponto sobre o segundo). Razões: textos curtos (overlap
baixo entre palavras = independência condicional pouco violada), features
discriminativas individualmente (ofensas, emojis), dataset balanceado, e
**poucos hiperparâmetros sensíveis** (alpha=1.0 já é ótimo).

**2. A hipótese tree-based + SVD foi parcialmente refutada.**

- RandomForest **piorou** com SVD (-2.86 pontos)
- LightGBM **melhorou** com SVD (+1.43 pontos)

Mas mesmo o melhor tree-based (LGBM + SVD) ficou **bem abaixo** do pior
linear (LogReg/SVC com TF-IDF). **Modelos lineares dominam em texto.**

**3. SVD prejudica também os lineares.** LogReg e SVC perderam ~3 pontos
com SVD. Confirma que SVD destrói features esparsas discriminativas
**universalmente**, não só para tree-based.

### O que isso ensina

**A escolha de modelo deve ser conjunta com a vetorização.** Quem usaria
LightGBM com TF-IDF "porque LGBM é estado da arte" obteria 0.798 — pior
que tudo. Em texto clássico, "mais sofisticado ≠ melhor".

**NB é frequentemente subestimado.** É comum tratá-lo como "baseline a
ser superado". No HateBR, é o vencedor. Sempre incluir NB na lista de
candidatos.

---

## 11. Fase 4 — Tuning fino

### Pergunta

Tuning de hiperparâmetros muda o vencedor?

### Resultado

| modelo        | F1 default | F1 tunado | best_params                 |
| ------------- | ---------- | --------- | --------------------------- |
| MultinomialNB | 0.8587     | 0.8587    | `alpha=1.0, fit_prior=True` |
| LogReg        | 0.8504     | 0.8505    | `C=10.0, penalty=l2`        |
| LinearSVC     | 0.8505     | 0.8505    | `C=1.0, loss=squared_hinge` |

### Insights

**1. Tuning teve ganho mínimo.** Praticamente zero para todos. O
`best_params` do NB é exatamente o default.

**2. NB se manteve vencedor.** Margem de 0.8 ponto sobre o segundo.

### O que isso ensina

**Quando preprocessing e vectorization estão bem feitos, tuning de
classificador clássico tem retorno marginal.** O orçamento de otimização
deveria ir primeiro para representação (preprocessing + vectorization),
e só depois para hiperparâmetros do modelo. Esse é um princípio clássico
em ML que a experiência empírica confirmou.

---

## 12. Fase 5 — Avaliação final no teste

### Configuração vencedora

```python
{
    "prep": {
        "lowercase": False,
        "remove_urls": True,
        "normalize_emojis": "demojize",
        "remove_punctuation": True,
        "handle_negations": True,
        "remove_stopwords": "keep_negations",
        "normalization": "stemming",
    },
    "vec": {
        "strategy": "tfidf",
        "sublinear_tf": True,
        "ngram_range": (1, 1),
        "max_features": 10000,
        "norm": "l2",
    },
    "clf": {
        "model": "multinomial_nb",
        "mode": "manual",
        "params": {"alpha": 1.0, "fit_prior": True},
    },
}
```

### Decisão metodológica

Antes de avaliar no teste, o modelo foi treinado em **treino + validação
combinados** (5.950 exemplos). Razão: máximo aproveitamento de dados, já
que todas as decisões de seleção já tinham sido tomadas.

### Resultados

| Métrica     | Valor      |
| ----------- | ---------- |
| F1 macro    | **0.8531** |
| Acurácia    | 0.8533     |
| F1 não-ódio | 0.8469     |
| F1 ódio     | 0.8592     |

**Confusion matrix:**

```
                  Pred não-ódio  Pred ódio
Real não-ódio          426           99
Real ódio               55          470
```

### Análise

**Diferença validação → teste: -0.0056.** Quase nada. Indica que o
validation set overfitting foi mínimo, e o modelo generaliza bem.

**Assimetria de erros.** 99 falsos positivos vs 55 falsos negativos. O
modelo erra quase 80% mais para "ódio" — é "agressivo" na detecção.

### O que isso ensina

**A diferença pequena entre validação e teste é resultado direto de fazer
muitas decisões cuidadosas, não de sorte.** Pipeline em fases (não
otimizar tudo junto), splits estratificados, métricas consistentes:
todas essas escolhas pagaram em estabilidade.

---

## 13. Análise de erros qualitativa

Ver os erros revelou **5 limitações fundamentais** do modelo clássico.

### Falsos positivos (não-ódio classificado como ódio)

**Padrão 1 — Tristeza/lamento confundidos com ódio.**

Exemplo: _"Só de pensar que perdemos esse presidente....💔"_

O modelo confunde **emoção negativa** com **ódio**. Aprendeu correlação
("textos com emoção forte tendem a ser ódio") mas não causalidade
("ódio é ataque direcionado a alguém").

**Padrão 2 — Crítica política sem ataque.**

Exemplo: _"Projeto do George Soros, patrocinador da esquerda no mundo."_

Vocabulário compartilhado entre crítica política legítima e ódio
político — mesmas palavras, intenções diferentes.

**Padrão 3 — Negação sutil não capturada.**

Exemplo: _"Não precisamos ficar vendo a imagem disso."_

`handle_negations` com janela fixa não captura esses padrões.

### Falsos negativos (ódio classificado como não-ódio)

**Padrão 4 — Hashtags e neologismos pejorativos.**

Exemplos: _"#DEPUTADADECEPÇÃOTRAÍRA"_, _"esquerdopatas piram"_,
_"sujeito desomano"_.

Tokens raros que não aparecem o suficiente no treino para o modelo
aprender sua polaridade.

**Padrão 5 — Ódio em linguagem culta/codificada.**

Exemplos: _"Tanto branco com alma negra..."_,
_"Obaaaaaa. Por na parede de casa... Espantar os mosquitos, baratas..."_

Sarcasmo, ironia e desumanização figurativa. Modelo bag-of-words não
captura significado pragmático.

### Implicações

Cada padrão de erro mapeia para **uma classe de modelo que poderia
resolvê-lo**:

| Limitação             | Solução possível                             |
| --------------------- | -------------------------------------------- |
| Negação sutil         | Modelos contextuais (BERT/BERTimbau)         |
| Sarcasmo/ironia       | Modelos com noção de pragmática              |
| Neologismos políticos | Subword tokenization (BPE, FastText)         |
| Hashtags compostas    | Tokenizadores customizados                   |
| Vocabulário tópico    | Datasets maiores + dados out-of-distribution |

### O que isso ensina

**Análise de erros qualitativa é o que separa um projeto de número 7
("rodei o modelo, deu 0.85") de um projeto de número 10 ("entendi por
que erra e o que faria diferente").** É inútil reportar só métricas — o
que define qualidade é entender o **comportamento** do modelo.

---

## 14. Limitações e próximos passos

### Limitações conhecidas

**1. Topic leakage potencial.** O dataset tem 6 contas, e o split foi
estratificado por classe (não por conta). Comentários no mesmo post podem
compartilhar vocabulário tópico, e o modelo pode estar aprendendo
"vocabulário do tópico" em vez de "sinal de ódio geral". Em produção
(perfil novo), o F1 provavelmente seria mais baixo.

**2. Bias para a classe ódio.** O modelo erra quase 80% mais como falso
positivo (99 vs 55 falsos negativos). Para uso em moderação automática,
o ajuste de threshold (`predict_proba` + cutoff) poderia compensar.

**3. Modelos lineares têm limites estruturais.** Sarcasmo, ironia e
contexto pragmático estão fora do alcance de bag-of-words. Para subir de
0.85 para 0.90+, é necessário sair de modelos clássicos.

**4. Lemmatization não foi adotada.** Foi pior empiricamente, mas isso é
específico do HateBR (corpus pequeno). Em projetos com mais dados,
lemmatization volta a ganhar.

### Próximos passos para investigação futura

1. **Group split por conta** — para medir generalização real.
2. **BERTimbau** — modelo contextual em PT-BR; provável salto de 5-10
   pontos.
3. **Lexicons de toxicidade em PT-BR** — para capturar gírias políticas
   raras.
4. **Threshold tuning** — para balancear precisão/recall conforme uso.
5. **Active learning** — anotar exemplos confusos para iteração.

---

## 15. Princípios generalizáveis para projetos de PLN

Síntese dos achados deste projeto, formulada como princípios reutilizáveis.

### Sobre dados e exploração

1. **EDA dirigida por decisões.** Não explorar genericamente; cada
   exploração responde a uma pergunta sobre uma decisão técnica futura.
2. **Investigar a estrutura social do dataset.** Quem produziu? Há
   grupos? O risco de leakage está sempre presente em datasets coletados
   de comunidades.

### Sobre arquitetura

3. **Componentes recebem configs serializáveis.** Logs de experimentos
   ficam triviais.
4. **Dados estáveis, configs variáveis.** Splits são gerados uma vez;
   experimentos só variam configurações.
5. **Cada componente atravessa a fronteira uma vez só.** Tokenização,
   lowercase, etc. acontecem em um lugar definido — não retransformados
   silenciosamente por bibliotecas downstream.

### Sobre pré-processamento

6. **Ordem das etapas é parte do design.** Desenhar o fluxo antes de
   codar.
7. **Intuições universais (lowercase ajuda) precisam ser testadas no
   contexto.** Ablation study é barato e revela contraintuições.
8. **Stemming agressivo > lemmatization em corpus pequeno.** A regra
   "sempre lemmatize" é falsa.

### Sobre vetorização

9. **Em texto, qualidade da feature > quantidade.** Mais ngramas, mais
   max_features, mais SVD components — nada disso melhora se as features
   não são informativas.
10. **TF-IDF/BoW dominam embeddings agregados em modelos clássicos.**
    Embeddings só ganham com deep learning ou pré-treinados em corpus
    grande.
11. **Feature engineering customizada (handle_negations, demojize) pode
    substituir features estatísticas (bigramas).**

### Sobre modelos

12. **Naive Bayes é frequentemente subestimado.** Sempre incluir nos
    baselines.
13. **Modelos lineares dominam em texto esparso de alta dimensão.** RF e
    LGBM são piores em texto que em ML tabular.
14. **A escolha do modelo deve considerar a vetorização.** Tree-based +
    matriz densa (SVD) vs lineares + matriz esparsa (TF-IDF) — combinações
    diferentes têm trade-offs diferentes.

### Sobre experimentação

15. **Pipeline em fases > grid completo.** Cada fase responde a uma
    pergunta clara. O grid completo (todas combinações) é caro e a
    análise vira impossível.
16. **Ablation study mede efeitos isolados, não interações.** Sempre
    fazer 1-2 rodadas de combinação focada após o ablation.
17. **Quando preprocessing e vectorization estão bem feitos, tuning de
    classificador tem retorno marginal.** Investir o orçamento de
    otimização nessa ordem: representação > modelo > hiperparâmetros.

### Sobre avaliação

18. **O conjunto de teste é sagrado.** Toque uma única vez, no fim. Toda
    decisão antes disso usa só treino + validação.
19. **F1 macro é a métrica padrão para classificação balanceada com
    múltiplas classes importantes.** Acurácia esconde assimetrias.
20. **Análise de erros qualitativa é o que separa um projeto técnico de
    um projeto científico.** Métricas dizem **quanto** o modelo erra;
    análise de erros diz **por quê**.

---

_Documento gerado a partir do processo iterativo de construção do
pipeline. Última atualização: ao fim da Fase 5._

Contexto

Em projetos reais de análise de sentimentos, a escolha do pré-processamento e da vetorização impacta o desempenho tanto quanto, ou mais do que, a escolha do modelo clássico. Um pipeline bem projetado testa sistematicamente essas combinações e seleciona automaticamente a melhor configuração para o problema em mãos. Neste exercício, você vai construir esse pipeline do zero.

Objetivo

Implementar um pipeline dinâmico e configurável que:

Aplique diferentes estratégias de pré-processamento ao mesmo corpus

Vetorize o texto com abordagens distintas

Treine múltiplos classificadores sobre cada combinação

Compare os resultados de forma estruturada e produza uma análise crítica

Dataset para Teste

Utilize um dos seguintes datasets (mas deve funcionar para qualquer um):

B2W-Reviews01 — avaliações de e-commerce em PT-BR (binarizar nota 1–5 em positivo/negativo)

HatEval 2019 PT — detecção de discurso de ódio em tweets em português

IMDB Dataset — reviews de filmes em inglês (se preferir trabalhar em EN)

O dataset deve ser dividido em treino (70%) / validação (15%) / teste (15%), com estratificação pela classe. O conjunto de teste só deve ser usado na avaliação final — nunca para selecionar configurações.

Ferramentas permitidas e recomendadas

Você não precisa implementar nenhuma das etapas de pré-processamento ou vetorização do zero. Use as bibliotecas já consolidadas para cada técnica. Documente e justifiqu as escolhas.

Parte 1 — Pré-processamento configurável

Implemente uma classe Preprocessor que receba um dicionário de configuração e aplique as etapas correspondentes.

Valores possíveis recomendados (podem sugerir melhorias):

Parâmetros do Preprocessor:

lowercase → True / False

remove_stopwords → True / False / "keep_negations"

normalization → "stemming" / "lemmatization" / None

handle_negations → True / False

remove_urls → True / False

normalize_emojis → True / False (aqui é necessário selecionar uma ou mais técnicas mais eficazes)

Sobre "keep_negations": remover stopwords normalmente, mas preservar explicitamente palavras como "não", "nunca", "jamais" e "nem" — determinantes para o sentimento.

Sobre handle_negations: marcar tokens seguintes a uma negação com sufixo \_NEG (ex: "não gostei" → ["não", "gostei_NEG"]), de modo que o vetorizador trate "gostei" e "gostei_NEG" como features distintas.

Parte 2 - Vetorização configurável

Implemente uma classe Vectorizer que suporte as seguintes estratégias:

BoW — parâmetros binary (True/False) e max_features.

TF-IDF — parâmetros sublinear_tf (True/False), ngram_range, max_features e norm.

TF-IDF + TruncatedSVD — aplicar redução de dimensionalidade após o TF-IDF, variando as dimensões do SVD entre 50, 100 e 300.

Word2Vec (média dos tokens) — representar cada texto pela média dos vetores de seus tokens. Utilize os embeddings pré-treinados do NILC para PT-BR ou GloVe 100d para EN. Como alternativa, treine os embeddings no próprio corpus e compare os resultados.

Parte 3 — Modelos

Implemente uma classe Classifier que encapsule os classificadores clássicos baseados em features e gerencie a estratégia de seleção de hiperparâmetros. Os classificadores suportados devem ser no mínimo:

Naive Bayes (MultinomialNB ou BernoulliNB conforme a vetorização)

Regressão Logística

LinearSVC

Random Forest

LightGBM

A classe deve receber um dicionário de configuração indicando qual classificador usar e como seus hiperparâmetros devem ser selecionados.

Duas modalidades são suportadas:

Manual — os hiperparâmetros são definidos explicitamente no dicionário de configuração, por exemplo {"C": 1.0} para Regressão Logística ou {"n_estimators": 200} para Random Forest. Útil para testar hipóteses específicas.

Automatizada — a classe aplica uma técnica de busca sobre um espaço de hiperparâmetros pré-definido e seleciona automaticamente a melhor configuração segundo o F1-macro na validação. As estratégias suportadas devem ser pelo menos GridSearchCV, para espaços pequenos, e RandomizedSearchCV, para espaços maiores. O uso de otimização bayesiana via optuna ou scikit-optimize é permitido e incentivado como alternativa mais eficiente.s

O produto principal do exercício é um projeto Python reutilizável, organizado de forma modular e com código limpo o suficiente para ser importado e utilizado em outros contextos sem modificações. Não se trata de um script ou notebook descartável, o objetivo é entregar algo que outra pessoa consiga instalar, entender e usar. A documentação é importante.

O projeto deve ter estrutura clara de arquivos, dependências declaradas e um README com instruções de uso. O critério informal é: se um colega clonar o repositório e seguir o README, ele deve conseguir instanciar o pipeline, treinar e avaliar um modelo em menos de dez minutos, sem precisar pedir ajuda.

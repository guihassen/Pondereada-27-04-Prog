# Hate Speech Pipeline — HateBR

Pipeline modular e configurável para classificação de discurso de ódio em
comentários do Instagram em português brasileiro, baseado no dataset HateBR.

O projeto compara sistematicamente combinações de pré-processamento,
vetorização e classificação clássica de texto. Cada componente é uma classe
independente que recebe um dicionário de configuração, permitindo reproduzir
qualquer experimento alterando apenas o config.

> Para a discussão das decisões de projeto, achados experimentais e
> reflexões sobre PLN, veja [`DOCUMENTACAO.md`](./DOCUMENTACAO.md).

## Como instalar

### Pré-requisitos

- Python ≥ 3.10
- Acesso ao dataset HateBR (`hatebr.csv`)

### Passos

```bash
# 1. Clone o repositório
git clone <url-do-repo>
cd hate-speech-pipeline

# 2. Crie e ative um ambiente virtual
python -m venv .venv
source .venv/bin/activate          # Linux/macOS
# .venv\Scripts\activate           # Windows

# 3. Instale as dependências
pip install -r streamlit_app/requirements.txt
# ou, se houver pyproject.toml:
# pip install -e .

# 4. Baixe os recursos do NLTK e do spaCy (uma vez)
python -c "import nltk; nltk.download('stopwords'); nltk.download('rslp'); nltk.download('punkt_tab')"
python -m spacy download pt_core_news_sm

# 5. Coloque o dataset no lugar esperado
mkdir -p data/raw
# copie hatebr.csv para data/raw/hatebr.csv
```

### Dependências principais

| Pacote                      | Uso                                                    |
| --------------------------- | ------------------------------------------------------ |
| `pandas`, `numpy`           | manipulação de dados                                   |
| `scikit-learn`              | vetorização, classificadores, busca de hiperparâmetros |
| `nltk`                      | stopwords PT, stemmer RSLP, tokenização                |
| `spacy` + `pt_core_news_sm` | lematização                                            |
| `emoji`                     | normalização de emojis (demojize)                      |
| `gensim`                    | Word2Vec                                               |
| `lightgbm`                  | classificador LGBM                                     |
| `streamlit`                 | interface web interativa                               |

## Como rodar

Há duas formas de usar o pipeline: via **interface Streamlit** (mais visual
e interativa) ou via **código Python direto** (para integração ou scripts).

### Opção A — Interface Streamlit (recomendado para demo)

A interface permite fazer upload de qualquer dataset binário, escolher
configurações pré-definidas ou editar parâmetros manualmente, e visualizar
resultados (métricas, matriz de confusão, análise de erros).

A partir da raiz do repositório:

```bash
streamlit run streamlit_app/app.py
```

O app abrirá automaticamente em `http://localhost:8501`.

**Páginas disponíveis:**

- **📤 Testar Pipeline** — upload de CSV + treino do pipeline + análise de
  resultados
- **📊 Resultados HateBR** — visualização interativa das 5 fases
  experimentais com gráficos e insights

**Requisitos do CSV (página Testar Pipeline):**

- Pelo menos uma coluna de texto e uma coluna de label
- Label binário (2 classes). Suporta automaticamente:
  - `0` / `1`
  - `True` / `False`
  - Strings (`"hate"` / `"non-hate"`, etc.)
- Mínimo recomendado: 500 exemplos
- Sem limite máximo, mas datasets grandes podem demorar

### Opção B — Código Python

#### Exemplo mínimo

```python
import pandas as pd
from src.hate_pipeline.utils import stratified_split
from src.hate_pipeline.preprocessing import Preprocessor
from src.hate_pipeline.vectorization import Vectorizer
from src.hate_pipeline.classification import Classifier
from sklearn.metrics import f1_score

# 1. Carregar e dividir os dados
df = pd.read_csv("data/raw/hatebr.csv")
X_train, X_val, X_test, y_train, y_val, y_test = stratified_split(
    df, text_col="comentario", label_col="label_final"
)

# 2. Pré-processamento
prep = Preprocessor({
    "lowercase": False,
    "remove_urls": True,
    "normalize_emojis": "demojize",
    "remove_punctuation": True,
    "handle_negations": True,
    "remove_stopwords": "keep_negations",
    "normalization": "stemming",
})
tokens_train = prep.transform(X_train)
tokens_val = prep.transform(X_val)

# 3. Vetorização
vec = Vectorizer({
    "strategy": "tfidf",
    "sublinear_tf": True,
    "ngram_range": (1, 1),
    "max_features": 10000,
    "norm": "l2",
})
X_train_vec = vec.fit_transform(tokens_train)
X_val_vec = vec.transform(tokens_val)

# 4. Classificação
clf = Classifier({
    "model": "multinomial_nb",
    "mode": "manual",
    "params": {"alpha": 1.0, "fit_prior": True},
})
clf.fit(X_train_vec, y_train)

# 5. Avaliação
y_pred = clf.predict(X_val_vec)
print(f"F1 macro: {f1_score(y_val, y_pred, average='macro'):.4f}")
```

#### Rodando experimentos em lote

A classe `Experiment` orquestra prep → vec → clf, e a função
`run_experiments` itera sobre uma lista de configurações e devolve um
DataFrame consolidado com métricas:

```python
from src.hate_pipeline.pipeline import run_experiments

configs = [
    {"label": "exp_a", "prep": {...}, "vec": {...}, "clf": {...}},
    {"label": "exp_b", "prep": {...}, "vec": {...}, "clf": {...}},
]

resultados = run_experiments(configs, X_train, y_train, X_val, y_val)
print(resultados[["label", "f1_macro", "tempo_segundos"]])
```

#### Modos de seleção de hiperparâmetros

O `Classifier` suporta três modos via a chave `mode` no config:

```python
# Manual: hiperparâmetros explícitos
{"model": "logreg", "mode": "manual", "params": {"C": 1.0}}

# GridSearch: testa todas as combinações
{"model": "logreg", "mode": "grid",
 "param_grid": {"C": [0.1, 1.0, 10.0], "penalty": ["l2"]},
 "cv": 5, "scoring": "f1_macro"}

# RandomizedSearch: amostra n combinações
{"model": "rf", "mode": "random",
 "param_dist": {"n_estimators": [50, 100, 200, 500],
                "max_depth": [None, 10, 20, 50]},
 "n_iter": 10, "cv": 5}
```

## Estrutura do projeto

```
hate-speech-pipeline/
├── README.md                       # este arquivo
├── DOCUMENTACAO.md                 # narrativa de decisões e achados
├── data/
│   ├── raw/
│   │   └── hatebr.csv              # dataset original (não versionado)
│   └── processed/                  # splits salvos (opcional)
├── src/
│   └── hate_pipeline/
│       ├── __init__.py
│       ├── utils.py                # split, helpers de I/O
│       ├── preprocessing.py        # classe Preprocessor (Parte 1)
│       ├── vectorization.py        # classe Vectorizer (Parte 2)
│       ├── classification.py       # classe Classifier (Parte 3)
│       └── pipeline.py             # Experiment + run_experiments
├── notebooks/                      # narrativa em fases (opcional)
├── streamlit_app/                  # interface web
│   ├── app.py                      # página inicial
│   ├── pages/
│   │   ├── 1_📤_Testar_Pipeline.py
│   │   ├── 2_📊_Resultados_HateBR.py
│   │
│   ├── requirements.txt
│   └── README.md
└── experiments/
    └── results/                    # CSVs de cada fase
        ├── fase1.csv
        ├── fase1_5.csv
        ├── fase2.csv
        ├── fase3.csv
        ├── fase4.csv
        └── fase5_final.json
```

### Responsabilidades por módulo

| Módulo              | Classe / Função                 | Responsabilidade                                       |
| ------------------- | ------------------------------- | ------------------------------------------------------ |
| `preprocessing.py`  | `Preprocessor`                  | aplica etapas configuráveis e devolve listas de tokens |
| `vectorization.py`  | `Vectorizer`                    | converte tokens em matriz (BoW, TF-IDF, SVD, W2V)      |
| `classification.py` | `Classifier`                    | treina modelo escolhido e seleciona hiperparâmetros    |
| `pipeline.py`       | `Experiment`, `run_experiments` | orquestra o ciclo prep → vec → clf → métrica           |
| `utils.py`          | `stratified_split`              | gera splits 70/15/15 estratificados                    |

### Configurações suportadas

**Preprocessor:**

| Chave                | Valores                                   | Descrição                                                         |
| -------------------- | ----------------------------------------- | ----------------------------------------------------------------- |
| `lowercase`          | `True` / `False`                          | converte para minúsculas                                          |
| `remove_urls`        | `True` / `False`                          | remove URLs via regex                                             |
| `normalize_emojis`   | `"demojize"` / `False`                    | converte emojis em tokens textuais (`emoji_red_heart`)            |
| `remove_punctuation` | `True` / `False`                          | remove tokens de pontuação após tokenização                       |
| `handle_negations`   | `True` / `False`                          | adiciona sufixo `_NEG` aos N tokens após uma negação (janela = 3) |
| `remove_stopwords`   | `False` / `True` / `"keep_negations"`     | remove stopwords; o terceiro modo preserva marcadores de negação  |
| `normalization`      | `"stemming"` / `"lemmatization"` / `None` | RSLP (NLTK) ou spaCy                                              |

**Vectorizer:**

| Strategy      | Parâmetros                                            |
| ------------- | ----------------------------------------------------- |
| `"bow"`       | `binary`, `max_features`                              |
| `"tfidf"`     | `sublinear_tf`, `ngram_range`, `max_features`, `norm` |
| `"tfidf_svd"` | parâmetros do TF-IDF + `svd_components`               |
| `"w2v"`       | `w2v_dim`, `w2v_window`, `w2v_min_count`, `w2v_sg`    |

**Classifier (`model`):**

- `"logreg"` (Logistic Regression)
- `"multinomial_nb"` (Multinomial Naive Bayes)
- `"bernoulli_nb"` (Bernoulli Naive Bayes)
- `"svc"` (LinearSVC)
- `"rf"` (Random Forest)
- `"lgbm"` (LightGBM)

## Reprodutibilidade

Todos os componentes aceitam `random_state` (default `42`). O split é
estratificado por classe e reprodutível.

## Resultado de referência

Configuração vencedora encontrada para o HateBR após as fases 1–4:

```python
config_vencedora = {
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

**F1 macro no conjunto de teste: 0.8531.**

A discussão completa dos experimentos, decisões e limitações está em
[`DOCUMENTACAO.md`](./DOCUMENTACAO.md).

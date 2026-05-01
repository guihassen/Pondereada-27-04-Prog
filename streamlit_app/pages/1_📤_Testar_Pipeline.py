"""Página de teste do pipeline com dataset customizado."""

import time
import  sys
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from sklearn.metrics import (
    f1_score,
    accuracy_score,
    classification_report,
    confusion_matrix,
)

# Componentes do pipeline
from src.hate_pipeline.utils import stratified_split
from src.hate_pipeline.preprocessing import Preprocessor
from src.hate_pipeline.vectorization import Vectorizer
from src.hate_pipeline.classification import Classifier

warnings.filterwarnings("ignore")

# Sobe 3 níveis a partir deste arquivo (1_Testar_Pipeline.py -> pages -> streamlit_app -> Raiz)
root_dir = Path(__file__).resolve().parent.parent.parent

# Adiciona a pasta raiz aos caminhos que o Python vasculha
if str(root_dir) not in sys.path:
    sys.path.append(str(root_dir))

st.set_page_config(page_title="Testar Pipeline", page_icon="📤", layout="wide")
st.title("📤 Testar Pipeline com Seu Dataset")

# ============================================================
# Perfis pré-definidos
# ============================================================

PROFILES = {
    "Rápido": {
        "descricao": "Configuração mínima, treino em segundos. Ideal para "
        "testar rapidamente se o pipeline funciona com seu dataset.",
        "prep": {
            "lowercase": True,
            "remove_urls": True,
            "remove_punctuation": True,
        },
        "vec": {
            "strategy": "tfidf",
            "max_features": 5000,
            "ngram_range": (1, 1),
            "norm": "l2",
        },
        "clf": {
            "model": "logreg",
            "mode": "manual",
            "params": {"C": 1.0},
            "random_state": 42,
        },
    },
    "Balanceado": {
        "descricao": "Configuração intermediária com etapas linguísticas "
        "completas. Trade-off bom entre tempo e qualidade.",
        "prep": {
            "lowercase": True,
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
    },
    "Completo (vencedor HateBR)": {
        "descricao": "Configuração vencedora descoberta nas 5 fases sobre o "
        "HateBR. Inclui handle_negations, demojize, stemming. NB + TF-IDF.",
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
    },
}

MODELOS = {
    "logreg": "Logistic Regression",
    "multinomial_nb": "Multinomial Naive Bayes",
    "bernoulli_nb": "Bernoulli Naive Bayes",
    "svc": "LinearSVC",
    "rf": "Random Forest",
    "lgbm": "LightGBM",
}

VETORIZADORES = {
    "bow": "Bag of Words",
    "tfidf": "TF-IDF",
    "tfidf_svd": "TF-IDF + SVD (dimensão reduzida)",
    "w2v": "Word2Vec (média dos tokens)",
}

# ============================================================
# 1. Upload do CSV
# ============================================================

st.markdown("## 1. Upload do dataset")
st.markdown(
    "Seu CSV precisa ter pelo menos **uma coluna de texto** e **uma coluna "
    "de label binário** (2 classes)."
)

uploaded = st.file_uploader("Escolha um arquivo CSV", type=["csv"])

if uploaded is None:
    st.info("Aguardando upload do CSV...")
    st.stop()

# Carrega o CSV
try:
    df = pd.read_csv(uploaded)
except Exception as e:
    st.error(f"Erro ao ler o CSV: {e}")
    st.stop()

st.success(f"CSV carregado: **{len(df)} linhas × {len(df.columns)} colunas**")

# Aviso de tamanho
if len(df) > 20000:
    st.warning(
        f"Dataset com {len(df)} linhas. O treinamento pode demorar "
        "vários minutos, especialmente com lemmatization ou GridSearch."
    )

with st.expander("Ver as primeiras linhas"):
    st.dataframe(df.head(10), use_container_width=True)

# ============================================================
# 2. Selecionar colunas
# ============================================================

st.markdown("## 2. Selecionar colunas")

col1, col2 = st.columns(2)
with col1:
    text_col = st.selectbox(
        "Coluna de texto",
        options=df.columns.tolist(),
        index=0,
    )
with col2:
    label_col = st.selectbox(
        "Coluna de label",
        options=df.columns.tolist(),
        index=min(1, len(df.columns) - 1),
    )

if text_col == label_col:
    st.error("Coluna de texto e label não podem ser iguais.")
    st.stop()

# Validação e conversão de label
df_work = df[[text_col, label_col]].copy().dropna()
labels_unicos = sorted(df_work[label_col].unique())

if len(labels_unicos) > 2:
    st.error(
        f"A coluna '{label_col}' tem {len(labels_unicos)} valores únicos. "
        f"Este pipeline suporta apenas classificação binária. "
        f"Valores encontrados: {labels_unicos[:10]}"
    )
    st.stop()

# Converte para 0/1
if set(labels_unicos) == {0, 1}:
    pass
elif set(labels_unicos) == {True, False}:
    df_work[label_col] = df_work[label_col].astype(int)
else:
    mapping = {labels_unicos[0]: 0, labels_unicos[1]: 1}
    df_work[label_col] = df_work[label_col].map(mapping)
    st.info(
        f"Labels convertidos: '{labels_unicos[0]}' → 0, '{labels_unicos[1]}' → 1"
    )

# Estatísticas
col1, col2, col3 = st.columns(3)
col1.metric("Total de exemplos", len(df_work))
col2.metric("Classe 0", int((df_work[label_col] == 0).sum()))
col3.metric("Classe 1", int((df_work[label_col] == 1).sum()))

if len(df_work) < 200:
    st.error(
        f"Dataset muito pequeno ({len(df_work)} linhas). "
        "Recomenda-se ao menos 500 exemplos."
    )
    st.stop()

# ============================================================
# 3. Escolher configuração
# ============================================================

st.markdown("## 3. Configuração do pipeline")

profile_name = st.radio(
    "Escolha um perfil",
    options=list(PROFILES.keys()),
    index=1,
    horizontal=True,
)
st.caption(PROFILES[profile_name]["descricao"])

# Modo avançado
modo_avancado = st.checkbox("⚙️ Modo avançado (editar parâmetros)")

config_prep = dict(PROFILES[profile_name]["prep"])
config_vec = dict(PROFILES[profile_name]["vec"])
config_clf = dict(PROFILES[profile_name]["clf"])

if modo_avancado:
    st.markdown("### Preprocessor")

    col1, col2, col3 = st.columns(3)
    with col1:
        config_prep["lowercase"] = st.checkbox(
            "lowercase", value=config_prep.get("lowercase", False)
        )
        config_prep["remove_urls"] = st.checkbox(
            "remove_urls", value=config_prep.get("remove_urls", False)
        )
        config_prep["remove_punctuation"] = st.checkbox(
            "remove_punctuation", value=config_prep.get("remove_punctuation", False)
        )
    with col2:
        emoji_opt = st.selectbox(
            "normalize_emojis",
            options=[False, "demojize"],
            index=1 if config_prep.get("normalize_emojis") == "demojize" else 0,
        )
        config_prep["normalize_emojis"] = emoji_opt
        config_prep["handle_negations"] = st.checkbox(
            "handle_negations", value=config_prep.get("handle_negations", False)
        )
    with col3:
        sw_options = [False, True, "keep_negations"]
        sw_idx = sw_options.index(config_prep.get("remove_stopwords", False))
        config_prep["remove_stopwords"] = st.selectbox(
            "remove_stopwords", options=sw_options, index=sw_idx
        )
        norm_options = [None, "stemming", "lemmatization"]
        norm_idx = norm_options.index(config_prep.get("normalization"))
        config_prep["normalization"] = st.selectbox(
            "normalization", options=norm_options, index=norm_idx
        )

    st.markdown("### Vectorizer")

    col1, col2 = st.columns(2)
    with col1:
        strategy = st.selectbox(
            "strategy",
            options=list(VETORIZADORES.keys()),
            format_func=lambda k: VETORIZADORES[k],
            index=list(VETORIZADORES.keys()).index(
                config_vec.get("strategy", "tfidf")
            ),
        )
        config_vec["strategy"] = strategy

        if strategy in ("tfidf", "tfidf_svd"):
            ngram_max = st.slider(
                "ngram_range (1, N)", min_value=1, max_value=3, value=1
            )
            config_vec["ngram_range"] = (1, ngram_max)
            config_vec["sublinear_tf"] = st.checkbox(
                "sublinear_tf", value=config_vec.get("sublinear_tf", True)
            )
    with col2:
        if strategy in ("bow", "tfidf", "tfidf_svd"):
            config_vec["max_features"] = st.number_input(
                "max_features",
                min_value=500,
                max_value=50000,
                value=config_vec.get("max_features", 10000),
                step=500,
            )
        if strategy == "tfidf_svd":
            config_vec["svd_components"] = st.slider(
                "svd_components", min_value=50, max_value=500, value=100, step=50
            )
        if strategy == "w2v":
            config_vec["w2v_dim"] = st.slider(
                "w2v_dim", min_value=50, max_value=300, value=100, step=50
            )
            config_vec["w2v_sg"] = (
                1 if st.radio("Algoritmo", ["CBOW", "Skip-gram"]) == "Skip-gram" else 0
            )

    st.markdown("### Classifier")

    col1, col2 = st.columns(2)
    with col1:
        model = st.selectbox(
            "model",
            options=list(MODELOS.keys()),
            format_func=lambda k: MODELOS[k],
            index=list(MODELOS.keys()).index(config_clf.get("model", "logreg")),
        )
        config_clf["model"] = model

        # Validação: NB não suporta SVD ou W2V (gera valores negativos)
        if model in ("multinomial_nb", "bernoulli_nb") and strategy in (
            "tfidf_svd",
            "w2v",
        ):
            st.warning(
                f"**{MODELOS[model]}** não suporta `{VETORIZADORES[strategy]}` "
                "(valores negativos). Escolha BoW ou TF-IDF puro."
            )
    with col2:
        mode = st.selectbox(
            "mode",
            options=["manual", "grid", "random"],
            index=["manual", "grid", "random"].index(
                config_clf.get("mode", "manual")
            ),
        )
        config_clf["mode"] = mode

        if mode == "manual":
            if model == "logreg":
                config_clf["params"] = {
                    "C": st.select_slider(
                        "C", options=[0.01, 0.1, 1.0, 10.0, 100.0], value=1.0
                    )
                }
            elif model in ("multinomial_nb", "bernoulli_nb"):
                config_clf["params"] = {
                    "alpha": st.select_slider(
                        "alpha", options=[0.01, 0.1, 0.5, 1.0, 2.0], value=1.0
                    )
                }
            elif model == "svc":
                config_clf["params"] = {
                    "C": st.select_slider(
                        "C", options=[0.01, 0.1, 1.0, 10.0], value=1.0
                    )
                }
            elif model == "rf":
                config_clf["params"] = {
                    "n_estimators": st.slider(
                        "n_estimators", 50, 500, 100, step=50
                    )
                }
            elif model == "lgbm":
                config_clf["params"] = {
                    "n_estimators": st.slider(
                        "n_estimators", 50, 500, 100, step=50
                    ),
                    "learning_rate": st.select_slider(
                        "learning_rate", options=[0.01, 0.05, 0.1, 0.2], value=0.1
                    ),
                }
        else:
            st.info(
                f"Modo **{mode}** vai usar um espaço de busca padrão. "
                "Pode demorar bastante."
            )

# Mostra os configs finais
with st.expander("📋 Ver configuração final"):
    st.markdown("**Preprocessor:**")
    st.json(config_prep)
    st.markdown("**Vectorizer:**")
    st.json(config_vec)
    st.markdown("**Classifier:**")
    st.json(config_clf)

# ============================================================
# 4. Treinar
# ============================================================

st.markdown("## 4. Treinar e avaliar")

if not st.button("🚀 Treinar pipeline", type="primary"):
    st.stop()

# Container para mostrar progresso
progress_text = st.empty()
progress_bar = st.progress(0)


def update(msg, pct):
    progress_text.text(msg)
    progress_bar.progress(pct)


try:
    # 1. Split
    update("📊 Dividindo dados (70/15/15)...", 10)
    X_train, X_val, X_test, y_train, y_val, y_test = stratified_split(
        df_work, text_col=text_col, label_col=label_col
    )

    # 2. Preprocessing
    update("🔧 Pré-processando textos...", 25)
    t0 = time.time()
    prep = Preprocessor(config_prep)
    tokens_train = prep.transform(X_train)
    tokens_val = prep.transform(X_val)
    tokens_test = prep.transform(X_test)
    tempo_prep = time.time() - t0

    # 3. Vetorização
    update("📐 Vetorizando...", 50)
    t0 = time.time()
    vec = Vectorizer(config_vec)
    X_train_vec = vec.fit_transform(tokens_train)
    X_val_vec = vec.transform(tokens_val)
    X_test_vec = vec.transform(tokens_test)
    tempo_vec = time.time() - t0

    # 4. Treino + validação combinados (igual Fase 5)
    update("🧠 Treinando classificador...", 75)
    t0 = time.time()
    clf = Classifier(config_clf)
    # Treina só no treino (não combina com val pra demo ser mais comparável)
    clf.fit(X_train_vec, y_train)
    tempo_clf = time.time() - t0

    # 5. Avaliação
    update("📈 Avaliando...", 95)
    y_pred_val = clf.predict(X_val_vec)
    y_pred_test = clf.predict(X_test_vec)

    f1_val = f1_score(y_val, y_pred_val, average="macro")
    f1_test = f1_score(y_test, y_pred_test, average="macro")
    acc_test = accuracy_score(y_test, y_pred_test)

    update("✅ Concluído!", 100)
    time.sleep(0.5)
    progress_text.empty()
    progress_bar.empty()

    # ============================================================
    # 5. Resultados
    # ============================================================

    st.success("🎉 Treinamento concluído!")

    st.markdown("### Métricas")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("F1 macro (val)", f"{f1_val:.4f}")
    col2.metric("F1 macro (teste)", f"{f1_test:.4f}")
    col3.metric("Acurácia (teste)", f"{acc_test:.4f}")
    col4.metric("Tempo total", f"{tempo_prep + tempo_vec + tempo_clf:.1f}s")

    col1, col2, col3 = st.columns(3)
    col1.metric("Preprocessing", f"{tempo_prep:.2f}s")
    col2.metric("Vetorização", f"{tempo_vec:.2f}s")
    col3.metric("Treino", f"{tempo_clf:.2f}s")

    # Best params (se for grid/random)
    if hasattr(clf, "best_params_") and clf.best_params_:
        st.markdown("### Melhores hiperparâmetros encontrados")
        st.json(clf.best_params_)

    # Classification report
    st.markdown("### Relatório por classe (no teste)")
    report = classification_report(y_test, y_pred_test, output_dict=True)
    df_report = pd.DataFrame(report).T.round(4)
    st.dataframe(df_report, use_container_width=True)

    # Confusion matrix
    st.markdown("### Matriz de confusão (no teste)")
    cm = confusion_matrix(y_test, y_pred_test)

    fig, ax = plt.subplots(figsize=(6, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Pred 0", "Pred 1"],
        yticklabels=["Real 0", "Real 1"],
        ax=ax,
    )
    ax.set_xlabel("Predição")
    ax.set_ylabel("Real")
    st.pyplot(fig)

    # Análise de erros
    st.markdown("### Análise de erros")
    df_errors = pd.DataFrame(
        {
            "texto": X_test,
            "real": y_test,
            "predito": y_pred_test,
        }
    )
    df_errors["erro"] = df_errors["real"] != df_errors["predito"]

    fp = df_errors[(df_errors["real"] == 0) & (df_errors["predito"] == 1)]
    fn = df_errors[(df_errors["real"] == 1) & (df_errors["predito"] == 0)]

    col1, col2 = st.columns(2)

    with col1:
        st.markdown(f"**Falsos positivos** ({len(fp)})")
        st.caption("Modelo previu classe 1, mas era classe 0")
        if len(fp) > 0:
            for _, row in fp.head(5).iterrows():
                st.text(f"• {row['texto'][:200]}")

    with col2:
        st.markdown(f"**Falsos negativos** ({len(fn)})")
        st.caption("Modelo previu classe 0, mas era classe 1")
        if len(fn) > 0:
            for _, row in fn.head(5).iterrows():
                st.text(f"• {row['texto'][:200]}")

    # Tokens de exemplo
    with st.expander("🔍 Ver exemplos de tokenização"):
        st.markdown("Compare como o pré-processamento transformou os textos:")
        for i in range(min(3, len(X_train))):
            st.markdown(f"**Texto original:** `{X_train[i][:200]}`")
            st.markdown(f"**Tokens:** `{tokens_train[i]}`")
            st.markdown("---")

except Exception as e:
    st.error(f"Erro durante o treinamento: {type(e).__name__}: {e}")
    st.exception(e)

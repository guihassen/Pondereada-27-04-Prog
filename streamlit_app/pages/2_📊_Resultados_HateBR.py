"""Página de resultados das fases rodadas no HateBR."""

from pathlib import Path
import sys
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

# Sobe 3 níveis a partir deste arquivo (1_Testar_Pipeline.py -> pages -> streamlit_app -> Raiz)
root_dir = Path(__file__).resolve().parent.parent.parent

# Adiciona a pasta raiz aos caminhos que o Python vasculha
if str(root_dir) not in sys.path:
    sys.path.append(str(root_dir))

st.set_page_config(page_title="Resultados HateBR", page_icon="📊", layout="wide")
st.title("📊 Resultados das Fases — HateBR")

st.markdown(
    """
Esta página exibe os achados das 5 fases experimentais rodadas no dataset
HateBR durante o desenvolvimento. O objetivo de cada fase é responder uma
pergunta específica, fixando algumas variáveis e variando outras.

**Configuração final descoberta:**
`MultinomialNB` + `TF-IDF (unigramas)` + pré-processamento com stemming,
demojize, handle_negations e keep_negations.
**F1 macro no teste: 0.8531.**
"""
)

# ============================================================
# Resultados embutidos (caso CSVs não estejam disponíveis)
# ============================================================

# Os resultados são embutidos pra que o app funcione mesmo sem os CSVs
# das fases (são pequenos e didáticos).

FASE1 = pd.DataFrame(
    [
        {"label": "baseline", "f1_macro": 0.8428, "tempo_segundos": 1.53},
        {"label": "sem lowercase", "f1_macro": 0.8504, "tempo_segundos": 2.48},
        {"label": "sem remove_urls", "f1_macro": 0.8428, "tempo_segundos": 3.26},
        {"label": "sem demojize", "f1_macro": 0.8390, "tempo_segundos": 1.20},
        {"label": "sem remove_punctuation", "f1_macro": 0.8485, "tempo_segundos": 1.47},
        {"label": "sem handle_negations", "f1_macro": 0.8447, "tempo_segundos": 2.24},
        {"label": "sem remove_stopwords", "f1_macro": 0.8399, "tempo_segundos": 3.83},
        {"label": "sem normalization", "f1_macro": 0.8205, "tempo_segundos": 0.77},
        {"label": "stopwords True", "f1_macro": 0.8437, "tempo_segundos": 1.48},
        {"label": "lemmatization", "f1_macro": 0.8360, "tempo_segundos": 86.79},
        {"label": "minimalista", "f1_macro": 0.8323, "tempo_segundos": 0.39},
    ]
)

FASE2 = pd.DataFrame(
    [
        {"label": "bow_basic", "f1_macro": 0.8409, "n_features": 6808},
        {"label": "bow_binary", "f1_macro": 0.8447, "n_features": 6808},
        {"label": "tfidf_unigrams", "f1_macro": 0.8504, "n_features": 6808},
        {"label": "tfidf_bigrams", "f1_macro": 0.8437, "n_features": 10000},
        {"label": "tfidf_trigrams", "f1_macro": 0.8379, "n_features": 20000},
        {"label": "tfidf_no_sublinear", "f1_macro": 0.8342, "n_features": 10000},
        {"label": "tfidf_svd_50", "f1_macro": 0.7895, "n_features": 50},
        {"label": "tfidf_svd_100", "f1_macro": 0.7970, "n_features": 100},
        {"label": "tfidf_svd_300", "f1_macro": 0.8160, "n_features": 300},
        {"label": "w2v_cbow_100", "f1_macro": 0.7032, "n_features": 100},
        {"label": "w2v_skipgram_100", "f1_macro": 0.7872, "n_features": 100},
    ]
)

FASE3 = pd.DataFrame(
    [
        {"label": "TFIDF + LogReg", "f1_macro": 0.8504, "vetorizador": "TF-IDF"},
        {"label": "TFIDF + MultinomialNB", "f1_macro": 0.8587, "vetorizador": "TF-IDF"},
        {"label": "TFIDF + LinearSVC", "f1_macro": 0.8505, "vetorizador": "TF-IDF"},
        {"label": "TFIDF + RandomForest", "f1_macro": 0.8276, "vetorizador": "TF-IDF"},
        {"label": "TFIDF + LightGBM", "f1_macro": 0.7980, "vetorizador": "TF-IDF"},
        {"label": "SVD + LogReg", "f1_macro": 0.8189, "vetorizador": "SVD"},
        {"label": "SVD + LinearSVC", "f1_macro": 0.8181, "vetorizador": "SVD"},
        {"label": "SVD + RandomForest", "f1_macro": 0.7990, "vetorizador": "SVD"},
        {"label": "SVD + LightGBM", "f1_macro": 0.8123, "vetorizador": "SVD"},
    ]
)

FASE4 = pd.DataFrame(
    [
        {
            "label": "NB tunado",
            "f1_macro": 0.8587,
            "best_params": "alpha=1.0, fit_prior=True",
        },
        {
            "label": "LogReg tunado",
            "f1_macro": 0.8505,
            "best_params": "C=10.0, penalty=l2",
        },
        {
            "label": "SVC tunado",
            "f1_macro": 0.8505,
            "best_params": "C=1.0, loss=squared_hinge",
        },
    ]
)


def _ensure_vetorizador_column(df):
    """Deriva a coluna 'vetorizador' a partir do label se não existir.

    Necessário porque o CSV salvo durante a Fase 3 não tem essa coluna —
    ela é uma anotação só pra visualização.
    """
    if "vetorizador" in df.columns:
        return df
    df = df.copy()
    df["vetorizador"] = df["label"].apply(
        lambda x: "TF-IDF" if str(x).upper().startswith("TFIDF") else "SVD"
    )
    return df


# Tenta ler os CSVs de verdade se existirem
csv_dir = Path("experiments/results")
if csv_dir.exists():
    try:
        if (csv_dir / "fase1.csv").exists():
            FASE1 = pd.read_csv(csv_dir / "fase1.csv")
        if (csv_dir / "fase2.csv").exists():
            FASE2 = pd.read_csv(csv_dir / "fase2.csv")
        if (csv_dir / "fase3.csv").exists():
            FASE3 = pd.read_csv(csv_dir / "fase3.csv")
            FASE3 = _ensure_vetorizador_column(FASE3)
        if (csv_dir / "fase4.csv").exists():
            FASE4 = pd.read_csv(csv_dir / "fase4.csv")
    except Exception:
        pass  # mantém os dados embutidos


# ============================================================
# Helper para barplot
# ============================================================


def plot_bars(df, x_col, y_col, title, color_col=None, top_color="#2ecc71"):
    df_sorted = df.sort_values(y_col, ascending=True)
    fig, ax = plt.subplots(figsize=(10, max(4, len(df_sorted) * 0.4)))

    # Defensivo: se color_col foi pedido mas não existe no df, ignora
    if color_col and color_col not in df_sorted.columns:
        color_col = None

    if color_col:
        palette = {"TF-IDF": "#3498db", "SVD": "#e67e22"}
        colors = [palette.get(v, "#95a5a6") for v in df_sorted[color_col]]
    else:
        colors = [
            top_color if i == len(df_sorted) - 1 else "#3498db"
            for i in range(len(df_sorted))
        ]

    ax.barh(df_sorted[x_col], df_sorted[y_col], color=colors)
    ax.set_xlabel(y_col)
    ax.set_title(title)

    for i, v in enumerate(df_sorted[y_col]):
        ax.text(v, i, f" {v:.4f}", va="center", fontsize=9)

    plt.tight_layout()
    return fig


# ============================================================
# Tabs por fase
# ============================================================

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "Fase 1: Pré-processamento",
        "Fase 2: Vetorização",
        "Fase 3: Classificadores",
        "Fase 4: Tuning",
        "Fase 5: Avaliação Final",
    ]
)

with tab1:
    st.markdown("### Fase 1 — Ablation study do pré-processamento")
    st.markdown(
        """
**Pergunta:** Quais etapas de pré-processamento mais impactam o F1?

**Desenho:** Baseline com todas as etapas ativadas, depois cada experimento
desliga UMA etapa e mede o delta. Vetor e classificador fixos
(TF-IDF unigrams + LogReg).
"""
    )
    st.pyplot(plot_bars(FASE1, "label", "f1_macro", "F1 macro por configuração"))

    st.markdown("### Insights")
    st.markdown(
        """
1. **Lowercase destruía sinal** (+0.8 ponto ao remover). A EDA mostrou que ódio
   tem 60% mais maiúsculas — desativar lowercase preserva esse sinal.
2. **Stemming é a etapa MAIS importante** (-2.2 pontos sem ele). Agrega
   variações morfológicas e reduz vocabulário.
3. **Lemmatization piora vs stemming** em corpus pequeno, e é 57x mais lenta.
4. **handle_negations sozinho foi marginal** (-0.002). Em textos curtos, a
   janela de 3 tokens é redundante porque a frase inteira já está perto da
   negação.
"""
    )

    st.dataframe(FASE1.sort_values("f1_macro", ascending=False), use_container_width=True)

with tab2:
    st.markdown("### Fase 2 — Comparação de vetorizadores")
    st.markdown(
        """
**Pergunta:** Dada a melhor config de pré-processamento, qual estratégia
de vetorização performa melhor?

**Fixos:** Pré-processamento vencedor da Fase 1 + LogReg(C=1.0).
"""
    )
    st.pyplot(plot_bars(FASE2, "label", "f1_macro", "F1 macro por vetorizador"))

    st.markdown("### Insights")
    st.markdown(
        """
1. **Unigramas venceram bigramas.** O `handle_negations` da config vencedora
   já cria pseudo-bigramas (`gostei_NEG`), tornando bigramas reais redundantes.
   **Investimento em feature engineering substituiu efetivamente os bigramas.**
2. **BoW binary surpreendentemente competitivo.** Em textos curtos, palavras
   raramente se repetem — binarizar (presença/ausência) já captura tudo.
3. **SVD destruiu performance.** SVD comprime informação esparsa, mas em
   texto as features importantes SÃO esparsas (palavras-chave aparecem em
   poucos documentos mas são discriminativas).
4. **Word2Vec foi o pior** (-15 pontos vs TF-IDF). Corpus pequeno, média de
   tokens dilui sinal, e tokens customizados viram ruído.
"""
    )

    st.dataframe(FASE2.sort_values("f1_macro", ascending=False), use_container_width=True)

with tab3:
    st.markdown("### Fase 3 — Comparação de classificadores")
    st.markdown(
        """
**Pergunta:** Qual classificador performa melhor?

**Desenho:** Cada modelo testado com TF-IDF (alta dimensão esparsa) e com
SVD (baixa dimensão densa). NB fica fora do SVD por incompatibilidade
matemática (não aceita valores negativos).
"""
    )
    st.pyplot(
        plot_bars(
            FASE3,
            "label",
            "f1_macro",
            "F1 macro por classificador × vetorizador",
            color_col="vetorizador",
        )
    )

    st.markdown("### Insights")
    st.markdown(
        """
1. **Naive Bayes liderou** (0.8587). Não foi acidente — venceu com margem
   confortável. Razões: textos curtos (suposição de independência menos
   violada), features discriminativas individualmente, dataset balanceado,
   e pouco hiperparâmetro sensível.
2. **Hipótese tree-based + SVD parcialmente refutada.** RF piorou com SVD,
   LGBM melhorou. Mas mesmo o melhor tree-based ficou abaixo do pior linear.
3. **Modelos lineares dominam em texto esparso de alta dimensão.** RF e LGBM
   sofrem com esparsidade extrema; lineares aproveitam.
4. **A escolha de modelo deve ser conjunta com a vetorização.** Quem usaria
   LightGBM com TF-IDF "porque LGBM é estado da arte" obteria 0.798 — pior
   que tudo. **Em texto clássico, mais sofisticado ≠ melhor.**
"""
    )

    st.dataframe(FASE3.sort_values("f1_macro", ascending=False), use_container_width=True)

with tab4:
    st.markdown("### Fase 4 — Tuning fino dos top 3")
    st.markdown(
        """
**Pergunta:** Tuning de hiperparâmetros muda o vencedor?

**Desenho:** GridSearchCV (cv=5, scoring=f1_macro) sobre os 3 melhores
modelos da Fase 3.
"""
    )
    st.pyplot(plot_bars(FASE4, "label", "f1_macro", "F1 macro após tuning"))
    st.dataframe(FASE4, use_container_width=True)

    st.markdown("### Insights")
    st.markdown(
        """
1. **Tuning teve ganho mínimo** para todos os modelos. O `best_params` do NB
   é exatamente o default (`alpha=1.0`).
2. **NB se manteve vencedor** com 0.8587, margem de 0.8 ponto sobre o segundo.
3. **Mensagem:** quando preprocessing e vectorization estão bem feitos,
   tuning de classificador clássico tem retorno marginal. O orçamento de
   otimização deveria priorizar **representação > modelo > hiperparâmetros**.
"""
    )

with tab5:
    st.markdown("### Fase 5 — Avaliação no conjunto de teste")
    st.markdown(
        """
**Decisão metodológica:** Antes de avaliar no teste, o modelo foi treinado
em **treino + validação combinados** (5.950 exemplos). Razão: máximo
aproveitamento de dados, já que todas as decisões já tinham sido tomadas.
"""
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("F1 macro (teste)", "0.8531")
    col2.metric("Acurácia", "0.8533")
    col3.metric("F1 não-ódio", "0.8469")
    col4.metric("F1 ódio", "0.8592")

    st.markdown("### Diferença validação → teste")
    col1, col2, col3 = st.columns(3)
    col1.metric("F1 validação", "0.8587")
    col2.metric("F1 teste", "0.8531")
    col3.metric("Δ", "-0.0056", help="Diferença pequena indica generalização robusta")

    st.markdown("### Matriz de confusão (teste)")
    cm_data = pd.DataFrame(
        [[426, 99], [55, 470]],
        index=["Real não-ódio", "Real ódio"],
        columns=["Pred não-ódio", "Pred ódio"],
    )

    fig, ax = plt.subplots(figsize=(6, 4))
    sns.heatmap(cm_data, annot=True, fmt="d", cmap="Blues", ax=ax)
    ax.set_title("Matriz de confusão no teste")
    st.pyplot(fig)

    st.markdown("### Análise da assimetria de erros")
    st.markdown(
        """
99 falsos positivos vs 55 falsos negativos — o modelo erra **80% mais para
"ódio"**. Implicações:

- ✅ **Bom para moderação automática** (recall de ódio = 89.5%)
- ⚠️ **Cuidado com censura excessiva** (precisão de ódio = 82.6%)

A análise qualitativa dos erros (ver `DOCUMENTACAO.md`) revelou 5 padrões
fundamentais:

1. **Tristeza/lamento confundidos com ódio** (modelo associa emoção negativa)
2. **Crítica política sem ataque** (vocabulário compartilhado)
3. **Negação sutil não capturada** (limite do handle_negations com janela fixa)
4. **Hashtags e neologismos pejorativos** (`#DEPUTADADECEPÇÃOTRAÍRA`,
   `esquerdopatas`)
5. **Ódio em linguagem culta/codificada** (sarcasmo, ironia, desumanização
   figurativa)

Esses padrões sugerem que **modelos contextuais (BERTimbau)** seriam o
próximo passo natural para passar de 0.85 para 0.90+.
"""
    )

# ============================================================
# Sidebar
# ============================================================

with st.sidebar:
    st.markdown("## Sobre as fases")
    st.markdown(
        """
| Fase | Pergunta |
|---|---|
| 1 | Melhor pré-processamento? |
| 2 | Melhor vetorizador? |
| 3 | Melhor classificador? |
| 4 | Tuning fino do vencedor? |
| 5 | Performance final no teste? |
"""
    )
    st.caption(
        "Cada fase fixa as variáveis decididas anteriormente e varia uma "
        "única dimensão por vez."
    )
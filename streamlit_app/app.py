"""Página inicial do app — visão geral do projeto."""

import streamlit as st

st.set_page_config(
    page_title="Pipeline NLP - Hate Speech",
    page_icon="🛡️",
    layout="wide",
)

st.title("🛡️ Pipeline de Classificação de Texto")
st.markdown("### Detecção de discurso de ódio em PT-BR")

st.markdown(
    """
Este app demonstra um **pipeline modular e configurável** para classificação
binária de texto, construído como exercício de PLN clássico sobre o dataset
HateBR.

O pipeline tem três componentes independentes, cada um configurável via
dicionário:

- **Preprocessor** — 7 etapas (URLs, emojis, pontuação, lowercase, negações,
  stopwords, normalização morfológica)
- **Vectorizer** — 4 estratégias (BoW, TF-IDF, TF-IDF+SVD, Word2Vec)
- **Classifier** — 5 modelos (NB, LogReg, SVC, RF, LGBM) com 3 modos de
  seleção de hiperparâmetros (manual, GridSearchCV, RandomizedSearchCV)

---

## Navegação

Use a barra lateral à esquerda para navegar entre as páginas:

#### 📤 Testar Pipeline
Faça upload do **seu próprio dataset** (CSV com texto + label binário) e
treine o pipeline. Você pode usar perfis pré-definidos (rápido, balanceado,
completo) ou ativar o modo avançado para configurar cada parâmetro.

#### 📊 Resultados HateBR
Veja os achados experimentais das 5 fases rodadas no HateBR durante o
desenvolvimento. Inclui ablation study, comparação de vetorizadores,
comparação de classificadores, tuning fino e avaliação final.

#### 📚 Sobre o Projeto
Documentação resumida das decisões de design e princípios generalizáveis
para projetos de PLN.

---

## Resultado de referência (HateBR)

| Métrica | Validação | Teste |
|---|---|---|
| F1 macro | 0.8587 | **0.8531** |
| Acurácia | 0.8590 | 0.8533 |

**Configuração vencedora:** `MultinomialNB` + `TF-IDF` (unigramas) +
pré-processamento com stemming e marcação de negações.

> Para discussão completa das decisões e achados, veja a página
> **Sobre o Projeto** ou o arquivo `DOCUMENTACAO.md` do repositório.
"""
)

with st.sidebar:
    st.markdown("## Como usar")
    st.markdown(
        """
1. Vá para **Testar Pipeline**
2. Faça upload do seu CSV
3. Selecione as colunas de texto e label
4. Escolha um perfil de configuração
5. Clique em "Treinar"
"""
    )
    st.markdown("---")
    st.caption("Construído com Streamlit + scikit-learn + NLTK + spaCy")

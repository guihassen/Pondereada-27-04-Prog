# Streamlit App — Pipeline NLP

App interativo para testar o pipeline de classificação de texto em qualquer
dataset binário.

## Como rodar

A partir da raiz do repositório (não da pasta `streamlit_app/`):

```bash
# 1. Garanta que as dependências estão instaladas
pip install -r streamlit_app/requirements.txt

# 2. Recursos do NLTK e spaCy (uma vez só)
python -c "import nltk; nltk.download('stopwords'); nltk.download('rslp'); nltk.download('punkt_tab')"
python -m spacy download pt_core_news_sm

# 3. Rode o app
streamlit run streamlit_app/app.py
```

O app abrirá no navegador em `http://localhost:8501`.

## Estrutura

```
streamlit_app/
├── app.py                          # página inicial
├── pages/
│   ├── 1_📤_Testar_Pipeline.py     # upload + treino + avaliação
│   ├── 2_📊_Resultados_HateBR.py   # achados das 5 fases
│   └── 3_📚_Sobre_o_Projeto.py     # documentação resumida
└── requirements.txt
```

## Páginas

### 📤 Testar Pipeline
Faça upload de um CSV com texto + label binário, escolha um perfil de
configuração (Rápido / Balanceado / Completo) ou ative o modo avançado
para configurar cada parâmetro. O app treina o pipeline e mostra:
- F1 macro (validação e teste)
- Matriz de confusão
- Relatório por classe
- Análise de erros (falsos positivos e negativos)
- Exemplos de tokenização

### 📊 Resultados HateBR
Visualização interativa dos achados das 5 fases experimentais rodadas no
HateBR. Inclui ablation study, comparação de vetorizadores, comparação de
classificadores, tuning fino e avaliação final.

### 📚 Sobre o Projeto
Documentação resumida da arquitetura, dos componentes do pipeline e dos
20 princípios generalizáveis aprendidos.

## Requisitos do dataset (página Testar Pipeline)

- CSV com pelo menos uma coluna de texto e uma coluna de label
- Label binário (2 classes). Suporta automaticamente:
  - `0` / `1`
  - `True` / `False`
  - Strings (`"hate"`/`"non-hate"`, etc.)
- Mínimo recomendado: 500 exemplos
- Sem limite máximo, mas datasets grandes podem demorar

## Notas

- O app **não** combina treino + validação como na Fase 5 final do projeto.
  Treina só no treino e usa validação + teste para avaliar separadamente.
  Isso facilita debugging e comparação entre diferentes configs do app.
- Algumas combinações são incompatíveis (ex: Naive Bayes + SVD/Word2Vec).
  O modo avançado avisa quando isso acontece.

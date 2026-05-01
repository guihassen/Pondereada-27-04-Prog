from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.pipeline import Pipeline
from gensim.models import Word2Vec
import numpy as np


class Vectorizer:
    def __init__(self, config):
        self.config = config
        self.vectorizer = None
        self.w2v_model = None

    def fit(self, tokens_list):
        strategy = self.config.get("strategy")

        if strategy == "bow":
            self.vectorizer = CountVectorizer(
                tokenizer=lambda x: x,
                preprocessor=lambda x: x,
                token_pattern=None,
                binary=self.config.get("binary", False),
                max_features=self.config.get("max_features"),
            )
            self.vectorizer.fit(tokens_list)

        elif strategy == "tfidf":
            self.vectorizer = TfidfVectorizer(
                tokenizer=lambda x: x,
                preprocessor=lambda x: x,
                token_pattern=None,
                sublinear_tf=self.config.get("sublinear_tf", False),
                ngram_range=self.config.get("ngram_range", (1, 1)),
                max_features=self.config.get("max_features"),
                norm=self.config.get("norm", "l2"),
            )
            self.vectorizer.fit(tokens_list)

        elif strategy == "tfidf_svd":
            self.vectorizer = Pipeline([
                ("tfidf", TfidfVectorizer(
                    tokenizer=lambda x: x,
                    preprocessor=lambda x: x,
                    token_pattern=None,
                    sublinear_tf=self.config.get("sublinear_tf", False),
                    ngram_range=self.config.get("ngram_range", (1, 1)),
                    max_features=self.config.get("max_features"),
                    norm=self.config.get("norm", "l2"),
                )),
                ("svd", TruncatedSVD(
                    n_components=self.config.get("svd_components", 100),
                    random_state=42,
                )),
            ])
            self.vectorizer.fit(tokens_list)

        elif strategy == "w2v":
            self.w2v_model = Word2Vec(
                sentences=tokens_list,
                vector_size=self.config.get("w2v_dim", 100),
                window=self.config.get("w2v_window", 5),
                min_count=self.config.get("w2v_min_count", 2),
                sg=self.config.get("w2v_sg", 0),
                workers=4,
                seed=42,
            )

        else:
            raise ValueError(f"Strategy '{strategy}' não implementada ainda")

        return self

    def transform(self, tokens_list):
        strategy = self.config.get("strategy")

        if strategy == "w2v":
            if self.w2v_model is None:
                raise RuntimeError("Word2Vec ainda não foi treinado.")
            return self._w2v_transform(tokens_list)

        if self.vectorizer is None:
            raise RuntimeError("Vectorizer ainda não foi 'fitted'.")
        return self.vectorizer.transform(tokens_list)

    def fit_transform(self, tokens_list):
        return self.fit(tokens_list).transform(tokens_list)

    def _w2v_transform(self, tokens_list):
        dim = self.w2v_model.vector_size
        wv = self.w2v_model.wv
        resultado = []
        for tokens in tokens_list:
            vetores = [wv[token] for token in tokens if token in wv]
            if vetores:
                doc_vec = np.mean(vetores, axis=0)
            else:
                doc_vec = np.zeros(dim)
            resultado.append(doc_vec)
        return np.array(resultado)
import re
import emoji
import nltk
from nltk.corpus import stopwords
from nltk.stem import RSLPStemmer
import spacy
from nltk.tokenize import word_tokenize
import string

STEMMER = RSLPStemmer()
NLP = spacy.load("pt_core_news_sm", disable=["parser", "ner"])
URL_PATTERN = re.compile(r'http[s]?://\S+')
NEGATION_MARKERS = {"não", "nao", "nunca", "jamais", "nem"}
STOPWORDS_PT = set(stopwords.words('portuguese'))
PUNCTUATION = set(string.punctuation)

class Preprocessor:
    def __init__(self, config):
        self.config = config
    
    def transform(self, texts):
        texts = self._apply_remove_urls(texts)
        texts = self._apply_normalize_emojis(texts)
        texts = self._apply_lowercase(texts)
        tokens_list = [word_tokenize(text, language='portuguese') for text in texts]
        tokens_list = self._apply_handle_negations(tokens_list)
        tokens_list = self._apply_remove_stopwords(tokens_list)
        tokens_list = self._apply_normalization(tokens_list)
        tokens_list = self._apply_remove_punctuation(tokens_list)  
        return tokens_list
    
    def _apply_lowercase(self, texts):
        if self.config.get("lowercase", False):
            return [t.lower() for t in texts]
        return texts  
    
    def _apply_remove_urls(self, texts):
        if self.config.get("remove_urls", False):
            return [URL_PATTERN.sub('', t) for t in texts]
        return texts  
    
    def _apply_normalize_emojis(self, texts):
        if self.config.get("normalize_emojis") == "demojize":
            return [emoji.demojize(t, delimiters=(" EMOJI_", " ")) for t in texts]
        return texts
    
    def _apply_remove_stopwords(self, tokens_list):
        modo = self.config.get("remove_stopwords", False)
    
        if modo is True:
            return [[token for token in tokens if token not in STOPWORDS_PT] 
                for tokens in tokens_list]
    
        if modo == "keep_negations":
            return [[token for token in tokens 
                 if token not in STOPWORDS_PT or token in NEGATION_MARKERS] 
                for tokens in tokens_list]
            
        return tokens_list
    
    def _apply_handle_negations(self, tokens_list):
        if not self.config.get("handle_negations", False):
            return tokens_list
    
        JANELA = 3
        resultado = []
    
        for tokens in tokens_list:
            novos_tokens = []
            contador_neg = 0
        
            for token in tokens:
                if token in NEGATION_MARKERS:
                    novos_tokens.append(token)
                    contador_neg = JANELA
                elif contador_neg > 0:
                    novos_tokens.append(token + "_NEG")
                    contador_neg -= 1
                else:
                    novos_tokens.append(token)
        
            resultado.append(novos_tokens)
    
        return resultado
    
    def _apply_normalization(self, tokens_list):
        modo = self.config.get("normalization")
    
        if modo is None:
            return tokens_list
    
        if modo == "stemming":
            return [
                [self._stem_token(token) for token in tokens]
                for tokens in tokens_list
            ]   
    
        if modo == "lemmatization":
            return [
                [self._lemma_token(token) for token in tokens]
                for tokens in tokens_list ]
            
    
        return tokens_list

    def _stem_token(self, token):
        # Cuidado com _NEG!
        if token.endswith("_NEG"):
            base = token[:-4]
            return STEMMER.stem(base) + "_NEG"
        return STEMMER.stem(token)

    def _lemma_token(self, token):
    # Mesma lógica
        if token.endswith("_NEG"):
            base = token[:-4]
            doc = NLP(base)
            return doc[0].lemma_ + "_NEG"
        doc = NLP(token)
        return doc[0].lemma_
    
    def _apply_remove_punctuation(self, tokens_list):
        if not self.config.get("remove_punctuation", False):
            return tokens_list
        return [
            [token for token in tokens if token not in PUNCTUATION]
            for tokens in tokens_list
        ]
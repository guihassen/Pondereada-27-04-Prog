import time
import pandas as pd
from sklearn.metrics import f1_score, accuracy_score
from src.hate_pipeline.preprocessing import Preprocessor
from src.hate_pipeline.vectorization import Vectorizer
from src.hate_pipeline.classification import Classifier


class Experiment:
    def __init__(self, config_prep, config_vec, config_clf, random_state=42):
        self.config_prep = config_prep
        self.config_vec = config_vec
        self.config_clf = config_clf
        self.random_state = random_state

    def run(self, X_train, y_train, X_val, y_val):
        """Executa o pipeline ponta a ponta e retorna dict com config + métricas."""
        inicio = time.time()
        
        # 1. Preprocessing
        prep = Preprocessor(self.config_prep)
        tokens_train = prep.transform(X_train)
        tokens_val = prep.transform(X_val)
        
        # 2. Vetorização (fit no treino, transform na val)
        vec = Vectorizer(self.config_vec)
        X_train_vec = vec.fit_transform(tokens_train)
        X_val_vec = vec.transform(tokens_val)
        
        # 3. Classificação
        clf = Classifier(self.config_clf)
        clf.fit(X_train_vec, y_train)
        y_pred = clf.predict(X_val_vec)
        
        # 4. Métricas
        f1_macro = f1_score(y_val, y_pred, average='macro')
        acc = accuracy_score(y_val, y_pred)
        
        tempo_total = time.time() - inicio
        
        # 5. Resultado consolidado
        return {
            # Configs
            "config_prep": self.config_prep,
            "config_vec": self.config_vec,
            "config_clf": self.config_clf,
            "best_params": clf.best_params_,
            
            # Métricas
            "f1_macro": f1_macro,
            "accuracy": acc,
            
            # Diagnóstico
            "tempo_segundos": round(tempo_total, 2),
            "n_features": X_train_vec.shape[1],
        }


def run_experiments(configs, X_train, y_train, X_val, y_val, random_state=42, verbose=True):
    rows = []
    for i, cfg in enumerate(configs):
        label = cfg.get("label", f"exp_{i}")
        if verbose:
            print(f"[{i+1}/{len(configs)}] {label}...")
        
        exp = Experiment(cfg["prep"], cfg["vec"], cfg["clf"], random_state=random_state)
        resultado = exp.run(X_train, y_train, X_val, y_val)
        resultado["label"] = label  # adiciona label ao resultado
        rows.append(resultado)
        
        if verbose:
            print(f"   F1 macro: {resultado['f1_macro']:.4f} (tempo: {resultado['tempo_segundos']}s)")
    
    return pd.DataFrame(rows)
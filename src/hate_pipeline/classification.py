from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB, BernoulliNB
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from lightgbm import LGBMClassifier
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV


def _build_estimator(model_name, random_state=42):
    """Instancia o estimador base conforme o nome do modelo."""
    if model_name == "logreg":
        return LogisticRegression(random_state=random_state, max_iter=1000)
    if model_name == "multinomial_nb":
        return MultinomialNB()
    if model_name == "bernoulli_nb":
        return BernoulliNB()
    if model_name == "svc":
        return LinearSVC(random_state=random_state, max_iter=2000)
    if model_name == "rf":
        return RandomForestClassifier(random_state=random_state, n_jobs=-1)
    if model_name == "lgbm":
        return LGBMClassifier(random_state=random_state, n_jobs=-1, verbose=-1)
    raise ValueError(f"Model '{model_name}' não implementado")


class Classifier:
    def __init__(self, config):
        self.config = config
        self.estimator = None
        self.best_params_ = None

    def fit(self, X, y):
        model_name = self.config.get("model")
        mode = self.config.get("mode", "manual")
        random_state = self.config.get("random_state", 42)
    
        base_estimator = _build_estimator(model_name, random_state=random_state)
    
        if mode == "manual":
            params = self.config.get("params", {})
            base_estimator.set_params(**params)
            base_estimator.fit(X, y)
            self.estimator = base_estimator
            self.best_params_ = params
    
        elif mode == "grid":
            param_grid = self.config.get("param_grid", {})
            cv = self.config.get("cv", 5)
            scoring = self.config.get("scoring", "f1_macro")
        
            search = GridSearchCV(
                base_estimator,
                param_grid=param_grid,
                cv=cv,
                scoring=scoring,
                n_jobs=-1,
        )
            search.fit(X, y)
            self.estimator = search.best_estimator_
            self.best_params_ = search.best_params_
    
        elif mode == "random":
            param_dist = self.config.get("param_dist", {})
            n_iter = self.config.get("n_iter", 10)
            cv = self.config.get("cv", 5)
            scoring = self.config.get("scoring", "f1_macro")
        
            search = RandomizedSearchCV(
                base_estimator,
                param_distributions=param_dist,
                n_iter=n_iter,
                cv=cv,
                scoring=scoring,
                n_jobs=-1,
                random_state=random_state,
            )
            search.fit(X, y)
            self.estimator = search.best_estimator_
            self.best_params_ = search.best_params_
    
        else:
            raise ValueError(f"Mode '{mode}' não implementado")

        return self

    def predict(self, X):
        if self.estimator is None:
            raise RuntimeError("Classifier ainda não foi treinado.")
        return self.estimator.predict(X)

    def predict_proba(self, X):
        if self.estimator is None:
            raise RuntimeError("Classifier ainda não foi treinado.")
        if hasattr(self.estimator, "predict_proba"):
            return self.estimator.predict_proba(X)
        raise NotImplementedError(f"{type(self.estimator).__name__} não suporta predict_proba")
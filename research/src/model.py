"""Pembuatan model SVM dan tuning hyperparameter (hanya memakai data latih)."""
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def build_model(C=10, gamma="scale", kernel="rbf"):
    return Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(kernel=kernel, C=C, gamma=gamma)),
    ])


def tune_model(X_train, y_train, param_grid, cv_folds=5, seed=42, n_jobs=-1):
    """Grid search dengan StratifiedKFold pada data latih. Data uji tidak disentuh."""
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    search = GridSearchCV(build_model(), param_grid, cv=cv,
                          scoring="f1_macro", n_jobs=n_jobs)
    search.fit(X_train, y_train)
    print("Parameter terbaik:", search.best_params_,
          "| F1 CV: %.4f" % search.best_score_)
    return search.best_estimator_, search

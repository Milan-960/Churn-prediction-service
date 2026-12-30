from sklearn.compose import ColumnTransformer, make_column_selector as selector
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import SEED

CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
CANDIDATES = {
    "logreg": lambda: LogisticRegression(max_iter=2000),
    "boosting": lambda: HistGradientBoostingClassifier(
        max_depth=3, learning_rate=0.05, max_iter=150, random_state=SEED),
}


def build(name="logreg"):
    # Preprocessing lives in the pipeline, so it is fit on training folds only.
    prep = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
         selector(dtype_include="number")),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
         selector(dtype_exclude="number")),
    ])
    return make_pipeline(prep, CANDIDATES[name]())

"""
Trees, Ensembles and SVMs with Scikit-Learn

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - load_boston
import os
import tempfile
import urllib.request
import pandas as pd
from sklearn.model_selection import train_test_split

ISLP_BASE = "https://raw.githubusercontent.com/intro-stat-learning/ISLP/main/ISLP/data/"


def load_islp(name):
    # TODO: download <name>.csv once into tempfile.gettempdir(); return pd.read_csv(path)
    filename = f"{name}.csv"
    path = os.path.join(tempfile.gettempdir(), filename)

    if not os.path.exists(path):
        url = ISLP_BASE + filename
        urllib.request.urlretrieve(url, path)
    
    return pd.read_csv(path)
    

def load_boston():
    # TODO: load_islp('Boston')
    return load_islp('Boston')
     
    

def split_xy(df, target):
    # TODO: (features without target, target series)
    X = df.drop(columns=[target])
    y = df[target]
    return X, y



def train_test(X, y, test_size=0.25, random_state=0):
    # TODO: train_test_split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)
    return X_train, X_test, y_train, y_test

# Step 2 - regression_tree
import numpy as np
from sklearn.metrics import mean_squared_error
from sklearn.tree import DecisionTreeRegressor

def fit_tree(X, y, max_depth=None, ccp_alpha=0.0):
    # TODO: DecisionTreeRegressor(max_depth, ccp_alpha, random_state=0).fit
    model = DecisionTreeRegressor(max_depth=max_depth, ccp_alpha=ccp_alpha, random_state=0)
    return model.fit(X, y)

def tree_summary(tree, feature_names):
    # TODO: n_leaves, depth, root_feature, root_threshold (3 decimals)
    n_leaves = tree.get_n_leaves()
    depth = tree.get_depth()
    root_index = tree.tree_.feature[0]
    if root_index == -2:
        root_feature = None
        root_threshold = None
    else:
        root_feature = feature_names[root_index]
        root_threshold = round(tree.tree_.threshold[0], 3)
    return {
    "n_leaves": n_leaves,
    "depth": depth,
    "root_feature": root_feature,
    "root_threshold": root_threshold
}
    

def rmse(model, X, y):
    # TODO: sqrt(MSE) rounded to 3 decimals
    y_pred = model.predict(X)

    mse = mean_squared_error(y, y_pred)
    return round(np.sqrt(mse),3)

# Step 3 - cost_complexity_pruning
import numpy as np
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeRegressor

def pruning_path(X, y):
    # TODO: ccp_alphas without the last value, and leaves per alpha
    tree = DecisionTreeRegressor(random_state=0)
    path = tree.cost_complexity_pruning_path(X,y)
    alphas = path.ccp_alphas[:-1]

    n_leaves = []

    for alpha in alphas:
        pruned_tree = DecisionTreeRegressor(
            random_state=0,
            ccp_alpha = alpha
        )
        pruned_tree.fit(X,y)
        n_leaves.append(pruned_tree.get_n_leaves())
    
    return alphas, np.array(n_leaves)


def cv_prune(X, y, alphas, cv):
    # TODO: cross-validated MSE per alpha, rounded to 2 decimals
    mses = []
    for alpha in alphas:
        decision_tree = DecisionTreeRegressor(
            random_state = 0,
            ccp_alpha = alpha

        )
        scores = cross_val_score(
            decision_tree,
            X,
            y,
            cv=cv,
            scoring="neg_mean_squared_error"
            )
        mses.append(round(-scores.mean(), 2))
    return mses


def best_alpha(alphas, mses):
    # TODO: alpha with the smallest mse
    best_idx = np.argmin(mses)
    return alphas[best_idx]

    

def pruned_tree(X, y, cv):
    # TODO: tree at the best alpha over at most 30 evenly spaced path alphas
    alphas, n_leaves = pruning_path(X, y)
    if len(alphas) > 30:
        indices = np.linspace(0, len(alphas)-1, 30, dtype=int)
        alpha = alphas[indices]
    mses = cv_prune(X, y, alphas, cv)
    alpha = best_alpha(alphas, mses)
    tree = DecisionTreeRegressor(random_state=0, ccp_alpha=alpha)
    tree.fit(X, y)
    return tree

# Step 4 - bagging_and_forests
import numpy as np
from sklearn.ensemble import BaggingRegressor, RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor

def bagging(X, y, n_estimators=200):
    # TODO: BaggingRegressor of trees with oob_score=True, random_state=0
    model = BaggingRegressor(
        estimator = DecisionTreeRegressor(),
        n_estimators = n_estimators,
        oob_score = True,
        random_state = 0
    )
    model.fit(X,y)
    return model

    

def random_forest(X, y, max_features, n_estimators=200):
    # TODO: RandomForestRegressor(n_estimators, max_features, oob_score=True, random_state=0)
    model = RandomForestRegressor(
        n_estimators = n_estimators,
        max_features = max_features,
        oob_score = True,
        random_state = 0

    )
    model.fit(X,y)
    return model

def oob_rmse(model, y):
    # TODO: RMSE of oob_prediction_ against y, rounded to 3 decimals
    errors = y - model.oob_prediction_
    mse = np.mean(errors ** 2)
    rmse = np.sqrt(mse)
    return round(rmse, 3)

def oob_by_max_features(X, y, options):
    # TODO: {option: oob_rmse}
    results = {}
    for option in options:
        model = random_forest(X, y, max_features=option)
        results[option] = oob_rmse(model, y)
    return results

# Step 5 - feature_importance
import numpy as np
from sklearn.inspection import permutation_importance

def importances(model, feature_names):
    # TODO: {name: importance} sorted descending, 4 decimals
    importance_dict = {}
    values = model.feature_importances_
    for name, value in zip(feature_names, values):
        importance_dict[name] = round(value, 4)
    return dict(sorted(
        importance_dict.items(),
        key=lambda item: item[1],
        reverse = True
    ))

def top_features(model, feature_names, k):
    # TODO: first k names
    importance_dict = importances(model, feature_names)
    return list(importance_dict.keys())[:k]

def permutation_importances(model, X, y, feature_names, n_repeats=10):
    # TODO: sorted dict from permutation_importance(..., random_state=0).importances_mean
    result = permutation_importance(
        model,
        X,
        y,
        n_repeats = n_repeats,
        random_state = 0
    )
    values = result.importances_mean
    importance_dict = {}
    for name, value in zip(feature_names, values):
        importance_dict[name] = round(value, 4)
    return dict(sorted(
        importance_dict.items(),
        key=lambda item: item[1],
        reverse = True

    ))

# Step 6 - gradient_boosting
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_squared_error

def boosting(X, y, n_estimators=500, learning_rate=0.1, max_depth=3):
    # TODO: GradientBoostingRegressor(..., random_state=0).fit
    model = GradientBoostingRegressor(
        n_estimators = n_estimators,
        learning_rate = learning_rate,
        max_depth = max_depth,
        random_state = 0
    )
    model.fit(X,y)
    return model

def staged_rmse(model, X, y):
    # TODO: RMSE after each stage via staged_predict, rounded to 3
    rmses = []
    for pred in model.staged_predict(X):
        mse = mean_squared_error(y, pred)
        rmse = np.sqrt(mse)
        rmses.append(round(rmse, 3))
    return rmses


def best_stage(staged):
    # TODO: 1-based index of the minimum
    best_idx = np.argmin(staged)

    return best_idx + 1


def learning_rate_comparison(X_tr, y_tr, X_te, y_te, rates):
    # TODO: {rate: (best_stage, min rmse)}
    results = {}

    for rate in rates:
        model = boosting(
            X_tr,
            y_tr,
            learning_rate=rate
        )
        staged = staged_rmse(model, X_te, y_te)
        stage = best_stage(staged)
        min_rmse = min(staged)
        results[rate] = (stage, min_rmse)
    
    return results

# Step 7 - early_stopping_and_partial_dependence
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import partial_dependence

def hist_boosting(X, y, max_iter=500, learning_rate=0.1):
    # TODO: HistGradientBoostingRegressor with early stopping, validation_fraction=0.2, n_iter_no_change=20, random_state=0
    model = HistGradientBoostingRegressor(
        max_iter = max_iter,
        learning_rate = learning_rate,
        early_stopping = True,
        validation_fraction = 0.2,
        n_iter_no_change = 20,
        random_state = 0
    )
    model.fit(X,y)
    return model

def iterations_used(model):
    # TODO: n_iter_
    return model.n_iter_


def partial_dependence_curve(model, X, feature, grid_resolution=20):
    # TODO: (grid values, averaged predictions) rounded to 3
    result = partial_dependence(
        model,
        X,
        features=[feature],
        grid_resolution=grid_resolution
    )
    grid = result["grid_values"][0]

    predictions = result["average"][0]

    return (np.round(grid, 3), np.round(predictions, 3))

def is_monotone(values, increasing=True):
    # TODO: never moves against the direction by more than 0.5
    diffs = np.diff(values)

    if increasing == True :
        return np.all(diffs >= -0.5)
    else:
        return np.all(diffs <= 0.5)

# Step 8 - oj_data
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

np.set_printoptions(legacy="1.25")  # show NumPy scalars as 0, not np.int64(0)


def load_oj():
    return load_islp('OJ')


def oj_xy(df):
    X = df.drop(columns=["Purchase"]).copy()
    X["Store7"] = X["Store7"].map({"Yes": 1, "No": 0}).astype(int)
    y = df["Purchase"] == "MM"
    return X, y


def oj_split(df, n_train=800, random_state=0):
    X, y = oj_xy(df)
    return train_test_split(
        X, y, train_size=n_train, random_state=random_state, stratify=y
    )

# Step 9 - linear_svc
import numpy as np
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def svc_pipeline(kernel, **params):
    model = make_pipeline(
        StandardScaler(),
        SVC(kernel=kernel, random_state=0, **params)
    )
    return model


def tune_svc(X, y, kernel, param_grid, cv):
    pipeline = svc_pipeline(kernel)
    grid = GridSearchCV(pipeline, param_grid=param_grid, cv=cv)
    grid.fit(X, y)
    return grid


def n_support_vectors(model):
    estimator = (
        model.best_estimator_
        if hasattr(model, "best_estimator_")
        else model
    )

    # Get the SVC inside the pipeline
    svc = estimator[-1]

    return int(np.sum(svc.n_support_))


def error_rate(model, X, y):
    predictions = model.predict(X)
    error = np.mean(predictions != y)
    return round(error, 4)

# Step 10 - kernels
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV


def _tune(kernel, param_grid, X, y, cv):
    grid = GridSearchCV(
        svc_pipeline(kernel),
        param_grid=param_grid,
        cv=cv
    )
    return grid.fit(X, y)


def tune_linear(X, y, cv):
    param_grid = {
        "svc__C": [0.01, 0.1, 1, 10]
    }
    return _tune("linear", param_grid, X, y, cv)


def tune_rbf(X, y, cv):
    param_grid = {
        "svc__C": [0.1, 1, 10, 100],
        "svc__gamma": [0.001, 0.01, 0.1, 1]
    }
    return _tune("rbf", param_grid, X, y, cv)


def tune_poly(X, y, cv):
    param_grid = {
        "svc__C": [0.1, 1, 10, 100],
        "svc__degree": [2, 3, 4, 5]
    }
    return _tune("poly", param_grid, X, y, cv)


def roc_auc(model, X, y):
    scores = model.decision_function(X)
    return round(float(roc_auc_score(y, scores)), 4)


def kernel_comparison(X_tr, y_tr, X_te, y_te, cv):
    tuners = {
        "linear": tune_linear,
        "poly": tune_poly,
        "rbf": tune_rbf
    }

    results = {}

    for kernel, tune in tuners.items():
        model = tune(X_tr, y_tr, cv)

        results[kernel] = {
            "train_error": error_rate(model, X_tr, y_tr),
            "test_error": error_rate(model, X_te, y_te),
            "auc": roc_auc(model, X_te, y_te),
            "support_vectors": n_support_vectors(model),
            "best_params": model.best_params_
        }

    return results

# Step 11 - final_tables
import numpy as np
from sklearn.ensemble import (
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import GridSearchCV
from sklearn.tree import DecisionTreeRegressor


def regression_table(X_tr, y_tr, X_te, y_te, cv):
    path = DecisionTreeRegressor(random_state=0).cost_complexity_pruning_path(
        X_tr, y_tr
    )
    alphas = np.unique(np.clip(path.ccp_alphas, 0, None))

    models = {
        "tree": (
            DecisionTreeRegressor(random_state=0),
            {"ccp_alpha": alphas},
        ),
        "bagging": (
            RandomForestRegressor(
                n_estimators=200,
                max_features=None,
                random_state=0
            ),
            {},
        ),
        "forest": (
            RandomForestRegressor(random_state=0),
            {"max_features": ["sqrt", 0.33, 0.5]},
        ),
        "boosting": (
            GradientBoostingRegressor(random_state=0),
            {
                "n_estimators": [100, 200, 500],
                "learning_rate": [0.01, 0.05, 0.1],
                "max_depth": [1, 2, 3],
            },
        ),
        "hist": (
            HistGradientBoostingRegressor(random_state=0),
            {
                "learning_rate": [0.01, 0.05, 0.1],
                "max_leaf_nodes": [7, 15, 31],
            },
        ),
    }

    table = {}

    for name, (model, grid) in models.items():
        search = GridSearchCV(
            model,
            grid,
            cv=cv,
            scoring="neg_mean_squared_error"
        )
        search.fit(X_tr, y_tr)

        predictions = search.predict(X_te)
        rmse = np.sqrt(mean_squared_error(y_te, predictions))

        if name == "boosting":
            setting = search.best_params_["n_estimators"]
        elif name == "bagging":
            setting = 200
        else:
            setting = search.best_params_

        table[name] = (round(float(rmse), 4), setting)

    return table


def format_rows(table, metric_name):
    rows = sorted(table.items(), key=lambda item: item[1][0])

    return [
        f"{name:<10} {metric_name}={value:7.3f} setting={setting}"
        for name, (value, setting) in rows
    ]


def svm_rows(cmp):
    rows = sorted(
        cmp.items(),
        key=lambda item: item[1]["test_error"]
    )

    return [
        (
            f"{kernel:<10} "
            f"test_error={values['test_error']:.4f} "
            f"auc={values['auc']:.4f} "
            f"support_vectors={values['support_vectors']}"
        )
        for kernel, values in rows
    ]


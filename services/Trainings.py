import os
import json
import pickle
import random
import logging
import inspect
from datetime import datetime

import numpy as np
import pandas as pd

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from sklearn.experimental import enable_halving_search_cv  # noqa
from sklearn.model_selection import (
    train_test_split, KFold, RandomizedSearchCV, GridSearchCV, HalvingGridSearchCV
)
from sklearn.multioutput import MultiOutputClassifier, MultiOutputRegressor
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    mean_squared_error, r2_score,
)
from sklearn.ensemble import (
    RandomForestClassifier, RandomForestRegressor,
    GradientBoostingClassifier, GradientBoostingRegressor,
    AdaBoostClassifier, AdaBoostRegressor,
    ExtraTreesClassifier, ExtraTreesRegressor,
)
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.linear_model import (
    LogisticRegression, RidgeClassifier,
    LinearRegression, Ridge, Lasso, ElasticNet,
)
from sklearn.svm import SVC, SVR
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier, MLPRegressor

# Your models, logger, etc.
from models import Training, Snapshot, TrainingExecution, Deployment, ModelDeployment
from logger import logger

from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, log_loss,
    mean_squared_error, r2_score, mean_absolute_error, mean_absolute_percentage_error, explained_variance_score,
    f1_score, precision_score, recall_score
)
from sklearn.model_selection import learning_curve, validation_curve

logger.info("Logging is working! You should see this in your console.")
def compute_learning_curve(model, X, y, scoring, n_jobs=-1):
    # This uses cross-validation to compute train/val scores at different train sizes
    train_sizes, train_scores, valid_scores = learning_curve(
        model, X, y, scoring=scoring, n_jobs=n_jobs, shuffle=True, random_state=42
    )
    return {
        "train_sizes": train_sizes.tolist(),
        "train_scores": train_scores.mean(axis=1).tolist(),
        "valid_scores": valid_scores.mean(axis=1).tolist(),
    }

def compute_validation_curve(model, X, y, param_name, param_range, scoring, n_jobs=-1):
    # Evaluates model for a range of hyperparameter values
    train_scores, valid_scores = validation_curve(
        model, X, y, param_name=param_name, param_range=param_range, scoring=scoring, n_jobs=n_jobs, cv=3
    )
    return {
        "param_range": list(param_range),
        "train_scores": train_scores.mean(axis=1).tolist(),
        "valid_scores": valid_scores.mean(axis=1).tolist(),
    }

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")

ALG_REGISTRY = {
    "random_forest":       RandomForestClassifier,
    "gradient_boosting":   GradientBoostingClassifier,
    "adaboost":            AdaBoostClassifier,
    "extra_trees":         ExtraTreesClassifier,
    "decision_tree":       DecisionTreeClassifier,
    "logistic_regression": LogisticRegression,
    "ridge_classifier":    RidgeClassifier,
    "svm":                 SVC,
    "knn":                 KNeighborsClassifier,
    "gaussian_nb":         GaussianNB,
    "mlp":                 MLPClassifier,

    "random_forest_reg":   RandomForestRegressor,
    "gradient_boosting_reg": GradientBoostingRegressor,
    "adaboost_reg":        AdaBoostRegressor,
    "extra_trees_reg":     ExtraTreesRegressor,
    "decision_tree_reg":   DecisionTreeRegressor,
    "linear_regression":   LinearRegression,
    "ridge":               Ridge,
    "lasso":               Lasso,
    "elastic_net":         ElasticNet,
    "svr":                 SVR,
    "knn_reg":             KNeighborsRegressor,
    "mlp_reg":             MLPRegressor,
}

CLASSIFIERS = {
    "random_forest", "gradient_boosting", "adaboost", "extra_trees", "decision_tree",
    "logistic_regression", "ridge_classifier", "svm", "knn", "gaussian_nb", "mlp",
}
REGRESSORS = {
    "random_forest_reg", "gradient_boosting_reg", "adaboost_reg", "extra_trees_reg", "decision_tree_reg",
    "linear_regression", "ridge", "lasso", "elastic_net", "svr", "knn_reg", "mlp_reg"
}

# 1) per-algorithm HPO search‐spaces
HPO_PARAM_DISTS = {
    "random_forest": {
        "n_estimators": {"type": "int", "range": [50, 500]},
        "max_depth":    {"type": "int_or_none", "range": [5, 50]},
        "max_features": [ "sqrt", "log2"],
    },
    "random_forest_reg": {
        "n_estimators": {"type": "int", "range": [50, 500]},
        "max_depth":    {"type": "int_or_none", "range": [5, 50]},
        "max_features": [ "sqrt", "log2"],
    },
    "gradient_boosting": {
        "n_estimators":  {"type": "int", "range": [50, 200]},
        "learning_rate": {"type": "float", "range": [0.01, 0.2]},
        "max_depth":     {"type": "int", "range": [3, 10]},
    },
    "gradient_boosting_reg": {
        "n_estimators":  {"type": "int", "range": [50, 200]},
        "learning_rate": {"type": "float", "range": [0.01, 0.2]},
        "max_depth":     {"type": "int", "range": [3, 10]},
    },
    "svm": {
        "C":      {"type": "float", "range": [0.1, 100]},
        "kernel": ["rbf", "linear", "poly"],
        "gamma":  ["scale", "auto"],
    },
    "svr": {
        "C":      {"type": "float", "range": [0.1, 100]},
        "kernel": ["rbf", "linear", "poly"],
        "gamma":  ["scale", "auto"],
    },
    "knn": {
        "n_neighbors": {"type": "int", "range": [3, 15]},
        "weights":     ["uniform", "distance"],
    },
    "knn_reg": {
        "n_neighbors": {"type": "int", "range": [3, 15]},
        "weights":     ["uniform", "distance"],
    },
    "logistic_regression": {
        "C":      {"type": "float", "range": [0.01, 100]},
        "solver": ["liblinear", "lbfgs"],
    },
    "ridge": {
        "alpha": {"type": "float", "range": [0.1, 100]},
    },
    "lasso": {
        "alpha": {"type": "float", "range": [0.01, 10]},
    },
    "elastic_net": {
        "alpha":    {"type": "float", "range": [0.01, 10]},
        "l1_ratio": {"type": "float", "range": [0.2, 0.8]},
    },
    "decision_tree": {
        "max_depth":         {"type": "int_or_none", "range": [5, 20]},
        "min_samples_split": {"type": "int", "range": [2, 10]},
    },
    "decision_tree_reg": {
        "max_depth":         {"type": "int_or_none", "range": [5, 20]},
        "min_samples_split": {"type": "int", "range": [2, 10]},
    },
    "mlp": {
        "hidden_layer_sizes": {
            "type": "mlp_hidden_layer_sizes",
            "range": {
                "n_layers": [1, 5],
                "units_per_layer": [10, 200]
            }
        },
        "activation":         ["relu", "tanh"],
        "alpha":              {"type": "float", "range": [0.0001, 0.01]},
    },
    "mlp_reg": {
        "hidden_layer_sizes": {
            "type": "mlp_hidden_layer_sizes",
            "range": {
                "n_layers": [1, 5],
                "units_per_layer": [10, 200]
            }
        },
        "activation":         ["relu", "tanh"],
        "alpha":              {"type": "float", "range": [0.0001, 0.01]},
    },
}



logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s"
)
logger = logging.getLogger(__name__)

def _instantiate(cls, **kwargs):
    sig = inspect.signature(cls)
    valid = {k: v for k, v in kwargs.items() if k in sig.parameters}
    return cls(**valid)

def are_params_complete(params, hpo_param_dists):
    """Check if all HPO keys are present in params."""
    if not hpo_param_dists:
        return True
    for k in hpo_param_dists:
        if k not in params:
            return False
    return True

def _build_sliding_window(df: pd.DataFrame, spec: dict):
    fw = [{"name":f["name"], "start_idx":int(f["start_idx"]), "end_idx":int(f["end_idx"])}
          for f in spec["features"]]
    tw = {"name": spec["target"]["name"], "start_idx": int(spec["target"]["start_idx"]), "end_idx": int(spec["target"]["end_idx"])}
    max_end = max(p["end_idx"] for p in fw + [tw])
    X_rows, y_rows = [], []
    for i in range(max_end, len(df)):
        feats = []
        for p in fw:
            window = df[p["name"]].iloc[i-p["end_idx"]:i-p["start_idx"]+1]
            feats.extend(window.tolist())
        X_rows.append(feats)
        tvals = df[tw["name"]].iloc[i-tw["end_idx"]:i-tw["start_idx"]+1]
        y_rows.append(tvals.iloc[0] if len(tvals)==1 else tvals.tolist())
    X = pd.DataFrame(X_rows)
    y = pd.Series(y_rows) if all(not isinstance(v,(list,tuple)) for v in y_rows) else pd.DataFrame(y_rows)
    return X, y

def update_progress(db, exec_rec, progress: dict):
    exec_rec.progress_json = json.dumps(progress)
    db.add(exec_rec)
    db.commit()

def run_local_hpo(model, hpo_strategy, param_dists, X_train, y_train, scoring, n_iter=20):
    if hpo_strategy == "random":
        search = RandomizedSearchCV(model, param_dists, n_iter=n_iter, scoring=scoring, cv=3, n_jobs=-1)
    elif hpo_strategy == "grid":
        search = GridSearchCV(model, param_dists, scoring=scoring, cv=3, n_jobs=-1)
    elif hpo_strategy == "halving":
        search = HalvingGridSearchCV(model, param_dists, scoring=scoring, cv=3)
    else:
        raise ValueError(f"Unknown hpo_strategy: {hpo_strategy}")
    search.fit(X_train, y_train)
    return search.best_estimator_, search.best_params_

def to_python_types(obj):
    """Recursively convert numpy types in dict/list to native python types for JSON serialization."""
    if isinstance(obj, dict):
        return {k: to_python_types(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [to_python_types(i) for i in obj]
    elif isinstance(obj, (np.integer, np.int32, np.int64)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float32, np.float64)):
        return float(obj)
    elif isinstance(obj, (np.ndarray,)):
        return obj.tolist()
    else:
        return obj

import csv
import random
import numpy as np
from joblib import Parallel, delayed
import multiprocessing


def mutate_param(val, spec, prob=0.5):
    if isinstance(spec, dict):
        typ = spec.get("type", "int")
        rng = spec.get("range", [0, 1])
        if random.random() > prob:
            return val  # no mutation
        if typ == "float":
            width = rng[1] - rng[0]
            noise = random.uniform(-0.1, 0.1) * width
            new_val = float(val) + noise
            new_val = max(rng[0], min(rng[1], new_val))
            return new_val
        elif typ == "int":
            delta = random.choice([-2, -1, 0, 1, 2])
            new_val = int(val) + delta
            new_val = max(rng[0], min(rng[1], new_val))
            return new_val
        elif typ == "float_or_none" or typ == "int_or_none":
            if random.random() < 0.1:
                return None
            else:
                if typ.startswith("float"):
                    width = rng[1] - rng[0]
                    noise = random.uniform(-0.1, 0.1) * width
                    new_val = float(val) + noise
                    new_val = max(rng[0], min(rng[1], new_val))
                    return new_val
                else:
                    delta = random.choice([-2, -1, 0, 1, 2])
                    new_val = int(val) + delta
                    new_val = max(rng[0], min(rng[1], new_val))
                    return new_val
        return val
    elif isinstance(spec, (list, tuple)):
        # Categorical: with prob, pick a different value
        if random.random() < prob:
            choices = [v for v in spec if v != val]
            if choices:
                return random.choice(choices)
        return val
    else:
        return val


def local_evolutionary_search(
        model_factory,
        param_space,
        X, y,
        X_val=None, y_val=None,
        pop_size=8,
        n_gens=10,
        score_func=None,
        progress_cb=None,
        csv_path="evo_hpo_log.csv"
):
    """
    Evolutionary hyperparameter search with full candidate/provenance logging to CSV.
    Each row in the CSV records: id, generation, parents, <HPO params>, score
    """
    if score_func is None:
        from sklearn.metrics import accuracy_score
        score_func = accuracy_score

    keys = list(param_space)
    candidate_log = []
    candidate_id_counter = 0

    def next_cid():
        nonlocal candidate_id_counter
        candidate_id_counter += 1
        return str(candidate_id_counter)  # Use string for IDs (matches CSV & Graphviz)

    def sample_value(spec):
        if isinstance(spec, dict):
            typ = spec.get("type", "int")
            rng = spec.get("range", [0, 1])
            if typ == "int":
                return random.randint(rng[0], rng[1])
            elif typ == "float":
                return random.uniform(rng[0], rng[1])
            elif typ == "int_or_none":
                return None if random.random() < 0.2 else random.randint(rng[0], rng[1])
            elif typ == "float_or_none":
                return None if random.random() < 0.2 else random.uniform(rng[0], rng[1])
            elif typ == "mlp_hidden_layer_sizes":
                n_layers_rng = rng["n_layers"]
                units_rng = rng["units_per_layer"]
                n_layers = random.randint(n_layers_rng[0], n_layers_rng[1])
                arr = [random.randint(units_rng[0], units_rng[1]) for _ in range(n_layers)]
                return tuple(arr)
            else:
                raise ValueError(f"Unknown HPO type: {typ}")
        elif isinstance(spec, (list, tuple)):
            return random.choice(spec)
        else:
            return spec

    def make_candidate():
        return {k: sample_value(param_space[k]) for k in keys}

    def crossover_layersizes(l1, l2):
        # Crossover for two tuples (can be different length!)
        min_len = min(len(l1), len(l2))
        out = []
        for i in range(max(len(l1), len(l2))):
            if i < min_len:
                out.append(random.choice([l1[i], l2[i]]))
            else:
                # For "extra" layers, just inherit from longer parent
                if len(l1) > len(l2):
                    out.append(l1[i])
                else:
                    out.append(l2[i])
        return tuple(out)

    def mutate_layersizes(layers, units_rng, n_layers_rng):
        # Randomly add/remove a layer or tweak a few
        layers = list(layers)
        # Mutation: Add/remove layer with some probability
        if random.random() < 0.15 and len(layers) < n_layers_rng[1]:
            # Add a layer at random position
            layers.insert(random.randint(0, len(layers)), random.randint(units_rng[0], units_rng[1]))
        if random.random() < 0.15 and len(layers) > n_layers_rng[0]:
            # Remove a random layer
            del layers[random.randint(0, len(layers) - 1)]
        # Mutation: change unit size of a random layer
        if len(layers) > 0 and random.random() < 0.4:
            idx = random.randint(0, len(layers)-1)
            layers[idx] = random.randint(units_rng[0], units_rng[1])
        return tuple(layers)

    # Initial population (generation 0, no parents)
    population = []
    for _ in range(pop_size):
        cid = next_cid()
        cand = make_candidate()
        population.append({
            "id": cid,
            "params": cand,
            "generation": 0,
            "parents": [],
            "score": None
        })
        candidate_log.append({
            "id": cid,
            "generation": 0,
            "parents": "",
            **cand,
            "score": None
        })

    best_candidate, best_score = None, -float("inf")
    num_cores = multiprocessing.cpu_count()
    best_curve = []
    mean_curve = []

    # Initial progress (0 generations done)
    if progress_cb is not None:
        progress_cb({
            "generation": 0,
            "total_generations": n_gens,
            "progress": 0.0,
            "stage": "evolutionary_search",
            "best_curve": [],
            "mean_curve": []
        })

    def eval_candidate(params):
        model = model_factory(**params)
        model.fit(X, y)
        if X_val is not None and y_val is not None:
            y_pred = model.predict(X_val)
            score = score_func(y_val, y_pred)
        else:
            y_pred = model.predict(X)
            score = score_func(y, y_pred)
        return score

    for gen in range(n_gens):
        # Parallel evaluation
        scores = Parallel(n_jobs=num_cores)(
            delayed(eval_candidate)(cand["params"]) for cand in population
        )
        # Assign scores and log
        for i, score in enumerate(scores):
            population[i]["score"] = score
            # Update candidate_log for this candidate's score
            for entry in candidate_log:
                if entry["id"] == population[i]["id"]:
                    entry["score"] = score
                    break

        # Sort population by score (descending)
        population.sort(reverse=True, key=lambda x: x["score"])

        best_curve.append(population[0]["score"])
        mean_curve.append(np.mean([x["score"] for x in population]))

        if population[0]["score"] > best_score:
            best_score = population[0]["score"]
            best_candidate = population[0]["params"]

        elites = population[:max(2, pop_size // 2)]
        new_pop = elites.copy()

        # In your child generation:
        while len(new_pop) < pop_size:
            p1, p2 = random.sample(elites, 2)
            child_params = {}
            for k in keys:
                if k == "hidden_layer_sizes" and param_space[k]["type"] == "mlp_hidden_layer_sizes":
                    child_layers = crossover_layersizes(
                        p1["params"][k], p2["params"][k]
                    )
                    # Let’s say always mutate layers a bit
                    child_layers = mutate_layersizes(
                        child_layers,
                        param_space[k]["range"]["units_per_layer"],
                        param_space[k]["range"]["n_layers"]
                    )
                    child_params[k] = child_layers
                else:
                    val = random.choice([p1["params"][k], p2["params"][k]])
                    val = mutate_param(val, param_space[k], prob=0.5)
                    child_params[k] = val
            cid = next_cid()
            child = {
                "id": cid,
                "params": child_params,
                "generation": gen + 1,
                "parents": [p1["id"], p2["id"]],
                "score": None
            }
            new_pop.append(child)
            candidate_log.append({
                "id": cid,
                "generation": gen + 1,
                "parents": f"{p1['id']},{p2['id']}",
                **child_params,
                "score": None
            })

        population = new_pop

        # Progress reporting
        if progress_cb is not None:
            progress_cb({
                "generation": gen + 1,
                "total_generations": n_gens,
                "progress": (gen + 1) / n_gens,
                "stage": "evolutionary_search",
                "best_curve": best_curve[:],
                "mean_curve": mean_curve[:]
            })

    # Write log to CSV
    fieldnames = ["id", "generation", "parents"] + list(param_space.keys()) + ["score"]
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(candidate_log)

    # Return best found candidate and (optional) history curves
    return best_candidate, {"best_curve": best_curve, "mean_curve": mean_curve}

def train_local_model(
        ModelCls,
        params,
        hpo_strategy,
        hpo_param_dists,
        X_train,
        y_train,
        X_val,
        y_val,
        is_classification,
        scoring,
        db=None,
        exec_rec=None,
        user_hpo_pop=None,
        user_hpo_gen=None,
        skip_fit=False,   # <-- ADDED!
):

    base = _instantiate(ModelCls, random_state=42, **params)
    if is_classification and len(y_train.shape) > 1:
        model = MultiOutputClassifier(base)
    elif not is_classification and len(y_train.shape) > 1:
        model = MultiOutputRegressor(base)
    else:
        model = base

    best_params = {}
    hpo_curves = None
    if hpo_strategy and hpo_param_dists:
        if hpo_strategy == "evolutionary":
            def factory(**params):
                return _instantiate(ModelCls, random_state=42, **params)
            score_func = accuracy_score if is_classification else r2_score

            def progress_cb(prog):
                if db is not None and exec_rec is not None:
                    update_progress(db, exec_rec, prog)

            best_params, hpo_curves = local_evolutionary_search(
                factory, hpo_param_dists, X_train, y_train,
                X_val=X_val, y_val=y_val,
                pop_size=user_hpo_pop or 8, n_gens=user_hpo_gen or 10, score_func=score_func,
                progress_cb=progress_cb if db and exec_rec else None
            )
            # Final progress: indicate refit starting
            if db is not None and exec_rec is not None:
                update_progress(db, exec_rec, {
                    "stage": "refit",
                    "progress": 1.0
                })
            model = factory(**best_params)
        else:
            model, best_params = run_local_hpo(
                model, hpo_strategy, hpo_param_dists, X_train, y_train, scoring
            )
    # Only fit if not skipping (so, only fit during HPO!)
    if not skip_fit:

        model.fit(X_train, y_train)
        y_train_pred = model.predict(X_train)
        y_val_pred = model.predict(X_val)
    else:
        y_train_pred = None
        y_val_pred = None
    return model, y_train_pred, y_val_pred, best_params, hpo_curves


def run_training(execution_id: str, db_url: str):
    engine = create_engine(db_url)
    SessionLocal = sessionmaker(bind=engine)
    db = SessionLocal()
    try:
        exec_rec = db.get(TrainingExecution, execution_id)
        tr = db.get(Training, exec_rec.training_id)
        cfg = json.loads(tr.config_json)
        algo_key = cfg["algorithm"]
        ModelCls = ALG_REGISTRY[algo_key]
        params = cfg.get("params", {}).copy()
        snap = db.get(Snapshot, exec_rec.snapshot_id)
        df = pd.read_csv(snap.path)
        window_spec = cfg.get("window_spec")
        if window_spec and isinstance(window_spec, dict) and window_spec.get("features") and window_spec.get("target"):
            X_fit, y_fit = _build_sliding_window(df, window_spec)
        else:
            X_fit = df[cfg["features"]]
            y_fit = df[cfg["target"]]
        test_ratio = float(cfg.get("split_ratio", 0.15))
        val_ratio = float(cfg.get("val_ratio", 0.15))
        X_temp, X_test, y_temp, y_test = train_test_split(X_fit, y_fit, test_size=test_ratio, random_state=42)
        X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=val_ratio / (1 - test_ratio), random_state=42)
        hpo_params = HPO_PARAM_DISTS.get(algo_key, {})
        hpo_strategy = cfg.get("hpo_strategy", None)
        use_hpo = (
                bool(hpo_params)
                and hpo_strategy
                and hpo_strategy != "manual"
                and not are_params_complete(params, hpo_params)
        )
        is_classification = algo_key in CLASSIFIERS
        scoring = "accuracy" if is_classification else "r2"

        # GET user overrides from config:
        user_hpo_pop = cfg.get("hpo_pop") or cfg.get("hpo_population") or None
        user_hpo_gen = cfg.get("hpo_gen") or cfg.get("hpo_generations") or None

        # PATCH: Only fit in train_local_model if using HPO or missing params
        model, y_train_pred, y_val_pred, best_params, hpo_curves = train_local_model(
            ModelCls, params, hpo_strategy if use_hpo else None, hpo_params if use_hpo else None,
            X_train, y_train, X_val, y_val, is_classification, scoring,
            db=db, exec_rec=exec_rec,
            user_hpo_pop=user_hpo_pop, user_hpo_gen=user_hpo_gen,
            skip_fit=not use_hpo   # <--- THIS LINE!
        )

        if use_hpo and best_params:
            params.update(best_params)
            cfg["params"] = params
            tr.config_json = json.dumps(cfg)
            db.add(tr)
            db.commit()
            db.refresh(tr)
        # Final progress: refit still running
        if use_hpo and db is not None and exec_rec is not None:
            update_progress(db, exec_rec, {
                "stage": "refit",
                "progress": 1.0
            })

        # Always fit ONCE here on train+val (for both metrics and to save model)
        X_final = pd.concat([X_train, X_val], axis=0).reset_index(drop=True)
        y_final = pd.concat([y_train, y_val], axis=0).reset_index(drop=True)
        model.fit(X_final, y_final)

        y_train_pred = model.predict(X_final)
        y_test_pred = model.predict(X_test)
        # Metrics
        def flatten_pred(y):
            if hasattr(y, "shape") and len(y.shape) > 1 and y.shape[1] == 1:
                return y.ravel()
            return y
        y_train_pred = flatten_pred(y_train_pred)
        y_test_pred  = flatten_pred(y_test_pred)
        y_final_np   = flatten_pred(y_final)
        y_test_np    = flatten_pred(y_test)
        end = datetime.utcnow()
        duration = (end - (exec_rec.started_at or end)).total_seconds()
        metrics = {"train_time_s": duration, "n_samples": len(y_final_np)}
        # Learning Curve
        try:
            metrics['learning_curve'] = compute_learning_curve(
                model, X_final, y_final, scoring=scoring
            )
            metrics['learning_curve_desc'] = (
                "Shows model performance (train/validation) as the training sample size increases. "
                "Helps diagnose underfitting/overfitting and data sufficiency."
            )
        except Exception as ex:
            logger.warning(f"Learning curve computation failed: {ex}")

        validation_curves = {}
        try:
            if hasattr(model, "get_params"):
                param_grid = HPO_PARAM_DISTS.get(algo_key, {})
                params = model.get_params()
                for param_name, param_info in param_grid.items():
                    # Get param_range
                    if isinstance(param_info, dict):
                        rng = param_info.get("range")
                        typ = param_info.get("type", "int")
                        if rng is None:
                            continue
                        if typ == "int":
                            param_range = np.linspace(rng[0], rng[1], 8, dtype=int)
                        elif typ == "float":
                            param_range = np.logspace(np.log10(rng[0]), np.log10(rng[1]), 8)
                        elif typ in ("int_or_none", "float_or_none"):
                            # Drop None for validation_curve (scikit-learn expects valid values)
                            if typ == "int_or_none":
                                param_range = np.linspace(rng[0], rng[1], 8, dtype=int)
                            else:
                                param_range = np.logspace(np.log10(rng[0]), np.log10(rng[1]), 8)
                        elif typ == "mlp_hidden_layer_sizes":
                            # Skip: can't sweep this in validation_curve
                            continue
                        else:
                            continue
                    elif isinstance(param_info, (list, tuple)):
                        param_range = param_info
                    else:
                        continue

                    # Only try if param is in model.get_params()
                    if param_name not in params:
                        continue

                    curve = compute_validation_curve(
                        model, X_final, y_final,
                        param_name=param_name,
                        param_range=param_range,
                        scoring=scoring
                    )
                    # Add description and save
                    desc = (
                        f"Model train/validation performance as '{param_name}' is varied. "
                        "Helps choose good hyperparameters and spot overfitting."
                    )
                    validation_curves[param_name] = {
                        "curve": curve,
                        "desc": desc,
                        "param_range": param_range.tolist() if hasattr(param_range, 'tolist') else list(param_range)
                    }

            if validation_curves:
                metrics['validation_curves'] = validation_curves

        except Exception as ex:
            logger.warning(f"Multi-param validation curve computation failed: {ex}")

        # Loss curve (neural nets, etc)
        if hasattr(model, 'loss_curve_'):
            metrics['loss_curve'] = list(getattr(model, 'loss_curve_'))
            metrics['loss_curve_desc'] = (
                "Training loss after each epoch/iteration. "
                "Monitors convergence and learning dynamics."
            )
        elif hasattr(model, 'loss_curve'):
            metrics['loss_curve'] = list(getattr(model, 'loss_curve'))
            metrics['loss_curve_desc'] = (
                "Training loss after each epoch/iteration. "
                "Monitors convergence and learning dynamics."
            )

        # Staged prediction curve (tree ensembles, boosting, etc.)
        def staged_metric_curve(model, X, y, metric_func, metric_name):
            if hasattr(model, 'staged_predict'):
                try:
                    staged = list(model.staged_predict(X))
                    scores = [metric_func(y, yhat) for yhat in staged]
                    return scores
                except Exception:
                    return None
            return None

        if is_classification:
            staged = staged_metric_curve(model, X_final, y_final, accuracy_score, "accuracy")
            if staged:
                metrics['staged_accuracy_curve'] = staged
                metrics['staged_accuracy_curve_desc'] = (
                    "Accuracy as the ensemble grows (after each boosting/bagging iteration). "
                    "Helps see if more estimators would help."
                )
        else:
            staged = staged_metric_curve(model, X_final, y_final, r2_score, "r2")
            if staged:
                metrics['staged_r2_curve'] = staged
                metrics['staged_r2_curve_desc'] = (
                    "R² score as the ensemble grows (after each boosting/bagging iteration). "
                    "Shows how model fit evolves."
                )

                # Save learning/loss curves if available
        if hpo_curves:
            metrics['evo_best_curve'] = hpo_curves.get('best_curve', [])
            metrics['evo_mean_curve'] = hpo_curves.get('mean_curve', [])

        if is_classification:
            try:
                metrics.update({
                    "accuracy": accuracy_score(y_final_np, y_train_pred),
                    "test_accuracy": accuracy_score(y_test_np, y_test_pred),
                    "train_confusion_matrix": confusion_matrix(y_final_np, y_train_pred).tolist(),
                    "test_confusion_matrix": confusion_matrix(y_test_np, y_test_pred).tolist(),
                    "train_classification_report": classification_report(y_final_np, y_train_pred, output_dict=True),
                    "test_classification_report": classification_report(y_test_np, y_test_pred, output_dict=True),
                    "train_f1": f1_score(y_final_np, y_train_pred, average="weighted", zero_division=0),
                    "test_f1": f1_score(y_test_np, y_test_pred, average="weighted", zero_division=0),
                    "train_precision": precision_score(y_final_np, y_train_pred, average="weighted", zero_division=0),
                    "test_precision": precision_score(y_test_np, y_test_pred, average="weighted", zero_division=0),
                    "train_recall": recall_score(y_final_np, y_train_pred, average="weighted", zero_division=0),
                    "test_recall": recall_score(y_test_np, y_test_pred, average="weighted", zero_division=0),
                })
                # log_loss only supports probability predictions; fallback if not available
                try:
                    if hasattr(model, "predict_proba"):
                        train_probs = model.predict_proba(X_final)
                        test_probs = model.predict_proba(X_test)
                        metrics["train_log_loss"] = log_loss(y_final_np, train_probs)
                        metrics["test_log_loss"] = log_loss(y_test_np, test_probs)
                except Exception:
                    pass
            except Exception:
                pass
        elif algo_key in REGRESSORS:
            try:
                mse = mean_squared_error(y_final_np, y_train_pred)
                test_mse = mean_squared_error(y_test_np, y_test_pred)
                r2 = r2_score(y_final_np, y_train_pred)
                test_r2 = r2_score(y_test_np, y_test_pred)
                mae = mean_absolute_error(y_final_np, y_train_pred)
                test_mae = mean_absolute_error(y_test_np, y_test_pred)
                mape = mean_absolute_percentage_error(y_final_np, y_train_pred)
                test_mape = mean_absolute_percentage_error(y_test_np, y_test_pred)
                evs = explained_variance_score(y_final_np, y_train_pred)
                test_evs = explained_variance_score(y_test_np, y_test_pred)
                metrics.update({
                    "mse": mse, "rmse": mse ** 0.5, "r2": r2,
                    "test_mse": test_mse, "test_rmse": test_mse ** 0.5, "test_r2": test_r2,
                    "mae": mae, "test_mae": test_mae,
                    "mape": mape, "test_mape": test_mape,
                    "explained_variance": evs, "test_explained_variance": test_evs,
                })
            except Exception:
                pass
        ts = end.strftime("%Y%m%dT%H%M%SZ")
        dpath = os.path.join(MODELS_DIR, exec_rec.training_id)
        os.makedirs(dpath, exist_ok=True)
        mpath = os.path.join(dpath, f"{ts}.pkl")
        with open(mpath, "wb") as f:
            pickle.dump(model, f)
        exec_rec.status = "success"
        exec_rec.finished_at = end
        exec_rec.metrics_json = json.dumps(to_python_types(metrics))
        exec_rec.model_path = mpath
        # Final done progress
        update_progress(db, exec_rec, {
            "stage": "done",
            "progress": 1.0
        })
        db.add(exec_rec)
        db.commit()
    except Exception as e:
        logger.exception("Training failed")
        db.rollback()
        now = datetime.utcnow()
        exec_rec.status = "failed"
        exec_rec.finished_at = now
        exec_rec.metrics_json = json.dumps({"error": str(e)})
        update_progress(db, exec_rec, {"stage": "failed", "status": "failed"})
        db.add(exec_rec)
        db.commit()
    finally:
        db.close()


def evaluate_and_promote(tr: Training, db_url: str):
    engine = create_engine(db_url)
    SessionLocal = sessionmaker(bind=engine)
    session = SessionLocal()
    dep = session.query(Deployment).filter_by(training_id=tr.id).first()
    if not dep:
        dep = Deployment(training_id=tr.id)
        session.add(dep)
        session.commit()
        session.refresh(dep)
    metrics = (tr.promotion_metrics or "").split(",")
    all_execs = (
        session.query(TrainingExecution)
        .filter_by(training_id=tr.id, status="success")
        .order_by(TrainingExecution.finished_at.desc())
        .all()
    )
    if not all_execs or not metrics or metrics == [""]:
        return
    for metric in metrics:
        current_auto = (
            session.query(ModelDeployment)
            .filter_by(deployment_id=dep.id, promotion_type="auto", metric=metric, locked=False)
            .order_by(ModelDeployment.id.desc())
            .first()
        )
        def get_metric(e, m):
            try:
                d = json.loads(e.metrics_json)
                return d.get(m)
            except Exception:
                return None
        best_exec = None
        best_value = None
        for exec_rec in all_execs:
            val = get_metric(exec_rec, metric)
            if val is None:
                continue
            if best_value is None or val > best_value:  # > for "higher is better", use < for loss
                best_value = val
                best_exec = exec_rec
        if not current_auto or best_exec.id != current_auto.training_execution_id:
            session.query(ModelDeployment).filter_by(
                deployment_id=dep.id, metric=metric, promotion_type="auto", locked=False
            ).delete()
            md = ModelDeployment(
                deployment_id=dep.id,
                training_execution_id=best_exec.id,
                promotion_type="auto",
                locked=False,
                metric=metric
            )
            session.add(md)
            session.commit()

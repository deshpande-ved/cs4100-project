# student_project/student_project.py
# CS4100 Final Project, Phase 1 - Student Success Prediction
#
# Predicts at_risk = 1 if G3 < 10 else 0. Two models:
# a sklearn gradient boosting pipeline, and a random forest I wrote
# from scratch (decision trees trained on bootstrap samples, then a
# majority vote across the trees).

from pathlib import Path
import os
import pandas as pd
import numpy as np
from collections import Counter

# repo root, so the csv paths work no matter where this gets run from
ROOT = Path(__file__).parents[1]

# never give these to the models: G3 is the label, and G1/G2 basically give it away
GRADE_COLS = ["G1", "G2", "G3"]


# -------------------------
# Section A: Data Loading
# -------------------------
def load_data(path=None):
    """
    Load the student dataset and return a pandas DataFrame.
    If path is None, use the first of these that exists:
    student-mat-mini.csv, datasets/student-mat-mini.csv,
    datasets/student-mat.csv, student-mat.csv
    """
    if path is None:
        candidates = [ROOT / "student-mat-mini.csv",
                      ROOT / "datasets" / "student-mat-mini.csv",
                      ROOT / "datasets" / "student-mat.csv",
                      ROOT / "student-mat.csv"]
        for c in candidates:
            if c.exists():
                path = c
                break

    # the full UCI file uses ';' but the mini file uses ',', so check the first line
    with open(path) as f:
        header = f.readline()
    sep = ";" if ";" in header else ","
    return pd.read_csv(path, sep=sep)


# -------------------------
# Section B: Exploratory / Preprocessing helpers
# -------------------------
def summary_stats():
    """
    Return {"mean_G3": ..., "median_absences": ...}
    """
    df = load_data()
    return {"mean_G3": df["G3"].mean(), "median_absences": df["absences"].median()}


def compute_correlations():
    """
    Return the correlations between the numeric columns.
    """
    df = load_data()
    return df.corr(numeric_only=True)


def preprocess_data(df):
    """
    Return the features (no grades, no object columns, everything in [0,1])
    plus the 'at_risk' column.
    """
    # make the label first, straight from G3, before anything else touches the data
    y = (df["G3"] < 10).astype(int)

    # drop the grades, plus the at_risk column the mini csv already comes with
    dropCols = []
    for c in GRADE_COLS + ["at_risk"]:
        if c in df.columns:
            dropCols.append(c)
    X = df.drop(columns=dropCols)

    # fill in missing values instead of dropping rows, so at_risk still lines up
    # with the original rows (most common value for text, median for numbers)
    for c in X.columns:
        if X[c].isnull().sum() > 0:
            if X[c].dtype == "O":
                X[c] = X[c].fillna(X[c].mode()[0])
            else:
                X[c] = X[c].fillna(X[c].median())

    # one-hot encode the text columns (school, sex, Mjob, ...)
    textCols = list(X.select_dtypes(include=["object"]).columns)
    X = pd.get_dummies(X, columns=textCols)
    X = X.astype(float)

    # min-max scale every column: (x - min) / (max - min)
    for c in X.columns:
        mn = X[c].min()
        mx = X[c].max()
        if mx == mn:
            # every row has the same value, so just make it 0
            X[c] = 0.0
        else:
            X[c] = (X[c] - mn) / (mx - mn)

    X["at_risk"] = y.values
    return X


# -------------------------
# Section B: Gradient Boosting Pipeline
# -------------------------
def train_gb_pipeline(X_train=None, y_train=None):
    """
    Fit and return Pipeline([("preprocessor", ...), ("classifier", GradientBoostingClassifier)])
    """
    from sklearn.pipeline import Pipeline
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import MinMaxScaler
    from sklearn.ensemble import GradientBoostingClassifier

    # the data is already numeric, so the preprocessor just scales every column.
    # it gets fit on the training rows only, so nothing leaks from validation
    preprocessor = ColumnTransformer([("scale", MinMaxScaler(), list(X_train.columns))])

    model = Pipeline([("preprocessor", preprocessor),
                      ("classifier", GradientBoostingClassifier(random_state=42))])
    model.fit(X_train, y_train)
    return model


# -------------------------
# Section C: Random Forest (From Scratch)
# -------------------------
def entropy(y):
    # B(q) = -(q log2 q + (1 - q) log2 (1 - q)), q = fraction of rows that are at risk (AIMA 19.3)
    if len(y) == 0:
        return 0.0
    q = np.mean(y)
    # a pure node has no uncertainty (and log2(0) would blow up)
    if q == 0 or q == 1:
        return 0.0
    return -(q * np.log2(q) + (1 - q) * np.log2(1 - q))


def majority(y):
    # most common label, a tie goes to 0 (not at risk)
    counts = Counter(y)
    if counts[1] > counts[0]:
        return 1
    return 0


class DecisionTree:
    def __init__(self, max_depth=None):
        """
        self.tree is nested dicts:
            leaf:  {"leaf": True, "label": 0 or 1}
            split: {"leaf": False, "feature": j, "threshold": t, "left": ..., "right": ...}
        rows with x[j] <= t go left, the rest go right.
        """
        self.max_depth = max_depth
        self.tree = None

    def best_split(self, X, y):
        # try every (feature, threshold) and keep the one with the highest information gain
        n, d = X.shape
        before = entropy(y)

        # a split has to gain something, otherwise it's pointless
        bestGain = 0.0
        bestFeature = None
        bestThreshold = None
        for j in range(d):
            # sorted values of this feature, try a threshold halfway between each pair of neighbors
            values = np.unique(X[:, j])
            for k in range(len(values) - 1):
                t = (values[k] + values[k + 1]) / 2
                left = y[X[:, j] <= t]
                right = y[X[:, j] > t]
                # remainder = entropy of each side, weighted by how many rows end up there
                # gain = entropy before the split - remainder
                remainder = (len(left) * entropy(left) + len(right) * entropy(right)) / n
                gain = before - remainder
                if gain > bestGain:
                    bestGain = gain
                    bestFeature = j
                    bestThreshold = t
        return bestFeature, bestThreshold

    def build(self, X, y, depth):
        # stop if every row has the same label or we hit max_depth
        if len(np.unique(y)) == 1 or depth == self.max_depth:
            return {"leaf": True, "label": majority(y)}

        feature, threshold = self.best_split(X, y)
        # no split made it any purer
        if feature is None:
            return {"leaf": True, "label": majority(y)}

        goLeft = X[:, feature] <= threshold
        return {"leaf": False,
                "feature": feature,
                "threshold": threshold,
                "left": self.build(X[goLeft], y[goLeft], depth + 1),
                "right": self.build(X[~goLeft], y[~goLeft], depth + 1)}

    def fit(self, X, y):
        self.tree = self.build(np.array(X), np.array(y), 0)

    def predict(self, X):
        preds = []
        for x in np.array(X):
            # walk down from the root until we hit a leaf
            node = self.tree
            while not node["leaf"]:
                if x[node["feature"]] <= node["threshold"]:
                    node = node["left"]
                else:
                    node = node["right"]
            preds.append(node["label"])
        return np.array(preds)


class RandomForest:
    def __init__(self, n_estimators=10, max_depth=None, sample_size=None, random_state=42):
        """
        Bagging over DecisionTrees.
        fit(X, y) trains each tree on a bootstrap sample and stores it in self.trees,
        predict(X) does a majority vote across the trees.
        """
        self.n_estimators = int(n_estimators)
        self.max_depth = max_depth
        self.sample_size = sample_size
        self.random_state = random_state
        self.trees = []

    def fit(self, X, y):
        X = np.array(X)
        y = np.array(y)
        n = len(X)

        # fixed seed so the forest is the same every run
        np.random.seed(self.random_state)

        size = self.sample_size if self.sample_size is not None else n

        self.trees = []
        for i in range(self.n_estimators):
            # bootstrap sample: pick size rows with replacement, so every tree
            # sees a slightly different dataset and they don't all come out the same
            rows = np.random.randint(0, n, size)
            tree = DecisionTree(self.max_depth)
            tree.fit(X[rows], y[rows])
            self.trees.append(tree)

    def votes(self, X):
        # votes[i][r] = tree i's prediction for row r
        votes = []
        for tree in self.trees:
            votes.append(tree.predict(X))
        return np.array(votes)

    def predict(self, X):
        votes = self.votes(X)
        preds = []
        for r in range(votes.shape[1]):
            counts = Counter(votes[:, r])
            # more trees said at risk than not, a tie goes to 0
            if counts[1] > counts[0]:
                preds.append(1)
            else:
                preds.append(0)
        return np.array(preds)

    def predict_proba(self, X):
        # P(at_risk) = fraction of trees that voted 1, needed for ROC-AUC
        votes = self.votes(X)
        probs = []
        for r in range(votes.shape[1]):
            p1 = np.mean(votes[:, r])
            probs.append([1 - p1, p1])
        return np.array(probs)


if __name__ == "__main__":
    from sklearn.model_selection import train_test_split
    from sklearn.dummy import DummyClassifier
    from sklearn.metrics import f1_score, roc_auc_score

    df = load_data()
    proc = preprocess_data(df)
    X = proc.drop(columns=["at_risk"])
    y = proc["at_risk"]
    print("shape:", X.shape, "at_risk rate:", round(y.mean(), 3))

    # stratified split with a fixed seed, everything below is on validation, not training
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

    # ---------------- dummy baseline (always predicts the majority class) ---------------- #
    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(Xtr, ytr)
    print("dummy F1:", round(f1_score(yte, dummy.predict(Xte), zero_division=0), 3))

    # ---------------- gradient boosting ---------------- #
    gb = train_gb_pipeline(Xtr, ytr)
    print("GB    F1:", round(f1_score(yte, gb.predict(Xte), zero_division=0), 3),
          "AUC:", round(roc_auc_score(yte, gb.predict_proba(Xte)[:, 1]), 3))

    # ---------------- random forest (from scratch) ---------------- #
    rf = RandomForest(n_estimators=25, max_depth=5, random_state=42)
    rf.fit(Xtr.values, ytr.values)
    print("RF    F1:", round(f1_score(yte, rf.predict(Xte.values), zero_division=0), 3),
          "AUC:", round(roc_auc_score(yte, rf.predict_proba(Xte.values)[:, 1]), 3))

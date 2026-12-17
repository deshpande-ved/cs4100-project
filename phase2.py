# CS4100 Final Project (practice), Phase 2
#
# Three things added on top of phase 1, all on the full dataset (student-mat.csv):
# (1) feature selection [1 pt]: score each feature with information gain (same
#     entropy as the phase 1 tree), keep only the best k, see if the models do better
# (2) stacking [1 pt]: train RF, GB and logistic regression, then train one more
#     logistic regression on their predictions to combine them (19.8.3)
# (3) online learning [2 pts]: start with a few students, then the rest show up one
#     at a time. combine the models with weighted majority and retrain them as new
#     students come in (19.8.6)
#
# The models never get tested on students they trained on: (1) and (2) use 5-fold
# cross validation (done 3 times), and (3) guesses each new student before seeing
# their label.
#
# run from the repo root with the anaconda python (plain "python" isn't set up on my mac):
# /Users/ved/anaconda3/bin/python phase2.py

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score

from student_project import load_data, preprocess_data, train_gb_pipeline, RandomForest
from student_project.student_project import entropy, ROOT

SEED = 42


# ---------------- models ---------------- #
# each fit_ function trains a model on (X, y) and returns it
def fit_rf(X, y):
    rf = RandomForest(n_estimators=25, max_depth=5, random_state=SEED)
    rf.fit(X, y)
    return rf


def fit_gb(X, y):
    return train_gb_pipeline(pd.DataFrame(X), pd.Series(y))


def fit_lr(X, y):
    lr = LogisticRegression(max_iter=1000)
    lr.fit(pd.DataFrame(X), y)
    return lr


MODELS = {"RF": fit_rf, "GB": fit_gb, "LR": fit_lr}


def prob(model, X):
    # chance each row is at risk. the models were trained on a DataFrame so give them one
    return model.predict_proba(pd.DataFrame(X))[:, 1]


def cross_validate(name, X, y, k=None, cutoff=0.5):
    # split the students into 5 groups, train on 4 and test on the 5th, for each group.
    # do it 3 times with different shuffles so one lucky split doesn't decide anything.
    # name is "RF", "GB", "LR" or "stack". the single models only get the best k
    # features (k = all 56 is just the normal model). a student counts as at risk
    # if their chance is over cutoff
    f1s = []
    aucs = []
    for repeat in range(3):
        folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=repeat)
        for trainRows, testRows in folds.split(X, y):
            Xtr = X[trainRows]
            ytr = y[trainRows]
            Xte = X[testRows]
            if name == "stack":
                base, top = fit_stack(Xtr, ytr)
                p = stack_prob(base, top, Xte)
            else:
                # rank the features on the training students only, so the test
                # students can't affect which ones get picked
                keep = rank_features(Xtr, ytr)[:k]
                model = MODELS[name](Xtr[:, keep], ytr)
                p = prob(model, Xte[:, keep])
            pred = (p > cutoff).astype(int)
            f1s.append(f1_score(y[testRows], pred, zero_division=0))
            aucs.append(roc_auc_score(y[testRows], p))
    return np.array(f1s), np.array(aucs)


def show(name, f1s, aucs):
    # average over the 15 tests. +/- is std / sqrt(15), roughly how much the
    # average could move around
    n = len(f1s)
    print("%-30s F1 %.3f (+/- %.3f)   AUC %.3f (+/- %.3f)"
          % (name, f1s.mean(), f1s.std() / np.sqrt(n), aucs.mean(), aucs.std() / np.sqrt(n)))


# ---------------- (1) feature selection ---------------- #
def feature_gain(x, y):
    # best information gain from one split on this feature,
    # same way the phase 1 tree scores a split
    before = entropy(y)
    values = np.unique(x)
    best = 0.0
    for k in range(len(values) - 1):
        t = (values[k] + values[k + 1]) / 2
        left = y[x <= t]
        right = y[x > t]
        remainder = (len(left) * entropy(left) + len(right) * entropy(right)) / len(y)
        gain = before - remainder
        if gain > best:
            best = gain
    return best


def rank_features(X, y):
    # feature numbers from most to least useful
    gains = []
    for j in range(X.shape[1]):
        gains.append((feature_gain(X[:, j], y), j))
    gains.sort(reverse=True)
    order = []
    for g, j in gains:
        order.append(j)
    return order


# ---------------- (2) stacking ---------------- #
def fit_stack(X, y):
    # the combining model has to learn from predictions on students the models
    # didn't train on, otherwise it would trust whichever model memorized the most.
    # so split again into 5 groups and get each model's guess for each group
    inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    names = list(MODELS)
    guesses = np.zeros((len(y), len(names)))
    for trainRows, valRows in inner.split(X, y):
        for m in range(len(names)):
            model = MODELS[names[m]](X[trainRows], y[trainRows])
            guesses[valRows, m] = prob(model, X[valRows])

    # logistic regression on the 3 guesses. only a third of students are at risk,
    # so without balancing it only flagged about 14% of them and missed most.
    # balanced makes missing an at risk student count for more
    top = LogisticRegression(class_weight="balanced")
    top.fit(guesses, y)

    # now retrain the 3 models on all the students for the real predictions
    base = []
    for name in names:
        base.append(MODELS[name](X, y))
    return base, top


def stack_prob(base, top, X):
    # each model's guesses, then flip it so it's one row per student, one column per model
    cols = []
    for model in base:
        cols.append(prob(model, X))
    guesses = np.array(cols).T
    return top.predict_proba(guesses)[:, 1]


# ---------------- (3) online learning ---------------- #
def online(X, y, order, baseSize=50, retrainEvery=25, beta=0.5):
    # students show up in this order. we start with the first baseSize of them,
    # and every student after that gets a guess before we find out their label.
    #
    # weighted majority: every model starts with weight 1, the guess is a vote
    # weighted by those, and a model that gets one wrong has its weight multiplied
    # by beta. also every retrainEvery students, retrain the models on everyone so far.
    #
    # keeps the guesses of each model never retrained ("frozen"), each model
    # retrained, and the weighted majority vote
    names = list(MODELS)
    base = order[:baseSize]
    stream = order[baseSize:]

    frozen = {}
    current = {}
    for name in names:
        frozen[name] = MODELS[name](X[base], y[base])
        current[name] = frozen[name]
    weights = {}
    for name in names:
        weights[name] = 1.0

    preds = {"WM": []}
    for name in names:
        preds[name + " frozen"] = []
        preds[name + " retrained"] = []

    seen = list(base)
    for i in range(len(stream)):
        r = stream[i]
        # just this student, as a table with one row
        x = X[r:r + 1]

        votes = {0: 0.0, 1: 0.0}
        for name in names:
            preds[name + " frozen"].append(int(prob(frozen[name], x)[0] > 0.5))
            guess = int(prob(current[name], x)[0] > 0.5)
            preds[name + " retrained"].append(guess)
            votes[guess] += weights[name]
        # a tie goes to 0, same as the random forest vote
        preds["WM"].append(1 if votes[1] > votes[0] else 0)

        # now we find out the label: lower the weight of every model that got it wrong
        for name in names:
            if preds[name + " retrained"][-1] != y[r]:
                weights[name] *= beta

        seen.append(r)
        if (i + 1) % retrainEvery == 0:
            for name in names:
                current[name] = MODELS[name](X[seen], y[seen])

    return preds, weights


if __name__ == "__main__":
    df = load_data(ROOT / "datasets" / "student-mat.csv")
    proc = preprocess_data(df)
    featureNames = list(proc.drop(columns=["at_risk"]).columns)
    X = proc.drop(columns=["at_risk"]).values
    y = proc["at_risk"].values
    print("full dataset:", X.shape, "at_risk rate:", round(y.mean(), 3))
    print()

    # ---------------- phase 1 models to compare against ---------------- #
    print("phase 1 baselines (+ logistic regression, used in stacking)")
    for name in ["RF", "GB", "LR"]:
        f1s, aucs = cross_validate(name, X, y, k=X.shape[1])
        show(name + " (all %d features)" % X.shape[1], f1s, aucs)
    print()

    # ---------------- (1) feature selection ---------------- #
    print("(1) feature selection: top features on the full data")
    ranked = rank_features(X, y)
    for j in ranked[:10]:
        print("   %-20s gain %.4f" % (featureNames[j], feature_gain(X[:, j], y)))
    print()
    for name in ["RF", "GB", "LR"]:
        for k in [5, 10, 20, 30]:
            f1s, aucs = cross_validate(name, X, y, k=k)
            show("%s top %d" % (name, k), f1s, aucs)
        print()

    # ---------------- (2) stacking ---------------- #
    print("(2) stacking: RF + GB + LR -> balanced logistic regression")
    # balanced flags more students, like a lower cutoff would. so to be fair the
    # single models also get a lower cutoff: the at risk rate (~0.33) instead of 0.5
    rate = y.mean()
    for name in ["RF", "GB", "LR"]:
        f1s, aucs = cross_validate(name, X, y, k=X.shape[1], cutoff=rate)
        show(name + " alone (cutoff %.2f)" % rate, f1s, aucs)
    f1s, aucs = cross_validate("stack", X, y)
    show("stacked", f1s, aucs)
    base, top = fit_stack(X, y)
    print("   how much it trusts each model (RF, GB, LR):", np.round(top.coef_[0], 3))
    print()

    # ---------------- (3) online learning ---------------- #
    baseSize = 50
    streamSize = len(y) - baseSize
    print("(3) online learning: %d base students, %d arrive one at a time, retrain every 25"
          % (baseSize, streamSize))

    # a: random orders, averaged over 5 so one lucky order doesn't decide it
    # b: the order in the file, which is all GP students and then all MS students,
    #    so the second school only shows up later on
    scenarios = []
    randomOrders = []
    for s in range(5):
        np.random.seed(s)
        randomOrders.append(np.random.permutation(len(y)))
    scenarios.append(("random order (avg of 5)", randomOrders))
    scenarios.append(("file order (GP then MS)", [np.arange(len(y))]))

    for label, orders in scenarios:
        print("   " + label)
        totals = {}
        for order in orders:
            preds, weights = online(X, y, order, baseSize=baseSize)
            truth = y[order[baseSize:]]
            # always guessing "not at risk" is wrong once for every at risk student
            preds["always 0"] = [0] * streamSize
            for key in preds:
                mistakes = 0
                for i in range(streamSize):
                    if preds[key][i] != truth[i]:
                        mistakes += 1
                f1 = f1_score(truth, preds[key], zero_division=0)
                if key not in totals:
                    totals[key] = []
                totals[key].append((mistakes, f1))
            # the weights get really small (0.5^100), so show each as a share of the total
            total = sum(weights.values())
            shares = []
            for name in weights:
                shares.append("%s %.3f" % (name, weights[name] / total))
            print("      final weight shares:", ", ".join(shares))
        for key in totals:
            mistakes = 0
            f1 = 0
            for m, f in totals[key]:
                mistakes += m
                f1 += f
            n = len(totals[key])
            print("      %-14s mistakes %5.1f / %d   F1 %.3f" % (key, mistakes / n, streamSize, f1 / n))
        print()

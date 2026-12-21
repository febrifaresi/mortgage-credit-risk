"""Weight-of-evidence logistic scorecard (kept in its own module so saved models load anywhere)."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

PDO, BASE_SCORE, BASE_ODDS = 20, 600, 50


class WoEScorecard:
    """Bins, weights of evidence and a logistic regression; score = points scale on the log-odds."""

    def __init__(self, num, cat, n_bins=8, eps=0.5):
        self.num, self.cat, self.n_bins, self.eps = num, cat, n_bins, eps

    def _bin(self, X, c):
        if c in self.edges:
            b = pd.Series(np.digitize(X[c].values, self.edges[c]), index=X.index).astype(str)
            return b.where(X[c].notna(), "missing")
        return X[c].astype(str).fillna("missing").where(X[c].notna(), "missing")

    def fit(self, X, y):
        self.edges, self.woe, self.iv = {}, {}, {}
        good, bad = (y == 0).sum(), (y == 1).sum()
        for c in self.num + self.cat:
            if c in self.num:
                v = X[c].dropna()
                if v.nunique() <= 12:          # discrete: one bin per value (upper edges just above each value)
                    e = np.sort(v.unique())[:-1] + 0.5
                else:
                    e = np.unique(np.quantile(v, np.linspace(0, 1, self.n_bins + 1)[1:-1]))
                self.edges[c] = e
            b = self._bin(X, c)
            t = pd.crosstab(b, y)
            g, bd = t.get(0, 0) + self.eps, t.get(1, 0) + self.eps
            dg, db = g / (good + self.eps * len(t)), bd / (bad + self.eps * len(t))
            w = np.log(dg / db)
            self.woe[c] = w.to_dict()
            self.iv[c] = float(((dg - db) * w).sum())
        Z = self.transform(X)
        self.lr = LogisticRegression(C=1.0, max_iter=2000).fit(Z, y)
        return self

    def transform(self, X):
        return pd.DataFrame({c: self._bin(X, c).map(self.woe[c]).fillna(0.0).values for c in self.num + self.cat},
                            index=X.index)

    def predict_proba(self, X):
        return self.lr.predict_proba(self.transform(X))[:, 1]

    def score(self, X):
        p = np.clip(self.predict_proba(X), 1e-9, 1 - 1e-9)
        factor = PDO / np.log(2)
        offset = BASE_SCORE - factor * np.log(BASE_ODDS)
        return offset + factor * np.log((1 - p) / p)

    def points_table(self):
        factor = PDO / np.log(2)
        rows = []
        for c, coef in zip(self.num + self.cat, self.lr.coef_[0]):
            for b, w in self.woe[c].items():
                label = b
                if c in self.edges and b != "missing":
                    i, e = int(b), self.edges[c]
                    lo = "−∞" if i == 0 else f"{e[i - 1]:g}"
                    hi = "∞" if i >= len(e) else f"{e[i]:g}"
                    label = f"[{lo}, {hi})"
                rows.append({"feature": c, "bin": label, "woe": w, "points": -coef * w * factor})
        return pd.DataFrame(rows)

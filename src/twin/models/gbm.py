"""S2: gradient-boosted trees on [person features] + [product] + [price terms].

Uses scikit-learn's HistGradientBoostingClassifier (histogram GBDT, same algorithm
family as LightGBM; LightGBM itself needs the system libomp, which isn't installed).
Product enters as a native categorical feature in regimes A/B. For new products
(regime C, `use_product_id=False`) product identity is dropped. Raw log(reference
price) is *not* used there: with only 32 training products the trees use it as a
product-ID proxy that does not transfer. Instead the average-shopper new-product
logit (price terms + log reference price, linear) enters as one feature with a
monotone-increasing constraint, and the trees learn person x price deviations from it. The number of boosting iterations is
chosen on an inner split of training *persons* (never rows).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance

from twin.models.baselines import _new_product_feats
from twin.models.common import CachedModel, inner_person_split, to_logit
from sklearn.linear_model import LogisticRegression


def _logloss(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


class S2GBM(CachedModel):
    name = "S2_gbm"

    def __init__(self, feats: pd.DataFrame, seed: int = 0, use_product_id: bool = True,
                 learning_rate: float = 0.05, max_leaf_nodes: int = 31, min_samples_leaf: int = 100,
                 l2: float = 1.0, max_iter: int = 1500, product_feats: pd.DataFrame | None = None,
                 importance: bool = True, name: str | None = None):
        """product_feats (H2): numeric product descriptors indexed by product_id, added as
        features; with use_product_id=False they replace product identity."""
        super().__init__()
        self.feats, self.seed, self.use_product_id = feats, seed, use_product_id
        self.product_feats, self.importance = product_feats, importance
        if name:
            self.name = name
        self.hp = dict(learning_rate=learning_rate, max_leaf_nodes=max_leaf_nodes,
                       min_samples_leaf=min_samples_leaf, l2_regularization=l2)
        self.max_iter = max_iter
        self.importances: list[pd.Series] = []

    def _X(self, df: pd.DataFrame, products: list[str] | None, newprod=None) -> pd.DataFrame:
        X = self.feats.loc[df.pid.to_numpy()].reset_index(drop=True)
        X["price"] = df.price.to_numpy(float)
        X["price_ratio"] = df.price_ratio.to_numpy(float)
        X["is_free"] = (df.price.to_numpy(float) == 0).astype(float)
        if products is not None:
            X["log_ref_price"] = np.log(df.ref_price.to_numpy(float))
            X["product"] = pd.Categorical(df.product_id.to_numpy(), categories=products).codes.astype(float)
        else:
            X["avg_shopper_logit"] = newprod.decision_function(_new_product_feats(df))
        if self.product_feats is not None:
            pf = self.product_feats.loc[df.product_id.to_numpy()].reset_index(drop=True)
            X[list(pf.columns)] = pf.to_numpy(float)
        return X

    def _clf(self, n_iter: int, cols) -> HistGradientBoostingClassifier:
        cat_mask = [c == "product" for c in cols]
        mono = [1 if c == "avg_shopper_logit" else 0 for c in cols]
        return HistGradientBoostingClassifier(max_iter=n_iter, early_stopping=False, random_state=self.seed,
                                              categorical_features=cat_mask, monotonic_cst=mono, **self.hp)

    def _fit(self, train):
        prods = sorted(train.product_id.unique()) if self.use_product_id else None
        newprod = None if self.use_product_id else LogisticRegression(max_iter=2000).fit(_new_product_feats(train), train.y)
        tr, va = inner_person_split(train, 0.2, self.seed + 31)
        Xtr, Xva = self._X(tr, prods, newprod), self._X(va, prods, newprod)
        cat_mask = list(Xtr.columns)
        m = self._clf(self.max_iter, cat_mask).fit(Xtr, tr.y)
        yva = va.y.to_numpy(float)
        losses = [_logloss(yva, p[:, 1]) for p in m.staged_predict_proba(Xva)]
        n_best = int(np.argmin(losses)) + 1
        final = self._clf(n_best, cat_mask).fit(self._X(train, prods, newprod), train.y)
        # permutation importance (log-loss increase) on inner-validation persons, using a
        # model of the chosen size fit without them (out-of-sample)
        if self.importance:
            m_imp = self._clf(n_best, cat_mask).fit(Xtr, tr.y)
            sub = np.random.default_rng(self.seed).choice(len(Xva), size=min(6000, len(Xva)), replace=False)
            pi = permutation_importance(m_imp, Xva.iloc[sub], yva[sub], scoring="neg_log_loss",
                                        n_repeats=3, random_state=self.seed)
            self.importances.append(pd.Series(pi.importances_mean, index=Xva.columns))
        return {"model": final, "products": prods, "newprod": newprod, "n_iter": n_best,
                "inner_logloss": float(min(losses))}

    def _decision(self, state, test):
        X = self._X(test, state["products"], state["newprod"])
        return to_logit(state["model"].predict_proba(X)[:, 1])

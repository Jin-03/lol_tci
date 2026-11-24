"""
라인별 TCI 지도학습 모델 - 다중 선형 회귀(OLS)로 통일

입력 X: 라인별 피처(누적 격차, 라인·분 단위 z-score)   출력 y: 누적 골드 격차(z-score)
최종 모델: OLS (모든 라인 공통)
강건성 점검: Ridge 로 다시 추정했을 때 OLS 계수의 부호와 크기 순위가 유지되는지
다중공선성: VIF > VIF_MAX 인 피처를 큰 것부터 제거
검증  : 게임 단위 5-겹 교차검증 (GroupKFold, matchId). 같은 게임의 행은 같은 겹에 들어간다.
        겹마다 추정한 계수의 표준편차(fold_std)로 계수의 안정성을 확인한다.
손실  : MSE (보고 지표: RMSE, MAE, R^2) + TCI 타당성 지표
   - acc_sign: sign(ŷ) 와 sign(y) 의 일치율 (|y| <= SIGN_EPS 동점 구간 제외)
   - acc_win : sign(ŷ) 로 해당 진영의 승패를 맞힌 비율

피처가 이미 z-score(분산≈1)이므로 선형 모델은 추가 표준화 없이 학습한다.
그 결과 계수 w_j 는 그대로 "피처 j 에서 1σ 앞설 때 타겟이 몇 σ 움직이는가"로 읽힌다.
"""
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold

warnings.filterwarnings("ignore")

RIDGE_ALPHAS = np.logspace(-2, 4, 25)


def make_model(name, groups_train):
    """Linear(OLS) 또는 Ridge. Ridge 의 α 는 학습 데이터의 게임 단위 내부 교차검증(3-겹)으로 고른다."""
    if name == "Linear":
        return LinearRegression()
    if name == "Ridge":
        k = max(2, min(3, len(np.unique(groups_train))))
        cv = list(GroupKFold(n_splits=k).split(np.zeros(len(groups_train)), groups=groups_train))
        return RidgeCV(alphas=RIDGE_ALPHAS, cv=cv)
    raise ValueError(name)


def sign_accuracy(y, yhat, eps):
    mask = np.abs(y) > eps
    return float((np.sign(y[mask]) == np.sign(yhat[mask])).mean()) if mask.any() else np.nan


def win_accuracy(yhat, win):
    mask = yhat != 0
    return float(((yhat[mask] > 0).astype(int) == win[mask]).mean()) if mask.any() else np.nan


def metrics(y, pred, win, eps):
    return {"RMSE": float(np.sqrt(mean_squared_error(y, pred))),
            "MSE": float(mean_squared_error(y, pred)),
            "MAE": float(mean_absolute_error(y, pred)),
            "R2": float(r2_score(y, pred)),
            "acc_sign": sign_accuracy(y, pred, eps),
            "acc_win": win_accuracy(pred, win)}


def oof_fit(d, features, target_col, name="Linear", n_splits=5, role_features=None):
    """GroupKFold OOF 예측.

    role_features: {"ADC": [ADC_x...], "SPT": [SPT_x...]}  (BOTTOM, 선형 모델일 때만)
      -> 각 fold 의 계수로 개인 TCI 도 함께 계산:  TCI_role = b/2 + Σ w_j · z_role,j
         (z_ADC + z_SPT = z_duo 이므로 TCI_ADC + TCI_SPT = TCI_duo 가 정확히 성립)
    """
    X = d[features].values.astype(float)
    y = d[target_col].values.astype(float)
    groups = d["matchId"].values
    pred = np.zeros_like(y)
    parts = {r: np.zeros_like(y) for r in (role_features or {})}
    coefs = []
    k = min(n_splits, len(np.unique(groups)))
    for tr, te in GroupKFold(n_splits=k).split(X, y, groups):
        m = make_model(name, groups[tr])
        m.fit(X[tr], y[tr])
        pred[te] = m.predict(X[te])
        if hasattr(m, "coef_"):
            coefs.append(np.r_[m.intercept_, m.coef_])
            for r, cols in (role_features or {}).items():
                Xr = d[cols].values.astype(float)[te]
                parts[r][te] = m.intercept_ / len(role_features) + Xr @ m.coef_
    return pred, parts, (np.array(coefs) if coefs else None)


# ---------------------------------------------------------------------------
# 다중공선성 점검과 계수 추정
# ---------------------------------------------------------------------------
def vif_table(d, features):
    """분산팽창계수 VIF_j = 1 / (1 - R²_j),  R²_j: 피처 j 를 나머지 피처로 회귀한 결정계수"""
    X = d[features].values.astype(float)
    out = {}
    for j, f in enumerate(features):
        A = np.c_[np.ones(len(X)), np.delete(X, j, axis=1)]
        b = np.linalg.lstsq(A, X[:, j], rcond=None)[0]
        r2 = 1 - np.var(X[:, j] - A @ b) / np.var(X[:, j]) if np.var(X[:, j]) > 0 else 1.0
        out[f] = 1 / (1 - r2) if r2 < 1 else np.inf
    return pd.Series(out)


def drop_high_vif(d, features, vif_max=10.0, protect=()):
    """VIF 가 vif_max 를 넘는 피처를 가장 큰 것부터 하나씩 제거 (protect 는 제거하지 않음)"""
    feats, dropped = list(features), []
    while len(feats) > 1:
        v = vif_table(d, feats)
        cand = v.drop([f for f in protect if f in v.index], errors="ignore")
        if cand.empty or cand.max() <= vif_max:
            break
        worst = cand.idxmax()
        dropped.append((worst, float(cand.max())))
        feats.remove(worst)
    return feats, dropped, vif_table(d, feats)


def ols_fit(d, features, target_col):
    """전체 데이터로 OLS 계수를 추정한다. 학습 데이터 R² 도 함께 돌려준다(교차검증 R² 와 비교해 과적합 확인)."""
    X = d[features].values.astype(float)
    y = d[target_col].values.astype(float)
    m = LinearRegression().fit(X, y)
    coef = pd.Series(np.r_[m.intercept_, m.coef_], index=["(intercept)"] + list(features), name="coef")
    return coef, {"n": int(len(d)), "R2_in_sample": float(r2_score(y, m.predict(X)))}


def ridge_robustness(d, features, target_col, ols_coef):
    """Ridge 로 다시 추정했을 때 OLS 계수와 부호/순위가 유지되는지"""
    from scipy.stats import spearmanr
    m = make_model("Ridge", d["matchId"].values)
    m.fit(d[features].values.astype(float), d[target_col].values.astype(float))
    rc = pd.Series(m.coef_, index=features)
    oc = ols_coef.loc[features]
    return rc, {"ridge_alpha": float(m.alpha_),
                "sign_agreement": float((np.sign(rc) == np.sign(oc)).mean()),
                "rank_corr": float(spearmanr(rc.abs(), oc.abs())[0])}

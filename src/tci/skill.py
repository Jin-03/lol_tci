"""
TCI 활용: 게임 단위 지표

  TCI(t)  분 단위 라인 기여 (선형 모델 OOF 예측, BOTTOM 은 ADC/SPT 로 정확 분해)
     │  게임 내 평균
  MCI     게임 단위 기여 (Match Contribution Index)
     │  팀 승패에 대한 로지스틱 회귀  logit P(win) = Σ_pos β_pos · MCI_pos / SD_pos
     │  (SD_pos: 포지션별 MCI 표준편차. β 는 '흔히 나는 크기의 우위 1만큼'의 효과)
  WCI     승리 기여 지수 (Win Contribution Index)
            WCI = β_pos · MCI / SD_pos : 승리 로그 오즈에 대한 기여.  5명 합 = 팀 로그 오즈,  P(win) = σ(Σ WCI)
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

POSITIONS = ["TOP", "JUNGLE", "MIDDLE", "ADC", "SPT"]


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


# ---------------------------------------------------------------------------
# 1. 플레이어-게임 단위 MCI
# ---------------------------------------------------------------------------
def player_game_table(tci):
    """tci: (matchId, lane, side, minute, win, puuid[, puuid_ADC, puuid_SPT], y, TCI[, TCI_ADC, TCI_SPT, y_ADC, y_SPT])"""
    frames = []
    keys = ["matchId", "side"]
    for lane in ["TOP", "JUNGLE", "MIDDLE"]:
        d = tci[tci["lane"] == lane]
        g = d.groupby(keys + ["puuid"], as_index=False).agg(
            MCI=("TCI", "mean"), Y=("y", "mean"), win=("win", "first"), minutes=("TCI", "size"))
        frames.append(g.assign(position=lane))
    d = tci[tci["lane"] == "BOTTOM"]
    for role in ("ADC", "SPT"):
        if f"TCI_{role}" not in d.columns:
            continue
        g = d.groupby(keys + [f"puuid_{role}"], as_index=False).agg(
            MCI=(f"TCI_{role}", "mean"), Y=(f"y_{role}", "mean"), win=("win", "first"),
            minutes=(f"TCI_{role}", "size")).rename(columns={f"puuid_{role}": "puuid"})
        frames.append(g.assign(position=role))
    pg = pd.concat(frames, ignore_index=True)
    pg["residual"] = pg["Y"] - pg["MCI"]          # 행동으로 설명되지 않은 성과(팀 지원·상성·운)
    return pg


# ---------------------------------------------------------------------------
# 2. 승리 기여 지수 (WCI)
# ---------------------------------------------------------------------------
def win_contribution(pg, n_splits=5, seed=42, n_boot=1000):
    """포지션별 MCI 로 팀 승리를 예측하는 로지스틱 회귀 (절편 없음: 격차 대칭이므로 P(blue)=1-P(red))"""
    team = pg.pivot_table(index=["matchId", "side"], columns="position", values="MCI").reset_index()
    team = team.dropna(subset=POSITIONS)
    win = pg.groupby(["matchId", "side"])["win"].first()
    team["win"] = win.loc[list(zip(team["matchId"], team["side"]))].values
    X, y, groups = team[POSITIONS].values, team["win"].values, team["matchId"].values

    # 포지션마다 MCI 의 폭이 다르므로(ADC·SPT 는 듀오 TCI 를 나눈 값) 포지션별 표준편차로 나눈 뒤 회귀한다.
    # -> β 는 "그 포지션에서 흔히 나는 크기의 우위(MCI 1 표준편차)"가 승리 로그 오즈에 미치는 영향
    sd = pd.Series(X.std(axis=0), index=POSITIONS)
    Xs = X / sd.values

    # L2 강도 C 는 게임 단위 교차검증으로 선택 (소표본에서의 완전분리·계수 폭주 방지)
    k_in = max(2, min(5, len(np.unique(groups))))
    inner = list(GroupKFold(n_splits=k_in).split(Xs, y, groups))
    C_best = float(LogisticRegressionCV(Cs=np.logspace(-3, 2, 21), cv=inner, fit_intercept=False,
                                        scoring="neg_log_loss", max_iter=5000).fit(Xs, y).C_[0])

    def fit(Xa, ya):
        return LogisticRegression(fit_intercept=False, C=C_best, max_iter=5000).fit(Xa, ya)

    # (a) 팀 단위 점검: 게임 단위 5-겹 교차검증으로 승패 예측 (다섯 명 vs 한 명 vs 단순 합)
    k = min(n_splits, len(np.unique(groups)))
    folds = list(GroupKFold(n_splits=k).split(X, y, groups))

    def cv_eval(Xa):
        p = np.zeros(len(y))
        for tr, te in folds:
            p[te] = fit(Xa[tr], y[tr]).predict_proba(Xa[te])[:, 1]
        auc = float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else np.nan
        return p, float(((p > 0.5) == y).mean()), auc

    p_oof, acc, auc = cv_eval(Xs)
    valid = {"acc": acc, "auc": auc,
             "logloss": float(-np.mean(y * np.log(np.clip(p_oof, 1e-9, 1)) + (1 - y) * np.log(np.clip(1 - p_oof, 1e-9, 1)))),
             "n_team_games": int(len(y)), "C": C_best}
    p_sum, a, u = cv_eval(X.sum(axis=1, keepdims=True))
    valid["equal_sum"] = {"acc": a, "auc": u}
    valid["single"] = {}
    # 그림 4-3 (ROC 곡선)용: 학습에 쓰지 않은 게임의 예측 승리 확률
    oof = team[["matchId", "side", "win"]].copy()
    oof["five"], oof["equal_sum"] = p_oof, p_sum
    for j, pos in enumerate(POSITIONS):
        p_j, a, u = cv_eval(X[:, [j]])
        valid["single"][pos] = {"acc": a, "auc": u}
        oof[pos] = p_j
    valid["oof"] = oof

    # 서포터 계수 해석용: 포지션 간 MCI 상관, SPT 혼자 / ADC 를 뺀 모델에서의 SPT 계수
    valid["mci_corr"] = pd.DataFrame(Xs, columns=POSITIONS).corr().to_dict()
    j_spt, j_adc = POSITIONS.index("SPT"), POSITIONS.index("ADC")
    no_adc = [j for j in range(len(POSITIONS)) if j != j_adc]
    valid["spt_check"] = {
        "beta_spt_alone": float(fit(Xs[:, [j_spt]], y).coef_[0][0]),
        "beta_top_alone": float(fit(Xs[:, [POSITIONS.index("TOP")]], y).coef_[0][0]),
        "beta_spt_without_adc": float(fit(Xs[:, no_adc], y).coef_[0][no_adc.index(j_spt)]),
    }

    # (b) 계수와 게임 단위 부트스트랩 95% CI
    model = fit(Xs, y)
    beta = pd.Series(model.coef_[0], index=POSITIONS)
    rng = np.random.default_rng(seed)
    idx_by_game = team.groupby("matchId").indices
    games = list(idx_by_game)
    boots = []
    for _ in range(n_boot):
        idx = np.concatenate([idx_by_game[g] for g in rng.choice(games, len(games), replace=True)])
        if len(np.unique(y[idx])) > 1:
            boots.append(fit(Xs[idx], y[idx]).coef_[0])
    boots = np.array(boots)
    beta_tab = pd.DataFrame({"beta": beta, "ci_low": np.percentile(boots, 2.5, axis=0),
                             "ci_high": np.percentile(boots, 97.5, axis=0),
                             "odds_ratio": np.exp(beta), "mci_sd": sd})
    # 포지션 쌍별 계수 차이의 부트스트랩 95% CI (신뢰구간이 겹쳐도 차이가 있는지 직접 확인)
    diffs = []
    for a in range(len(POSITIONS)):
        for b in range(a + 1, len(POSITIONS)):
            d = boots[:, a] - boots[:, b]
            diffs.append({"pos_a": POSITIONS[a], "pos_b": POSITIONS[b], "diff": float(beta.iloc[a] - beta.iloc[b]),
                          "ci_low": float(np.percentile(d, 2.5)), "ci_high": float(np.percentile(d, 97.5))})
    valid["beta_differences"] = diffs

    # (c) 선수-게임별 승리 기여:  WCI = β_pos · MCI / SD_pos
    eta = pd.Series(Xs @ beta.values, index=pd.MultiIndex.from_frame(team[["matchId", "side"]]))
    pg = pg.copy()
    pg["eta"] = eta.loc[list(zip(pg["matchId"], pg["side"]))].values
    pg["WCI"] = pg["position"].map(beta) * pg["MCI"] / pg["position"].map(sd)
    pg["P_win"] = _sigmoid(pg["eta"])
    return pg, beta_tab, valid


def challenger_comparison(pg, challengers, n_boot=1000, seed=42):
    """같은 라인에서 챌린저 1명과 비챌린저 1명이 맞붙은 경우, 챌린저 쪽의 MCI·WCI·승률.

    MCI 는 맞상대 대비 지표이므로, 챌린저의 평균 MCI > 0 이면 챌린저가 맞상대보다 앞섰다는 뜻이다.
    신뢰구간은 게임 단위 부트스트랩 (한 게임의 모든 포지션 맞대결을 함께 뽑는다).
    """
    ch = set(challengers)
    d = pg.assign(ch=pg["puuid"].isin(ch))
    n_ch = d.groupby(["matchId", "position"])["ch"].transform("sum")
    d = d[(n_ch == 1) & d["ch"]].copy()                     # 맞대결 하나당 챌린저 쪽 한 행
    d["ahead"] = (d["MCI"] > 0).astype(float)

    games = pd.Index(d["matchId"].unique())
    d["g"] = games.get_indexer(d["matchId"])
    G = len(games)
    groups = [("ALL", d)] + [(p, d[d["position"] == p]) for p in POSITIONS]
    stats = ["MCI", "WCI", "ahead", "win"]

    # 게임별 합계와 개수 -> 부트스트랩은 게임 가중치(뽑힌 횟수)로 계산
    sums = {name: {s: np.bincount(x["g"], weights=x[s], minlength=G) for s in stats} for name, x in groups}
    cnts = {name: np.bincount(x["g"], minlength=G).astype(float) for name, x in groups}
    rng = np.random.default_rng(seed)
    boot = {name: {s: np.empty(n_boot) for s in stats} for name, _ in groups}
    for b in range(n_boot):
        w = np.bincount(rng.integers(0, G, G), minlength=G)
        for name, _ in groups:
            n = w @ cnts[name]
            for s in stats:
                boot[name][s][b] = (w @ sums[name][s]) / n

    rows = []
    for name, x in groups:
        r = {"position": name, "n_matchups": len(x), "n_challengers": x["puuid"].nunique()}
        for s in stats:
            lo, hi = np.percentile(boot[name][s], [2.5, 97.5])
            r.update({s: x[s].mean(), f"{s}_ci_low": lo, f"{s}_ci_high": hi})
        rows.append(r)
    return pd.DataFrame(rows).rename(columns={"ahead": "ahead_share", "ahead_ci_low": "ahead_share_ci_low",
                                              "ahead_ci_high": "ahead_share_ci_high", "win": "win_rate",
                                              "win_ci_low": "win_rate_ci_low", "win_ci_high": "win_rate_ci_high"})


def challenger_by_result(pg, challengers, n_boot=1000, seed=42):
    """승패를 고정한 비교: 팀이 이겼을 때와 졌을 때 각각, 맞대결의 챌린저 WCI 와 같은 승패의 전체 플레이어 WCI.

    챌린저 팀의 승률이 50%보다 높으므로, 챌린저의 평균 WCI 가 높은 것이 '이긴 팀에 자주 있어서'인지
    확인한다. 같은 승패 안에서도 챌린저의 WCI 가 전체 플레이어보다 높으면 WCI 는 승패와 별개로 실력을 반영한다.
    챌린저 쪽 신뢰구간은 게임 단위 부트스트랩, 전체 플레이어 값은 기준값(점추정)이다.
    """
    ch = set(challengers)
    d = pg.assign(ch=pg["puuid"].isin(ch))
    n_ch = d.groupby(["matchId", "position"])["ch"].transform("sum")
    c = d[(n_ch == 1) & d["ch"]].copy()                     # 맞대결 하나당 챌린저 쪽 한 행
    rng = np.random.default_rng(seed)
    rows = []
    for w, name in [(1, "win"), (0, "lose")]:
        x = c[c["win"] == w].assign(pos=lambda t: (t["WCI"] > 0).astype(float))
        games = pd.Index(x["matchId"].unique())
        g = games.get_indexer(x["matchId"])
        G = len(games)
        cnt = np.bincount(g, minlength=G).astype(float)
        sums = {s: np.bincount(g, weights=x[s], minlength=G) for s in ("WCI", "pos")}
        boot = {s: np.empty(n_boot) for s in sums}
        for b in range(n_boot):
            wt = np.bincount(rng.integers(0, G, G), minlength=G)
            n = wt @ cnt
            for s in sums:
                boot[s][b] = (wt @ sums[s]) / n
        allp = d.loc[d["win"] == w, "WCI"]
        r = {"team_result": name, "n_matchups": len(x),
             "challenger_WCI": x["WCI"].mean(), "challenger_positive_share": x["pos"].mean(),
             "all_WCI": allp.mean(), "all_positive_share": float((allp > 0).mean())}
        for s, col in [("WCI", "challenger_WCI"), ("pos", "challenger_positive_share")]:
            lo, hi = np.percentile(boot[s], [2.5, 97.5])
            r.update({f"{col}_ci_low": lo, f"{col}_ci_high": hi})
        rows.append(r)
    return pd.DataFrame(rows)

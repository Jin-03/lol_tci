"""
타겟 변수(y) 구성과 선정

1) 분 단위 z-score 정규화
   z(t) = gap(t) / std_t(gap)       (격차는 블루/레드 대칭이라 평균이 0이므로 표준편차로만 나눔)
   -> 시간이 지날수록 커지는 누적값의 스케일 차이를 제거한다 (논문 3.3절과 동일 취지)
2) 복합 타겟: 구성 지표 z-score 의 평균  (예: gold+xp = (z_gold + z_xp) / 2)
   -> 단위가 다른 지표(골드 vs 경험치 vs 데미지)를 합칠 때 한 지표가 지배하는 정보 손실을 방지
3) 선정 기준: sign(y) 로 해당 진영의 승패를 맞히는 정확도 (y=0 동점 행은 제외)
"""
import numpy as np
import pandas as pd


def zscore_by_minute(df, cols, group_cols=("lane", "minute"), role_prefixes=("ADC", "SPT")):
    """격차 컬럼을 (라인, 분) 그룹별 표준편차로 나눈다. 매치 모드에서는 minute 대신 lane 만 사용.

    BOTTOM 의 개인 격차 컬럼(ADC_x, SPT_x)은 '듀오 격차 x 의 표준편차'로 나눈다.
    그래야 z_ADC + z_SPT = z_duo 가 유지되어 선형 TCI 를 개인 단위로 정확히 분해할 수 있다.
    """
    out = df.copy()
    g = out.groupby(list(group_cols))
    for c in cols:
        std = g[c].transform(lambda s: np.sqrt(np.nanmean(np.square(s))))  # 평균 0 가정 RMS
        for col in [c] + [f"{r}_{c}" for r in role_prefixes if f"{r}_{c}" in out.columns]:
            # std=0(모두 동점) 이면 0, 원래 결측(매치 모드 soloDeaths)은 결측 유지
            out[col] = np.where(std > 0, out[col] / std.where(std > 0, 1.0), np.where(out[col].isna(), np.nan, 0.0))
    return out


def make_target(dfz, components):
    return dfz[components].mean(axis=1)


def win_accuracy(y, win):
    mask = y != 0
    if mask.sum() == 0:
        return np.nan
    return float(((y[mask] > 0).astype(int) == win[mask]).mean())


def evaluate_targets(dfz, candidates, eval_minutes=None):
    """라인별 타겟 후보의 승패 예측 정확도 표"""
    recs = []
    for lane, d in dfz.groupby("lane"):
        for name, comps in candidates.items():
            y = make_target(d, comps).values
            rec = {"lane": lane, "target": name, "n_comp": len(comps),
                   "acc_all": win_accuracy(y, d["win"].values)}
            if eval_minutes:
                for m in eval_minutes:
                    sel = (d["minute"] == m).values
                    rec[f"acc_{m}m"] = win_accuracy(y[sel], d["win"].values[sel]) if sel.any() else np.nan
            recs.append(rec)
    return pd.DataFrame(recs)


def select_targets(table, tol_pp=0.5):
    """라인별로 acc_all 최고값과 tol_pp(%p) 이내인 후보 중 구성 지표 수가 가장 적은 것을 선택"""
    chosen = {}
    for lane, t in table.groupby("lane"):
        best = t["acc_all"].max()
        near = t[t["acc_all"] >= best - tol_pp / 100]
        pick = near.sort_values(["n_comp", "acc_all"], ascending=[True, False]).iloc[0]
        chosen[lane] = pick["target"]
    return chosen

"""
4대 라인 TCI(선형 지도학습) → 매치 기여 지수(MCI) → 승리 기여 지수(WCI) 파이프라인

예)
  python run_pipeline.py --data-dir match_data --out results   # 전체
  python run_pipeline.py --max-files 50                         # 앞 50개 파일쌍만 (빠른 동작 확인)
  python run_pipeline.py --mode match                           # 타임라인 없이 매치 데이터만
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from tci import config as C                                                   # noqa: E402
from tci.extract import BOTTOM_ROLES, RAW_STATS                               # noqa: E402
from tci.figures import make_figures, team_gold_accuracy                      # noqa: E402
from tci.io import DEFAULT_DATA_DIR, build_from_dir, find_challengers         # noqa: E402
from tci.models import drop_high_vif, metrics, oof_fit, ols_fit, ridge_robustness, sign_accuracy  # noqa: E402
from tci.skill import challenger_by_result, challenger_comparison, player_game_table, win_contribution  # noqa: E402
from tci.targets import evaluate_targets, make_target, select_targets, zscore_by_minute  # noqa: E402

EXAMPLE_MATCH = "KR_7475078616"  # 표 4-3 승리 기여 분해 예시 게임


def event_gold_effect(raw, lane, coef, minutes=(10, 15, 20)):
    """계수를 원래 골드 단위로 환산: 이벤트 1회가 골드 격차를 몇 골드 바꾸는가 (다른 피처는 고정).

    z-score 계수 b_j 는 '피처 j 1σ 당 골드 σ' 이므로, 이벤트 1회 효과 = Σ (b_j / σ_j) · Δx_j · σ_gold.
      - 킬(솔로킬 아님): 맞상대를 아군의 도움을 받아 잡은 킬. kills +1, deaths(상대 데스) -1
        (킬에 따라 함께 바뀌는 assists·killPart 등은 고정한 값이다)
      - 솔로킬        : 위 + soloKills +1
      - 드래곤 관여    : dragonTakedowns +1
    σ 는 해당 라인·시점 원 격차의 RMS (z-score 정규화와 같은 방식)
    """
    rows = []
    for t in minutes:
        g = raw[(raw["lane"] == lane) & (raw["minute"] == t)]
        if g.empty:
            continue
        sd = lambda c: float(np.sqrt(np.mean(np.square(g[c]))))
        per = lambda f: coef[f] / sd(f) * sd("gold") if f in coef.index else 0.0
        kill = per("kills") - per("deaths")
        events = {"kill_non_solo": kill}
        if "soloKills" in coef.index:
            events["solo_kill"] = kill + per("soloKills")
        if "dragonTakedowns" in coef.index:
            events["dragon_takedown"] = per("dragonTakedowns")
        rows += [{"lane": lane, "minute": t, "event": e, "gold": v} for e, v in events.items()]
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=DEFAULT_DATA_DIR, help="match·timeline 파일이 있는 폴더 (기본 match_data)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--mode", choices=["timeline", "match"], default="timeline")
    ap.add_argument("--challengers", default=None, help="puuid_challengers.txt (선택)")
    ap.add_argument("--max-files", type=int, default=None)
    ap.add_argument("--target", default=C.DEFAULT_TARGET,
                    help="모든 라인 공통 타겟 (기본 gold). 'auto' 이면 라인별 승패 예측 정확도로 자동 선택")
    ap.add_argument("--n-boot", type=int, default=1000, help="부트스트랩 반복 수")
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--figures-only", action="store_true",
                    help="분석은 다시 하지 않고 저장된 results/ 로 README 그림만 다시 그림")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    use_tl = args.mode == "timeline"
    t0 = time.time()
    out = lambda name: os.path.join(args.out, name)

    if args.figures_only:
        # 그림 4-2 기준선(20분 팀 골드 격차 정확도)이 summary.json 에 없으면 저장된 피처로 계산해 넣는다
        with open(out("summary.json"), encoding="utf-8") as f:
            summary = json.load(f)
        if "team_gold_acc_20" not in summary and os.path.exists(out("features_timeline.csv.gz")):
            df = pd.read_csv(out("features_timeline.csv.gz"), usecols=["matchId", "side", "minute", "win", "gold"])
            summary["team_gold_acc_20"] = team_gold_accuracy(df, 20)
            with open(out("summary.json"), "w", encoding="utf-8") as f:
                json.dump(summary, f, ensure_ascii=False, indent=2, default=float)
        make_figures(args.out)
        return

    # 1. 피처 추출 -------------------------------------------------------------
    cache = out(f"features_{args.mode}.csv.gz")
    if os.path.exists(cache) and not args.rebuild:
        print(f"[1] 캐시 사용: {cache}")
        df = pd.read_csv(cache)
    else:
        print(f"[1] 피처 추출 ({args.mode})")
        chall = find_challengers(args.data_dir, args.challengers)
        df, skipped = build_from_dir(args.data_dir, use_tl, chall, args.workers, args.max_files)
        print(f"    유효 게임 {df['matchId'].nunique():,}개, 제외 {len(skipped):,}개, 행 {len(df):,}개")
        df.to_csv(cache, index=False, compression="gzip")

    # 2. 라인·분 단위 z-score ----------------------------------------------------
    dfz = zscore_by_minute(df, RAW_STATS, ("lane", "minute") if use_tl else ("lane",))

    # 3. 타겟 선정 ---------------------------------------------------------------
    tsel = evaluate_targets(dfz, C.TARGET_CANDIDATES, [10, 15, 20] if use_tl else None)
    tsel.to_csv(out("target_selection.csv"), index=False)
    chosen = select_targets(tsel, C.TARGET_TIE_TOLERANCE) if args.target == "auto" else {l: args.target for l in C.LANES}
    print("[3] 라인별 타겟:", chosen)

    summary = {"mode": args.mode, "n_games": int(df["matchId"].nunique()), "n_rows": int(len(df)),
               "targets": chosen, "lanes": {}}
    if use_tl:
        # 1.1절: 분석 시점 수 (한 라인·한 진영 기준이면 게임 × 시점 하나당 한 행)
        per_game = df[(df["lane"] == C.LANES[0]) & (df["side"] == "blue")].groupby("matchId")["minute"].size()
        summary["time_points"] = {"minute_min": int(df["minute"].min()), "minute_max": int(df["minute"].max()),
                                  "n_minutes": int(df["minute"].nunique()),
                                  "n_game_minutes": int(per_game.sum()),
                                  "per_game_mean": float(per_game.mean()), "per_game_median": float(per_game.median()),
                                  "per_game_min": int(per_game.min()), "per_game_max": int(per_game.max()),
                                  "rows_per_lane": int((df["lane"] == C.LANES[0]).sum())}
        # 4.2절 비교 기준: 20분 팀 전체 골드 격차의 부호로 승패를 맞힌 비율 (그림 4-2 기준선)
        summary["team_gold_acc_20"] = team_gold_accuracy(df, 20)
    tci_parts = []
    gold_rows = []

    for lane in C.LANES:
        d = dfz[dfz["lane"] == lane].copy()
        comps = C.TARGET_CANDIDATES[chosen[lane]]
        d["y"] = make_target(d, comps)
        drop = set(comps) | (C.MATCH_MODE_UNAVAILABLE if not use_tl else set())
        feats = [f for f in C.LANE_FEATURES[lane] if f not in drop]
        assert not set(feats) & set(comps), "타겟 지표가 피처에 포함됨 (자기 참조)"
        corr = d[feats].corrwith(d["y"]).abs()
        leak = corr[corr > 0.95].index.tolist()
        if leak:
            print(f"    [경고] {lane}: 타겟과 |r|>0.95 피처 {leak}")
        # 다중공선성 점검: VIF > VIF_MAX 인 피처를 큰 것부터 제거
        feats, vif_dropped, vif = drop_high_vif(d, feats, C.VIF_MAX)
        vif.rename("VIF").to_csv(out(f"vif_{lane}.csv"))
        if vif_dropped:
            print(f"    [VIF] {lane}: 제거 {vif_dropped}")
        roles = None
        if lane == "BOTTOM":
            roles = {r: [f"{r}_{f}" for f in feats] for r in BOTTOM_ROLES}
            for r in BOTTOM_ROLES:
                d[f"y_{r}"] = d[[f"{r}_{c}" for c in comps]].mean(axis=1)

        # 4. TCI 모델(OLS): 전체 데이터 계수 + Ridge 강건성 점검 + 5-겹 교차검증 OOF TCI
        coef, meta = ols_fit(d, feats, "y")
        ridge_coef, rob = ridge_robustness(d, feats, "y", coef)
        meta.update(rob)
        meta["vif_max"] = float(vif.max())
        meta["vif_dropped"] = vif_dropped
        pred, parts, fold_coefs = oof_fit(d, feats, "y", "Linear", C.N_SPLITS, roles)
        coef_tab = pd.DataFrame({"coef": coef,
                                 "fold_std": pd.Series(fold_coefs.std(axis=0), index=coef.index),  # 겹 간 계수 흔들림
                                 "ridge_coef": ridge_coef.reindex(coef.index),
                                 "VIF": vif.reindex(coef.index)})
        coef_tab.to_csv(out(f"coefficients_{lane}.csv"))
        if use_tl:
            gold_rows += event_gold_effect(df, lane, coef)
        if roles and use_tl:
            # ADC·SPT 개인 TCI 의 변동이 어떤 피처에서 오는지 (15분): 피처 j 의 기여 c_j = θ_j·z_role,j,
            # 변동 비중 = Cov(c_j, TCI_role) / Var(TCI_role)  (합 = 1)
            g15 = d[d["minute"] == 15]
            comp_rows = []
            for r, cols in roles.items():
                contrib = g15[cols].values * coef[feats].values
                tot = contrib.sum(axis=1)
                share = [np.cov(contrib[:, j], tot)[0, 1] / tot.var(ddof=1) for j in range(len(feats))]
                comp_rows += [{"role": r, "feature": f, "variance_share": s} for f, s in zip(feats, share)]
            pd.DataFrame(comp_rows).to_csv(out("bottom_tci_composition.csv"), index=False)
        d["TCI"] = pred
        for r, v in parts.items():
            d[f"TCI_{r}"] = v
        m = metrics(d["y"].values, pred, d["win"].values, C.SIGN_EPS)

        by_min = []
        if use_tl:
            for t, g in d.groupby("minute"):
                if t % 5 == 0:
                    by_min.append({"minute": int(t), "acc_sign": sign_accuracy(g["y"].values, g["TCI"].values, C.SIGN_EPS),
                                   "pearson": float(np.corrcoef(g["y"], g["TCI"])[0, 1])})
            pd.DataFrame(by_min).to_csv(out(f"minute_eval_{lane}.csv"), index=False)

        decomp_err = None
        if roles:
            decomp_err = float(np.abs(d["TCI_ADC"] + d["TCI_SPT"] - d["TCI"]).max())
        summary["lanes"][lane] = {"target": chosen[lane], "features": feats, "final_model": "Linear", **meta, **m,
                                  "leak_warning": leak, "bottom_decomposition_max_error": decomp_err,
                                  "coef_fold_std_max": float(coef_tab["fold_std"].iloc[1:].max())}
        keep = ["matchId", "lane", "side", "minute", "puuid", "win", "y", "TCI"]
        if roles:
            keep += [f"puuid_{r}" for r in BOTTOM_ROLES] + [f"y_{r}" for r in BOTTOM_ROLES] + [f"TCI_{r}" for r in BOTTOM_ROLES]
        tci_parts.append(d[keep])

    if gold_rows:
        pd.DataFrame(gold_rows).to_csv(out("event_gold_effect.csv"), index=False)

    # 5. 게임 단위 지표: MCI -> WCI ----------------------------------------------
    tci = pd.concat(tci_parts, ignore_index=True)
    tci.to_csv(out("tci_minute.csv.gz"), index=False, compression="gzip")
    pg = player_game_table(tci)
    pg, beta, valid = win_contribution(pg, C.N_SPLITS, C.RANDOM_STATE, args.n_boot)
    pg.to_csv(out("player_game_contribution.csv"), index=False)
    beta.to_csv(out("wci_position_coefficients.csv"))
    pd.DataFrame(valid.pop("mci_corr")).to_csv(out("mci_correlation.csv"))
    pd.DataFrame(valid.pop("beta_differences")).to_csv(out("wci_beta_differences.csv"), index=False)
    valid.pop("oof").to_csv(out("wci_oof_predictions.csv.gz"), index=False, compression="gzip")
    print("[5] WCI 로지스틱 계수\n", beta.round(3).to_string(), "\n    검증:", valid)

    # 4.2절 본문 수치: 승패와 WCI 부호가 엇갈리는 비율, 표 4-3 예시 게임
    win, lose = pg[pg["win"] == 1], pg[pg["win"] == 0]
    wci_sign = {"win_negative_share": float((win["WCI"] < 0).mean()),
                "lose_positive_share": float((lose["WCI"] > 0).mean())}
    ex = pg[(pg["matchId"] == EXAMPLE_MATCH) & (pg["side"] == "blue")]
    example = None
    if len(ex):
        rest = ex.loc[ex["position"] != "MIDDLE", "WCI"].sum()
        ex_min = tci.loc[tci["matchId"] == EXAMPLE_MATCH, "minute"]
        example = {"matchId": EXAMPLE_MATCH, "side": "blue", "minutes": int(ex["minutes"].iloc[0]),
                   "minute_range": [int(ex_min.min()), int(ex_min.max())],
                   "win": int(ex["win"].iloc[0]),
                   "players": ex.set_index("position")[["MCI", "WCI"]].to_dict("index"),
                   "wci_sum": float(ex["WCI"].sum()), "p_win": float(ex["P_win"].iloc[0]),
                   "wci_sum_without_middle": float(rest),
                   "p_win_without_middle": float(1 / (1 + np.exp(-rest)))}

    # 4.2절 본문: 같은 MCI(+0.5)가 포지션별로 어떤 WCI 가 되는지, WCI 합 -> 팀 승리 확률 환산표
    mci_ex = 0.5
    wci_mci_example = {"mci": mci_ex,
                       "wci": {p: float(beta.at[p, "beta"] * mci_ex / beta.at[p, "mci_sd"]) for p in beta.index}}
    wci_prob_table = {str(k): float(1 / (1 + np.exp(-k))) for k in (-2, -1, 0, 1, 2)}

    # 4.3절: 챌린저 대 비챌린저 맞대결 (분석 질문의 셋째 근거)
    chall = find_challengers(args.data_dir, args.challengers)
    chall_cmp = chall_res = None
    if chall:
        chall_cmp = challenger_comparison(pg, chall, args.n_boot, C.RANDOM_STATE)
        chall_cmp.to_csv(out("challenger_comparison.csv"), index=False)
        print("[6] 챌린저 대 비챌린저 맞대결\n", chall_cmp.round(3).to_string())
        chall_cmp = chall_cmp.set_index("position").to_dict("index")
        # 4.3절: 승패를 고정한 비교 (진 팀일 때도 챌린저의 WCI 가 높은가)
        chall_res = challenger_by_result(pg, chall, args.n_boot, C.RANDOM_STATE)
        chall_res.to_csv(out("challenger_by_result.csv"), index=False)
        print("[6] 승패별 챌린저 WCI\n", chall_res.round(3).to_string())
        chall_res = chall_res.set_index("team_result").to_dict("index")

    summary.update({"wci_validation": valid, "wci_beta": beta["beta"].to_dict(),
                    "wci_sign_mismatch": wci_sign, "wci_example": example,
                    "wci_mci_example": wci_mci_example, "wci_prob_table": wci_prob_table,
                    "challenger_comparison": chall_cmp, "challenger_by_result": chall_res})
    with open(out("summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, default=float)
    make_figures(args.out)
    print(f"[완료] {time.time() - t0:.1f}s → {args.out}/")


if __name__ == "__main__":
    main()

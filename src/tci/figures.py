"""
README 결과 그림 (results/figures/)

run_pipeline.py 가 저장한 결과 파일(results/*.csv, summary.json)만 읽어 그린다.
그림의 수치는 모두 이 파일들에서 오므로 README 표·본문의 수치와 같다.
스타일(색, 글꼴)은 eda.py 의 그림과 같다.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                 # noqa: E402
import numpy as np                              # noqa: E402
import pandas as pd                             # noqa: E402
from matplotlib import font_manager             # noqa: E402

from . import config as C                       # noqa: E402

# ---------------------------------------------------------------- 스타일 (eda.py 와 같음)
INK, INK2, MUTED, GRID, AXIS, SURF = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#ffffff"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
LANE_COLOR = dict(zip(C.LANES, SERIES))
POSITIONS = ["TOP", "JUNGLE", "MIDDLE", "ADC", "SPT"]
POS_COLOR = dict(zip(POSITIONS, SERIES))
BLUE, RED, LIGHT = "#2a78d6", "#e34948", "#86b6ef"
KOREAN_FONTS = ["Malgun Gothic", "맑은 고딕", "Apple SD Gothic Neo", "AppleGothic", "NanumGothic",
                "NanumBarunGothic", "Noto Sans CJK KR", "Noto Sans KR", "UnDotum"]

FEATURE_NAME = {"kills": "킬", "deaths": "데스", "assists": "어시스트", "cs": "CS (정글은 정글 CS)",
                "xp": "경험치", "dmgToChamps": "챔피언 대상 피해량", "killPart": "킬 관여율",
                "turretPlates": "포탑 방패", "towerTakedowns": "포탑 파괴 관여", "soloKills": "솔로킬",
                "dmgTaken": "받은 피해량", "wardsPlaced": "와드 설치", "wardsKilled": "와드 제거",
                "dragonTakedowns": "드래곤", "heraldTakedowns": "전령", "grubTakedowns": "공허 유충",
                "baronTakedowns": "바론"}


def _setup_style():
    for f in font_manager.findSystemFonts():
        low = os.path.basename(f).lower()
        if any(k in low for k in ("malgun", "applesd", "applegothic", "nanum", "notosanscjk", "notosanskr", "undotum")):
            try:
                font_manager.fontManager.addfont(f)
            except Exception:  # noqa: BLE001
                pass
    installed = {f.name for f in font_manager.fontManager.ttflist}
    kfont = next((n for n in KOREAN_FONTS if n in installed), None)
    if not kfont:
        print("  [경고] 한글 폰트를 찾지 못해 그림의 한글이 깨질 수 있습니다.")
    plt.rcParams.update({
        "font.family": [kfont, "DejaVu Sans"] if kfont else ["DejaVu Sans"],
        "axes.unicode_minus": False, "figure.facecolor": SURF, "axes.facecolor": SURF,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 12,
        "axes.titleweight": "bold", "axes.titlecolor": INK, "axes.titlelocation": "left",
        "font.size": 10, "lines.linewidth": 2, "savefig.dpi": 150, "savefig.bbox": "tight",
        "legend.frameon": False})


def _save(fig, out, name):
    fig.savefig(os.path.join(out, name))
    plt.close(fig)


def _direct_labels(ax, items, min_gap, dx=0.8):
    """선 끝에 이름표 (겹치지 않게 위로 밀어 둔다). items: (x, y, text, color)"""
    placed = []
    for x, y, text, color in sorted(items, key=lambda t: t[1]):
        ly = max(y, placed[-1] + min_gap) if placed else y
        placed.append(ly)
        ax.plot([x], [y], "o", ms=5, color=color, mec=SURF, mew=1.5)
        ax.annotate(text, (x, y), xytext=(x + dx, ly), textcoords="data", va="center", fontsize=9,
                    color=INK2, fontweight="bold",
                    arrowprops=dict(arrowstyle="-", color=color, lw=1.2, shrinkA=0, shrinkB=3))


# ---------------------------------------------------------------- 팀 골드 격차 기준선
def team_gold_accuracy(df, minute=20):
    """t분 시점 팀 전체 골드 격차(네 라인 골드 격차의 합)의 부호로 승패를 맞힌 비율 (격차 0 제외).

    BOTTOM 행의 gold 는 듀오 합산이므로 네 라인의 격차를 더하면 팀 전체 격차가 된다.
    """
    g = df[df["minute"] == minute].groupby(["matchId", "side"]).agg(gap=("gold", "sum"), win=("win", "first"))
    g = g[g["gap"] != 0]
    return float(((g["gap"] > 0).astype(int) == g["win"]).mean())


# ---------------------------------------------------------------- 그림
def fig_minute_sign(res, out):
    """그림 3-1: 시점별 TCI 부호 일치율"""
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    items = []
    for l in C.LANES:
        m = pd.read_csv(os.path.join(res, f"minute_eval_{l}.csv"))
        ax.plot(m["minute"], m["acc_sign"] * 100, color=LANE_COLOR[l], marker="o", ms=4, mec=SURF, mew=1)
        items.append((m["minute"].iloc[-1], m["acc_sign"].iloc[-1] * 100, l, LANE_COLOR[l]))
    ax.set_ylim(85, 100)
    _direct_labels(ax, items, min_gap=0.9)
    ax.set_xlim(4, 41)
    ax.set_xticks(range(5, 40, 5))
    ax.set(title="TCI와 실제 골드 격차의 부호 일치율", xlabel="경과 시간 (분)", ylabel="부호 일치율 (%)")
    _save(fig, out, "fig_3_1_minute_sign.png")


def _lane_coefficients(res):
    """라인별 TCI 계수 (절편 제외). 정글 CS 는 다른 라인의 CS 와 같은 행에 놓는다."""
    coef = {}
    for l in C.LANES:
        s = pd.read_csv(os.path.join(res, f"coefficients_{l}.csv"), index_col=0)["coef"].drop("(intercept)")
        coef[l] = s.rename({"jungleCs": "cs"})
    return coef


def fig_coefficients(res, out, top_n=5):
    """그림 3-2: 라인별 계수 상위 5개 (킬은 회색, 나머지는 라인 색, 네 칸 공통 축)"""
    coef = _lane_coefficients(res)
    fig, axes = plt.subplots(2, 2, figsize=(8, 5.6), sharex=True)
    y = np.arange(top_n)[::-1]
    for ax, l in zip(axes.flat, C.LANES):
        top = coef[l].sort_values(ascending=False).head(top_n)
        colors = [MUTED if f == "kills" else LANE_COLOR[l] for f in top.index]
        ax.barh(y, top.values, color=colors, height=0.65)
        for yy, v in zip(y, top.values):
            ax.text(v + 0.01, yy, f"{v:.2f}", va="center", fontsize=9, color=INK2)
        ax.set_yticks(y, ["정글 CS" if (f == "cs" and l == "JUNGLE") else
                          ("CS" if f == "cs" else FEATURE_NAME[f]) for f in top.index])
        ax.set_xlim(0, 0.75)
        ax.grid(axis="y", visible=False)
        ax.set_title(l, color=LANE_COLOR[l])
    for ax in axes[1]:
        ax.set_xlabel("계수 (피처 1 표준편차당 골드 격차 표준편차)")
    fig.suptitle(f"라인별 TCI 모델 계수 상위 {top_n}개", x=0.02, ha="left", fontweight="bold", fontsize=13)
    fig.tight_layout()
    _save(fig, out, "fig_3_2_coefficients.png")


def fig_coefficient_heatmap(res, out):
    """그림 3-3: 라인별 TCI 모델 계수 전체 (피처 x 라인, 빈칸은 그 라인에 없는 피처)"""
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    coef = _lane_coefficients(res)
    order = ["kills", "cs", "xp", "assists", "turretPlates", "towerTakedowns", "killPart", "dmgToChamps",
             "deaths", "soloKills", "dmgTaken", "wardsKilled", "wardsPlaced", "heraldTakedowns",
             "grubTakedowns", "dragonTakedowns", "baronTakedowns"]
    M = np.array([[coef[l].get(f, np.nan) for l in C.LANES] for f in order])
    cmap = LinearSegmentedColormap.from_list("coef", [RED, SURF, BLUE])
    cmap.set_bad("#efeee9")
    fig, ax = plt.subplots(figsize=(6, 7.2))
    ax.imshow(np.ma.masked_invalid(M), cmap=cmap, norm=TwoSlopeNorm(0, -0.7, 0.7), aspect="auto")
    for i in range(len(order)):
        for j in range(len(C.LANES)):
            v = M[i, j]
            if np.isnan(v):
                txt, color = "—", MUTED
            else:
                r = round(v, 2)
                txt = "0.00" if r == 0 else f"{r:+.2f}".replace("-", "−")
                color = "white" if abs(v) > 0.4 else INK2
            ax.text(j, i, txt, ha="center", va="center", fontsize=9, color=color)
    ax.set_xticks(range(len(C.LANES)), C.LANES)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(order)), [FEATURE_NAME[f] for f in order])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    ax.set_title("라인별 TCI 모델 계수 전체 (— : 그 라인에 없는 피처)", pad=28)
    _save(fig, out, "fig_3_3_coefficient_heatmap.png")


def fig_wci_beta(res, out):
    """그림 4-1: 포지션별 승리 기여 계수와 95% 신뢰구간"""
    b = pd.read_csv(os.path.join(res, "wci_position_coefficients.csv"), index_col=0).sort_values("beta")
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    y = np.arange(len(b))
    ax.hlines(y, b["ci_low"], b["ci_high"], color=[POS_COLOR[p] for p in b.index], lw=3)
    ax.scatter(b["beta"], y, s=60, color=[POS_COLOR[p] for p in b.index], edgecolor=SURF, linewidth=1.5, zorder=3)
    for yi, (p, r) in zip(y, b.iterrows()):
        ax.text(r["ci_high"] + 0.03, yi, f"{r['beta']:.2f}", va="center", fontsize=9, color=INK2)
    ax.set_yticks(y, b.index)
    ax.set_xlim(0, 1.3)
    ax.grid(axis="y", visible=False)
    ax.set(title="포지션별 승리 기여 계수 β (점: 추정값, 선: 95% 신뢰구간)",
           xlabel="흔히 나는 크기의 우위(MCI 1 표준편차)가 올리는 승리 로그 오즈")
    _save(fig, out, "fig_4_1_wci_beta.png")


def fig_accuracy(summary, out):
    """그림 4-2: 팀 승패 예측 정확도"""
    v = summary["wci_validation"]
    rows = [("다섯 명의 MCI (WCI 모델)", v["acc"], BLUE), ("다섯 명 MCI의 단순 합", v["equal_sum"]["acc"], LIGHT)]
    single = sorted(v["single"].items(), key=lambda kv: -kv[1]["acc"])
    rows += [(f"한 명의 MCI: {p}", s["acc"], AXIS) for p, s in single]
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    y = np.arange(len(rows))[::-1]
    ax.barh(y, [r[1] * 100 for r in rows], height=0.6, color=[r[2] for r in rows])
    base = summary.get("team_gold_acc_20")
    for yi, r in zip(y, rows):
        x = r[1] * 100
        if base is not None and abs(x - base * 100) < 2:   # 기준선과 겹치지 않게 선 오른쪽에 표시
            x = max(x, base * 100)
        ax.text(x + 0.4, yi, f"{r[1] * 100:.1f}%", va="center", fontsize=9, color=INK2)
    if base is not None:
        ax.axvline(base * 100, color=INK2, ls="--", lw=1.3)
        ax.text(base * 100 + 0.4, y[-1], f"점선: 20분 팀 전체\n골드 격차 {base * 100:.1f}%", ha="left", va="center",
                fontsize=9, color=INK2)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_xlim(50, 85)
    ax.grid(axis="y", visible=False)
    ax.set(title="팀 승패 예측 정확도 (5-겹 교차검증)", xlabel="정확도 (%)")
    _save(fig, out, "fig_4_2_accuracy.png")


def fig_roc(res, summary, out):
    """그림 4-3: 팀 승패 예측의 ROC 곡선 (다섯 명의 MCI와 한 명의 MCI, 학습에 쓰지 않은 게임 기준)"""
    from sklearn.metrics import roc_curve
    p = os.path.join(res, "wci_oof_predictions.csv.gz")
    if not os.path.exists(p):
        return
    oof = pd.read_csv(p)
    v = summary["wci_validation"]
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    ax.plot([0, 1], [0, 1], color=AXIS, ls="--", lw=1)
    ax.text(0.62, 0.55, "찍기 (AUC 0.5)", color=MUTED, fontsize=9, rotation=42)
    for pos in POSITIONS:
        fpr, tpr, _ = roc_curve(oof["win"], oof[pos])
        ax.plot(fpr, tpr, color=POS_COLOR[pos], lw=1.3, alpha=0.8,
                label=f"{pos} 한 명 ({v['single'][pos]['auc']:.2f})")
    fpr, tpr, _ = roc_curve(oof["win"], oof["five"])
    ax.plot(fpr, tpr, color=INK, lw=2.6, label=f"다섯 명의 MCI ({v['auc']:.3f})")
    ax.set(xlim=(0, 1), ylim=(0, 1.01), title="팀 승패 예측의 ROC 곡선 (괄호: AUC)",
           xlabel="진 팀을 이긴다고 잘못 예측한 비율", ylabel="이긴 팀을 이긴다고 맞게 예측한 비율")
    ax.legend(loc="lower right", fontsize=8.5)
    _save(fig, out, "fig_4_3_roc.png")


def fig_example(summary, out):
    """그림 4-4: 예시 게임의 WCI 분해"""
    ex = summary.get("wci_example")
    if not ex:
        return
    pl = pd.DataFrame(ex["players"]).T.rename(index={"BOTTOM": "ADC", "UTILITY": "SPT"})
    pl = pl.reindex([p for p in POSITIONS if p in pl.index]).sort_values("WCI")
    fig, ax = plt.subplots(figsize=(7.5, 3.0))
    y = np.arange(len(pl))
    ax.barh(y, pl["WCI"], height=0.6, color=[BLUE if w > 0 else RED for w in pl["WCI"]])
    for yi, w in zip(y, pl["WCI"]):
        ax.text(w + (0.06 if w >= 0 else -0.06), yi, f"{w:+.2f}", va="center",
                ha="left" if w >= 0 else "right", fontsize=9, color=INK2)
    ax.axvline(0, color=INK2, lw=1)
    ax.set_yticks(y, pl.index)
    lim = max(abs(pl["WCI"]).max() * 1.3, 0.5)
    ax.set_xlim(-lim, lim)
    ax.grid(axis="y", visible=False)
    ax.set(title=f"한 게임의 WCI 분해 (WCI 합 {ex['wci_sum']:+.2f}, 승리 확률 {ex['p_win'] * 100:.1f}%)",
           xlabel="WCI (양수: 팀의 승리 확률을 높임, 음수: 낮춤)")
    _save(fig, out, "fig_4_4_example.png")


def fig_wci_by_result(res, summary, out):
    """그림 4-5: 이긴 팀 플레이어의 WCI 분포 (진 팀은 맞상대의 부호가 반대라 좌우를 뒤집은 분포와 같다)"""
    pg = pd.read_csv(os.path.join(res, "player_game_contribution.csv"), usecols=["WCI", "win"])
    bins = np.linspace(-4, 4, 81)                     # 0 이 구간 경계가 되도록 0.1 간격
    x = pg.loc[pg["win"] == 1, "WCI"].clip(bins[0], bins[-1])
    dens, _ = np.histogram(x, bins=bins, density=True)
    neg = bins[:-1] < 0
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    ax.bar(bins[:-1][neg], dens[neg], width=np.diff(bins)[neg], align="edge", color=RED, alpha=0.35)
    ax.bar(bins[:-1][~neg], dens[~neg], width=np.diff(bins)[~neg], align="edge", color=BLUE, alpha=0.25)
    ax.stairs(dens, bins, color=INK2, lw=1.4)
    ax.axvline(0, color=INK2, lw=1)
    s = summary["wci_sign_mismatch"]
    top = ax.get_ylim()[1]
    ax.text(-1.4, top * 0.6, f"WCI가 음수\n(팀은 이겼지만 맞상대에게 밀림)\n{s['win_negative_share'] * 100:.1f}%",
            ha="right", va="center", fontsize=9, color=RED)
    ax.text(1.4, top * 0.6, f"WCI가 양수\n{(1 - s['win_negative_share']) * 100:.1f}%", ha="left", va="center",
            fontsize=9, color=BLUE)
    ax.set(title="이긴 팀 플레이어의 WCI 분포", xlabel="WCI", ylabel="밀도")
    _save(fig, out, "fig_4_5_wci_by_result.png")


def fig_challenger(res, out):
    """그림 4-6: 챌린저 대 비챌린저 맞대결에서 챌린저의 평균 WCI"""
    p = os.path.join(res, "challenger_comparison.csv")
    if not os.path.exists(p):
        return
    c = pd.read_csv(p).set_index("position").rename(index={"ALL": "전체"})
    c = c.reindex(["전체"] + [x for x in POSITIONS if x in c.index])
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    y = np.arange(len(c))[::-1]
    colors = [INK2] + [POS_COLOR[x] for x in c.index[1:]]
    ax.hlines(y, c["WCI_ci_low"], c["WCI_ci_high"], color=colors, lw=3)
    ax.scatter(c["WCI"], y, s=60, color=colors, edgecolor=SURF, linewidth=1.5, zorder=3)
    for yi, (_, r) in zip(y, c.iterrows()):
        ax.text(r["WCI_ci_high"] + 0.01, yi, f"{r['WCI']:+.2f}", va="center", fontsize=9, color=INK2)
    ax.axvline(0, color=INK2, lw=1)
    ax.set_yticks(y, c.index)
    ax.set_xlim(-0.05, 0.38)
    ax.grid(axis="y", visible=False)
    ax.set(title="맞대결에서 챌린저의 평균 WCI (점: 평균, 선: 95% 신뢰구간)",
           xlabel="평균 WCI (0보다 크면 챌린저가 맞상대보다 승리에 더 기여)")
    _save(fig, out, "fig_4_6_challenger.png")


def fig_challenger_by_result(res, out):
    """그림 4-7: 승패를 고정했을 때 맞대결 챌린저의 평균 WCI와 같은 승패의 플레이어 전체 평균"""
    p = os.path.join(res, "challenger_by_result.csv")
    if not os.path.exists(p):
        return
    c = pd.read_csv(p).set_index("team_result").loc[["lose", "win"]]
    fig, ax = plt.subplots(figsize=(7.5, 2.6))
    y = np.array([1, 0])
    ax.hlines(y, c["all_WCI"], c["challenger_WCI"], color=GRID, lw=6, zorder=1)
    ax.scatter(c["all_WCI"], y, s=70, color=MUTED, zorder=3, label="같은 승패의 플레이어 전체")
    ax.hlines(y, c["challenger_WCI_ci_low"], c["challenger_WCI_ci_high"], color=BLUE, lw=3, zorder=2)
    ax.scatter(c["challenger_WCI"], y, s=80, color=BLUE, edgecolor=SURF, linewidth=1.5, zorder=4,
               label="맞대결의 챌린저")
    for yi, (_, r) in zip(y, c.iterrows()):
        ax.text(r["all_WCI"], yi + 0.22, f"{r['all_WCI']:+.2f}", ha="center", fontsize=9, color=MUTED)
        ax.text(r["challenger_WCI"], yi + 0.22, f"{r['challenger_WCI']:+.2f}", ha="center", fontsize=9,
                color=BLUE, weight="bold")
    ax.axvline(0, color=INK2, lw=1)
    ax.set_yticks(y, ["팀이 졌을 때", "팀이 이겼을 때"])
    ax.set_ylim(-0.6, 1.6)
    ax.set_xlim(-0.4, 0.55)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", fontsize=8.5, ncol=2, bbox_to_anchor=(1, -0.02))
    ax.set(title="승패를 고정했을 때 챌린저의 평균 WCI (선: 95% 신뢰구간)", xlabel="평균 WCI")
    _save(fig, out, "fig_4_7_challenger_by_result.png")


def make_figures(res):
    """results/ 의 결과 파일로 README 그림 10개를 results/figures/ 에 저장한다."""
    out = os.path.join(res, "figures")
    os.makedirs(out, exist_ok=True)
    _setup_style()
    with open(os.path.join(res, "summary.json"), encoding="utf-8") as f:
        summary = json.load(f)
    fig_minute_sign(res, out)
    fig_coefficients(res, out)
    fig_coefficient_heatmap(res, out)
    fig_wci_beta(res, out)
    fig_accuracy(summary, out)
    fig_roc(res, summary, out)
    fig_example(summary, out)
    fig_wci_by_result(res, summary, out)
    fig_challenger(res, out)
    fig_challenger_by_result(res, out)
    print(f"[그림] {out}/ 에 저장")

"""
match / timeline 데이터 탐색적 분석(EDA)

  python eda.py                                   # 전체 (match_data/)
  python eda.py --max-files 20                    # 앞 20개 파일쌍만 (빠른 동작 확인)
  python eda.py --rebuild                         # 캐시를 무시하고 파일을 다시 읽음

출력: eda/EDA.md (표 + 주요 발견), eda/fig_*.png, eda/_cache_*.pkl (수집 결과 캐시)

집계 기준
- 데이터 품질(파일·게임 식별자 대응, 프레임 구성)은 수집된 '전체 게임'으로 점검한다.
- 그 밖의 모든 통계는 분석 파이프라인(src/tci/extract.is_valid_game)과 같은 '유효 게임'으로 계산한다.
  유효 게임 = 솔로랭크(큐 420) · 소환사의 협곡 · 다시하기 아님 · 포지션 10명 완비 · 20~40분
- 보고서(EDA.md)의 모든 수치와 비교 문장은 코드에서 계산한 값으로 채운다 (고정 문구 없음).
"""
import argparse
import datetime as dt
import hashlib
import json
import os
import pickle
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                 # noqa: E402
import numpy as np                              # noqa: E402
import pandas as pd                             # noqa: E402
from matplotlib import font_manager             # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from tci import config as C                     # noqa: E402
from tci.extract import (_membership, _participant_cumulative_timeline,  # noqa: E402
                         _rows_from_participant_stats, get_default_match_data, is_valid_game)
from tci.io import DEFAULT_DATA_DIR, find_challengers, find_pairs, load_json  # noqa: E402

# Windows 콘솔(cp949)에서 진행 막대 등 특수문자 출력 오류 방지
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(errors="replace")
    except AttributeError:
        pass

EDA_VERSION = 4          # 수집 로직을 바꾸면 올린다 (캐시 무효화)
KST = dt.timezone(dt.timedelta(hours=9))

# 분 단위 피처 중 EDA에 쓰는 열 (타겟 골드 + 라인별 피처 합집합 + 공선성 점검용 soloDeaths)
FEAT_COLS = ["gold"] + sorted({f for fs in C.LANE_FEATURES.values() for f in fs} | {"soloDeaths"})
# 이벤트로 만들어지는 피처 (희소성 비교 대상)
EVENT_FEATS = ["kills", "deaths", "assists", "soloKills", "wardsPlaced", "wardsKilled", "turretPlates",
               "towerTakedowns", "dragonTakedowns", "heraldTakedowns", "grubTakedowns", "baronTakedowns"]
SPARSE_MINUTE = 15       # 희소성·상관 비교 시점

# ---------------------------------------------------------------- 스타일 (라이트 배경)
INK, INK2, MUTED, GRID, AXIS, SURF = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#ffffff"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
LANE_COLOR = dict(zip(C.LANES, SERIES))
POS_ORDER = ["TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY"]
POS_NAME = dict(zip(POS_ORDER, ["TOP", "JUNGLE", "MIDDLE", "ADC", "SPT"]))
BLUE, RED, NEUTRAL, LIGHT = "#2a78d6", "#e34948", "#f0efec", "#86b6ef"
KOREAN_FONTS = ["Malgun Gothic", "맑은 고딕", "Apple SD Gothic Neo", "AppleGothic", "NanumGothic",
                "NanumBarunGothic", "Noto Sans CJK KR", "Noto Sans KR", "Noto Sans CJK JP", "UnDotum"]


def find_korean_font():
    for f in font_manager.findSystemFonts():
        low = os.path.basename(f).lower()
        if any(k in low for k in ("malgun", "applesd", "applegothic", "nanum", "notosanscjk", "notosanskr", "undotum")):
            try:
                font_manager.fontManager.addfont(f)
            except Exception:  # noqa: BLE001
                pass
    installed = {f.name for f in font_manager.fontManager.ttflist}
    return next((n for n in KOREAN_FONTS if n in installed), None)


def setup_style():
    kfont = find_korean_font()
    if not kfont:
        print("  [경고] 한글 폰트를 찾지 못해 그림의 한글이 깨질 수 있습니다.")
    plt.rcParams.update({
        "font.family": [kfont, "DejaVu Sans"] if kfont else ["DejaVu Sans"],
        "axes.unicode_minus": False, "figure.facecolor": SURF, "axes.facecolor": SURF,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 12,
        "axes.titleweight": "bold", "axes.titlecolor": INK, "axes.titlelocation": "left",
        "font.size": 10, "lines.linewidth": 2, "savefig.dpi": 150, "savefig.bbox": "tight"})


# ---------------------------------------------------------------- 진행 상황
class Progress:
    def __init__(self, total):
        self.total, self.done, self.games, self.t0 = total, 0, 0, time.time()
        self.tty, self.step = sys.stdout.isatty(), max(1, total // 50)

    @staticmethod
    def fmt(sec):
        sec = int(sec)
        return f"{sec // 3600}:{sec % 3600 // 60:02d}:{sec % 60:02d}" if sec >= 3600 else f"{sec // 60:02d}:{sec % 60:02d}"

    def update(self, n_games):
        self.done += 1
        self.games += n_games
        if not (self.tty or self.done % self.step == 0 or self.done == self.total):
            return
        el = time.time() - self.t0
        pct = self.done / self.total
        bar = "█" * int(pct * 25) + "·" * (25 - int(pct * 25))
        msg = (f"  [{bar}] {pct * 100:5.1f}%  파일 {self.done:,}/{self.total:,}  게임 {self.games:,}  "
               f"경과 {self.fmt(el)}  남은 시간 약 {self.fmt(el / self.done * (self.total - self.done))}")
        print("\r" + msg if self.tty else msg, end="" if self.tty else "\n", flush=True)
        if self.tty and self.done == self.total:
            print()


def stage(msg, t0):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}  (시작 후 {Progress.fmt(time.time() - t0)})", flush=True)


# ---------------------------------------------------------------- 1. 수집 (파일 단위 병렬)
def _sparsity_counts(data, cum, minutes, acc):
    """이벤트 피처의 '0인 비율'을 세 가지 방식으로 센다 (라인 unit 기준, 같은 행 집합).
       delta: 자기 unit의 1분 증감 (샘플 코드의 '시점' 방식)
       cum  : 자기 unit의 누적값
       gap  : 맞상대 unit 대비 누적 격차 (본 연구의 방식)"""
    for lane in C.LANES:
        feats = [f for f in C.LANE_FEATURES[lane] if f in EVENT_FEATS]
        for side in ("blue", "red"):
            opp = "red" if side == "blue" else "blue"
            me, op = data[lane][side]["participantId"], data[lane][opp]["participantId"]
            for f in feats:
                own = np.array([sum(cum[p][f][t] for p in me) for t in range(len(cum[me[0]][f]))])
                oth = np.array([sum(cum[p][f][t] for p in op) for t in range(len(cum[op[0]][f]))])
                idx = np.array(minutes)
                vals = {"delta": own[idx] - own[idx - 1], "cum": own[idx], "gap": own[idx] - oth[idx]}
                for mode, v in vals.items():
                    zero = np.isclose(v, 0)
                    acc[(lane, f, mode, "all")] += np.array([zero.sum(), zero.size])
                    if SPARSE_MINUTE in minutes:
                        k = minutes.index(SPARSE_MINUTE)
                        acc[(lane, f, mode, SPARSE_MINUTE)] += np.array([int(zero[k]), 1])


def _collect_one(pair):
    mp, tp = pair
    ms = load_json(mp)
    ms = ms if isinstance(ms, list) else [ms]
    tls = load_json(tp) if tp else []
    tls = tls if isinstance(tls, list) else [tls]
    tl_by = {t["metadata"]["matchId"]: t for t in tls}

    games, players, team_min, elites, feat_rows = [], [], [], [], []
    ev = Counter()                    # 이벤트 귀속 관련 카운트 (유효 게임)
    kill_min = Counter()              # 분별 챔피언 처치 수 (유효 게임)
    class _Acc(dict):
        def __missing__(self, k):
            self[k] = np.zeros(2, dtype=np.int64)
            return self[k]
    sparse = _Acc()

    for m in ms:
        info, mid = m["info"], m["metadata"]["matchId"]
        parts = info["participants"]
        teams = {t["teamId"]: t for t in info["teams"]}
        blue_win = int(next(p["win"] for p in parts if p["teamId"] == 100))
        try:
            data = get_default_match_data(m)
            positions_ok = 1
        except ValueError:
            data, positions_ok = None, 0
        g = {"matchId": mid, "file": os.path.basename(mp), "duration_sec": info["gameDuration"],
             "created": info["gameCreation"], "version": ".".join(info["gameVersion"].split(".")[:2]),
             "queueId": info["queueId"], "mapId": info.get("mapId"), "blueWin": blue_win,
             "surrender": int(any(p.get("gameEndedInSurrender") for p in parts)),
             "early_surrender": int(any(p.get("gameEndedInEarlySurrender") for p in parts)),
             "positions_ok": positions_ok,
             "valid": int(positions_ok and is_valid_game(m, C.MIN_GAME_SEC, C.MAX_GAME_SEC)),
             "puuids": tuple(p["puuid"] for p in parts)}
        for obj in ("champion", "tower", "dragon", "riftHerald", "horde", "baron"):
            fb = [tid for tid, t in teams.items() if t["objectives"].get(obj, {}).get("first")]
            g[f"first_{obj}_blue"] = (1.0 if fb[0] == 100 else 0.0) if fb else np.nan
        tl = tl_by.get(mid)
        g["has_timeline"] = int(tl is not None)
        if tl is not None:
            frames = tl["info"]["frames"]
            g["n_frames"] = len(frames)
            g["last_frame_sec"] = frames[-1].get("timestamp", 0) / 1000
            g["pf10_ok"] = int(all(len(f["participantFrames"]) == 10 for f in frames))
        games.append(g)
        if not g["valid"]:
            continue

        for p in parts:
            c = p.get("challenges", {})
            players.append({"matchId": mid, "position": p["teamPosition"], "win": int(p["win"]),
                            "champion": p["championName"], "duration_min": info["gameDuration"] / 60,
                            "gold": p["goldEarned"], "kills": p["kills"], "deaths": p["deaths"],
                            "assists": p["assists"], "cs": p["totalMinionsKilled"] + p["neutralMinionsKilled"],
                            "dmgToChamps": p["totalDamageDealtToChampions"], "dmgTaken": p["totalDamageTaken"],
                            "visionScore": p["visionScore"], "ccTime": p["timeCCingOthers"],
                            "killPart": c.get("killParticipation", np.nan)})
        if tl is None:
            continue

        # ---- 이벤트 (유효 게임)
        herald = grub = 0
        for f in frames:
            for e in f.get("events", []):
                t = e.get("type")
                ev["events"] += 1
                if t == "CHAMPION_KILL":
                    ev["kill"] += 1
                    ev["kill_no_assist"] += int(not e.get("assistingParticipantIds"))
                    ev["kill_by_nonchamp"] += int(not (1 <= (e.get("killerId") or 0) <= 10))
                    kill_min[int(e.get("timestamp", 0) // 60000)] += 1
                elif t == "TURRET_PLATE_DESTROYED":
                    ev["plate"] += 1
                    ev["plate_killer0"] += int(not e.get("killerId"))
                elif t == "WARD_PLACED":
                    ev[("ward", "placed", e.get("wardType"))] += 1
                elif t == "WARD_KILL":
                    ev[("ward", "killed", e.get("wardType"))] += 1
                elif t == "ELITE_MONSTER_KILL":
                    mt = e.get("monsterType")
                    elites.append((mid, mt, e.get("timestamp", 0) / 60000))
                    herald += int(mt == "RIFTHERALD")
                    grub += int(mt == "HORDE")
        ev[("herald_grub", herald, grub)] += 1

        # ---- 팀 전체 골드 격차 (분 단위, 마지막 종료 프레임 제외)
        blue = [str(p["participantId"]) for p in parts if p["teamId"] == 100]
        red = [str(p["participantId"]) for p in parts if p["teamId"] == 200]
        for i, f in enumerate(frames[:-1]):
            pf = f["participantFrames"]
            team_min.append((mid, i, sum(pf[k]["totalGold"] for k in blue) - sum(pf[k]["totalGold"] for k in red),
                             blue_win))

        # ---- 라인 단위 분 피처 (분석 파이프라인과 같은 추출 함수 사용)
        mem = _membership(data)
        cum = _participant_cumulative_timeline(tl, mem)
        minutes = list(range(C.MIN_MINUTE, min(C.MAX_MINUTE, len(frames) - 2) + 1))
        stats = {p: {k: [v[t] for t in minutes] for k, v in s.items()} for p, s in cum.items()}
        for r in _rows_from_participant_stats(data, stats, minutes, mem):
            feat_rows.append({k: r[k] for k in ["matchId", "lane", "side", "minute", "win"] + FEAT_COLS})
        _sparsity_counts(data, cum, minutes, sparse)

    feat = pd.DataFrame(feat_rows)
    if len(feat):
        feat[FEAT_COLS] = feat[FEAT_COLS].astype("float32")
        feat["minute"] = feat["minute"].astype("int16")
        feat["win"] = feat["win"].astype("int8")
    return (pd.DataFrame(games), pd.DataFrame(players),
            pd.DataFrame(team_min, columns=["matchId", "minute", "teamGoldGap", "blueWin"]),
            pd.DataFrame(elites, columns=["matchId", "monster", "minute"]), feat, ev, kill_min, dict(sparse))


def collect(pairs, workers):
    print(f"  파일 {len(pairs):,}쌍을 프로세스 {workers}개로 읽습니다.", flush=True)
    keys = ("games", "players", "team_min", "elites", "feat")
    parts = {k: [] for k in keys}
    ev, kill_min, sparse = Counter(), Counter(), {}
    seen, dup = set(), 0
    prog = Progress(len(pairs))
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(_collect_one, p) for p in pairs]
        for fut in as_completed(futures):
            g, pl, tm, el, ft, e, km, sp = fut.result()
            new = set(g["matchId"]) - seen if len(g) else set()
            dup += len(g) - len(new)
            if len(new) < len(g):      # 중복 게임이 섞인 파일: 새 게임만 반영 (카운터는 근사)
                print(f"\n  [참고] 다른 파일과 중복된 게임 {len(g) - len(new)}건 제외")
            seen |= new
            for k, v in zip(keys, (g, pl, tm, el, ft)):
                if len(v):
                    v = v[v["matchId"].isin(new)]
                    if len(v):
                        parts[k].append(v)
            ev.update(e)
            kill_min.update(km)
            for k, v in sp.items():
                sparse[k] = sparse.get(k, 0) + v
            prog.update(len(new))
    out = {k: (pd.concat(v, ignore_index=True) if v else pd.DataFrame()) for k, v in parts.items()}
    if len(out["feat"]):
        for c in ("matchId", "lane", "side"):
            out["feat"][c] = out["feat"][c].astype("category")
    out.update(events=ev, kill_min=kill_min, sparse=sparse, dup_games=dup)
    return out


def cache_path(out_dir, data_dir, pairs):
    """데이터 폴더·파일 목록(크기·수정 시각)·분석 설정·EDA 버전이 같을 때만 캐시를 재사용"""
    sig = {"v": EDA_VERSION, "dir": os.path.abspath(data_dir),
           "files": [(os.path.basename(p), os.path.getsize(p), int(os.path.getmtime(p)))
                     for pair in pairs for p in pair if p],
           "cfg": [C.MIN_GAME_SEC, C.MAX_GAME_SEC, C.MIN_MINUTE, C.MAX_MINUTE, C.LANE_FEATURES]}
    h = hashlib.sha1(json.dumps(sig, sort_keys=True).encode()).hexdigest()[:10]
    return os.path.join(out_dir, f"_cache_{h}.pkl")


# ---------------------------------------------------------------- 2. 계산 (표와 수치)
def sign_acc(x, w):
    """격차 부호로 승패를 맞힌 비율 (격차 0 은 제외)"""
    x, w = np.asarray(x), np.asarray(w)
    m = x != 0
    return float(((x[m] > 0).astype(int) == w[m]).mean()) if m.any() else np.nan


def reliable_max_minute(feat, min_share=0.3):
    """그 분까지 진행된 게임이 전체의 30% 이상인 마지막 분 (후반 소수 게임에 의한 요동 방지)"""
    n = feat.groupby("minute", observed=True)["matchId"].nunique()
    return int(n[n >= min_share * feat["matchId"].nunique()].index.max())


def analyze(D, challenger_list):
    challengers = set(challenger_list)          # 명단 파일의 줄(중복 포함) -> 고유 인원
    games, feat = D["games"], D["feat"]
    valid = games[games["valid"] == 1]
    vid = set(valid["matchId"])
    pv, tm = D["players"], D["team_min"]
    K, T = {}, {}                       # K: 문장용 수치, T: 표

    # ---- 2.1 분석 대상 (제외 흐름)
    q420 = games["queueId"] == 420
    over = q420 & (games["duration_sec"] > C.MAX_GAME_SEC)
    under = q420 & (games["duration_sec"] < C.MIN_GAME_SEC)
    remake = q420 & ~over & ~under & (games["early_surrender"] == 1)
    other = q420 & ~over & ~under & ~remake & (games["valid"] == 0)
    flow = [("수집된 전체 게임", len(games)),
            ("자유랭크 등 솔로랭크가 아닌 게임 제외", -int((~q420).sum())),
            ("20분 미만 게임 제외", -int(under.sum())),
            (f"{C.MAX_GAME_SEC // 60}분 초과 게임 제외", -int(over.sum())),
            ("다시하기(조기 항복) 게임 제외", -int(remake.sum())),
            ("포지션 누락 등 기타 제외", -int(other.sum())),
            ("유효 게임 (분석 대상)", len(valid))]
    T["flow"] = pd.DataFrame([(a, (f"−{-b:,}" if b else "0") if 0 < i < len(flow) - 1 else f"{b:,}")
                              for i, (a, b) in enumerate(flow)],
                             columns=["단계", "게임 수"])
    K.update(n_all=len(games), n_valid=len(valid), n_other_q=int((~q420).sum()), n_under=int(under.sum()),
             n_over=int(over.sum()), n_remake=int(remake.sum()), n_other=int(other.sum()),
             over_share=over.sum() / max(q420.sum(), 1) * 100,
             queues=games["queueId"].value_counts().to_dict())

    # ---- 2.2 데이터 개요 (유효 게임)
    t0 = valid["created"].min() / 1000
    t1 = valid["created"].max() / 1000
    K["period"] = (dt.datetime.fromtimestamp(t0, KST), dt.datetime.fromtimestamp(t1, KST))
    dur = valid["duration_sec"] / 60
    ch_per_game = valid["puuids"].map(lambda ps: sum(p in challengers for p in ps)) if challengers else None
    appearing = {p for ps in valid["puuids"] for p in ps if p in challengers} if challengers else set()
    K.update(n_challengers=len(challengers) if challengers else None, n_ch_lines=len(challenger_list),
             n_ch_dup=len(challenger_list) - len(challengers), n_ch_appear=len(appearing),
             blue=valid["blueWin"].mean() * 100, surrender=valid["surrender"].mean() * 100,
             dur_mean=dur.mean(), dur_sd=dur.std(), dur_min=dur.min(), dur_max=dur.max())
    rows = [("수집 기간 (게임 생성 시각, KST)", f"{K['period'][0]:%Y-%m-%d} ~ {K['period'][1]:%Y-%m-%d}"),
            ("유효 게임", f"{len(valid):,}"),
            ("게임 길이 평균 ± 표준편차 (분)", f"{K['dur_mean']:.1f} ± {K['dur_sd']:.1f}"),
            ("게임 길이 범위 (분)", f"{K['dur_min']:.1f} ~ {K['dur_max']:.1f}"),
            ("패치 버전 (게임 수)", ", ".join(f"{k} ({v:,})" for k, v in valid["version"].value_counts().items())),
            ("블루 팀 승률", f"{K['blue']:.1f}%"),
            ("항복으로 끝난 게임", f"{K['surrender']:.1f}%")]
    if challengers:
        K["ch_dist"] = ch_per_game.value_counts().sort_index()
        K["ch_one"] = (ch_per_game == 1).mean() * 100
        rows += [("챌린저 명단 (명단 줄 수 / 중복 / 고유 인원 / 유효 게임에 등장)",
                  f"{len(challenger_list)} / {K['n_ch_dup']} / {len(challengers)} / {len(appearing)}"),
                 ("게임당 챌린저 수 (중앙값, 범위)",
                  f"{ch_per_game.median():.0f} ({ch_per_game.min()}~{ch_per_game.max()}), 1명인 게임 {K['ch_one']:.1f}%")]
    T["overview"] = pd.DataFrame(rows, columns=["항목", "값"])

    # ---- 2.3 데이터 품질 (전체 게임)
    g = games[games["has_timeline"] == 1].copy()
    g["expected"] = g["duration_sec"] // 60 + 2
    g["frame_diff"] = g["n_frames"] - g["expected"]
    bad = g[g["frame_diff"] != 0]
    # 사용 가능한 마지막 분(n_frames-2)이 게임 길이의 마지막 완료 분(⌊길이⌋)보다 짧아지는 유효 게임
    gv = g[g["valid"] == 1]
    lost = gv[(gv["n_frames"] - 2) < np.minimum(gv["duration_sec"] // 60, C.MAX_MINUTE)]
    K["frame_bad_exact_min"] = int((bad["duration_sec"] % 60 == 0).sum())
    K.update(n_tl=len(g), n_frame_bad=len(bad), frame_diff=bad["frame_diff"].value_counts().to_dict(),
             n_lost_minute=len(lost),
             pf10=int(g["pf10_ok"].sum()), pos_ok=int(games["positions_ok"].sum()))
    T["quality"] = pd.DataFrame([
        ("match ↔ timeline 게임 식별자 대응", f"{len(g):,} / {len(games):,} 게임"),
        ("포지션 10명 완비 (TOP·JG·MID·BOT·SUP × 2)", f"{K['pos_ok']:,} / {len(games):,} 게임"),
        ("모든 프레임에 참가자 10명", f"{K['pf10']:,} / {len(g):,} 게임"),
        ("프레임 수 = ⌊게임 길이(분)⌋ + 2", f"{len(g) - len(bad):,} / {len(g):,} 게임"
         + (" (불일치 " + ", ".join(f"{int(k):+d}개: {v:,}게임" for k, v in sorted(K['frame_diff'].items())) + ")"
            if len(bad) else "")),
        ("└ 그중 유효 게임에서 마지막 1분이 분석에서 빠지는 게임", f"{len(lost):,}게임"),
    ], columns=["점검 항목", "결과"])
    if len(bad):
        T["frame_bad"] = (bad.assign(sec=bad["duration_sec"] % 60)
                          .groupby("frame_diff")["sec"].describe()[["count", "min", "50%", "max"]]
                          .rename(columns={"count": "게임 수", "min": "초 단위 나머지 최소", "50%": "중앙값", "max": "최대"})
                          .reset_index().rename(columns={"frame_diff": "프레임 차이"}))
        T["frame_bad"] = T["frame_bad"].astype(int)

    # ---- 2.4 이벤트 귀속 (유효 게임)
    e = D["events"]
    pct = lambda a, b: e[a] / e[b] * 100 if e[b] else np.nan
    hg = Counter({(h, gb): n for k, n in e.items() if isinstance(k, tuple) and k[0] == "herald_grub"
                  for (_, h, gb) in [k]})
    n_hg = sum(hg.values())
    herald_mean = sum(h * n for (h, _), n in hg.items()) / max(n_hg, 1)
    grub_mean = sum(gb * n for (_, gb), n in hg.items()) / max(n_hg, 1)
    wt = pd.DataFrame([(k[1], k[2], n) for k, n in e.items() if isinstance(k, tuple) and k[0] == "ward"],
                      columns=["kind", "wardType", "n"]).pivot_table(index="wardType", columns="kind", values="n",
                                                                       aggfunc="sum", fill_value=0)
    wt = wt.reindex(columns=["placed", "killed"], fill_value=0)
    share = wt / wt.sum() * 100
    is_vision = wt.index.isin(C.VISION_WARDS)
    K["ward_other"] = {k: share.loc[~is_vision, k].sum() for k in ("placed", "killed")}
    K["ward_other_types"] = list(wt.index[~is_vision])
    order = [w for w in C.VISION_WARDS if w in wt.index] + sorted(wt.index[~is_vision])
    T["wards"] = pd.DataFrame([(w, "세는 와드" if w in C.VISION_WARDS else "제외",
                                f"{int(wt.loc[w, 'placed']):,} ({share.loc[w, 'placed']:.1f}%)",
                                f"{int(wt.loc[w, 'killed']):,} ({share.loc[w, 'killed']:.1f}%)") for w in order],
                              columns=["wardType", "피처 처리", "설치 (비율)", "제거 (비율)"])
    K.update(plate0=pct("plate_killer0", "plate"), kill_noassist=pct("kill_no_assist", "kill"),
             kill_nonchamp=pct("kill_by_nonchamp", "kill"), herald_mean=herald_mean, grub_mean=grub_mean,
             grub_share=grub_mean / max(herald_mean + grub_mean, 1e-9) * 100, n_events=e["events"])
    T["attrib"] = pd.DataFrame([
        ("포탑 방패 파괴 중 처치자 없음(미니언, killerId=0)", f"{K['plate0']:.1f}%", "turretPlates를 라인 단위로 집계"),
        ("와드 설치 / 제거 중 시야 와드 4종이 아닌 것", f"{K['ward_other']['placed']:.1f}% / {K['ward_other']['killed']:.1f}%",
         "wardsPlaced·wardsKilled에서 제외 (아래 표)"),
        ("챔피언 처치 중 어시스트 없음", f"{K['kill_noassist']:.1f}%", "soloKills 정의 참고"),
        ("챔피언 처치 중 처치자가 챔피언이 아님(포탑·미니언 등)", f"{K['kill_nonchamp']:.1f}%", "kills에 포함되지 않음"),
        ("게임당 전령 / 공허 유충 처치 수", f"{herald_mean:.2f} / {grub_mean:.2f}",
         "heraldTakedowns, grubTakedowns로 분리"),
    ], columns=["항목", "값", "피처 처리"])

    # ---- 2.5 포지션별 게임 종료 시점 지표 (유효 게임)
    p = pv.copy()
    for c in ("gold", "cs", "dmgToChamps", "dmgTaken", "visionScore"):
        p[c + "_pm"] = p[c] / p["duration_min"]
    agg = p.groupby("position")[["gold_pm", "cs_pm", "dmgToChamps_pm", "dmgTaken_pm", "visionScore_pm",
                                 "kills", "deaths", "assists"]].mean().reindex(POS_ORDER)
    wl = p.groupby(["position", "win"])["gold_pm"].mean().unstack().reindex(POS_ORDER)
    rows = []
    for pos in POS_ORDER:
        a = agg.loc[pos]
        top = p.loc[p["position"] == pos, "champion"].value_counts()
        rows.append((POS_NAME[pos], f"{a['gold_pm']:.0f}", f"{wl.loc[pos, 1] - wl.loc[pos, 0]:+.0f}",
                     f"{a['cs_pm']:.1f}", f"{a['kills']:.1f} / {a['deaths']:.1f} / {a['assists']:.1f}",
                     f"{a['dmgToChamps_pm']:.0f}", f"{a['dmgTaken_pm']:.0f}", f"{a['visionScore_pm']:.2f}",
                     f"{top.size}", ", ".join(f"{k}({v:,})" for k, v in top.head(3).items())))
    T["position"] = pd.DataFrame(rows, columns=["포지션", "분당 골드", "승−패 분당 골드", "분당 CS", "K / D / A",
                                                "분당 가한 피해", "분당 받은 피해", "분당 시야", "챔피언 수", "최다 챔피언"])
    nm = lambda s: POS_NAME[s]
    K["pos"] = {"gold_min": nm(agg["gold_pm"].idxmin()), "gold_max": nm(agg["gold_pm"].idxmax()),
                "vision_max": nm(agg["visionScore_pm"].idxmax()), "assist_max": nm(agg["assists"].idxmax()),
                "taken_top2": [nm(x) for x in agg["dmgTaken_pm"].sort_values(ascending=False).index[:2]],
                "dealt_max": nm(agg["dmgToChamps_pm"].idxmax()),
                "wl_gap": {nm(k): v for k, v in (wl[1] - wl[0]).round(0).astype(int).items()}}

    # ---- 2.6 오브젝트 선취와 승패 (유효 게임)
    names = {"champion": "첫 킬", "tower": "첫 포탑", "dragon": "첫 드래곤", "horde": "첫 공허 유충",
             "riftHerald": "첫 전령", "baron": "첫 바론"}
    rows = []
    for k, n in names.items():
        c = valid[f"first_{k}_blue"]
        m = c.notna()
        rows.append((n, f"{m.sum():,}", f"{(c[m] == valid.loc[m, 'blueWin']).mean() * 100:.1f}%"))
    T["first"] = pd.DataFrame(rows, columns=["오브젝트", "발생 게임", "선취 팀 승률"])

    if feat.empty:
        return K, T

    # ---- 2.7 골드 격차의 분산과 승패
    blue_f = feat[feat["side"] == "blue"]
    std = blue_f.groupby(["lane", "minute"], observed=True)["gold"].std().unstack(0)
    K["tmax"] = reliable_max_minute(feat)
    T["std"] = pd.DataFrame([(l, f"{std.loc[5, l]:.0f}", f"{std.loc[15, l]:.0f}", f"{std.loc[25, l]:.0f}",
                              f"{std.loc[25, l] / std.loc[5, l]:.1f}배") for l in C.LANES],
                            columns=["라인", "5분", "15분", "25분", "25분/5분"])
    ratio = [std.loc[25, l] / std.loc[5, l] for l in C.LANES]
    K["std_ratio"] = (min(ratio), max(ratio))
    K["std_curve"] = std
    tmv = tm[tm["matchId"].isin(vid)]
    acc_rows, K["acc"] = [], {}
    for mnt in (10, 15, 20, 25):
        r = {"시점": f"{mnt}분"}
        t = tmv[tmv["minute"] == mnt]
        r["팀 전체"] = sign_acc(t["teamGoldGap"], t["blueWin"])
        for l in C.LANES:
            d = blue_f[(blue_f["lane"] == l) & (blue_f["minute"] == mnt)]
            r[l] = sign_acc(d["gold"], d["win"])
        K["acc"][mnt] = r
        acc_rows.append({k: (f"{v * 100:.1f}%" if isinstance(v, float) else v) for k, v in r.items()})
    T["acc"] = pd.DataFrame(acc_rows)
    K["acc_curve_team"] = tmv.groupby("minute").apply(lambda d: sign_acc(d["teamGoldGap"], d["blueWin"]))
    K["acc_curve_lane"] = {l: blue_f[blue_f["lane"] == l].groupby("minute").apply(
        lambda d: sign_acc(d["gold"], d["win"])) for l in C.LANES}

    # ---- 2.8 이벤트 피처의 희소성 (같은 행 집합에서 세 방식 비교)
    sp = D["sparse"]
    rows = []
    for l in C.LANES:
        for f in C.LANE_FEATURES[l]:
            if f not in EVENT_FEATS:
                continue
            r = {"라인": l, "피처": f}
            for mode, name in (("delta", "1분 증감"), ("cum", "누적"), ("gap", "누적 격차")):
                for scope in (SPARSE_MINUTE, "all"):
                    z, n = sp.get((l, f, mode, scope), (0, 0))
                    r[f"{name}|{scope}"] = z / n * 100 if n else np.nan
            rows.append(r)
    sdf = pd.DataFrame(rows)
    K["sparse"] = sdf
    # 실제 분석 시점 범위 (종료 프레임 제외로 최대 39분)
    rng = f"{int(feat['minute'].min())}~{int(feat['minute'].max())}분"
    K["minute_range"] = rng
    cols = [("1분 증감", SPARSE_MINUTE), ("누적", SPARSE_MINUTE), ("누적 격차", SPARSE_MINUTE),
            ("1분 증감", "all"), ("누적 격차", "all")]
    T["sparse"] = pd.DataFrame([[r["라인"], r["피처"]] + [f"{r[f'{a}|{b}']:.0f}%" for a, b in cols] for r in rows],
                               columns=["라인", "피처", f"1분 증감 ({SPARSE_MINUTE}분)", f"누적 ({SPARSE_MINUTE}분)",
                                        f"누적 격차 ({SPARSE_MINUTE}분)", f"1분 증감 ({rng})", f"누적 격차 ({rng})"])
    K["sparse_mean"] = {(a, b): sdf[f"{a}|{b}"].mean() for a, b in cols}

    # ---- 2.9 솔로킬·솔로데스 (정의상 관계 확인)
    nj = feat[feat["lane"] != "JUNGLE"]
    # 블루 행: soloDeaths_gap = 솔로데스(블루) - 솔로데스(레드) = 솔로킬(레드) - 솔로킬(블루) = -soloKills_gap
    K["solo_identity"] = float(np.mean(np.isclose(nj["soloKills"], -nj["soloDeaths"])))
    K["solo_r"] = float(nj[["soloKills", "soloDeaths"]].corr().iloc[0, 1])

    # ---- 2.10 피처와 골드 격차의 상관 (라인별, 15분) / 피처 간 상관
    d15 = feat[feat["minute"] == SPARSE_MINUTE]
    K["gold_corr"], pair_rows, K["corr_mat"] = {}, [], {}
    allf = sorted({f for fs in C.LANE_FEATURES.values() for f in fs}, key=lambda f: FEAT_COLS.index(f))
    for l in C.LANES:
        cm = d15[d15["lane"] == l][["gold"] + C.LANE_FEATURES[l]].corr()
        K["corr_mat"][l] = cm
        gc = cm["gold"].drop("gold")
        K["gold_corr"][l] = gc
        fc = cm.drop(index="gold", columns="gold").abs()
        fc = fc.where(np.triu(np.ones(fc.shape, dtype=bool), 1)).stack().sort_values(ascending=False)
        pair_rows.append((l, ", ".join(f"{a}–{b} ({v:.2f})" for (a, b), v in fc.head(3).items())))
    gcm = pd.concat(K["gold_corr"], axis=1).reindex(allf)
    T["gold_corr"] = gcm.apply(lambda c: c.map(lambda v: "" if pd.isna(v) else f"{v:+.2f}")).reset_index() \
        .rename(columns={"index": "피처"})
    T["pairs"] = pd.DataFrame(pair_rows, columns=["라인", f"{SPARSE_MINUTE}분 피처 간 상관 상위 3쌍 (|r|)"])
    K["gold_corr_top"] = {l: K["gold_corr"][l].abs().sort_values(ascending=False).head(3) for l in C.LANES}
    return K, T


# ---------------------------------------------------------------- 3. 그림
def direct_labels(ax, items, min_gap):
    items = sorted(items, key=lambda t: t[1])
    placed = []
    for x, y, text, color in items:
        ly = max(y, placed[-1] + min_gap) if placed else y
        placed.append(ly)
        ax.plot([x], [y], "o", ms=5, color=color, mec=SURF, mew=1.5)
        ax.annotate(text, (x, y), xytext=(x + 0.8, ly), textcoords="data", va="center", fontsize=9,
                    color=INK2, fontweight="bold", arrowprops=dict(arrowstyle="-", color=color, lw=1.2, shrinkA=0, shrinkB=3))


def save(fig, out, name):
    fig.savefig(os.path.join(out, name))
    plt.close(fig)


def fig_duration(games, out):
    q = games[games["queueId"] == 420]["duration_sec"] / 60
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    ax.hist(q, bins=np.arange(np.floor(q.min()), np.ceil(q.max()) + 1, 1), color=BLUE, edgecolor=SURF, linewidth=1)
    for x, t in [(C.MIN_GAME_SEC / 60, "20분"), (C.MAX_GAME_SEC / 60, "40분")]:
        ax.axvline(x, color=INK2, lw=1, ls="--")
        ax.text(x, ax.get_ylim()[1] * 0.95, f" {t}", color=INK2, fontsize=9, va="top")
    ax.set(title="솔로랭크 게임 길이 분포 (점선: 분석 구간)", xlabel="게임 길이 (분)", ylabel="게임 수")
    save(fig, out, "fig_01_duration.png")


def fig_events(kill_min, durations_sec, elites, out):
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), gridspec_kw={"width_ratios": [1, 1.2]})
    ax = axes[0]
    s = pd.Series(kill_min).sort_index()
    s = s[s.index < C.MAX_GAME_SEC // 60]
    # 분모: 그 1분 구간이 끝날 때까지 진행 중인 게임 수 (끝난 게임을 0으로 세지 않음)
    alive = pd.Series({m: int((durations_sec >= (m + 1) * 60).sum()) for m in s.index})
    s = (s / alive)[alive >= 0.3 * len(durations_sec)]
    ax.plot(s.index, s.values, color=BLUE)
    ax.set(title="분당 챔피언 처치 수 (진행 중인 게임 기준, 30% 이상 남은 구간)", xlabel="경과 시간 (분)",
           ylabel="킬 / 분")
    ax = axes[1]
    order = [("HORDE", "공허 유충"), ("RIFTHERALD", "전령"), ("DRAGON", "드래곤"), ("BARON_NASHOR", "바론")]
    for i, (mt, name) in enumerate(order):
        t = elites.loc[elites["monster"] == mt, "minute"]
        if t.empty:
            continue
        h, edges = np.histogram(t, bins=np.arange(0, 42.5, 0.5))
        w = h / h.max() * 0.38
        ax.fill_between(edges[:-1], i - w, i + w, step="post", color=LIGHT, lw=0)
        ax.plot([t.median()] * 2, [i - 0.3, i + 0.3], color=INK, lw=2)
        ax.text(t.median(), i + 0.34, f"중앙값 {t.median():.1f}분", fontsize=8, color=INK2, ha="center", va="bottom")
    ax.set_yticks(range(len(order)), [n for _, n in order])
    ax.set(title="오브젝트 처치 시점 분포", xlabel="경과 시간 (분)")
    ax.set_xlim(0, 42); ax.set_ylim(-0.5, len(order) - 0.2); ax.grid(axis="y", visible=False)
    fig.tight_layout(); save(fig, out, "fig_02_events.png")


def fig_position_stats(players, out):
    p = players.copy()
    for c in ("gold", "cs", "dmgToChamps", "dmgTaken", "visionScore"):
        p[c + "_pm"] = p[c] / p["duration_min"]
    panels = [("gold_pm", "분당 골드"), ("cs_pm", "분당 CS"), ("dmgToChamps_pm", "분당 가한 피해"),
              ("dmgTaken_pm", "분당 받은 피해"), ("visionScore_pm", "분당 시야 점수"), ("deaths", "데스")]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.2))
    for ax, (col, name) in zip(axes.flat, panels):
        data = [p.loc[p["position"] == pos, col].dropna().values for pos in POS_ORDER]
        bp = ax.boxplot(data, widths=0.5, patch_artist=True, showfliers=False, medianprops=dict(color=INK, lw=2),
                        whiskerprops=dict(color=MUTED), capprops=dict(color=MUTED), boxprops=dict(edgecolor=SURF, lw=2))
        for b in bp["boxes"]:
            b.set_facecolor(LIGHT)
        ax.set_xticks(range(1, 6), [POS_NAME[x] for x in POS_ORDER])
        ax.set_title(name); ax.grid(axis="x", visible=False)
    fig.suptitle("포지션별 게임 종료 시점 지표 (상자: 사분위, 선: 중앙값)", x=0.01, ha="left",
                 fontsize=12, fontweight="bold", color=INK)
    fig.tight_layout(); save(fig, out, "fig_03_position_stats.png")


def fig_gap_std(K, out):
    std, tmax = K["std_curve"], K["tmax"]
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    items = []
    for l in C.LANES:
        s = std[l][(std.index >= C.MIN_MINUTE) & (std.index <= tmax)]
        ax.plot(s.index, s.values, color=LANE_COLOR[l])
        items.append((s.index[-1], s.values[-1], l, LANE_COLOR[l]))
    direct_labels(ax, items, min_gap=ax.get_ylim()[1] * 0.06)
    ax.set(title="라인별 누적 골드 격차의 표준편차", xlabel="경과 시간 (분)", ylabel="표준편차 (골드)")
    ax.set_xlim(C.MIN_MINUTE, tmax + 4)
    save(fig, out, "fig_04_gap_std.png")


def fig_gap_win(K, out):
    tmax = K["tmax"]
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    cut = lambda s: s[(s.index >= C.MIN_MINUTE) & (s.index <= tmax)]
    s = cut(K["acc_curve_team"])
    ax.plot(s.index, s.values * 100, color=INK2, ls="--", lw=1.5)
    items = [(s.index[-1], s.values[-1] * 100, "팀 전체", INK2)]
    for l in C.LANES:
        s = cut(K["acc_curve_lane"][l])
        ax.plot(s.index, s.values * 100, color=LANE_COLOR[l])
        items.append((s.index[-1], s.values[-1] * 100, l, LANE_COLOR[l]))
    ax.axhline(50, color=AXIS, lw=1)
    ax.set_ylim(45, 100)
    ax.axvline(20, color=MUTED, lw=1.2, ls=":")   # 본문에서 쓰는 시점 (모든 게임이 진행 중인 마지막 분)
    ax.text(20.3, 97, "20분", fontsize=9, color=MUTED, va="top")
    direct_labels(ax, items, min_gap=3.5)
    ax.set(title="골드 우위의 승패 예측 정확도", xlabel="경과 시간 (분)", ylabel="정확도 (%)")
    ax.set_xlim(C.MIN_MINUTE, tmax + 4)
    save(fig, out, "fig_05_gap_win.png")


def fig_sparsity(K, out):
    sdf = K["sparse"]
    keys = [f"{m}|{SPARSE_MINUTE}" for m in ("1분 증감", "누적", "누적 격차")]
    agg = sdf.groupby("피처")[keys].mean().sort_values(keys[0])
    fig, ax = plt.subplots(figsize=(8, 4.6))
    y = np.arange(len(agg))
    for i, (col, color, name) in enumerate(zip(keys, ["#c3c2b7", LIGHT, BLUE],
                                               ["1분 증감 (샘플 코드 '시점')", "누적", "누적 격차 (본 연구)"])):
        ax.barh(y + (i - 1) * 0.27, agg[col], height=0.26, color=color, label=name)
    ax.set_yticks(y, agg.index)
    ax.set_xlim(0, 100)
    ax.set(title=f"{SPARSE_MINUTE}분 시점 이벤트 피처 값이 0인 비율 (라인 평균)", xlabel="0인 비율 (%)")
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    ax.grid(axis="y", visible=False)
    save(fig, out, "fig_06_sparsity.png")


def fig_corr(K, out):
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("div", [RED, "#f2a5a4", NEUTRAL, LIGHT, BLUE])
    fig, axes = plt.subplots(2, 2, figsize=(13, 11.5))
    for ax, l in zip(axes.flat, C.LANES):
        cm = K["corr_mat"][l]
        cols = list(cm.columns)
        ax.imshow(cm.values, cmap=cmap, vmin=-1, vmax=1)
        for i in range(len(cols)):
            for j in range(len(cols)):
                v = cm.values[i, j]
                ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=6.5, color="#ffffff" if abs(v) > 0.7 else INK)
        ax.set_xticks(range(len(cols)), cols, rotation=60, ha="right", fontsize=8)
        ax.set_yticks(range(len(cols)), cols, fontsize=8)
        ax.grid(False); ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(l)
    fig.suptitle(f"{SPARSE_MINUTE}분 시점 누적 격차 간 상관계수 (파랑 +1, 빨강 −1, 첫 행·열 = 골드 격차)",
                 x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK)
    fig.tight_layout(); save(fig, out, "fig_07_corr.png")


# ---------------------------------------------------------------- 4. 보고서
def md_table(df):
    cols = [c if isinstance(c, str) else " ".join(map(str, c)) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(f"{v:.1f}" if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(lines)


def findings(K):
    f = []
    f.append(f"**분석 대상**: 수집된 {K['n_all']:,}게임에서 솔로랭크가 아닌 게임 {K['n_other_q']:,}건"
             + (f", 20분 미만 {K['n_under']:,}건" if K["n_under"] else "")
             + f", {C.MAX_GAME_SEC // 60}분 초과 {K['n_over']:,}건(솔로랭크의 {K['over_share']:.1f}%)"
             + (f", 다시하기 {K['n_remake']:,}건" if K["n_remake"] else "")
             + (f", 기타 {K['n_other']:,}건" if K["n_other"] else "")
             + f"을 제외한 **{K['n_valid']:,}게임**을 분석한다."
             + ("" if K["n_under"] or K["n_remake"] else " 수집 데이터에는 20분 미만 게임과 다시하기 게임이 없다."))
    ymd = lambda d: f"{d.year}년 {d.month}월 {d.day}일"
    s = f"**수집 기간**: 유효 게임의 생성 시각은 {ymd(K['period'][0])}부터 {ymd(K['period'][1])}까지이다(KST)."
    if K.get("n_challengers"):
        s += (f" 챌린저 명단은 {K['n_ch_lines']}명이나 중복 {K['n_ch_dup']}명을 제외하면 {K['n_challengers']}명이며"
              if K["n_ch_dup"] else f" 챌린저 명단은 {K['n_challengers']}명이며")
        s += (" 모두 유효 게임에 등장한다. " if K["n_ch_appear"] == K["n_challengers"]
              else f" 그중 {K['n_ch_appear']}명이 유효 게임에 등장한다. ")
        s += f"한 게임에 챌린저가 1명만 있는 게임이 {K['ch_one']:.0f}%로, 나머지 참가자 대부분은 명단 밖의 플레이어이다."
    f.append(s)
    fd = ", ".join(f"{int(k):+d}개 {v:,}게임" for k, v in sorted(K["frame_diff"].items()))
    f.append(f"**데이터 품질**: 전체 {K['n_all']:,}게임 모두 매치와 타임라인의 게임 식별자가 대응하고"
             if K["n_tl"] == K["n_all"] else f"**데이터 품질**: {K['n_tl']:,}/{K['n_all']:,}게임에 타임라인이 있고")
    if not K["n_frame_bad"]:
        f[-1] += " 포지션 10명이 완비되었고 프레임 수도 모두 기대값과 같다."
    else:
        f[-1] += f" 포지션 10명이 완비되었다. 타임라인 프레임 수는 {K['n_frame_bad']:,}게임에서 기대값(⌊게임 길이⌋+2)과 달랐다({fd})."
        if K["frame_bad_exact_min"] == K["n_frame_bad"]:
            f[-1] += (" 이 게임들은 모두 게임 길이가 정확히 분 단위(나머지 0초)로 끝나, 마지막 분 프레임과 종료 프레임이 "
                      "하나로 합쳐진 경우로 데이터 결함은 아니다. 다만 추출 코드는 마지막 프레임을 종료 프레임으로 보고 제외하므로, "
                      f"유효 게임 중 {K['n_lost_minute']:,}게임은 마지막 1분이 분석에서 빠진다(분석 행의 극히 일부).")
        else:
            f[-1] += f" 이로 인해 유효 게임 중 {K['n_lost_minute']:,}게임은 마지막 1분이 분석에서 빠진다."
    f.append(f"**이벤트 귀속**: 포탑 방패 파괴의 {K['plate0']:.0f}%는 처치자가 없어(미니언) 개인에게 귀속할 수 없으므로 "
             f"방패는 '자기 라인에서 파괴된 상대 방패 수'로 집계한다. 와드 이벤트에는 시야 와드 외에 "
             f"{', '.join(K['ward_other_types'])} 유형(티모 버섯, 챔피언 스킬 설치물, 룬으로 생긴 와드 등)이 섞여 있어 설치의 "
             f"{K['ward_other']['placed']:.0f}%, 제거의 {K['ward_other']['killed']:.0f}%를 차지한다. 와드 피처는 플레이어가 직접 "
             "설치하는 시야 와드 4종(와드 토템, 시야 와드, 제어 와드, 망원형 개조)만 센다. "
             f"협곡의 전령과 공허 유충은 게임당 각각 {K['herald_mean']:.2f}회, {K['grub_mean']:.2f}회 처치되어, 둘을 합치면 "
             f"{K['grub_share']:.0f}%가 공허 유충이 된다. 성격이 다른 두 오브젝트를 구분하기 위해 처치 관여를 "
             "heraldTakedowns와 grubTakedowns로 나누어 센다.")
    P = K["pos"]
    f.append(f"**포지션별 역할 차이**: 분당 골드는 {P['gold_max']}가 가장 높고 {P['gold_min']}가 가장 낮다. "
             f"시야 점수는 {P['vision_max']}, 어시스트는 {P['assist_max']}가 가장 높고, 받은 피해는 {P['taken_top2'][0]}와 "
             f"{P['taken_top2'][1]} 순으로 크다. 승리 팀과 패배 팀의 분당 골드 차이는 "
             + ", ".join(f"{k} {v:+d}" for k, v in P["wl_gap"].items())
             + "로 포지션마다 다르다. 지표 수준이 포지션마다 다르므로 라인별 모델과 맞상대 대비 격차가 필요하다.")
    if "std_ratio" in K:
        a = K["acc"]
        lanes20 = [a[20][l] * 100 for l in C.LANES]
        f.append(f"**격차 분산의 시간 증가**: 라인별 누적 골드 격차의 표준편차는 5분 대비 25분에 "
                 f"{K['std_ratio'][0]:.1f}~{K['std_ratio'][1]:.1f}배 커진다. 같은 격차도 시점에 따라 의미가 다르므로 "
                 "라인·분 단위 z-score 정규화가 필요하다.")
        f.append(f"**개인 격차와 팀 승패**: 20분 시점 팀 전체 골드 격차의 부호는 승패를 {a[20]['팀 전체'] * 100:.1f}% 맞히지만, "
                 f"개별 라인의 골드 격차는 {min(lanes20):.1f}~{max(lanes20):.1f}%에 그친다"
                 f"(최고 {max(C.LANES, key=lambda l: a[20][l])}, 최저 {min(C.LANES, key=lambda l: a[20][l])}). "
                 "한 라인의 우위만으로는 승패가 정해지지 않으며, 라인마다 승패와 연결되는 정도가 다르다.")
        m = K["sparse_mean"]
        f.append(f"**이벤트 피처의 희소성**: 같은 {SPARSE_MINUTE}분 시점 행에서 이벤트 피처가 0인 비율은 평균적으로 "
                 f"1분 증감(샘플 코드의 '시점' 방식) {m[('1분 증감', SPARSE_MINUTE)]:.0f}%, "
                 f"누적 {m[('누적', SPARSE_MINUTE)]:.0f}%, 누적 격차 {m[('누적 격차', SPARSE_MINUTE)]:.0f}%이다. "
                 f"{K['minute_range']} 전체에서도 1분 증감 {m[('1분 증감', 'all')]:.0f}%, 누적 격차 {m[('누적 격차', 'all')]:.0f}%로, "
                 "1분 증감 방식은 대부분의 행에 정보가 없다.")
        f.append(f"**솔로킬과 솔로데스**: 맞상대 격차로 바꾸면 나의 솔로킬은 정의상 상대의 솔로데스와 같은 사건이므로 "
                 f"soloDeaths 격차 = −soloKills 격차가 행의 {K['solo_identity'] * 100:.1f}%에서 정확히 성립하고 상관은 "
                 f"r = {K['solo_r']:.3f}이다. 데이터의 특성이 아니라 정의에서 나오는 완전 공선이므로 soloDeaths는 피처에서 제외한다.")
        tops = "; ".join(f"{l} " + ", ".join(f"{k}({K['gold_corr'][l][k]:+.2f})" for k in K["gold_corr_top"][l].index)
                         for l in C.LANES)
        f.append(f"**라인별로 골드와 함께 움직이는 행동**: {SPARSE_MINUTE}분 시점 골드 격차와 상관이 가장 큰 피처 3개는 "
                 f"{tops}이다. 상위 피처의 구성과 크기가 라인마다 다르다는 점은 라인별 모델(Q1)의 출발점이 된다. "
                 "다만 상관은 다른 피처를 통제하지 않은 값이므로, 행동별 기여는 3장의 회귀 계수로 판단한다.")
    return f


def write_md(out, K, T, data_dir):
    s = ["# 데이터 탐색적 분석 (EDA)\n",
         f"> 분석 대상: 유효 게임 {K['n_valid']:,}건 (솔로랭크, {C.MIN_GAME_SEC // 60}~{C.MAX_GAME_SEC // 60}분). "
         f"데이터 품질 점검(2절)만 수집된 전체 게임을 대상으로 한다. `python eda.py --data-dir {data_dir}` 로 재생성한다.\n",
         "## 주요 발견\n", "\n".join(f"{i}. {x}" for i, x in enumerate(findings(K), 1)) + "\n",
         "## 1. 분석 대상과 데이터 개요\n", "**[표] 분석 대상 선정**\n", md_table(T["flow"]) + "\n",
         "**[표] 데이터 개요 (유효 게임)**\n", md_table(T["overview"]) + "\n", "![게임 길이](fig_01_duration.png)\n",
         "## 2. 데이터 품질 (전체 게임)\n", md_table(T["quality"]) + "\n"]
    if "frame_bad" in T:
        s += ["**[표] 프레임 수 불일치 게임의 게임 길이 (60초로 나눈 나머지, 초)**\n", md_table(T["frame_bad"]) + "\n"]
    s += ["## 3. 이벤트 귀속과 피처 정의\n", md_table(T["attrib"]) + "\n",
          "**[표] 와드 이벤트의 wardType 구성 (유효 게임)**\n", md_table(T["wards"]) + "\n",
          "## 4. 포지션별 게임 종료 시점 지표\n", md_table(T["position"]) + "\n", "![포지션별 지표](fig_03_position_stats.png)\n",
          "## 5. 타임라인 이벤트와 오브젝트\n", "![이벤트](fig_02_events.png)\n",
          "**[표] 오브젝트 선취와 승패**\n", md_table(T["first"]) + "\n"]
    if "std" in T:
        s += ["## 6. 분 단위 골드 격차\n", "**[표] 누적 골드 격차의 표준편차 (골드)**\n", md_table(T["std"]) + "\n",
              "![격차 표준편차](fig_04_gap_std.png)\n", "**[표] 골드 격차 부호의 승패 일치율 (격차 0 제외)**\n",
              md_table(T["acc"]) + "\n", "![격차와 승패](fig_05_gap_win.png)\n",
              "## 7. 피처 특성\n",
              f"**[표] 이벤트 피처 값이 0인 비율 (같은 행 집합에서 세 가지 추출 방식 비교)**\n",
              md_table(T["sparse"]) + "\n", "![희소성](fig_06_sparsity.png)\n",
              f"**[표] {SPARSE_MINUTE}분 시점 골드 격차와 피처 격차의 상관 (빈칸: 해당 라인 미사용 피처, 또는 그 시점까지 값이 모두 0이라 계산 불가)**\n",
              md_table(T["gold_corr"]) + "\n", "**[표] 피처 간 상관 상위 쌍**\n", md_table(T["pairs"]) + "\n",
              "![상관](fig_07_corr.png)\n"]
    with open(os.path.join(out, "EDA.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(s))


# ---------------------------------------------------------------- main
def load_challengers(data_dir, path):
    """챌린저 puuid 명단 (파일의 줄 순서 그대로, 중복 포함). 없으면 빈 리스트"""
    return find_challengers(data_dir, path) or []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    ap.add_argument("--out", default="eda")
    ap.add_argument("--max-files", type=int, default=None)
    ap.add_argument("--workers", type=int, default=None, help="병렬 프로세스 수 (기본: min(CPU 수 - 1, 12))")
    ap.add_argument("--challengers", default=None, help="챌린저 puuid 목록 파일 (기본: 데이터 폴더 또는 프로젝트 최상위의 puuid_challengers.txt)")
    ap.add_argument("--rebuild", action="store_true", help="캐시를 무시하고 파일을 다시 읽음")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    setup_style()
    t0 = time.time()

    pairs = find_pairs(args.data_dir)
    if args.max_files:
        pairs = pairs[:args.max_files]
    if not pairs:
        raise SystemExit(f"'{args.data_dir}' 에서 match 파일을 찾지 못했습니다.")
    cache = cache_path(args.out, args.data_dir, pairs)
    if os.path.exists(cache) and not args.rebuild:
        stage(f"1/3 저장된 수집 결과 사용: {cache}  (다시 읽으려면 --rebuild)", t0)
        with open(cache, "rb") as f:
            D = pickle.load(f)
    else:
        stage("1/3 match·timeline 파일 읽기", t0)
        D = collect(pairs, args.workers or max(1, min((os.cpu_count() or 2) - 1, 12)))
        with open(cache, "wb") as f:
            pickle.dump(D, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"  게임 {len(D['games']):,}개, 분 단위 행 {len(D['feat']):,}개", flush=True)

    stage("2/3 표·수치 계산", t0)
    K, T = analyze(D, load_challengers(args.data_dir, args.challengers))

    stage("3/3 그림·보고서", t0)
    fig_duration(D["games"], args.out)
    fig_position_stats(D["players"], args.out)
    if not D["feat"].empty:
        fig_events(D["kill_min"], D["games"].loc[D["games"]["valid"] == 1, "duration_sec"], D["elites"], args.out)
        fig_gap_std(K, args.out)
        fig_gap_win(K, args.out)
        fig_sparsity(K, args.out)
        fig_corr(K, args.out)
    write_md(args.out, K, T, args.data_dir)
    stage(f"완료 → {os.path.join(args.out, 'EDA.md')}", t0)


if __name__ == "__main__":
    main()

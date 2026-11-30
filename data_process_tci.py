"""
TCI 학습용 타겟 변수(y)와 라인별 피처(x) 추출 코드
- data_process_sample.py 의 구조(get_default_match_data -> 라인별 feature 함수 -> main)를 따른다.

[설계]
  1) 방식 통일: 모든 값은 '누적 격차(cumulative gap)'
       누적 : x(t) = 0~t분까지 쌓인 값              (샘플 코드 1번 방식)
       격차 : gap(t) = x_my(t) - x_opp(t)           (샘플 코드 2번 방식)
       이벤트(킬, 와드, 오브젝트)도 분마다 누적한 뒤 격차를 취한다 (샘플 코드 4번 방식 + 격차)
     블루 관점 = 블루 - 레드, 레드 관점 = 레드 - 블루
  2) 타겟 변수(y): 모든 라인 공통으로 '누적 골드 격차' (goldDiffCum)
     -> 골드(totalGold)와 골드 파생 지표는 피처에 절대 넣지 않는다 (자기 참조 방지)
  3) BOTTOM: ADC(teamPosition=BOTTOM) + SPT(teamPosition=UTILITY) 듀오의 합산
     개인 값도 함께 저장하므로  듀오 격차 = ADC 격차 + SPT 격차  가 정확히 성립한다.

[출력]  (게임, 라인, 진영, 분) 한 행
  tci_dataset_raw.csv : 누적 격차 원값
  tci_dataset_z.csv   : (라인, 분) 단위 z-score 정규화 값  -> 모델 학습에 사용

[실행]
  python data_process_tci.py                            # match_data/ 아래 전체 파일쌍
  python data_process_tci.py --max-files 1              # 첫 번째 파일쌍만 (빠른 확인용)
  python data_process_tci.py --data-dir 다른폴더 --out-dir 결과폴더
"""
import argparse
import gzip
import json
import os
import re

import numpy as np
import pandas as pd

LANES = ["TOP", "JUNGLE", "MIDDLE", "BOTTOM"]
LANE_TYPE = {"TOP": "TOP_LANE", "MIDDLE": "MID_LANE", "BOTTOM": "BOT_LANE", "JUNGLE": None}
# 와드 피처로 세는 시야 와드 4종 (티모 버섯, UNDEFINED = 챔피언 스킬 설치물·룬으로 생긴 와드 등은 제외)
VISION_WARDS = ("YELLOW_TRINKET", "SIGHT_WARD", "CONTROL_WARD", "BLUE_TRINKET")

# 타겟 변수
TARGET = "goldDiffCum"

# 라인별 피처 (모두 누적 격차). gold 는 타겟이므로 어느 라인에도 없다.
LANE_FEATURES = {
    "TOP":    ["kills", "deaths", "assists", "soloKills", "cs", "xp", "dmgToChamps", "dmgTaken",
               "killPart", "turretPlates", "towerTakedowns", "heraldTakedowns", "grubTakedowns"],
    "JUNGLE": ["kills", "deaths", "assists", "jungleCs", "xp", "dmgToChamps", "killPart",
               "towerTakedowns", "dragonTakedowns", "heraldTakedowns", "grubTakedowns",
               "baronTakedowns", "wardsPlaced", "wardsKilled", "ccTime"],
    "MIDDLE": ["kills", "deaths", "assists", "soloKills", "cs", "xp", "dmgToChamps",
               "dmgTaken", "killPart", "ccTime", "turretPlates", "towerTakedowns",
               "dragonTakedowns"],
    "BOTTOM": ["kills", "deaths", "assists", "soloKills", "cs", "xp", "dmgToChamps",
               "dmgTaken", "ccTime", "wardsPlaced", "wardsKilled", "turretPlates",
               "towerTakedowns", "dragonTakedowns"],
}
ALL_STATS = ["gold"] + sorted({f for v in LANE_FEATURES.values() for f in v})

# 분석 범위 (선행연구와 동일)
MIN_GAME_SEC, MAX_GAME_SEC = 20 * 60, 40 * 60
MIN_MINUTE, MAX_MINUTE = 5, 40


# =============================================================================
# 1. 기본 정보 (샘플 코드의 get_default_match_data 를 확장)
# =============================================================================
def get_default_match_data(match, timeline, challengers):
    data = {}
    data["matchId"] = match["metadata"]["matchId"]
    data["gameDurationSec"] = match["info"]["gameDuration"]
    data["numFrames"] = len(timeline["info"]["frames"])
    tmp_teamId = match["info"]["participants"][0]["teamId"]
    tmp_win = match["info"]["participants"][0]["win"]
    data["blueWin"] = tmp_win if tmp_teamId == 100 else (not tmp_win)

    # 라인별 틀: BOTTOM 은 ADC / SPT 두 명이므로 dict 로 둔다 (샘플 코드와 동일)
    for lane in LANES:
        data[lane] = {"blue": {"feature": {}}, "red": {"feature": {}}}
    for side in ("blue", "red"):
        data["BOTTOM"][side]["participantId"] = {}
        data["BOTTOM"][side]["puuid"] = {}
        data["BOTTOM"][side]["challengerPuuid"] = {}

    # 라인 구분은 teamPosition 으로 한다
    for p in match["info"]["participants"]:
        team = p["teamId"]
        side = "blue" if team == 100 else "red"
        pos = p["teamPosition"]
        pid, puid = p["participantId"], p["puuid"]
        chall = puid if puid in challengers else None

        if pos in ("TOP", "MIDDLE", "JUNGLE"):
            data[pos][side]["teamId"] = team
            data[pos][side]["participantId"] = pid
            data[pos][side]["puuid"] = puid
            data[pos][side]["challengerPuuid"] = chall
        elif pos in ("BOTTOM", "UTILITY"):
            role = "ADC" if pos == "BOTTOM" else "SPT"
            data["BOTTOM"][side]["teamId"] = team
            data["BOTTOM"][side]["participantId"][role] = pid
            data["BOTTOM"][side]["puuid"][role] = puid
            data["BOTTOM"][side]["challengerPuuid"][role] = chall
        else:
            raise ValueError(f"{data['matchId']}: 알 수 없는 teamPosition '{pos}'")
    return data


def lane_pids(data, lane, side):
    """라인 unit 의 participantId 리스트 (BOTTOM 은 [ADC, SPT])"""
    pid = data[lane][side]["participantId"]
    return [pid["ADC"], pid["SPT"]] if lane == "BOTTOM" else [pid]


def team_pids(data, side):
    return [p for lane in LANES for p in lane_pids(data, lane, side)]


# =============================================================================
# 2. 참가자 개인별 분 단위 누적 지표
#    라인 값은 개인 값의 합으로 만든다 (BOTTOM = ADC + SPT)
# =============================================================================
def get_participant_cumulative(timeline, data):
    """반환: cum[pid][stat] = [0분, 1분, 2분, ...] 누적값 리스트"""
    # 참가자별 소속 정보
    info = {}
    for lane in LANES:
        for side in ("blue", "red"):
            opp = "red" if side == "blue" else "blue"
            for pid in lane_pids(data, lane, side):
                info[pid] = {
                    "lane": lane,
                    "teamId": 100 if side == "blue" else 200,
                    "unit": set(lane_pids(data, lane, side)),   # 나(와 듀오)
                    "opp": set(lane_pids(data, lane, opp)),     # 맞상대 (듀오)
                }
    pids = list(info)

    event_keys = ["kills", "deaths", "assists", "soloKills", "wardsPlaced", "wardsKilled",
                  "lanePlates", "towerTakedowns", "dragonTakedowns",
                  "heraldTakedowns", "grubTakedowns", "baronTakedowns"]
    count = {p: {k: 0 for k in event_keys} for p in pids}
    team_kills = {100: 0, 200: 0}
    cum = {p: {k: [] for k in ALL_STATS} for p in pids}

    for frame in timeline["info"]["frames"]:
        # ---------------- (a) 이벤트 누적 (샘플 코드 4번 방식)
        for e in frame.get("events", []):
            etype = e.get("type")
            killer = e.get("killerId")
            assists = set(e.get("assistingParticipantIds", []) or [])

            if etype == "CHAMPION_KILL":
                victim = e.get("victimId")
                if killer in info:
                    team_kills[info[killer]["teamId"]] += 1
                    count[killer]["kills"] += 1
                    # 솔로킬: 피해자가 맞상대이고, 어시스트가 내 unit 안에서만 나온 킬
                    # (BOTTOM 은 2:2 교전에서 아군 정글/미드 관여 없이 낸 킬)
                    if victim in info[killer]["opp"] and assists <= info[killer]["unit"]:
                        count[killer]["soloKills"] += 1
                for a in assists:
                    if a in info:
                        count[a]["assists"] += 1
                if victim in info:
                    count[victim]["deaths"] += 1
                # 참고: soloDeaths 는 만들지 않는다. 격차 기준에서
                #       soloDeaths 격차 = -soloKills 격차 (나의 솔로킬 = 상대의 솔로데스) 이므로 완전 공선

            elif etype == "WARD_PLACED":
                creator = e.get("creatorId")
                if creator in info and e.get("wardType") in VISION_WARDS:
                    count[creator]["wardsPlaced"] += 1

            elif etype == "WARD_KILL":
                if killer in info and e.get("wardType") in VISION_WARDS:
                    count[killer]["wardsKilled"] += 1

            elif etype == "TURRET_PLATE_DESTROYED":
                # killerId 의 약 39%가 미니언(0) -> 개인이 아닌 '자기 라인' 단위로 집계
                # teamId = 방패를 잃은 팀 -> 상대 팀 방패가 내 라인에서 깨졌으면 +1
                for p in pids:
                    lt = LANE_TYPE[info[p]["lane"]]
                    if lt and e.get("laneType") == lt and e.get("teamId") != info[p]["teamId"]:
                        count[p]["lanePlates"] += 1

            elif etype == "BUILDING_KILL":
                if e.get("buildingType") == "TOWER_BUILDING":
                    for p in ({killer} | assists) & set(pids):
                        count[p]["towerTakedowns"] += 1

            elif etype == "ELITE_MONSTER_KILL":
                key = {"DRAGON": "dragonTakedowns", "RIFTHERALD": "heraldTakedowns",
                       "HORDE": "grubTakedowns", "BARON_NASHOR": "baronTakedowns"
                       }.get(e.get("monsterType"))
                if key:
                    for p in ({killer} | assists) & set(pids):
                        count[p][key] += 1

        # ---------------- (b) participantFrames 누적값 (샘플 코드 1번 방식)
        pf = frame["participantFrames"]
        for p in pids:
            f, c = pf[str(p)], cum[p]
            c["gold"].append(f["totalGold"])
            c["xp"].append(f["xp"])
            c["cs"].append(f["minionsKilled"])
            c["jungleCs"].append(f["jungleMinionsKilled"])
            c["ccTime"].append(f["timeEnemySpentControlled"])
            c["dmgToChamps"].append(f["damageStats"]["totalDamageDoneToChampions"])
            c["dmgTaken"].append(f["damageStats"]["totalDamageTaken"])
            for k in ["kills", "deaths", "assists", "soloKills", "wardsPlaced", "wardsKilled",
                      "towerTakedowns", "dragonTakedowns", "heraldTakedowns", "grubTakedowns", "baronTakedowns"]:
                c[k].append(count[p][k])
            # 라인 단위 방패 수를 unit 인원으로 나눠 배분 (BOTTOM: ADC/SPT 각 1/2)
            c["turretPlates"].append(count[p]["lanePlates"] / len(info[p]["unit"]))
            tk = team_kills[info[p]["teamId"]]
            c["killPart"].append((count[p]["kills"] + count[p]["assists"]) / tk if tk else 0.0)
    return cum


# =============================================================================
# 3. 라인별 타겟/피처 추출 (샘플 코드의 get_top_features 를 4개 라인으로 일반화)
# =============================================================================
def get_lane_features(lane, data, cum):
    """data[lane][side]["feature"] 에 분 단위 누적 격차 리스트를 채운다.

    feature 키
      goldDiffCum            : 타겟 y  (블루: 블루-레드, 레드: 레드-블루)
      <피처>DiffCum          : 라인 피처 x
      ADC_<...>, SPT_<...>   : BOTTOM 만, 같은 역할끼리의 개인 격차 (ADC vs ADC, SPT vs SPT)
    """
    n = data["numFrames"]
    stats = ["gold"] + LANE_FEATURES[lane]
    for side in ("blue", "red"):
        opp = "red" if side == "blue" else "blue"
        me, op = lane_pids(data, lane, side), lane_pids(data, lane, opp)
        feat = {}
        for k in stats:
            feat[f"{k}DiffCum"] = [sum(cum[p][k][t] for p in me) - sum(cum[p][k][t] for p in op)
                                   for t in range(n)]
        if lane == "BOTTOM":
            for i, role in enumerate(("ADC", "SPT")):
                for k in stats:
                    feat[f"{role}_{k}DiffCum"] = [cum[me[i]][k][t] - cum[op[i]][k][t] for t in range(n)]
        data[lane][side]["feature"].update(feat)
    return data[lane]["blue"]["feature"], data[lane]["red"]["feature"]


# =============================================================================
# 4. 행(row) 변환과 z-score 정규화
# =============================================================================
def to_rows(data):
    """(라인, 진영, 분) 행 리스트. 마지막 프레임(게임 종료, 1분 미만)은 제외"""
    rows = []
    last = min(MAX_MINUTE, data["numFrames"] - 2)
    for lane in LANES:
        for side in ("blue", "red"):
            d = data[lane][side]
            win = data["blueWin"] if side == "blue" else not data["blueWin"]
            puuid = d["puuid"]
            for t in range(MIN_MINUTE, last + 1):
                row = {"matchId": data["matchId"], "lane": lane, "side": side, "minute": t,
                       "win": int(win)}
                if lane == "BOTTOM":
                    row["puuid_ADC"], row["puuid_SPT"] = puuid["ADC"], puuid["SPT"]
                else:
                    row["puuid"] = puuid
                for k, v in d["feature"].items():
                    row[k] = v[t]
                rows.append(row)
    return rows


def zscore_by_lane_minute(df):
    """(라인, 분) 그룹별 표준편차로 나눈다. 격차는 블루/레드 대칭이라 평균이 0이므로 표준편차만 사용.
    BOTTOM 의 ADC_/SPT_ 개인 격차는 '듀오 격차의 표준편차'로 나눠  z_ADC + z_SPT = z_duo  를 유지한다."""
    out = df.copy()
    base_cols = [c for c in df.columns if c.endswith("DiffCum") and not c.startswith(("ADC_", "SPT_"))]
    for c in base_cols:
        # 해당 라인에서 쓰지 않는 피처는 결측(NaN)이므로 결측을 뺀 값으로 계산
        std = out.groupby(["lane", "minute"])[c].transform(
            lambda s: np.sqrt(np.mean(np.square(s.dropna()))) if s.notna().any() else np.nan)
        for col in [c, f"ADC_{c}", f"SPT_{c}"]:
            if col in out.columns:
                out[col] = np.where(std > 0, out[col] / std.where(std > 0, 1.0),
                                    np.where(out[col].isna(), np.nan, 0.0))
    return out


# =============================================================================
# 5. 실행
# =============================================================================
def is_valid_game(match):
    info = match["info"]
    return (info.get("queueId") == 420 and info.get("mapId") == 11
            and not any(p.get("gameEndedInEarlySurrender") for p in info["participants"])
            and all(p.get("teamPosition") for p in info["participants"])
            and MIN_GAME_SEC <= info["gameDuration"] <= MAX_GAME_SEC)


def load_json(path):
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def find_pairs(data_dir):
    """data_dir 아래(하위 폴더 포함)에서 match_번호.json 과 timeline_번호.json(.gz / .slim.json.gz) 을 번호로 짝지음
    - 대소문자, 구분자(_ - 공백), 번호 앞자리 0 은 무시한다 (match_012.json <-> timeline_12.json)
    - 같은 번호가 여러 개면 원본 .json 을 우선하고, 경고를 출력한다
    - 자세한 점검은  python check_data.py"""
    match_re = re.compile(r"^match[_\-\s]*(\d+)\.json(\.gz)?$", re.IGNORECASE)
    tl_re = re.compile(r"^timeline[_\-\s]*(\d+)(\.slim)?\.json(\.gz)?$", re.IGNORECASE)
    prio = lambda p: (".slim" in p.lower(), p.lower().endswith(".gz"), p)
    matches, timelines, ignored = {}, {}, []
    for root, _, files in os.walk(data_dir):
        for name in files:
            if name.startswith("."):
                continue
            path = os.path.join(root, name)
            m, t = match_re.match(name), tl_re.match(name)
            if m:
                matches.setdefault(int(m.group(1)), []).append(path)
            elif t:
                timelines.setdefault(int(t.group(1)), []).append(path)
            elif "match" in name.lower() or "timeline" in name.lower():
                ignored.append(path)
    dups = [k for k, v in matches.items() if len(v) > 1]
    if dups:
        print(f"  [경고] 같은 번호의 match 파일이 여러 개인 번호 {len(dups)}개: {sorted(dups)[:10]} (첫 번째만 사용)")
    if ignored:
        print(f"  [경고] 이름 규칙에 맞지 않아 무시한 파일 {len(ignored)}개: {ignored[:5]}{' ...' if len(ignored) > 5 else ''}")
    no_tl = sorted(set(matches) - set(timelines))
    if no_tl:
        print(f"  [경고] timeline 이 없는 match 번호 {len(no_tl)}개: {no_tl[:10]}{' ...' if len(no_tl) > 10 else ''}")
    return [(sorted(matches[n], key=prio)[0], sorted(timelines[n], key=prio)[0] if n in timelines else None)
            for n in sorted(matches)]


def process_pair(match_path, timeline_path, challengers):
    matches, timelines = load_json(match_path), load_json(timeline_path)
    tl_by_id = {tl["metadata"]["matchId"]: tl for tl in timelines}
    rows, skipped = [], 0
    for m in matches:
        tl = tl_by_id.get(m["metadata"]["matchId"])
        if tl is None or not is_valid_game(m):
            skipped += 1
            continue
        data = get_default_match_data(m, tl, challengers)
        cum = get_participant_cumulative(tl, data)
        for lane in LANES:
            get_lane_features(lane, data, cum)
        rows += to_rows(data)
    return rows, skipped


def main():
    ap = argparse.ArgumentParser(description="TCI 타겟(누적 골드 격차)과 라인별 피처 추출")
    ap.add_argument("--data-dir", default="match_data", help="match·timeline 파일 폴더 (기본 match_data)")
    ap.add_argument("--out-dir", default="processed", help="CSV 저장 폴더 (기본 processed)")
    ap.add_argument("--max-files", type=int, default=None, help="앞에서부터 N개 파일쌍만 처리")
    args = ap.parse_args()

    if not os.path.isdir(args.data_dir):
        raise SystemExit(f"데이터 폴더 '{args.data_dir}' 가 없습니다.")
    # 챌린저 명단: 데이터 폴더 -> 프로젝트 최상위 순으로 찾는다
    root = os.path.dirname(os.path.abspath(__file__))
    cands = [os.path.join(args.data_dir, "puuid_challengers.txt"), os.path.join(root, "puuid_challengers.txt")]
    chall_path = next((p for p in cands if os.path.exists(p)), None)
    challengers = set(x.strip() for x in open(chall_path, encoding="utf-8") if x.strip()) if chall_path else set()

    pairs = find_pairs(args.data_dir)
    if args.max_files:
        pairs = pairs[:args.max_files]
    print(f"[데이터] {args.data_dir}: match 파일 {len(pairs)}개, 그중 timeline 짝 {sum(t is not None for _, t in pairs)}개")

    rows, skipped, n_files = [], 0, 0
    for mp, tp in pairs:
        if tp is None:
            print(f"  [건너뜀] {os.path.basename(mp)}: 짝이 되는 timeline 파일 없음")
            continue
        r, s = process_pair(mp, tp, challengers)
        rows += r
        skipped += s
        n_files += 1
        if n_files % 50 == 0:
            print(f"  {n_files}/{len(pairs)}개 파일 처리")
    if not rows:
        raise SystemExit("추출된 행이 없습니다. 파일 이름(match_번호.json / timeline_번호.json)을 확인해 주세요.")

    raw = pd.DataFrame(rows).drop_duplicates(subset=["matchId", "lane", "side", "minute"])
    z = zscore_by_lane_minute(raw)
    os.makedirs(args.out_dir, exist_ok=True)
    raw.to_csv(os.path.join(args.out_dir, "tci_dataset_raw.csv"), index=False)
    z.to_csv(os.path.join(args.out_dir, "tci_dataset_z.csv"), index=False)

    print(f"파일 {n_files}개, 유효 게임 {raw['matchId'].nunique():,}개 (제외 {skipped}개), 행 {len(raw):,}개")
    print(f"저장: {args.out_dir}/tci_dataset_raw.csv, {args.out_dir}/tci_dataset_z.csv")
    for lane in LANES:
        feats = [f"{f}DiffCum" for f in LANE_FEATURES[lane]]
        assert TARGET not in feats, "타겟이 피처에 포함됨"
        print(f"  {lane:6s} y = {TARGET}  |  x = {len(feats)}개: {', '.join(LANE_FEATURES[lane])}")


if __name__ == "__main__":
    main()

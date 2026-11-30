"""
data_process_sample.py 를 4개 라인으로 확장한 피처 추출 모듈

- get_default_match_data(): 샘플 코드의 기본정보 추출을 계승 (teamPosition 기준 라인 구분)
- extract_timeline_rows(): 타임라인(분 단위) -> (게임, 라인, 진영, 분) 행
- extract_match_rows():    매치(게임 종료 시점) -> (게임, 라인, 진영) 행  [타임라인이 없을 때의 대안]

설계 원칙
1) 모든 피처는 '누적 격차' 하나로 통일한다.
     누적:  x(t) = 0~t분 동안 쌓인 값            (샘플 코드의 1번 방식)
     격차:  gap(t) = x_my(t) - x_opp(t)           (샘플 코드의 2번 방식)
     이벤트(킬/와드/오브젝트)도 분마다 누적한 뒤 격차를 취한다 (샘플 코드 4번 + 격차)
2) 지표는 먼저 '참가자 개인' 단위로 계산하고, 라인 unit 은 그 합으로 만든다.
     BOTTOM 듀오:  x_duo = x_ADC + x_SPT
   따라서  gap_duo = (x_ADC - x_oppADC) + (x_SPT - x_oppSPT) = gap_ADC + gap_SPT  가 정확히 성립하고,
   선형 모델에서는 듀오 TCI 를 ADC / SPT 개인 TCI 로 '정확히' 분해할 수 있다.
"""
import pandas as pd

from .config import LANES, VISION_WARDS

RAW_STATS = ["gold", "xp", "dmgToChamps", "kills", "deaths", "assists",
             "soloKills", "soloDeaths", "cs", "jungleCs", "dmgTaken", "ccTime",
             "killPart", "wardsPlaced", "wardsKilled", "turretPlates",
             "towerTakedowns", "dragonTakedowns", "heraldTakedowns", "grubTakedowns",
             "baronTakedowns"]
EVENT_STATS = ["kills", "deaths", "assists", "soloKills", "soloDeaths", "wardsPlaced",
               "wardsKilled", "laneTurretPlates", "towerTakedowns", "dragonTakedowns",
               "heraldTakedowns", "grubTakedowns", "baronTakedowns"]
BOTTOM_ROLES = ("ADC", "SPT")     # BOTTOM 행에 추가되는 개인 격차 컬럼 접두어
LANE_TYPE = {"TOP": "TOP_LANE", "MIDDLE": "MID_LANE", "BOTTOM": "BOT_LANE", "JUNGLE": None}


# ---------------------------------------------------------------------------
# 1. 기본 정보 (샘플 코드 계승)
# ---------------------------------------------------------------------------
def get_default_match_data(match, challengers=None):
    challengers = set(challengers or [])
    data = {"matchId": match["metadata"]["matchId"],
            "gameDurationSec": match["info"]["gameDuration"]}
    p0 = match["info"]["participants"][0]
    data["blueWin"] = p0["win"] if p0["teamId"] == 100 else (not p0["win"])

    for lane in LANES:
        data[lane] = {s: {"participantId": [], "puuid": [], "challenger": []} for s in ("blue", "red")}

    for p in match["info"]["participants"]:
        side = "blue" if p["teamId"] == 100 else "red"
        pos = p["teamPosition"]
        lane = "BOTTOM" if pos in ("BOTTOM", "UTILITY") else pos
        if lane not in LANES:
            raise ValueError(f"{data['matchId']}: 알 수 없는 teamPosition '{pos}'")
        idx = 0 if pos == "BOTTOM" else len(data[lane][side]["participantId"])  # BOTTOM: [ADC, SPT]
        data[lane][side]["participantId"].insert(idx, p["participantId"])
        data[lane][side]["puuid"].insert(idx, p["puuid"])
        data[lane][side]["challenger"].insert(idx, p["puuid"] in challengers)

    for lane in LANES:
        for side in ("blue", "red"):
            n, need = len(data[lane][side]["participantId"]), (2 if lane == "BOTTOM" else 1)
            if n != need:
                raise ValueError(f"{data['matchId']}: {lane}/{side} 인원 {n}명 (기대 {need}명)")
    return data


def is_valid_game(match, min_sec, max_sec):
    info = match["info"]
    if info.get("queueId") != 420 or info.get("mapId") != 11:
        return False
    if any(p.get("gameEndedInEarlySurrender") for p in info["participants"]):
        return False
    if not all(p.get("teamPosition") for p in info["participants"]):
        return False
    return min_sec <= info["gameDuration"] <= max_sec


def _membership(data):
    """참가자별 (라인, 진영, 자기 unit 집합, 상대 unit 집합, 팀 집합, 팀ID)"""
    team = {s: {pid for lane in LANES for pid in data[lane][s]["participantId"]} for s in ("blue", "red")}
    info = {}
    for lane in LANES:
        for side in ("blue", "red"):
            opp = "red" if side == "blue" else "blue"
            unit = set(data[lane][side]["participantId"])
            for pid in unit:
                info[pid] = dict(lane=lane, side=side, unit=unit,
                                 opp=set(data[lane][opp]["participantId"]),
                                 team=team[side], team_id=100 if side == "blue" else 200)
    return info


# ---------------------------------------------------------------------------
# 2. 타임라인 기반: 참가자 개인의 분 단위 누적 지표
# ---------------------------------------------------------------------------
def _participant_cumulative_timeline(timeline, mem):
    """반환: stats[pid][stat] -> 분 단위 누적 리스트

    - soloKills : 내가 킬러이고, 피해자가 맞상대 unit 이며, 어시스트가 내 unit 안에서만 나온 킬
    - soloDeaths: 내가 피해자이고, 킬러가 맞상대 unit 이며, 어시스트가 상대 unit 안에서만 나온 데스
    - turretPlates: 방패 이벤트의 killerId 는 약 39%가 미니언(0)이므로 '자기 라인에서 파괴된
      상대 포탑 방패 수'를 라인 unit 인원수로 나눠 개인에게 배분 (BOTTOM 은 ADC/SPT 각 1/2)
    - 와드: 시야 와드 4종(config.VISION_WARDS)만 설치·제거 모두 센다
            (티모 버섯, UNDEFINED = 챔피언 스킬 설치물·룬으로 생긴 와드 등은 제외)
    - 오브젝트: 협곡의 전령(RIFTHERALD)과 공허 유충(HORDE)은 별도 피처로 센다
    """
    pids = list(mem)
    ev = {p: {k: 0 for k in EVENT_STATS} for p in pids}
    team_kills = {100: 0, 200: 0}
    out = {p: {k: [] for k in RAW_STATS} for p in pids}

    for frame in timeline["info"]["frames"]:
        for e in frame.get("events", []):
            t = e.get("type")
            killer = e.get("killerId")
            assists = set(e.get("assistingParticipantIds", []) or [])
            if t == "CHAMPION_KILL":
                victim = e.get("victimId")
                if killer in mem:
                    team_kills[mem[killer]["team_id"]] += 1
                    ev[killer]["kills"] += 1
                    if victim in mem[killer]["opp"] and assists <= mem[killer]["unit"]:
                        ev[killer]["soloKills"] += 1
                for a in assists & set(pids):
                    ev[a]["assists"] += 1
                if victim in mem:
                    ev[victim]["deaths"] += 1
                    if killer in mem[victim]["opp"] and assists <= mem[victim]["opp"]:
                        ev[victim]["soloDeaths"] += 1
            elif t == "WARD_PLACED":
                c = e.get("creatorId")
                if c in mem and e.get("wardType") in VISION_WARDS:
                    ev[c]["wardsPlaced"] += 1
            elif t == "WARD_KILL":
                if killer in mem and e.get("wardType") in VISION_WARDS:
                    ev[killer]["wardsKilled"] += 1
            elif t == "TURRET_PLATE_DESTROYED":
                for p in pids:
                    lt = LANE_TYPE[mem[p]["lane"]]
                    if lt and e.get("laneType") == lt and e.get("teamId") != mem[p]["team_id"]:
                        ev[p]["laneTurretPlates"] += 1
            elif t in ("BUILDING_KILL", "ELITE_MONSTER_KILL"):
                takers = ({killer} | assists) & set(pids)
                if t == "BUILDING_KILL":
                    key = "towerTakedowns" if e.get("buildingType") == "TOWER_BUILDING" else None
                else:
                    key = {"DRAGON": "dragonTakedowns", "RIFTHERALD": "heraldTakedowns",
                           "HORDE": "grubTakedowns", "BARON_NASHOR": "baronTakedowns"}.get(e.get("monsterType"))
                if key:
                    for p in takers:
                        ev[p][key] += 1

        pf = frame["participantFrames"]
        for p in pids:
            f, o = pf[str(p)], out[p]
            o["gold"].append(f["totalGold"])
            o["xp"].append(f["xp"])
            o["cs"].append(f["minionsKilled"])
            o["jungleCs"].append(f["jungleMinionsKilled"])
            o["ccTime"].append(f["timeEnemySpentControlled"])
            o["dmgToChamps"].append(f["damageStats"]["totalDamageDoneToChampions"])
            o["dmgTaken"].append(f["damageStats"]["totalDamageTaken"])
            for k in EVENT_STATS:
                if k != "laneTurretPlates":
                    o[k].append(ev[p][k])
            o["turretPlates"].append(ev[p]["laneTurretPlates"] / len(mem[p]["unit"]))
            tk = team_kills[mem[p]["team_id"]]
            o["killPart"].append((ev[p]["kills"] + ev[p]["assists"]) / tk if tk else 0.0)
    return out


def _rows_from_participant_stats(data, stats, minutes, mem):
    """참가자 통계 -> (라인, 진영, 분) 격차 행. BOTTOM 은 ADC_/SPT_ 개인 격차 컬럼을 추가."""
    rows = []
    for lane in LANES:
        for side in ("blue", "red"):
            opp = "red" if side == "blue" else "blue"
            me, op = data[lane][side]["participantId"], data[lane][opp]["participantId"]
            win = int(data["blueWin"] if side == "blue" else not data["blueWin"])
            for i, t in enumerate(minutes):
                row = {"matchId": data["matchId"], "lane": lane, "side": side, "minute": t,
                       "win": win, "puuid": "|".join(data[lane][side]["puuid"])}
                for k in RAW_STATS:
                    row[k] = sum(stats[p][k][i] for p in me) - sum(stats[p][k][i] for p in op)
                if lane == "BOTTOM":
                    for r, (pm, po) in enumerate(zip(me, op)):          # ADC vs ADC, SPT vs SPT
                        role = BOTTOM_ROLES[r]
                        row[f"puuid_{role}"] = data[lane][side]["puuid"][r]
                        for k in RAW_STATS:
                            row[f"{role}_{k}"] = stats[pm][k][i] - stats[po][k][i]
                rows.append(row)
    return rows


def extract_timeline_rows(match, timeline, challengers=None, min_minute=5, max_minute=40):
    data = get_default_match_data(match, challengers)
    mem = _membership(data)
    cum = _participant_cumulative_timeline(timeline, mem)
    n_frames = len(timeline["info"]["frames"])
    minutes = list(range(min_minute, min(max_minute, n_frames - 2) + 1))  # 마지막(종료) 프레임 제외
    stats = {p: {k: [v[t] for t in minutes] for k, v in s.items()} for p, s in cum.items()}
    return _rows_from_participant_stats(data, stats, minutes, mem)


# ---------------------------------------------------------------------------
# 3. 매치(게임 종료 시점) 기반  - 타임라인이 없을 때의 예비 경로 (본 분석에서는 쓰지 않음)
#    타임라인 경로와 정의가 다른 지표가 있다:
#      soloKills    : 맞상대 한정이 아닌 전체 솔로킬 (challenges.soloKills)
#      turretPlates : 라인 단위 배분이 아닌 개인 기록 (challenges.turretPlatesTaken)
#      ccTime       : 챔피언 대상 값 (timeCCingOthers). 타임라인 ccTime 은 모든 대상 총량
# ---------------------------------------------------------------------------
def _participant_end_stats(p, team_kills, unit_size):
    c = p.get("challenges", {})
    return {
        "gold": p["goldEarned"], "xp": p["champExperience"],
        "dmgToChamps": p["totalDamageDealtToChampions"],
        "kills": p["kills"], "deaths": p["deaths"], "assists": p["assists"],
        "soloKills": c.get("soloKills", 0),     # 주의: 맞상대 한정이 아닌 전체 솔로킬
        "soloDeaths": float("nan"),            # 매치 데이터에서 제공되지 않음
        "cs": p["totalMinionsKilled"], "jungleCs": p["neutralMinionsKilled"],
        "dmgTaken": p["totalDamageTaken"], "ccTime": p["timeCCingOthers"],
        "killPart": (p["kills"] + p["assists"]) / team_kills if team_kills else 0.0,
        "wardsPlaced": p["wardsPlaced"], "wardsKilled": p["wardsKilled"],
        "turretPlates": c.get("turretPlatesTaken", 0),
        "towerTakedowns": p.get("turretTakedowns", 0),
        "dragonTakedowns": c.get("dragonTakedowns", 0),
        "heraldTakedowns": c.get("riftHeraldTakedowns", 0),
        "grubTakedowns": c.get("voidMonsterKill", 0),
        "baronTakedowns": c.get("baronTakedowns", 0),
    }


def extract_match_rows(match, challengers=None):
    data = get_default_match_data(match, challengers)
    mem = _membership(data)
    by_pid = {p["participantId"]: p for p in match["info"]["participants"]}
    tk = {tid: sum(p["kills"] for p in by_pid.values() if p["teamId"] == tid) for tid in (100, 200)}
    stats = {pid: {k: [v] for k, v in _participant_end_stats(
        by_pid[pid], tk[mem[pid]["team_id"]], len(mem[pid]["unit"])).items()} for pid in mem}
    return _rows_from_participant_stats(data, stats, [match["info"]["gameDuration"] / 60], mem)


# ---------------------------------------------------------------------------
# 4. 일괄 처리
# ---------------------------------------------------------------------------
def build_dataset(matches, timelines=None, challengers=None, cfg=None):
    from . import config as C
    cfg = cfg or C
    rows, skipped = [], []
    tl_by_id = {tl["metadata"]["matchId"]: tl for tl in timelines} if timelines is not None else {}
    for m in matches:
        mid = m["metadata"]["matchId"]
        if not is_valid_game(m, cfg.MIN_GAME_SEC, cfg.MAX_GAME_SEC):
            skipped.append(mid)
            continue
        if timelines is not None:
            if mid not in tl_by_id:
                skipped.append(mid)
                continue
            rows += extract_timeline_rows(m, tl_by_id[mid], challengers, cfg.MIN_MINUTE, cfg.MAX_MINUTE)
        else:
            rows += extract_match_rows(m, challengers)
    return pd.DataFrame(rows), skipped

"""
TCI 설정 파일
- 피처 방식: '누적 격차(cumulative gap)'로 통일
    x_gap(t) = x_my(t) - x_opp(t)  (x는 0~t분까지의 누적값)
    블루 관점 = 블루-레드, 레드 관점 = 레드-블루 (부호만 반대)
- 라인 단위(unit): TOP / JUNGLE / MIDDLE 은 1명, BOTTOM 은 BOTTOM(ADC)+UTILITY(SPT) 듀오 합산
"""

LANES = ["TOP", "JUNGLE", "MIDDLE", "BOTTOM"]

# 와드 피처(wardsPlaced, wardsKilled)로 세는 시야 와드 4종.
# 그 밖의 wardType (TEEMO_MUSHROOM, UNDEFINED: 챔피언 스킬 설치물·룬으로 생긴 와드 등)은 세지 않는다.
VISION_WARDS = ("YELLOW_TRINKET", "SIGHT_WARD", "CONTROL_WARD", "BLUE_TRINKET")

# 게임/시간 필터 (선행연구와 같이 20~40분 게임, 5~40분 구간 사용)
# 게임이 mm분 ss초에 끝나면 5분 ~ mm분 행을 쓴다 (마지막 종료 프레임 제외, extract.py)
MIN_GAME_SEC = 20 * 60
MAX_GAME_SEC = 40 * 60
MIN_MINUTE = 5
MAX_MINUTE = 40

# ---------------------------------------------------------------------------
# 원시 누적 지표(raw cumulative stats) - 타임라인/매치 모드 공통 이름
# ---------------------------------------------------------------------------
# gold        : 누적 획득 골드 (timeline: totalGold / match: goldEarned)          -> 타겟 후보 전용
# xp          : 누적 경험치 (timeline: xp / match: champExperience)
# dmgToChamps : 챔피언에게 가한 누적 피해량
# kills, deaths, assists
# soloKills / soloDeaths : 상대 라인 unit과의 교전에서 같은 unit 외 관여자가 없는 킬/데스
# cs          : 미니언 처치 (minionsKilled)
# jungleCs    : 정글 몬스터 처치 (jungleMinionsKilled)
# dmgTaken    : 받은 누적 피해량 (챔피언·미니언·포탑·몬스터 등 모든 출처)
# ccTime      : 모든 대상(챔피언·미니언·몬스터)에게 건 CC 누적 시간, 둔화 포함
#               (timeline timeEnemySpentControlled = match totalTimeCCDealt, 밀리초 단위).
#               챔피언 대상 값(match timeCCingOthers)과는 다른 지표이다.
#               교전 기여로 해석할 수 없어 라인별 피처에서 제외하였다(추출은 유지).
# killPart    : 팀 킬 중 (kill+assist) 비중
# wardsPlaced, wardsKilled
# turretPlates, towerTakedowns
# dragonTakedowns, heraldTakedowns(협곡의 전령), grubTakedowns(공허 유충), baronTakedowns

# ---------------------------------------------------------------------------
# 라인별 피처 후보 (도메인 지식 기반, README 2장 참고)
# soloDeaths 는 제외: 격차 기준에서  soloDeaths_gap = -soloKills_gap  (내 솔로킬 = 상대의 솔로데스) 이라
# 두 피처가 완전 공선(r = -1)이 된다 (EDA 6절).
# 타겟 변수에 쓰인 지표는 run 시점에 자동으로 제거된다(자기 참조 방지).
# ---------------------------------------------------------------------------
# 공통 피처: kills, deaths, assists, xp, dmgToChamps, towerTakedowns (+ 성장 축 cs / 정글은 jungleCs)
# 라인별 피처는 역할에 따라 고른다 (README 2.2절):
#   1:1 라인전(TOP·MIDDLE·BOTTOM): soloKills, dmgTaken, turretPlates
#   라인 밖 교전 합류(TOP 텔레포트·JUNGLE 갱킹·MIDDLE 로밍): killPart
#   시야(JUNGLE·BOTTOM): wardsPlaced, wardsKilled
#   오브젝트 위치: 드래곤(JG·MID·BOT), 전령·유충(TOP·JG), 바론(JG)
# ccTime 은 위 정의 때문에 모든 라인에서 제외.
LANE_FEATURES = {
    # 1:1 스플릿/라인전 중심, 포탑 압박 + 팀 교전 합류(assists, killPart)
    "TOP": ["kills", "deaths", "assists", "soloKills", "cs", "xp",
            "dmgToChamps", "dmgTaken", "killPart", "turretPlates", "towerTakedowns",
            "heraldTakedowns", "grubTakedowns"],
    # 정글 동선/갱킹/오브젝트 통제/시야가 핵심, 라인 CS 대신 정글 CS
    "JUNGLE": ["kills", "deaths", "assists", "jungleCs", "xp", "dmgToChamps", "killPart",
               "towerTakedowns", "dragonTakedowns", "heraldTakedowns", "grubTakedowns",
               "baronTakedowns", "wardsPlaced", "wardsKilled"],
    # 라인전 + 로밍, 포탑 압박과 로밍 오브젝트 관여
    "MIDDLE": ["kills", "deaths", "assists", "soloKills", "cs",
               "xp", "dmgToChamps", "dmgTaken", "killPart",
               "turretPlates", "towerTakedowns", "dragonTakedowns"],
    # 2:2 라인전(ADC 성장 + SPT 시야), 드래곤 주도권과 포탑 압박
    "BOTTOM": ["kills", "deaths", "assists", "soloKills", "cs",
               "xp", "dmgToChamps", "dmgTaken", "wardsPlaced",
               "wardsKilled", "turretPlates", "towerTakedowns", "dragonTakedowns"],
}

# 매치(게임 종료 시점) 데이터에서는 soloDeaths 를 직접 얻을 수 없다
MATCH_MODE_UNAVAILABLE = {"soloDeaths"}

# ---------------------------------------------------------------------------
# 타겟 변수 후보: 구성 지표들의 '누적 격차'를 각각 z-score 정규화한 뒤 평균
# ---------------------------------------------------------------------------
TARGET_CANDIDATES = {
    "gold": ["gold"],
    "xp": ["xp"],
    "dmg": ["dmgToChamps"],
    "gold+xp": ["gold", "xp"],
    "gold+dmg": ["gold", "dmgToChamps"],
    "gold+xp+dmg": ["gold", "xp", "dmgToChamps"],
}

# 기본 타겟: 모든 라인 공통 '누적 골드 격차' (README 2.1절). 아래 후보들은 민감도 분석용으로 함께 평가한다.
DEFAULT_TARGET = "gold"

# 타겟 선정 시(--target auto): 최고 정확도와의 차이가 이 값(%p) 이내면 구성 지표가 더 적은(단순한) 후보를 선택
TARGET_TIE_TOLERANCE = 0.5

# 부호 일치 평가에서 '동점 구간'으로 제외할 |y| 임계값 (z-score 단위)
SIGN_EPS = 0.1

# 다중공선성 기준: VIF 가 이 값을 넘는 피처는 가장 큰 것부터 제거
VIF_MAX = 10.0

N_SPLITS = 5
RANDOM_STATE = 42

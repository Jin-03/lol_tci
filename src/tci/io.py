"""
데이터 파일 입출력
- 기본 데이터 폴더: match_data/
- match_data/ 아래(하위 폴더 포함)의 파일을 번호로 짝지음
      match_{i}.json  <->  timeline_{i}.json | timeline_{i}.json.gz | timeline_{i}.slim.json.gz
  예) match_data/match_0.json + match_data/timeline_0.json
      match_data/match/match_0.json + match_data/timeline/timeline_0.json  (하위 폴더로 나뉘어 있어도 됨)
- 파일쌍(1,075쌍, 번호 1~1087 중 559~570 결번)을 병렬로 읽어 피처 행으로 변환
"""
import gzip
import json
import os
import re
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from .extract import build_dataset


def load_json(path):
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        return json.load(f)


DEFAULT_DATA_DIR = "match_data"

# 파일 이름 규칙 (대소문자 무시)
#   match_12.json, Match-12.json, match 12.json, match_012.json(앞자리 0) , match_12.json.gz
#   timeline_12.json, timeline_12.json.gz, timeline_12.slim.json.gz
# 번호는 정수로 바꿔 비교하므로 match_012 와 timeline_12 도 짝이 된다.
_MATCH_RE = re.compile(r"^match[_\-\s]*(\d+)\.json(\.gz)?$", re.IGNORECASE)
_TIMELINE_RE = re.compile(r"^timeline[_\-\s]*(\d+)(\.slim)?\.json(\.gz)?$", re.IGNORECASE)


def _file_priority(name):
    """같은 번호의 파일이 여러 개일 때: 원본 .json > .json.gz > .slim.json.gz"""
    n = name.lower()
    return (".slim" in n, n.endswith(".gz"))


def scan_data_dir(data_dir=DEFAULT_DATA_DIR):
    """data_dir 아래(하위 폴더 포함)를 훑어 파일을 분류한다. JSON 내용은 읽지 않으므로 빠르다.

    반환 dict
      matches / timelines : {번호(int): [경로, ...]}   (우선순위 순 정렬, 첫 번째를 사용)
      unrecognized        : 이름에 match/timeline 이 들어가지만 규칙에 맞지 않아 무시된 파일
      archives            : 압축 해제가 필요한 .zip/.7z/.tar 파일
    """
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"데이터 폴더 '{data_dir}' 가 없습니다. match_data/ 폴더에 match·timeline 파일을 넣어 주세요.")
    matches, timelines, unrecognized, archives = {}, {}, [], []
    for root, _, files in os.walk(data_dir):
        for name in files:
            if name.startswith("."):                       # ._match_1.json 같은 숨김/시스템 파일
                continue
            path = os.path.join(root, name)
            m, t = _MATCH_RE.match(name), _TIMELINE_RE.match(name)
            if m:
                matches.setdefault(int(m.group(1)), []).append(path)
            elif t:
                timelines.setdefault(int(t.group(1)), []).append(path)
            elif name.lower().endswith((".zip", ".7z", ".tar", ".tar.gz", ".rar")):
                archives.append(path)
            elif ("match" in name.lower() or "timeline" in name.lower()) and "challenger" not in name.lower():
                unrecognized.append(path)
    for d in (matches, timelines):
        for k in d:
            d[k].sort(key=lambda p: (_file_priority(os.path.basename(p)), p))
    return {"matches": matches, "timelines": timelines,
            "unrecognized": sorted(unrecognized), "archives": sorted(archives)}


def _short(nums, k=15):
    nums = sorted(nums)
    return ", ".join(map(str, nums[:k])) + (f" ... (총 {len(nums)}개)" if len(nums) > k else "")


def describe_scan(scan, data_dir, detail=False):
    """스캔 결과 요약(및 문제점) 문자열"""
    M, T = scan["matches"], scan["timelines"]
    paired = sorted(set(M) & set(T))
    lines = [f"  [데이터] {data_dir}: match {len(M)}개, timeline {len(T)}개 → 짝 {len(paired)}쌍"]
    no_tl, no_m = sorted(set(M) - set(T)), sorted(set(T) - set(M))
    dup_m = {k: v for k, v in M.items() if len(v) > 1}
    # timeline 은 형식만 다른 사본(.json 과 .slim.json.gz)이 함께 있는 것은 정상 -> 같은 형식이 2개 이상일 때만 경고
    dup_t = {k: v for k, v in T.items()
             if sum(_file_priority(os.path.basename(p)) == _file_priority(os.path.basename(v[0])) for p in v) > 1}
    if no_tl:
        lines.append(f"  [경고] timeline 이 없는 match 번호 {len(no_tl)}개: {_short(no_tl)}")
    if no_m:
        lines.append(f"  [경고] match 가 없는 timeline 번호 {len(no_m)}개: {_short(no_m)}")
    if dup_m or dup_t:
        lines.append(f"  [경고] 같은 번호의 파일이 여러 개: match {len(dup_m)}개 번호, timeline {len(dup_t)}개 번호 "
                     f"(첫 번째 파일만 사용)")
        for k, v in list(dup_m.items())[: (None if detail else 5)]:
            lines.append(f"         match {k}: " + " | ".join(v))
        for k, v in list(dup_t.items())[: (None if detail else 5)]:
            lines.append(f"         timeline {k}: " + " | ".join(v))
    if scan["unrecognized"]:
        lines.append(f"  [경고] 이름 규칙(match_번호.json / timeline_번호.json)에 맞지 않아 무시한 파일 {len(scan['unrecognized'])}개:")
        for p in scan["unrecognized"][: (None if detail else 10)]:
            lines.append(f"         {p}")
        if not detail and len(scan["unrecognized"]) > 10:
            lines.append("         ... (전체 목록: python check_data.py)")
    if scan["archives"]:
        lines.append(f"  [경고] 압축 파일 {len(scan['archives'])}개는 읽지 않습니다. 압축을 풀어 주세요: "
                     + ", ".join(scan["archives"][:5]))
    return "\n".join(lines)


def find_pairs(data_dir=DEFAULT_DATA_DIR, verbose=True):
    """[(match_path, timeline_path or None), ...] 를 번호 순으로 반환"""
    scan = scan_data_dir(data_dir)
    if verbose:
        print(describe_scan(scan, data_dir), flush=True)
    M, T = scan["matches"], scan["timelines"]
    return [(M[n][0], T[n][0] if n in T else None) for n in sorted(M)]


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def find_challengers(data_dir=DEFAULT_DATA_DIR, path=None):
    """챌린저 puuid 목록 (선택, 파일의 줄 그대로·중복 포함).
    지정 경로 -> 데이터 폴더/puuid_challengers.txt -> 프로젝트 최상위/puuid_challengers.txt 순으로 찾는다."""
    for p in [path, os.path.join(data_dir, "puuid_challengers.txt"),
              os.path.join(PROJECT_ROOT, "puuid_challengers.txt")]:
        if p and os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                return [x.strip() for x in f if x.strip()]
    return None


def _process_pair(args):
    match_path, timeline_path, use_timeline, challengers = args
    matches = load_json(match_path)
    matches = matches if isinstance(matches, list) else [matches]
    timelines = None
    if use_timeline:
        if timeline_path is None:
            return pd.DataFrame(), [m["metadata"]["matchId"] for m in matches]
        timelines = load_json(timeline_path)
        timelines = timelines if isinstance(timelines, list) else [timelines]
    return build_dataset(matches, timelines, challengers)


def build_from_dir(data_dir, use_timeline=True, challengers=None, workers=None, max_files=None):
    pairs = find_pairs(data_dir)
    if max_files:
        pairs = pairs[:max_files]
    if not pairs:
        raise FileNotFoundError(f"{data_dir} 에서 match_*.json 을 찾지 못했습니다.")
    jobs = [(m, t, use_timeline, challengers) for m, t in pairs]
    frames, skipped = [], []
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, (df, sk) in enumerate(ex.map(_process_pair, jobs, chunksize=4), 1):
            frames.append(df)
            skipped += sk
            if i % 50 == 0 or i == len(jobs):
                print(f"  [{i}/{len(jobs)}] 파일 처리 완료")
    df = pd.concat(frames, ignore_index=True)
    # 같은 게임이 여러 파일에 중복 수집된 경우 제거
    df = df.drop_duplicates(subset=["matchId", "lane", "side", "minute"])
    num = df.select_dtypes("float64").columns
    df[num] = df[num].astype("float32")
    return df, skipped

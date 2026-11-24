"""
데이터 폴더 점검: match·timeline 파일이 몇 쌍으로 인식되는지, 빠진 번호와 무시된 파일이 무엇인지 확인한다.

  python check_data.py                 # 파일 이름만 빠르게 점검
  python check_data.py --deep          # 각 파일을 열어 게임 수와 matchId 대응까지 점검 (느림)
  python check_data.py --data-dir 폴더

결과는 화면과 data_check_report.txt 에 함께 저장된다.
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from tci.io import DEFAULT_DATA_DIR, describe_scan, load_json, scan_data_dir  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    ap.add_argument("--deep", action="store_true", help="파일 내용을 열어 matchId 대응까지 확인")
    ap.add_argument("--report", default="data_check_report.txt")
    args = ap.parse_args()

    scan = scan_data_dir(args.data_dir)
    out = [describe_scan(scan, args.data_dir, detail=True)]
    M, T = scan["matches"], scan["timelines"]
    total_files = sum(len(f) for _, _, f in os.walk(args.data_dir))
    out.append(f"\n  폴더 안 전체 파일 수: {total_files:,}개")
    if M:
        lo, hi = min(M), max(M)
        missing = sorted(set(range(lo, hi + 1)) - set(M))
        out.append(f"  match 번호 범위: {lo} ~ {hi} (이 범위에서 비어 있는 번호 {len(missing)}개"
                   + (f": {missing[:30]}{' ...' if len(missing) > 30 else ''})" if missing else ")"))

    if args.deep:
        out.append("\n  [내용 점검] 파일을 열어 matchId 를 비교합니다.")
        n_games, bad, t0 = 0, [], time.time()
        pairs = [(n, M[n][0], T[n][0]) for n in sorted(set(M) & set(T))]
        seen = {}
        for i, (n, mp, tp) in enumerate(pairs, 1):
            try:
                ms, ts = load_json(mp), load_json(tp)
                ms = ms if isinstance(ms, list) else [ms]
                ts = ts if isinstance(ts, list) else [ts]
                mi = {m["metadata"]["matchId"] for m in ms}
                ti = {t["metadata"]["matchId"] for t in ts}
                n_games += len(mi)
                for mid in mi:
                    seen.setdefault(mid, []).append(n)
                if mi != ti:
                    bad.append(f"{n}: match 에만 {len(mi - ti)}게임, timeline 에만 {len(ti - mi)}게임")
            except Exception as e:  # noqa: BLE001
                bad.append(f"{n}: 읽기 실패 ({type(e).__name__}: {e})")
            if i % 50 == 0 or i == len(pairs):
                print(f"\r  {i}/{len(pairs)} 확인 ({time.time() - t0:.0f}초)", end="", flush=True)
        print()
        dup = {k: v for k, v in seen.items() if len(v) > 1}
        out.append(f"  게임 수: {n_games:,}개 (서로 다른 게임 {len(seen):,}개, 여러 파일에 중복된 게임 {len(dup):,}개)")
        if bad:
            out.append(f"  [경고] match 와 timeline 의 게임 구성이 다르거나 읽지 못한 파일쌍 {len(bad)}개:")
            out += [f"         {b}" for b in bad]
        else:
            out.append("  모든 파일쌍에서 match 와 timeline 의 게임 구성이 일치합니다.")

    text = "\n".join(out)
    print(text)
    with open(args.report, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(f"\n  보고서 저장: {args.report}")


if __name__ == "__main__":
    main()

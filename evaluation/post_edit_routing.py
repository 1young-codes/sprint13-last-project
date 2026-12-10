"""후수정 라우터가 요청을 맞는 분기로 보내는지 정답 세트로 잽니다.

- 검색 적중률: 정답 분기가 하이브리드 검색 상위 3개 후보 안에 있는 비율.
  사장님 말만 찾을 때(hit)와, 요청을 나누는 언어모델이 다시 쓴 문장까지 같이 찾을 때(hit_rewrite)를 잽니다.
- 최종 정확도(--select): 언어모델이 광고 그림을 보고 고른 분기가 정답인 비율. 되물으면 맞음으로 세지 않고
  따로 셉니다(되물음). 다른 분기를 고르면 틀림입니다.

    python -m evaluation.post_edit_routing --out evaluation/results/post_edit_routing/routing.csv
    python -m evaluation.post_edit_routing --select 광고폴더 --out evaluation/results/post_edit_routing/routing.csv

프로젝트 루트 .env에 OPENAI_API_KEY가 있어야 합니다. 문서 임베딩은 data/post_edit/에 저장해 다시 씁니다.
"""

import argparse
import csv
import tomllib
from collections import defaultdict
from pathlib import Path

from models.generative_ai.ad_layers.layers import PROJECT_ROOT
from models.generative_ai.ad_layers.post_edit import router

REQUESTS = Path(__file__).resolve().parent / "post_edit_requests.toml"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--select", type=Path, help="언어모델 선택까지 잴 때 쓸 광고 결과 폴더(layout.json, ad.png)")
    p.add_argument("--out", type=Path, required=True, help="요청별 결과를 쓸 CSV")
    args = p.parse_args(argv)

    from models.generative_ai.photo_retouch.interpret import Interpreter

    ai = Interpreter()
    retriever = router.Retriever(router.openai_embedder(ai.client), PROJECT_ROOT / "data" / "post_edit")
    with open(REQUESTS, "rb") as file:
        requests = tomllib.load(file)["requests"]

    rows = []
    for text, answer in requests:
        plain = retriever.search(text)
        query = " ".join(part["query"] for part in router.split_request(ai, text))
        candidates = retriever.search(text, query)
        row = {"request": text, "answer": answer, "query": query, "candidates": " ".join(candidates),
               "hit": answer in plain, "hit_rewrite": answer in candidates}
        if args.select:
            result = router.plan_parts(ai, retriever, args.select, [{"text": text, "branches": candidates}])
            row["chosen"] = result["steps"][0]["branch"] if result["steps"] else "clarify"
            row["correct"] = row["chosen"] == answer
            row["asked"] = row["chosen"] == "clarify"
        rows.append(row)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    by_branch = defaultdict(list)
    for row in rows:
        by_branch[row["answer"]].append(row)
    keys = ["hit", "hit_rewrite"] + (["correct", "asked"] if args.select else [])
    print("| 분기 | 요청 수 | 상위 3개 적중 (말만) | 상위 3개 적중 (다시 쓴 문장 포함) |"
          + (" 최종 정확도 | 되물음 |" if args.select else ""))
    print("| --- | --- | --- | --- |" + (" --- | --- |" if args.select else ""))
    for branch, items in [*by_branch.items(), ("전체", rows)]:
        cells = " | ".join(f"{sum(r[k] for r in items)}/{len(items)}" for k in keys)
        print(f"| {branch} | {len(items)} | {cells} |")
    misses = [r for r in rows if not r["hit_rewrite"] or (args.select and not r["correct"])]
    for r in misses:
        print(f"틀림: {r['request']} → 정답 {r['answer']}, 질의 {r['query']}, 후보 {r['candidates']}" + (f", 선택 {r['chosen']}" if args.select else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

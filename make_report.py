from __future__ import annotations
import json
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.lr2.data import claim_label
from src.lr2.metrics import relevant_doc_ids, contains_rationale, retrieval_metrics
from src.lr2.utils import read_jsonl, write_json


def _runs(root=Path("runs")):
    out = []
    if not root.exists(): return out
    for d in sorted(root.iterdir()):
        if not d.is_dir() or not (d / "results.jsonl").exists(): continue
        meta = json.loads((d / "metadata.json").read_text(encoding="utf-8")) if (d / "metadata.json").exists() else {}
        rows = read_jsonl(d / "results.jsonl")
        out.append({"path": d, "meta": meta, "rows": rows})
    return out


def _latest(rows):
    result = {}
    for r in rows:
        result[(r.get("claim_id"), r.get("mode"), r.get("k"))] = r
    return list(result.values())


def _summary(rows):
    ans = {}
    groups = {}
    for r in rows:
        groups.setdefault((r.get("mode"), r.get("k")), []).append(r)
    for (mode, k), group in groups.items():
        key = f"{mode}_k{k}"
        n = len(group)
        acc = sum(bool(r.get("correct_label")) for r in group) / n if n else None
        recalls = {}
        for label in ("SUPPORT", "CONTRADICT", "NOINFO"):
            subset = [r for r in group if r.get("gold_label") == label]
            recalls[label] = sum(bool(r.get("correct_label")) for r in subset) / len(subset) if subset else None
        positives = [r for r in group if r.get("gold_label") in ("SUPPORT", "CONTRADICT")]
        ans[key] = {"n":n,"accuracy":acc,"class_recall":recalls,
                    "correct_citation_fraction_positive":sum(bool(r.get("correct_citation")) for r in positives)/len(positives) if positives and mode!="llm_only" else None,
                    "api_errors":sum(r.get("status")=="api_error" for r in group),
                    "parse_errors":sum(r.get("status")=="parse_error" for r in group)}
    return ans


def _find_errors(rag_rows, claims_by_id, rankings):
    categories = {
        "retrieval_miss": "Свидетельство не найдено в top-3",
        "found_but_not_transmitted": "Документ найден, но rationale не целиком попало в контекст",
        "transmitted_but_wrong": "Обоснование передано, но ответ модели неверен",
        "noinfo_error": "Ошибка на утверждении NOINFO",
    }
    selected = {}
    for r in rag_rows:
        claim = claims_by_id.get(str(r.get("claim_id")))
        if not claim: continue
        gold = claim_label(claim)
        found = r.get("found", [])[:3]
        relevant = relevant_doc_ids(claim)
        hit = bool({str(x["doc_id"]) for x in found} & relevant)
        tx_has = contains_rationale(r.get("transmitted", []), claim)
        wrong = not bool(r.get("correct_label")) or not bool(r.get("correct_citation"))
        category = None
        if gold in ("SUPPORT", "CONTRADICT") and not hit:
            category = "retrieval_miss"
        elif gold in ("SUPPORT", "CONTRADICT") and hit and not tx_has:
            category = "found_but_not_transmitted"
        elif gold in ("SUPPORT", "CONTRADICT") and tx_has and wrong:
            category = "transmitted_but_wrong"
        elif gold == "NOINFO" and not bool(r.get("correct_label")):
            category = "noinfo_error"
        if category and category not in selected:
            selected[category] = {"claim":claim,"result":r,"found":found,"gold_label":gold}
    return categories, selected


def _format_case(title, item):
    if not item:
        return f"### {title}\n\nПодходящего случая в выполненных запусках не обнаружено. Это фиксируется как результат; вместо искусственного примера случай не создаётся.\n"
    c, r = item["claim"], item["result"]
    found = "\n".join(f"- rank {x.get('rank')}: doc_id={x.get('doc_id')}, score={x.get('score'):.6f}" for x in r.get("found", [])) or "- (нет выдачи)"
    transmitted = []
    for d in r.get("transmitted", []):
        transmitted.append(f"DOC {d['doc_id']} — {d.get('title','')}")
        transmitted.extend(f"[{s['sentence_id']}] {s['text']}" for s in d.get("sentences", []))
    tx = "\n".join(transmitted) if transmitted else "(пустой контекст)"
    return (f"### {title}\n\n**Claim {c['id']} ({item['gold_label']}):** {c['claim']}\n\n"
            f"**Top-3:**\n{found}\n\n**Переданный контекст:**\n\n{tx}\n\n"
            f"**Сырой ответ:**\n```text\n{r.get('raw_response') or r.get('error') or '(нет ответа)'}\n```\n\n"
            f"**Диагностика:** mode={r.get('mode')}, parse_status={r.get('parse_status')}, "
            f"predicted={r.get('predicted_label')}, correct_label={r.get('correct_label')}, "
            f"correct_citation={r.get('correct_citation')}.\n")


def main():
    run_list = _runs()
    if not run_list:
        print("No LR2 run results found. Run run_experiment.py first.")
        return
    out = Path("reports/generated"); out.mkdir(parents=True, exist_ok=True)
    all_rows = []
    for rr in run_list: all_rows.extend(rr["rows"])
    all_rows = _latest(all_rows)
    exp1_rows = [r for r in all_rows if r.get("mode") in ("llm_only", "oracle") or (r.get("mode")=="rag" and r.get("k")==3)]
    exp2_rows = [r for r in all_rows if r.get("mode")=="rag" and r.get("k") in (1,5)]
    exp1_summary = _summary(exp1_rows)
    exp2_summary = _summary(exp2_rows)
    rows_table = []
    for k,v in {**exp1_summary, **exp2_summary}.items():
        rows_table.append({"mode":k,"n":v["n"],"accuracy":v["accuracy"],
                           "recall_SUPPORT":v["class_recall"]["SUPPORT"],
                           "recall_CONTRADICT":v["class_recall"]["CONTRADICT"],
                           "recall_NOINFO":v["class_recall"]["NOINFO"],
                           "correct_citation_fraction_positive":v["correct_citation_fraction_positive"],
                           "api_errors":v["api_errors"],"parse_errors":v["parse_errors"]})
    pd.DataFrame(rows_table).to_csv(out/"classification_summary.csv", index=False)

    # Paired transitions: exp1 LLM-only -> RAG k=3; exp2 k=3 -> k=1 / k=5.
    by_key = {(r.get("claim_id"),r.get("mode"),r.get("k")):r for r in all_rows}
    def transitions(mode_a, k_a, mode_b, k_b):
        ids = sorted({key[0] for key in by_key if key[1:]==(mode_a,k_a)} & {key[0] for key in by_key if key[1:]==(mode_b,k_b)})
        pairs = [(by_key[(cid,mode_a,k_a)], by_key[(cid,mode_b,k_b)]) for cid in ids]
        return {"paired_n":len(pairs),"fixed":sum(not a.get("correct_label") and b.get("correct_label") for a,b in pairs),
                "broken":sum(a.get("correct_label") and not b.get("correct_label") for a,b in pairs),
                "both_correct":sum(a.get("correct_label") and b.get("correct_label") for a,b in pairs),
                "both_wrong":sum(not a.get("correct_label") and not b.get("correct_label") for a,b in pairs)}
    paired = {"llm_only_to_rag_k3":transitions("llm_only",None,"rag",3),
              "rag_k3_to_k1":transitions("rag",3,"rag",1),
              "rag_k3_to_k5":transitions("rag",3,"rag",5)}
    write_json(paired, out/"paired_transitions.json")

    # Experiment 2 retrieval/context diagnostics derived from the index and saved context files.
    if Path("data/claims_dev_labeled.jsonl").exists() and Path("index/rankings.jsonl").exists():
        claims = read_jsonl("data/claims_dev_labeled.jsonl")
        split = json.loads(Path("data/splits.json").read_text(encoding="utf-8"))
        dev_ids = {str(x) for x in split["dev_ids"]}
        claims = [c for c in claims if str(c["id"]) in dev_ids]
        rankings = {r["claim_id"]:r for r in read_jsonl("index/rankings.jsonl")}
        doc_by_id = {str(d["doc_id"]):d for d in read_jsonl("index/documents.jsonl")}
        from src.lr2.prompts import ChatTokenCounter, build_context
        cfg = __import__("src.lr2.config",fromlist=["load_config"]).load_config()
        counter = ChatTokenCounter(cfg["llm"]["tokenizer"])
        budget = int(cfg["llm"]["input_token_budget"])
        if not counter.exact_chat_template:
            budget = int(budget * (1.0 - float(cfg["llm"].get("reserve_fraction_if_usage_only", 0.1))))
        qplus = [c for c in claims if c.get("gold_label") in ("SUPPORT","CONTRADICT")]
        retrieval_rows=[]
        for k in (1,3,5):
            diag=[]
            for c in qplus:
                cid=str(c["id"]); tx, msgs, tokens=build_context(c["claim"],rankings[cid]["found"][:k],doc_by_id,counter,budget)
                rel=relevant_doc_ids(c)
                m=retrieval_metrics(rankings[cid]["found"],rel,k)
                diag.append({"contains_rationale":contains_rationale(tx,c),"n_transmitted_documents":len(tx),"prompt_tokens":tokens,**m})
            n=len(diag)
            retrieval_rows.append({"k":k,"n_q_plus":n,
                "hit":float(np.mean([x[f"hit@{k}"] for x in diag])) if n else None,
                "recall":float(np.mean([x[f"recall@{k}"] for x in diag])) if n else None,
                "mrr":float(np.mean([x[f"rr@{k}"] for x in diag])) if n else None,
                "transmitted_rationale_fraction":float(np.mean([x["contains_rationale"] for x in diag])) if n else None,
                "avg_transmitted_documents":float(np.mean([x["n_transmitted_documents"] for x in diag])) if n else None,
                "avg_prompt_tokens":float(np.mean([x["prompt_tokens"] for x in diag])) if n else None})
        pd.DataFrame(retrieval_rows).to_csv(out/"retrieval_context_by_k.csv",index=False)
        pd.DataFrame(retrieval_rows).set_index("k")[["hit","recall","mrr","transmitted_rationale_fraction"]].plot(marker="o")
        plt.ylabel("Score / fraction"); plt.xlabel("k"); plt.title("Retrieval and transmitted rationale by k")
        plt.tight_layout(); plt.savefig(out/"retrieval_by_k.png",dpi=160); plt.close()

    # Oracle must be compared only with LLM-only/RAG on the same positive 60 IDs.
    oracle = [r for r in exp1_rows if r.get("mode")=="oracle"]
    positive_ids = {r["claim_id"] for r in oracle}
    oracle_comparison={}
    for mode,k in (("llm_only",None),("rag",3),("oracle",None)):
        subset=[r for r in exp1_rows if r.get("mode")==mode and r.get("k")==k and r.get("claim_id") in positive_ids]
        oracle_comparison[f"{mode}_k{k}"]={"n":len(subset),"accuracy":sum(bool(r.get("correct_label")) for r in subset)/len(subset) if subset else None}
    write_json(oracle_comparison,out/"oracle_positive_60.json")

    # Error case analysis for the required four failure stages.
    claims_by_id={str(c["id"]):c for c in read_jsonl("data/claims_dev_labeled.jsonl")} if Path("data/claims_dev_labeled.jsonl").exists() else {}
    index_rankings={r["claim_id"]:r for r in read_jsonl("index/rankings.jsonl")} if Path("index/rankings.jsonl").exists() else {}
    rag3=[r for r in exp1_rows if r.get("mode")=="rag" and r.get("k")==3]
    categories, cases = _find_errors(rag3,claims_by_id,index_rankings)
    error_md="\n\n".join(_format_case(categories[key],cases.get(key)) for key in categories)
    (out/"error_cases.md").write_text(error_md+"\n",encoding="utf-8")

    def markdown_table(rows):
        if not rows: return "Нет данных."
        cols = list(rows[0].keys())
        fmt = lambda x: "" if x is None else (f"{x:.4f}" if isinstance(x, (float, np.floating)) else str(x))
        head = "| " + " | ".join(cols) + " |"
        sep = "| " + " | ".join(["---"] * len(cols)) + " |"
        body = ["| " + " | ".join(fmt(r.get(c)) for c in cols) + " |" for r in rows]
        return "\n".join([head, sep] + body)
    report = ["# ЛР2. Базовый RAG на SciFact", "", "## Прогноз", "См. `reports/forecast.md` (зафиксировать до запусков).", "",
              "## Эксперимент 1 — LLM-only, RAG k=3 и Oracle", "",
              markdown_table(rows_table), "",
              "Попарные переходы:", "```json", json.dumps(paired,indent=2,ensure_ascii=False), "```", "",
              "Oracle сравнивается только на тех же положительных 60 утверждениях:", "```json",
              json.dumps(oracle_comparison,indent=2,ensure_ascii=False), "```", "",
              "## Эксперимент 2 — влияние k", "",
              "Таблица `retrieval_context_by_k.csv` содержит Hit@k, Recall@k, MRR@k, долю полностью переданного rationale, среднее число документов и prompt tokens.", "",
              "## Разбор ошибок", "", error_md, "",
              "## Выводы", "Заполнить выводы по фактическим результатам; улучшение Accuracy не предполагается заранее.", "",
              "## Кодогенерация и проверки", "Код подготовлен с помощью ChatGPT; перед запуском выполнены unit-тесты метрик, парсера JSON, контроля ссылок и сборки контекста."]
    (out/"report.md").write_text("\n".join(report)+"\n",encoding="utf-8")
    print(f"Report artifacts saved to {out}")

if __name__ == "__main__": main()

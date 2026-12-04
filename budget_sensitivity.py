from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from src.lr2.config import load_config
from src.lr2.index import load_index
from src.lr2.prompts import ChatTokenCounter, build_context
from src.lr2.metrics import contains_rationale
from src.lr2.utils import read_jsonl, write_json


def main():
    p=argparse.ArgumentParser(description="Recompute rationale coverage for a smaller prompt budget; makes no LLM calls")
    p.add_argument("--budget",type=int,default=1024)
    p.add_argument("--k",type=int,default=3,choices=[1,3,5])
    p.add_argument("--config",default="configs/lr2.yaml")
    a=p.parse_args()
    cfg=load_config(a.config)
    _,_,documents,rankings=load_index()
    split=json.loads(Path("data/splits.json").read_text(encoding="utf-8"))
    dev_ids={str(x) for x in split["dev_ids"]}
    claims=[c for c in read_jsonl("data/claims_dev_labeled.jsonl")
            if str(c["id"]) in dev_ids and c.get("gold_label") in ("SUPPORT","CONTRADICT")]
    counter=ChatTokenCounter(cfg["llm"]["tokenizer"])
    budget=a.budget if counter.exact_chat_template else int(a.budget*(1-cfg["llm"].get("reserve_fraction_if_usage_only",0.1)))
    rows=[]
    for c in claims:
        cid=str(c["id"])
        tx,messages,n_tokens=build_context(c["claim"],rankings[cid]["found"][:a.k],documents,counter,budget)
        rows.append({"claim_id":cid,"gold_label":c["gold_label"],"contains_rationale":contains_rationale(tx,c),
                     "transmitted_documents":len(tx),"prompt_tokens":n_tokens,
                     "transmitted_doc_ids":[d["doc_id"] for d in tx]})
    result={"budget_tokens":a.budget,"effective_budget_tokens":budget,"k":a.k,"n_q_plus":len(rows),
            "rationale_coverage":float(np.mean([r["contains_rationale"] for r in rows])) if rows else None,
            "avg_transmitted_documents":float(np.mean([r["transmitted_documents"] for r in rows])) if rows else None,
            "avg_prompt_tokens":float(np.mean([r["prompt_tokens"] for r in rows])) if rows else None,
            "llm_calls":0}
    out=Path("reports/generated"); out.mkdir(parents=True,exist_ok=True)
    write_json(result,out/f"budget_sensitivity_{a.budget}_k{a.k}.json")
    pd.DataFrame(rows).to_csv(out/f"budget_sensitivity_{a.budget}_k{a.k}_per_claim.csv",index=False)
    print(json.dumps(result,indent=2,ensure_ascii=False))

if __name__=="__main__": main()

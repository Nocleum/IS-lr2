from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from .data import claim_label, rationale_sentences

VALID_LABELS = {"SUPPORT", "CONTRADICT", "NOINFO"}
RESPONSE_KEYS = {"label", "doc_id", "sentences"}


def evidence_by_doc(claim):
    out = {}
    for doc_id, items in (claim.get("evidence") or {}).items():
        for item in items:
            label = item.get("label")
            rationale = rationale_sentences(item)
            if label and rationale:
                out.setdefault(str(doc_id), []).append({"label": label, "rationale": rationale})
    return out


def relevant_doc_ids(claim):
    return set(evidence_by_doc(claim))


def retrieval_metrics(found, relevant, k):
    selected = [str(x["doc_id"]) for x in found[:k]]
    hit = int(bool(set(selected) & set(relevant)))
    recall = len(set(selected) & set(relevant)) / len(relevant) if relevant else None
    rank = next((i + 1 for i, d in enumerate(selected) if d in relevant), None)
    rr = 1.0 / rank if rank else 0.0
    return {f"hit@{k}": hit, f"recall@{k}": recall, f"rr@{k}": rr}


def contains_rationale(transmitted, claim):
    sent_by_doc = {str(d["doc_id"]): {int(s["sentence_id"]) for s in d.get("sentences", [])} for d in transmitted}
    for doc_id, golds in evidence_by_doc(claim).items():
        actual = sent_by_doc.get(doc_id, set())
        for item in golds:
            if set(item["rationale"]).issubset(actual):
                return True
    return False


def parse_and_validate(raw_text, mode, transmitted):
    result = {"parsed": None, "parse_status": "invalid_json", "validation_errors": []}
    try:
        obj = json.loads(raw_text)
    except Exception as exc:
        result["validation_errors"] = [f"JSON parse error: {exc}"]
        return result
    result["parsed"] = obj
    if not isinstance(obj, dict):
        result["parse_status"] = "invalid_structure"
        result["validation_errors"] = ["Response must be a JSON object"]
        return result
    if set(obj) != RESPONSE_KEYS:
        result["parse_status"] = "invalid_structure"
        result["validation_errors"] = [f"Expected exactly keys {sorted(RESPONSE_KEYS)}, got {sorted(obj)}"]
        return result
    if obj.get("label") not in VALID_LABELS:
        result["parse_status"] = "invalid_label"
        result["validation_errors"] = [f"Unknown label: {obj.get('label')!r}"]
        return result
    if obj.get("doc_id") is not None and not isinstance(obj.get("doc_id"), str):
        result["parse_status"] = "invalid_doc_id"
        result["validation_errors"] = ["doc_id must be string or null"]
        return result
    if not isinstance(obj.get("sentences"), list) or any(type(x) is not int or x < 0 for x in obj["sentences"]):
        result["parse_status"] = "invalid_sentences"
        result["validation_errors"] = ["sentences must be an array of non-negative integers"]
        return result
    if obj["label"] == "NOINFO":
        if obj["doc_id"] is not None or obj["sentences"]:
            result["parse_status"] = "invalid_noinfo_reference"
            result["validation_errors"] = ["NOINFO requires doc_id=null and sentences=[]"]
            return result
        result["parse_status"] = "valid"
        result["citation_valid"] = True
        return result
    if mode == "llm_only":
        if obj["doc_id"] is not None or obj["sentences"]:
            result["parse_status"] = "invalid_llm_only_reference"
            result["validation_errors"] = ["LLM-only positive verdicts must not invent a document citation"]
            return result
        result["parse_status"] = "valid"
        result["citation_valid"] = None
        return result
    doc_id = obj["doc_id"]
    transmitted_map = {str(d["doc_id"]): {int(s["sentence_id"]) for s in d.get("sentences", [])} for d in transmitted}
    if doc_id is None or doc_id not in transmitted_map:
        result["parse_status"] = "invalid_citation"
        result["validation_errors"] = ["Positive verdict must cite a transmitted doc_id"]
        result["citation_valid"] = False
        return result
    valid_sents = transmitted_map[doc_id]
    if not obj["sentences"] or not set(obj["sentences"]).issubset(valid_sents):
        result["parse_status"] = "invalid_citation"
        result["validation_errors"] = ["Citation includes an empty or non-transmitted sentence list"]
        result["citation_valid"] = False
        return result
    result["parse_status"] = "valid"
    result["citation_valid"] = True
    return result


def correct_citation(parsed, claim):
    if not parsed or parsed.get("label") != claim_label(claim): return False
    doc_id = parsed.get("doc_id")
    if doc_id is None: return False
    cited = set(parsed.get("sentences", []))
    for gold in evidence_by_doc(claim).get(str(doc_id), []):
        if set(gold["rationale"]).issubset(cited): return True
    return False


def class_recall(rows, labels= ("SUPPORT", "CONTRADICT", "NOINFO")):
    out = {}
    for label in labels:
        subset = [r for r in rows if r.get("gold_label") == label]
        if not subset:
            out[label] = None
        else:
            out[label] = sum(r.get("predicted_label") == label for r in subset) / len(subset)
    return out


def classification_summary(rows):
    n = len(rows)
    correct = sum(r.get("parsed_valid_for_label", False) and r.get("predicted_label") == r.get("gold_label") for r in rows)
    return {"n": n, "accuracy": correct / n if n else None,
            "class_recall": class_recall(rows)}


def aggregate_retrieval(claims, ranking_by_id, transmitted_by_id, ks=(1,3,5)):
    qplus = [c for c in claims if claim_label(c) in ("SUPPORT", "CONTRADICT")]
    rows = []
    for c in qplus:
        cid = str(c["id"]); found = ranking_by_id[cid]["found"]
        tx = transmitted_by_id.get(cid, {})
        rel = relevant_doc_ids(c)
        row = {"claim_id": cid, "transmitted_rationale": bool(tx.get("contains_rationale", False)),
               "n_transmitted_documents": int(tx.get("n_transmitted_documents", 0)),
               "prompt_tokens": tx.get("prompt_tokens")}
        for k in ks: row.update(retrieval_metrics(found, rel, k))
        rows.append(row)
    out = {"n_q_plus": len(rows)}
    for k in ks:
        out[f"hit@{k}"] = float(np.mean([r[f"hit@{k}"] for r in rows])) if rows else None
        out[f"recall@{k}"] = float(np.mean([r[f"recall@{k}"] for r in rows])) if rows else None
        out[f"mrr@{k}"] = float(np.mean([r[f"rr@{k}"] for r in rows])) if rows else None
        out[f"transmitted_rationale@{k}"] = float(np.mean([r["transmitted_rationale"] for r in rows])) if rows else None
        out[f"avg_transmitted_documents@{k}"] = float(np.mean([r["n_transmitted_documents"] for r in rows])) if rows else None
        vals = [r["prompt_tokens"] for r in rows if r["prompt_tokens"] is not None]
        out[f"avg_prompt_tokens@{k}"] = float(np.mean(vals)) if vals else None
    out["per_claim"] = rows
    return out

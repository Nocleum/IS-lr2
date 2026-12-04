from __future__ import annotations
import json, os, time, uuid
from pathlib import Path
import yaml
import mlflow
from openai import OpenAI
from .config import load_config, load_endpoint
from .data import claim_label
from .index import load_index
from .metrics import evidence_by_doc, contains_rationale, parse_and_validate, correct_citation
from .prompts import ChatTokenCounter, build_context, llm_only_messages, oracle_context
from .utils import utc_now, write_json, append_jsonl, read_jsonl, package_versions, git_metadata, sha256_file


def _get_schema():
    return json.loads(Path("response_schema.json").read_text(encoding="utf-8"))


def _gold_oracle_item(claim):
    by_doc = evidence_by_doc(claim)
    if not by_doc: return None
    doc_id = sorted(by_doc)[0]
    first = by_doc[doc_id][0]
    return {"doc_id": doc_id, "rationale": first["rationale"]}


def _make_run_dir(experiment, config, endpoint, index_passport, resumed=None, allow_dirty=False):
    root = Path(config["runs"].get("root", "runs")); root.mkdir(parents=True, exist_ok=True)
    if resumed:
        d = root / resumed
        if not d.exists(): raise FileNotFoundError(f"Cannot resume: {d} does not exist")
        meta_path = d / "metadata.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("experiment") != experiment:
            raise ValueError(f"Run {resumed} belongs to {meta.get('experiment')}, not {experiment}")
        saved_cfg = yaml.safe_load((d / "config.yaml").read_text(encoding="utf-8"))
        if saved_cfg != config:
            raise ValueError("Cannot resume with a changed config.yaml; create a new run instead")
        saved_ep = yaml.safe_load((d / "endpoint_snapshot.yaml").read_text(encoding="utf-8"))
        current_ep = {"base_url": endpoint["base_url"], "model": endpoint.get("model"),
                      "model_revision": endpoint.get("model_revision"), "weights_format": endpoint.get("weights_format")}
        if saved_ep != current_ep:
            raise ValueError("Cannot resume with a changed endpoint/model; create a new run instead")
        if meta.get("retrieval_index_sha256") != index_passport.get("vectors_sha256"):
            raise ValueError("Cannot resume with a changed retrieval index")
        current_git = git_metadata(require_clean=not allow_dirty)
        if meta.get("commit") and current_git.get("commit") != meta.get("commit"):
            raise ValueError("Cannot resume from a different Git commit")
        meta["status"] = "running"; meta["resumed_at"] = utc_now()
        write_json(meta, meta_path)
        return resumed, d, meta
    run_id = f"{experiment}_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    d = root / run_id; d.mkdir(parents=True, exist_ok=False)
    git = git_metadata(require_clean=not allow_dirty)
    meta = {
        "run_id": run_id, "work": "LR2", "experiment": experiment, "status": "running",
        "started_at": utc_now(), "ended_at": None, "commit": git["commit"], "dirty_worktree": git["dirty"],
        "versions": package_versions(), "endpoint": endpoint["base_url"],
        "model": endpoint.get("model", config["llm"]["model"]),
        "model_revision": endpoint.get("model_revision"), "weights_format": endpoint.get("weights_format"),
        "server": endpoint.get("server"), "server_version": package_versions().get("vllm"),
        "hardware": endpoint.get("hardware"),
        "tokenizer": config["llm"]["tokenizer"], "temperature": config["llm"]["temperature"],
        "max_output_tokens": config["llm"]["max_output_tokens"],
        "retrieval_encoder": config["retrieval"]["model"],
        "retrieval_index_sha256": index_passport["vectors_sha256"],
        "data_archive_sha256": json.loads(Path("data/manifest.json").read_text())["archive_sha256"],
        "input_token_budget": config["llm"]["input_token_budget"],
    }
    write_json(meta, d / "metadata.json")
    (d / "config.yaml").write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8")
    (d / "endpoint_snapshot.yaml").write_text(yaml.safe_dump({
        "base_url": endpoint["base_url"], "model": endpoint.get("model"),
        "model_revision": endpoint.get("model_revision"), "weights_format": endpoint.get("weights_format")
    }, sort_keys=False), encoding="utf-8")
    return run_id, d, meta


def _prepare_contexts(claims, ranking_by_id, documents, counter, budget, ks=(1,3,5)):
    contexts = {k: {} for k in ks}
    diag = {k: {} for k in ks}
    for claim in claims:
        cid = str(claim["id"])
        found5 = ranking_by_id[cid]["found"]
        for k in ks:
            tx, messages, n_tokens = build_context(claim["claim"], found5[:k], documents, counter, budget)
            contexts[k][cid] = {"transmitted": tx, "messages": messages, "prompt_tokens": n_tokens}
            diag[k][cid] = {
                "contains_rationale": contains_rationale(tx, claim),
                "n_transmitted_documents": len(tx), "prompt_tokens": n_tokens,
                "transmitted_doc_ids": [d["doc_id"] for d in tx],
                "transmitted": tx,
            }
    return contexts, diag


def _call_model(client, model, messages, max_tokens, schema):
    start = time.perf_counter()
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0.0,
        max_tokens=max_tokens,
        response_format=schema,
    )
    elapsed = time.perf_counter() - start
    content = response.choices[0].message.content if response.choices else None
    usage = getattr(response, "usage", None)
    usage_prompt = getattr(usage, "prompt_tokens", None) if usage else None
    usage_completion = getattr(usage, "completion_tokens", None) if usage else None
    finish = response.choices[0].finish_reason if response.choices else None
    return content, elapsed, usage_prompt, usage_completion, finish


def _result_record(client, model, schema, claim, mode, k, found, transmitted, messages, prompt_tokens,
                   search_time, gold_label, max_tokens, budget, oracle_gold=None):
    started_at = utc_now()
    record = {
        "request_id": uuid.uuid4().hex, "claim_id": str(claim["id"]), "claim": claim["claim"],
        "mode": mode, "k": k, "gold_label": gold_label,
        "found": found, "transmitted": transmitted,
        "prompt": messages, "prompt_tokens": prompt_tokens,
        "prompt_budget": budget, "search_time_seconds": float(search_time),
        "generation_time_seconds": None, "raw_response": None, "parsed_json": None,
        "parse_status": "not_called", "validation_errors": [], "status": "running",
        "api_usage_prompt_tokens": None, "api_usage_completion_tokens": None,
        "prompt_token_mismatch": False, "started_at": started_at, "ended_at": None,
        "oracle_gold_used": oracle_gold,
    }
    try:
        raw, generation_s, usage_prompt, usage_completion, finish_reason = _call_model(
            client, model, messages, max_tokens, schema)
        record.update({"raw_response": raw, "generation_time_seconds": generation_s,
                       "api_usage_prompt_tokens": usage_prompt,
                       "api_usage_completion_tokens": usage_completion,
                       "finish_reason": finish_reason,
                       "prompt_token_mismatch": usage_prompt is not None and int(usage_prompt) != int(prompt_tokens),
                       "prompt_token_budget_violation": usage_prompt is not None and int(usage_prompt) > int(budget)})
        if raw is None:
            parsed = {"parsed": None, "parse_status": "empty_response", "validation_errors": ["Empty response content"]}
        else:
            parsed = parse_and_validate(raw, mode, transmitted)
        record["parsed_json"] = parsed["parsed"]
        record["parse_status"] = parsed["parse_status"]
        record["validation_errors"] = parsed.get("validation_errors", [])
        record["citation_valid"] = parsed.get("citation_valid")
        obj = parsed.get("parsed")
        record["predicted_label"] = obj.get("label") if isinstance(obj, dict) and obj.get("label") in {"SUPPORT", "CONTRADICT", "NOINFO"} else None
        # Accuracy is label accuracy; malformed/unparsed model answers remain incorrect.
        record["parsed_valid_for_label"] = parsed["parse_status"] == "valid"
        record["correct_label"] = bool(record["parsed_valid_for_label"] and record["predicted_label"] == gold_label)
        record["correct_citation"] = bool(mode != "llm_only" and parsed.get("citation_valid") is True and correct_citation(obj, claim))
        if record.get("prompt_token_budget_violation"):
            record["status"] = "prompt_token_budget_violation"
            record["parsed_valid_for_label"] = False
            record["correct_label"] = False
            record["correct_citation"] = False
        else:
            record["status"] = "completed" if record["parse_status"] == "valid" else "parse_error"
    except Exception as exc:
        record.update({"status": "api_error", "parse_status": "not_available", "error": repr(exc),
                       "predicted_label": None, "parsed_valid_for_label": False,
                       "correct_label": False, "correct_citation": False})
    record["ended_at"] = utc_now()
    return record


def _load_experiment_inputs():
    corpus = read_jsonl("data/claims_dev_labeled.jsonl")
    split = json.loads(Path("data/splits.json").read_text(encoding="utf-8"))
    dev_ids = {str(x) for x in split["dev_ids"]}
    dev_claims = [c for c in corpus if str(c["id"]) in dev_ids]
    if len(dev_claims) != 90:
        raise ValueError(f"Expected 90 dev claims, found {len(dev_claims)}")
    return dev_claims


def _warmup_from_train(client, model, schema, config, run_dir):
    """One unscored format/warm-up call using claims_train, as required by the handout."""
    warmup_path = run_dir / "warmup.json"
    if warmup_path.exists():
        previous = json.loads(warmup_path.read_text(encoding="utf-8"))
        if previous.get("status") == "completed" and previous.get("parse_status") == "valid":
            return
    train_path = Path("data/claims_train.jsonl")
    if not train_path.exists():
        raise FileNotFoundError("data/claims_train.jsonl missing; rerun prepare_data.py")
    train_claims = read_jsonl(train_path)
    if not train_claims:
        raise ValueError("claims_train.jsonl is empty")
    claim = train_claims[0]
    messages = llm_only_messages(claim["claim"])
    start = time.perf_counter()
    try:
        raw, generation_s, usage_prompt, usage_completion, finish = _call_model(
            client, model, messages, int(config["llm"]["max_output_tokens"]), schema)
        from .metrics import parse_and_validate
        parsed = parse_and_validate(raw or "", "llm_only", [])
        item = {"source": "claims_train.jsonl", "claim_id": str(claim["id"]),
                "scored": False, "raw_response": raw, "generation_time_seconds": generation_s,
                "api_usage_prompt_tokens": usage_prompt, "api_usage_completion_tokens": usage_completion,
                "finish_reason": finish, "parse_status": parsed["parse_status"],
                "status": "completed" if parsed["parse_status"] == "valid" else "format_error"}
    except Exception as exc:
        item = {"source": "claims_train.jsonl", "claim_id": str(claim["id"]),
                "scored": False, "status": "failed", "error": repr(exc),
                "elapsed_seconds": time.perf_counter() - start}
        write_json(item, warmup_path)
        raise RuntimeError(f"LR2 warm-up using claims_train failed: {exc}") from exc
    write_json(item, warmup_path)
    if item["status"] != "completed":
        raise RuntimeError(f"Warm-up response did not pass JSON/semantic validation: {item}")


def run_experiment(experiment, config_path="configs/lr2.yaml", endpoint_path="endpoint.yaml", resume=None, allow_dirty=False):
    config = load_config(config_path); endpoint = load_endpoint(endpoint_path)
    if endpoint.get("model"): config["llm"]["model"] = endpoint["model"]
    # Dataset and index artifacts must exist and be hash-consistent before any LLM call.
    for path in ("data/manifest.json", "data/claims_dev_labeled.jsonl", "data/splits.json", "index/passport.json"):
        if not Path(path).exists(): raise FileNotFoundError(f"Missing {path}; run preparation/build steps first")
    passport = json.loads(Path("index/passport.json").read_text(encoding="utf-8"))
    vectors, doc_map, documents, rankings = load_index()
    claims = _load_experiment_inputs()
    missing = {str(c["id"]) for c in claims} - set(rankings)
    if missing: raise ValueError(f"Missing retrieval rankings for claim IDs: {sorted(missing)[:5]}")
    if experiment == "exp2":
        baseline_complete = False
        for previous in Path(config["runs"].get("root", "runs")).glob("*/results.jsonl"):
            meta_file = previous.parent / "metadata.json"
            if not meta_file.exists():
                continue
            prev_meta = json.loads(meta_file.read_text(encoding="utf-8"))
            if prev_meta.get("experiment") != "exp1" or prev_meta.get("status") != "completed":
                continue
            rows = read_jsonl(previous)
            k3 = {str(r.get("claim_id")): r for r in rows
                  if r.get("mode") == "rag" and r.get("k") == 3 and r.get("status") in ("completed", "parse_error", "prompt_token_budget_violation", "api_error")}
            if set(k3) == {str(c["id"]) for c in claims}:
                baseline_complete = True
                break
        if not baseline_complete:
            raise RuntimeError("Experiment 2 requires a completed Experiment 1 run with one RAG k=3 result for all 90 dev claims.")

    counter = ChatTokenCounter(config["llm"]["tokenizer"])
    budget = int(config["llm"]["input_token_budget"])
    if not counter.exact_chat_template:
        budget = int(budget * (1.0 - float(config["llm"].get("reserve_fraction_if_usage_only", 0.1))))
    contexts, diagnostics = _prepare_contexts(claims, rankings, documents, counter, budget, (1,3,5))

    # Match the course rule: official experiments require a clean, committed working tree.
    git_metadata(require_clean=not allow_dirty)
    run_id, run_dir, metadata = _make_run_dir(experiment, config, endpoint, passport, resume, allow_dirty)
    metadata["prompt_counter_mode"] = counter.mode
    metadata["prompt_counter_load_error"] = getattr(counter, "load_error", None)
    metadata["effective_prompt_budget_tokens"] = budget
    write_json(metadata, run_dir / "metadata.json")
    results_path = run_dir / "results.jsonl"
    existing = read_jsonl(results_path) if results_path.exists() else []
    done_keys = {(r.get("claim_id"), r.get("mode"), r.get("k")) for r in existing if r.get("status") in ("completed", "parse_error")}

    # Save the three-list diagnostics for all dev Q+ claims at all k values, even before model calls.
    with open(run_dir / "context_diagnostics.jsonl", "w", encoding="utf-8") as f:
        for k in (1,3,5):
            for c in claims:
                cid = str(c["id"])
                r = {"claim_id": cid, "gold_label": c["gold_label"], "k": k,
                     "found": rankings[cid]["found"][:k], **diagnostics[k][cid]}
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    model = endpoint.get("model", config["llm"]["model"])
    client = OpenAI(base_url=endpoint["base_url"], api_key=endpoint.get("api_key", "none"),
                    timeout=float(config["llm"].get("timeout_seconds", 300)), max_retries=0)
    schema = _get_schema()
    calls = []
    try:
        _warmup_from_train(client, model, schema, config, run_dir)
        if experiment == "exp1":
            for c in claims:
                cid = str(c["id"]); gold_label = c["gold_label"]
                llm_messages = llm_only_messages(c["claim"])
                llm_tokens = counter.count(llm_messages)
                if llm_tokens > budget:
                    raise ValueError(f"LLM-only prompt for claim {cid} uses {llm_tokens}>{budget} tokens")
                tasks = [
                    ("llm_only", None, [], [], llm_messages, llm_tokens, 0.0, None),
                    ("rag", 3, rankings[cid]["found"][:3], contexts[3][cid]["transmitted"], contexts[3][cid]["messages"],
                     contexts[3][cid]["prompt_tokens"], rankings[cid]["search_time_seconds_estimated"], None),
                ]
                if gold_label in ("SUPPORT", "CONTRADICT"):
                    oracle_gold = _gold_oracle_item(c)
                    tx, msgs, n_tokens = oracle_context(c["claim"], [oracle_gold], documents, counter, budget)
                    tasks.append(("oracle", None, [], tx, msgs, n_tokens, 0.0, oracle_gold))
                for mode, k, found, transmitted, messages, prompt_tokens, search_s, oracle_gold in tasks:
                    key = (cid, mode, k)
                    if key in done_keys: continue
                    rec = _result_record(client, model, schema, c, mode, k, found, transmitted, messages,
                                         prompt_tokens, search_s, gold_label,
                                         int(config["llm"]["max_output_tokens"]), budget, oracle_gold)
                    append_jsonl(results_path, rec); calls.append(rec)
        elif experiment == "exp2":
            for c in claims:
                cid = str(c["id"]); gold_label = c["gold_label"]
                for k in (1,5):
                    key = (cid, "rag", k)
                    if key in done_keys: continue
                    rec = _result_record(client, model, schema, c, "rag", k, rankings[cid]["found"][:k],
                                         contexts[k][cid]["transmitted"], contexts[k][cid]["messages"],
                                         contexts[k][cid]["prompt_tokens"], rankings[cid]["search_time_seconds_estimated"],
                                         gold_label, int(config["llm"]["max_output_tokens"]), budget)
                    append_jsonl(results_path, rec); calls.append(rec)
        else:
            raise ValueError("experiment must be 'exp1' or 'exp2'")

        all_results = read_jsonl(results_path) if results_path.exists() else []
        # On resume, retain the last attempt per (claim, mode, k) for metrics while preserving every attempt in JSONL.
        latest = {}
        for row in all_results:
            latest[(row.get("claim_id"), row.get("mode"), row.get("k"))] = row
        summary_rows = list(latest.values())
        # Experiment 2 is paired against the already completed k=3 baseline from Experiment 1.
        if experiment == "exp2":
            baseline = []
            for previous in Path(config["runs"].get("root", "runs")).glob("*/results.jsonl"):
                if previous.parent == run_dir: continue
                meta_file = previous.parent / "metadata.json"
                if not meta_file.exists(): continue
                prev_meta = json.loads(meta_file.read_text(encoding="utf-8"))
                if prev_meta.get("experiment") != "exp1": continue
                for row in read_jsonl(previous):
                    if row.get("mode") == "rag" and row.get("k") == 3:
                        baseline.append(row)
            if baseline:
                base_latest = {}
                for row in baseline:
                    base_latest[row.get("claim_id")] = row
                summary_rows.extend(base_latest.values())
                metadata["paired_k3_baseline_run_ids"] = sorted({
                    p.parent.name for p in Path(config["runs"].get("root", "runs")).glob("*/results.jsonl")
                    if p.parent != run_dir and (p.parent / "metadata.json").exists()
                    and json.loads((p.parent / "metadata.json").read_text(encoding="utf-8")).get("experiment") == "exp1"
                })
        metrics = _summarize_run(experiment, summary_rows, claims, rankings, diagnostics)
        write_json(metrics, run_dir / "metrics.json")
        metadata["status"] = "completed"
        metadata["ended_at"] = utc_now()
        metadata["calls_in_this_process"] = len(calls)
        metadata["calls_total_in_run"] = len(all_results)
        write_json(metadata, run_dir / "metadata.json")
        _log_mlflow(run_id, run_dir, metadata, metrics, config)
        print(json.dumps({"run_id": run_id, "path": str(run_dir), "calls_added": len(calls),
                          "calls_total": len(all_results), "metrics": metrics.get("classification", {})},
                         ensure_ascii=False, indent=2))
    except Exception:
        metadata["status"] = "failed"; metadata["ended_at"] = utc_now()
        write_json(metadata, run_dir / "metadata.json")
        raise
    finally:
        client.close()
    return run_dir


def _summarize_run(experiment, results, claims, rankings, diagnostics):
    by_mode = {}
    for r in results:
        by_mode.setdefault((r.get("mode"), r.get("k")), []).append(r)
    out = {"experiment": experiment, "records": len(results), "mode_summaries": {}}
    for (mode, k), rows in by_mode.items():
        good_cites = sum(bool(r.get("correct_citation")) for r in rows if r.get("gold_label") in ("SUPPORT", "CONTRADICT"))
        n_positive = sum(r.get("gold_label") in ("SUPPORT", "CONTRADICT") for r in rows)
        out["mode_summaries"][f"{mode}_k{k}"] = {
            "n": len(rows), "accuracy": sum(bool(r.get("correct_label")) for r in rows) / len(rows) if rows else None,
            "class_recall": {lab: (sum(r.get("gold_label") == lab and r.get("predicted_label") == lab and r.get("parsed_valid_for_label") for r in rows) /
                                     sum(r.get("gold_label") == lab for r in rows)) if any(r.get("gold_label") == lab for r in rows) else None
                              for lab in ("SUPPORT", "CONTRADICT", "NOINFO")},
            "correct_citation_count": good_cites if mode != "llm_only" else None,
            "correct_citation_fraction_positive": good_cites / n_positive if mode != "llm_only" and n_positive else None,
            "api_errors": sum(r.get("status") == "api_error" for r in rows),
            "parse_errors": sum(r.get("status") == "parse_error" for r in rows),
            "prompt_budget_violations": sum(r.get("status") == "prompt_token_budget_violation" for r in rows),
            "prompt_token_mismatches": sum(bool(r.get("prompt_token_mismatch")) for r in rows),
            "avg_api_prompt_tokens": (sum(r.get("api_usage_prompt_tokens", 0) or 0 for r in rows if r.get("api_usage_prompt_tokens") is not None) /
                                      sum(r.get("api_usage_prompt_tokens") is not None for r in rows)) if any(r.get("api_usage_prompt_tokens") is not None for r in rows) else None,
        }
    if experiment == "exp1":
        llm = {r["claim_id"]: r for r in by_mode.get(("llm_only", None), [])}
        rag = {r["claim_id"]: r for r in by_mode.get(("rag", 3), [])}
        paired = [(llm[cid], rag[cid]) for cid in llm.keys() & rag.keys()]
        out["llm_only_to_rag_k3"] = {
            "paired_n": len(paired),
            "fixed": sum(not a.get("correct_label") and b.get("correct_label") for a,b in paired),
            "broken": sum(a.get("correct_label") and not b.get("correct_label") for a,b in paired),
            "both_correct": sum(a.get("correct_label") and b.get("correct_label") for a,b in paired),
            "both_wrong": sum(not a.get("correct_label") and not b.get("correct_label") for a,b in paired),
        }
        oracle = by_mode.get(("oracle", None), [])
        oracle_ids = {r["claim_id"] for r in oracle}
        def acc_subset(rows, ids):
            ss = [r for r in rows if r.get("claim_id") in ids]
            return sum(r.get("correct_label", False) for r in ss)/len(ss) if ss else None
        out["positive_60_comparison"] = {
            "n_oracle": len(oracle),
            "llm_only_accuracy_same_60": acc_subset(by_mode.get(("llm_only", None), []), oracle_ids),
            "rag_k3_accuracy_same_60": acc_subset(by_mode.get(("rag", 3), []), oracle_ids),
            "oracle_accuracy": sum(r.get("correct_label", False) for r in oracle)/len(oracle) if oracle else None,
        }
    if experiment == "exp2":
        out["retrieval_context_metrics"] = {}
        qplus = [c for c in claims if c.get("gold_label") in ("SUPPORT", "CONTRADICT")]
        for k in (1,3,5):
            diag_rows = [diagnostics[k][str(c["id"])] for c in qplus]
            found = [rankings[str(c["id"])]["found"] for c in qplus]
            from .metrics import retrieval_metrics, relevant_doc_ids
            per = [retrieval_metrics(f, relevant_doc_ids(c), k) for c,f in zip(qplus,found)]
            n = len(qplus)
            out["retrieval_context_metrics"][str(k)] = {
                "n_q_plus": n,
                "hit": sum(x[f"hit@{k}"] for x in per)/n if n else None,
                "recall": sum(x[f"recall@{k}"] for x in per)/n if n else None,
                "mrr": sum(x[f"rr@{k}"] for x in per)/n if n else None,
                "transmitted_rationale_fraction": sum(x["contains_rationale"] for x in diag_rows)/n if n else None,
                "avg_transmitted_documents": sum(x["n_transmitted_documents"] for x in diag_rows)/n if n else None,
                "avg_prompt_tokens": sum(x["prompt_tokens"] for x in diag_rows)/n if n else None,
            }
        for k in (1,5):
            base = {r["claim_id"]:r for r in by_mode.get(("rag",3),[])}
            current = {r["claim_id"]:r for r in by_mode.get(("rag",k),[])}
            pairs = [(base[cid],current[cid]) for cid in base.keys() & current.keys()]
            out.setdefault("paired_rag_k3_transitions", {})[str(k)] = {
                "paired_n": len(pairs),
                "fixed": sum(not a.get("correct_label") and b.get("correct_label") for a,b in pairs),
                "broken": sum(a.get("correct_label") and not b.get("correct_label") for a,b in pairs),
            }
    return out


def _log_mlflow(run_id, run_dir, metadata, metrics, config):
    tracking_uri = config["runs"].get("mlflow_tracking_uri", "sqlite:///mlflow.db")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(config["runs"].get("mlflow_experiment", "lr2_scifact_rag"))
    with mlflow.start_run(run_name=run_id):
        mlflow.set_tags({"work": "LR2", "experiment": metadata["experiment"],
                         "commit": str(metadata.get("commit")), "model": metadata["model"],
                         "server": str(metadata.get("server")), "retrieval_encoder": metadata.get("retrieval_encoder")})
        mlflow.log_params({"retrieval_model": config["retrieval"]["model"],
                           "input_token_budget": config["llm"]["input_token_budget"],
                           "temperature": config["llm"]["temperature"],
                           "max_output_tokens": config["llm"]["max_output_tokens"]})
        for name, row in metrics.get("mode_summaries", {}).items():
            for key in ("accuracy", "correct_citation_fraction_positive"):
                val = row.get(key)
                if isinstance(val, (int,float)) and val is not None:
                    mlflow.log_metric(f"{name}.{key}", val)
            for label, val in row.get("class_recall", {}).items():
                if isinstance(val, (int,float)) and val is not None:
                    mlflow.log_metric(f"{name}.recall_{label}", val)
        for k, row in metrics.get("retrieval_context_metrics", {}).items():
            for key, val in row.items():
                if isinstance(val, (int,float)) and val is not None:
                    mlflow.log_metric(f"retrieval.k{k}.{key}", val)
        mlflow.log_artifacts(str(run_dir), artifact_path="run")

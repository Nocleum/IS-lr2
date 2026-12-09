from __future__ import annotations
from pathlib import Path
import json

PROMPT_DIR = Path("prompts")


def _read(name):
    return (PROMPT_DIR / name).read_text(encoding="utf-8").strip()


class ChatTokenCounter:
    """Count the full chat prompt with the served model's tokenizer/template."""
    def __init__(self, tokenizer_name):
        self.tokenizer = None
        try:
            from transformers import AutoTokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        except Exception as exc:
            # Some remote APIs do not expose/download their tokenizer. Use a conservative
            # character estimate with a 10% budget reserve, then compare against API usage.
            self.load_error = repr(exc)
        else:
            self.load_error = None
        self.exact_chat_template = bool(
            self.tokenizer is not None and hasattr(self.tokenizer, "apply_chat_template")
            and getattr(self.tokenizer, "chat_template", None) is not None
        )
        self.mode = ("model_chat_template" if self.exact_chat_template else
                     "local_tokenizer_no_chat_template" if self.tokenizer is not None else "character_estimate")


    def count(self, messages):
        if self.exact_chat_template:
            ids = self.tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
            )

            # BatchEncoding: извлекаем именно token IDs,
            # а не количество сообщений.
            if hasattr(ids, "input_ids"):
                ids = ids["input_ids"]

            if hasattr(ids, "tolist"):
                ids = ids.tolist()

            if ids and isinstance(ids[0], list):
                ids = ids[0]

            return len(ids)

        text = "\n".join(
            f"{m['role'].upper()}: {m['content']}" for m in messages
        ) + "\nASSISTANT:"

        if self.tokenizer is not None:
            return len(
                self.tokenizer(
                    text,
                    add_special_tokens=True,
                    truncation=False,
                )["input_ids"]
            )

        return max(1, (len(text) + 2) // 3)



def render_context(transmitted):
    blocks = []
    for doc in transmitted:
        lines = [f"DOC_ID: {doc['doc_id']}", f"TITLE: {doc.get('title', '')}"]
        for sent in doc.get("sentences", []):
            lines.append(f"[{int(sent['sentence_id'])}] {sent['text']}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks) if blocks else "[No evidence documents were retrieved or fit the prompt budget.]"


def llm_only_messages(claim):
    system = _read("system.txt")
    user = _read("llm_only_user.txt").format(claim=claim)
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def rag_messages(claim, transmitted):
    system = _read("system.txt")
    user = _read("rag_user.txt").format(claim=claim, context=render_context(transmitted))
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def oracle_messages(claim, transmitted):
    system = _read("system.txt")
    user = _read("oracle_user.txt").format(claim=claim, context=render_context(transmitted))
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def build_context(claim, found, documents, token_counter, budget=2048):
    """Greedy rank-order packing. Include whole docs where possible; partial final doc by sentence."""
    transmitted = []
    base = rag_messages(claim, transmitted)
    base_tokens = token_counter.count(base)
    if base_tokens > budget:
        raise ValueError(f"RAG instruction and claim alone need {base_tokens} tokens, over budget={budget}")
    stop = False
    for hit in found:
        if stop: break
        doc_id = str(hit["doc_id"])
        doc = documents.get(doc_id)
        if doc is None: continue
        candidate_doc = {"doc_id": doc_id, "title": doc.get("title", ""), "sentences": []}
        # If title+first sentence cannot fit, no part of this document is sent and packing stops.
        for sentence_id, sentence in enumerate(doc.get("sentences", [])):
            candidate_doc["sentences"].append({"sentence_id": sentence_id, "text": sentence})
            candidate = transmitted + [candidate_doc]
            count = token_counter.count(rag_messages(claim, candidate))
            if count > budget:
                candidate_doc["sentences"].pop()
                stop = True
                break
        if candidate_doc["sentences"]:
            transmitted.append(candidate_doc)
        elif doc.get("sentences"):
            stop = True
        # Empty abstract rows are skipped; they cannot provide evidence.
    messages = rag_messages(claim, transmitted)
    tokens = token_counter.count(messages)
    if tokens > budget:
        raise AssertionError(f"Context builder exceeded budget: {tokens}>{budget}")
    return transmitted, messages, tokens


def oracle_context(claim, gold_evidence, documents, token_counter, budget=2048):
    """Construct an oracle-only rationale excerpt; only evaluator code supplies this data."""
    if not gold_evidence:
        raise ValueError("Oracle is only defined for SUPPORT/CONTRADICT claims")
    item = sorted(gold_evidence, key=lambda x: str(x["doc_id"]))[0]
    doc = documents[str(item["doc_id"])]
    sentence_ids = list(item["rationale"])
    transmitted = [{"doc_id": str(item["doc_id"]), "title": doc.get("title", ""),
                    "sentences": [{"sentence_id": sid, "text": doc["sentences"][sid]} for sid in sentence_ids]}]
    messages = oracle_messages(claim, transmitted)
    tokens = token_counter.count(messages)
    if tokens > budget:
        raise ValueError(f"Gold oracle excerpt uses {tokens} tokens, exceeds input budget {budget}")
    return transmitted, messages, tokens

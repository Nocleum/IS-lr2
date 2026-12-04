import math
from src.lr2.metrics import retrieval_metrics, contains_rationale, parse_and_validate, correct_citation


def test_known_retrieval_metric_example_from_handout():
    found = [{"doc_id":"x"}, {"doc_id":"y"}, {"doc_id":"d1"}]
    relevant = {"d1", "d2"}
    k3 = retrieval_metrics(found, relevant, 3)
    assert k3["hit@3"] == 1
    assert k3["recall@3"] == 0.5
    assert math.isclose(k3["rr@3"], 1/3)
    k1 = retrieval_metrics(found, relevant, 1)
    assert k1["hit@1"] == 0
    assert k1["recall@1"] == 0.0
    assert k1["rr@1"] == 0.0


def sample_claim():
    return {"id": 1, "claim": "example", "evidence": {"doc-1": [
        {"label":"SUPPORT", "sentences":[2,3]}
    ]}}


def test_rationale_requires_all_gold_sentences():
    claim = sample_claim()
    full = [{"doc_id":"doc-1", "sentences":[{"sentence_id":2,"text":"a"},{"sentence_id":3,"text":"b"}]}]
    partial = [{"doc_id":"doc-1", "sentences":[{"sentence_id":2,"text":"a"}]}]
    assert contains_rationale(full, claim) is True
    assert contains_rationale(partial, claim) is False


def test_response_parser_rejects_unknown_label_and_extra_key():
    tx = [{"doc_id":"doc-1", "sentences":[{"sentence_id":2,"text":"a"}]}]
    bad_label = parse_and_validate('{"label":"MAYBE","doc_id":null,"sentences":[]}', "rag", tx)
    extra = parse_and_validate('{"label":"NOINFO","doc_id":null,"sentences":[],"why":"x"}', "rag", tx)
    assert bad_label["parse_status"] == "invalid_label"
    assert extra["parse_status"] == "invalid_structure"


def test_response_parser_rejects_non_transmitted_sentence():
    tx = [{"doc_id":"doc-1", "sentences":[{"sentence_id":2,"text":"a"}]}]
    result = parse_and_validate('{"label":"SUPPORT","doc_id":"doc-1","sentences":[3]}', "rag", tx)
    assert result["parse_status"] == "invalid_citation"
    assert result["citation_valid"] is False


def test_correct_link_requires_same_document_and_complete_rationale():
    claim = sample_claim()
    correct = {"label":"SUPPORT", "doc_id":"doc-1", "sentences":[2,3,4]}
    wrong_doc = {"label":"SUPPORT", "doc_id":"doc-2", "sentences":[2,3]}
    partial = {"label":"SUPPORT", "doc_id":"doc-1", "sentences":[2]}
    assert correct_citation(correct, claim)
    assert not correct_citation(wrong_doc, claim)
    assert not correct_citation(partial, claim)


def test_normalized_self_similarity_is_one():
    import numpy as np
    vector = np.array([3.0, 4.0], dtype=np.float32)
    vector /= np.linalg.norm(vector)
    assert math.isclose(float(vector @ vector), 1.0, rel_tol=1e-6)

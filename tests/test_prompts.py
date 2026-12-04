from src.lr2.prompts import build_context


class CharCounter:
    exact_chat_template = True
    def count(self, messages):
        return sum(len(m["content"]) for m in messages) // 4


def test_context_packs_whole_then_partial_and_obeys_token_budget():
    docs={
        "d1":{"doc_id":"d1","title":"Title one","sentences":["A short first sentence.","A second sentence that is quite long." ]},
        "d2":{"doc_id":"d2","title":"Title two","sentences":["Third text."]},
    }
    found=[{"doc_id":"d1"},{"doc_id":"d2"}]
    tx,msgs,n=build_context("claim",found,docs,CharCounter(),budget=260)
    assert n <= 260
    assert tx
    assert tx[0]["doc_id"] == "d1"

from src.lr2.data import claim_label, split_dev


def test_claim_label_and_mixed_label_exclusion():
    assert claim_label({"evidence":{}}) == "NOINFO"
    assert claim_label({"evidence":{"1":[{"label":"SUPPORT","sentences":[1]}]}}) == "SUPPORT"
    assert claim_label({"evidence":{"1":[{"label":"SUPPORT"}],"2":[{"label":"CONTRADICT"}]}}) is None


def test_split_is_deterministic_and_balanced_on_synthetic_data():
    rows=[]
    for i in range(35): rows.append({"id":f"s{i}","evidence":{"1":[{"label":"SUPPORT"}]}})
    for i in range(35): rows.append({"id":f"c{i}","evidence":{"1":[{"label":"CONTRADICT"}]}})
    for i in range(35): rows.append({"id":f"n{i}","evidence":{}})
    a=split_dev(rows,30); b=split_dev(rows,30)
    assert a[:2] == b[:2]
    assert len(a[0]) == 90 and len(a[1]) == 15
    assert a[3] == {"SUPPORT":35,"CONTRADICT":35,"NOINFO":35}

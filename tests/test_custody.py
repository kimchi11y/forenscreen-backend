from datetime import datetime, timezone

import custody

T0 = datetime(2026, 1, 1, 12, 0, 0)


def make_chain(n=3):
    entries, prev = [], None
    for seq in range(1, n + 1):
        fields = dict(
            prev_hash=prev, subject_type="asset", subject_id="a1",
            event_type="registered", actor="u1", occurred_at=T0, payload={"n": seq},
        )
        digest = custody.compute_entry_hash(**fields)
        entries.append({**fields, "seq": seq, "entry_hash": digest, "occurred_at": T0.isoformat()})
        prev = digest
    return entries


def test_canonical_json_ignores_key_order():
    assert custody.canonical_json({"b": 1, "a": 2}) == custody.canonical_json({"a": 2, "b": 1})


def test_hash_ignores_timezone_representation():
    kwargs = dict(prev_hash=None, subject_type="asset", subject_id=1, event_type="x", actor="u", payload={})
    aware = custody.compute_entry_hash(occurred_at=T0.replace(tzinfo=timezone.utc), **kwargs)
    assert aware == custody.compute_entry_hash(occurred_at=T0, **kwargs)


def test_intact_chain_verifies():
    report = custody.verify_chain(make_chain())
    assert report["intact"] and report["entries"] == 3 and report["problems"] == []


def test_edited_payload_is_detected():
    chain = make_chain()
    chain[1]["payload"] = {"n": 999}
    report = custody.verify_chain(chain)
    assert not report["intact"]
    assert report["problems"][0]["problem"] == "hash_mismatch"
    assert report["problems"][0]["seq"] == 2


def test_removed_entry_is_detected():
    chain = make_chain()
    del chain[1]
    problems = custody.verify_chain(chain)["problems"]
    assert any(p["problem"] == "broken_link" for p in problems)

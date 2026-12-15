from fpl.api import Quota


def test_quota_window():
    q = Quota(limit=2, seconds=60)
    assert [q.allow(0), q.allow(1), q.allow(59)] == [True, True, False]  # 3rd in window blocked
    assert q.allow(60)  # new window resets

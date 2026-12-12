"""MELD face tracks and speaker selectors (PLANS/02 §2, decision M1)."""

from aumambafer.data.tracks import Track, iou, link, select_m1a, select_m1c, track_stats


def test_iou():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    assert abs(iou((0, 0, 10, 10), (5, 0, 15, 10)) - 50 / 150) < 1e-9


def test_link_keeps_two_faces_apart_and_bridges_gaps():
    left, right = (0, 0, 10, 10), (50, 0, 60, 10)
    dets = [[left, right], [left], [], [left, right], [right]]
    assert [t.frames for t in link(dets, max_gap=3)] == [[0, 1, 3], [0, 3, 4]]
    # a 3-frame gap is too long for max_gap=2: the right face starts a new track
    assert [t.frames for t in link(dets, max_gap=2)] == [[0, 1, 3], [0], [3, 4]]


def test_selectors_prefer_moving_mouth_vs_largest_face():
    still_big = Track([0, 1, 2, 3], [(0, 0, 40, 40)] * 4, [0.1, 0.1, 0.1, 0.1])
    talking = Track([0, 1, 2, 3], [(50, 20, 80, 50)] * 4, [0.05, 0.2, 0.05, 0.2])
    stats = [track_stats(t, 4, 100, 100) for t in (still_big, talking)]
    assert select_m1c(stats) == 0 and select_m1a(stats) == 1
    assert select_m1a([]) is None and select_m1c([]) is None

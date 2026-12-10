import numpy as np
import pytest

from gemrl.graph import load_graph


@pytest.fixture(scope="module")
def g():
    return load_graph()


def test_ten_nodes(g):
    assert g.n_nodes == 10
    for needed in ["grand_hall", "grand_staircase", "tutankhamun_a", "tutankhamun_b", "khufu_ships"]:
        assert needed in g.ids


def test_walking_times_are_symmetric_and_positive(g):
    assert np.allclose(g.walk, g.walk.T)
    off_diagonal = g.walk[~np.eye(g.n_nodes, dtype=bool)]
    assert (off_diagonal > 0).all()


def test_grand_hall_is_entry_and_exit(g):
    assert g.entry_id == "grand_hall"
    assert g.exit_id == "grand_hall"


def test_staircase_is_a_mandatory_chokepoint(g):
    upper = {i for i in g.ids if i.startswith("galleries_") or i.startswith("tutankhamun_")}
    reachable_without_stairs = g.reachable_from("grand_hall", avoid_id="grand_staircase")
    assert upper.isdisjoint(reachable_without_stairs)


def test_khufu_needs_a_dedicated_trip(g):
    khufu = g.index_of("khufu_ships")
    assert [g.ids[j] for j in g.neighbors(khufu)] == ["grand_hall"]
    assert g.nodes[khufu].requires_dedicated_trip


def test_mentor_walking_time_ranges(g):
    d = g.shortest_walk_minutes()
    hall = g.index_of("grand_hall")
    far_end_nk = d[hall, g.index_of("galleries_7_9")]
    assert 10 <= far_end_nk <= 15           # mentor: 10 to 15 min to the far end of the New Kingdom galleries
    assert d[hall, g.index_of("khufu_ships")] > far_end_nk   # mentor: Khufu is even longer


def test_dwell_samples_stay_inside_bounds(g):
    rng = np.random.default_rng(0)
    for node in g.nodes:
        samples = [g.sample_dwell(node.index, rng) for _ in range(300)]
        assert min(samples) >= node.dwell["min"] - 1e-9
        assert max(samples) <= node.dwell["max"] + 1e-9


def test_two_tutankhamun_halls_take_about_an_hour(g):
    rng = np.random.default_rng(1)
    a, b = g.index_of("tutankhamun_a"), g.index_of("tutankhamun_b")
    totals = [g.sample_dwell(a, rng) + g.sample_dwell(b, rng) for _ in range(5000)]
    assert 50 < np.mean(totals) < 65         # mentor: mean about 60 minutes
    assert np.percentile(totals, 95) > 90    # mentor: a meaningful fraction stays 90 to 120 minutes


def test_staircase_transit_is_5_to_8_minutes(g):
    rng = np.random.default_rng(2)
    stairs = g.index_of("grand_staircase")
    samples = [g.sample_dwell(stairs, rng) for _ in range(500)]
    assert 5 <= min(samples) and max(samples) <= 8


def test_limited_mobility_staircase_is_slower(g):
    rng = np.random.default_rng(3)
    stairs = g.index_of("grand_staircase")
    normal = np.mean([g.sample_dwell(stairs, rng) for _ in range(500)])
    limited = np.mean([g.sample_dwell(stairs, rng, limited_mobility=True) for _ in range(500)])
    assert limited > normal


def test_childrens_museum_can_be_dropped():
    g9 = load_graph(include_childrens_museum=False)
    assert g9.n_nodes == 9
    assert "childrens_museum" not in g9.ids

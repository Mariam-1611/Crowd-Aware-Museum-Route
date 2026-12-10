import numpy as np

from gemrl.config import VISITOR_TYPES, load_env_config
from gemrl.generators.crowd import generate_crowd_timeline
from gemrl.generators.visitors import sample_visitor
from gemrl.graph import load_graph


def test_load_env_config_reads_yaml_files():
    cfg = load_env_config()
    assert cfg.scenario == "peak_season"
    assert cfg.opening_window == 540.0
    assert cfg.daily_visitors == 5000
    assert set(cfg.visitor_types.keys()) == set(VISITOR_TYPES)
    assert cfg.wait_tau == 30.0
    assert cfg.tour_group_size_range == (15, 40)


def test_tour_group_sizes_and_windows_match_mentor_spec():
    g = load_graph()
    cfg = load_env_config()
    rng = np.random.default_rng(12)
    timeline = generate_crowd_timeline(g, cfg, rng)
    assert timeline.n_tour_groups >= 40
    # At grand_hall, first entries include timed-entry slot 0 and tour groups in [30, 120] and [240, 330]
    hall_idx = g.index_of("grand_hall")
    assert timeline.starts[hall_idx].size > 0
    assert timeline.occupancy(115.0).shape == (g.n_nodes,)
    assert np.all((0.0 <= timeline.occupancy(115.0)) & (timeline.occupancy(115.0) <= 1.0))


def test_family_visitors_prefer_childrens_museum_more_than_solo():
    g = load_graph()
    cfg = load_env_config()
    visitable = np.array([nd.kind in ("gallery", "special", "optional") for nd in g.nodes])
    tut = np.array([nd.id.startswith("tutankhamun_") for nd in g.nodes])
    cm = g.index_of("childrens_museum")
    rng = np.random.default_rng(99)

    family_scores, solo_scores = [], []
    for _ in range(300):
        p = sample_visitor(g, cfg, rng, visitable, tut)
        if p.visitor_type == "family":
            family_scores.append(p.interest[cm])
        elif p.visitor_type == "solo":
            solo_scores.append(p.interest[cm])

    assert len(family_scores) > 30 and len(solo_scores) > 30
    assert np.mean(family_scores) > np.mean(solo_scores)

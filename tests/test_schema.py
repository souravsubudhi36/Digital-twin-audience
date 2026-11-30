import numpy as np


def test_pricing_shape(load):
    p = load("pricing")
    assert p.pid.nunique() == 2058
    assert p.product_id.nunique() == 40
    assert (p.groupby("pid").size() == 40).all()
    assert (p.groupby("pid").product_id.nunique() == 40).all()
    assert (p.groupby("pid").slot.nunique() == 40).all()
    assert p.price.between(0, 60).all()
    assert set(p.bought_w3.unique()) <= {0, 1} and set(p.bought_w4.unique()) <= {0, 1}
    assert (p.is_free == (p.price == 0)).all()
    # price = ref_price x level/5, 11 levels
    assert set(p.price_level) == set(range(11))
    assert np.allclose(p.price, p.ref_price * p.price_ratio, atol=0.02)


def test_products(load):
    pr = load("products")
    assert len(pr) == 40 and pr.product_id.is_unique and pr.product_name.is_unique


def test_persons_and_traits(load):
    persons, traits, text = load("persons"), load("trait_scores"), load("persona_text")
    assert len(persons) == len(traits) == len(text) == 2058
    assert set(persons.pid) == set(traits.pid) == set(text.pid) == set(load("pricing").pid)
    assert persons.drop(columns="pid").notna().all().all()
    assert traits["big5_openness"].between(1, 5).all()
    assert traits["spendthrift"].between(4, 26).all()
    assert traits["crt"].between(0, 3).all()
    for c in ["impatience", "risk_aversion_gains", "loss_aversion", "trust_return_share"]:
        assert traits[c].between(0, 1).all(), c


def test_person_folds(load, cfg):
    f = load("person_folds")
    assert f.pid.is_unique and len(f) == 2058
    assert set(f.person_fold) == set(range(cfg.n_person_folds))
    sizes = f.person_fold.value_counts()
    assert sizes.max() - sizes.min() <= 1
    # train/test disjoint for every fold
    for k in range(cfg.n_person_folds):
        test, train = set(f.pid[f.person_fold == k]), set(f.pid[f.person_fold != k])
        assert not test & train and len(test | train) == 2058
    assert f.smoke.sum() == cfg.smoke_n_persons


def test_product_folds(load, cfg):
    f = load("product_folds")
    assert len(f) == 40 and f.product_id.is_unique
    assert (f.product_fold.value_counts() == 40 // cfg.n_product_folds).all()


def test_splits_deterministic(cfg, load):
    from twin.data.splits import person_folds
    a = person_folds(load("persons").pid.to_numpy(), cfg.n_person_folds, cfg.seed)
    assert np.array_equal(a.person_fold.to_numpy(), load("person_folds").person_fold.to_numpy())

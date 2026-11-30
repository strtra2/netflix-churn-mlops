import pandas as pd

from src.split import split_data


def test_split_proportions_and_stratified(df, cfg):
    train, val, test = split_data(df, cfg)
    n = len(df)
    assert len(train) + len(val) + len(test) == n
    assert abs(len(test) / n - 0.15) < 0.02
    assert abs(len(val) / n - 0.15) < 0.02
    rate = df["churned"].mean()
    for part in (train, val, test):
        assert abs(part["churned"].mean() - rate) < 0.03


def test_no_overlap(df, cfg):
    train, val, test = split_data(df, cfg)
    ids = [set(p["customer_id"]) for p in (train, val, test)]
    assert not (ids[0] & ids[1]) and not (ids[0] & ids[2]) and not (ids[1] & ids[2])


def test_frozen_test_set_reused_after_new_batch(df, cfg):
    _, _, test1 = split_data(df, cfg)
    # simulasi batch baru masuk
    extra = df.sample(100, random_state=1).copy()
    extra["customer_id"] = [f"new-{i}" for i in range(len(extra))]
    _, _, test2 = split_data(pd.concat([df, extra], ignore_index=True), cfg)
    assert set(test1["customer_id"]) == set(test2["customer_id"])

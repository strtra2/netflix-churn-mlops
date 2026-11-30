from scripts.make_batch import make_batch


def test_batch_not_derived_from_test_set(df):
    # Tandai baris test set lewat kolom yang tidak diubah oleh make_batch,
    # karena customer_id di batch selalu baru.
    test_ids = set(df["customer_id"].iloc[:300])
    df["favorite_genre"] = df["customer_id"].isin(test_ids).map({True: "TEST", False: "TRAIN"})

    batch = make_batch(df, test_ids, n=500, seed=0)

    assert len(batch) == 500
    assert set(batch["favorite_genre"]) == {"TRAIN"}
    assert batch["customer_id"].is_unique
    assert not batch["customer_id"].isin(df["customer_id"]).any()

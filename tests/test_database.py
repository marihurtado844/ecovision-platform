from app import database


def test_save_and_list_predictions(tmp_path):
    connection = database.connect(tmp_path / "sub" / "history.db")

    first = database.save_prediction(connection, "a.jpg", "fake", "glass", 0.9)
    second = database.save_prediction(connection, "b.jpg", "fake", "metal", 0.6)
    rows = database.list_predictions(connection)

    assert [row["id"] for row in rows] == [second, first]
    assert rows[0]["label"] == "metal"
    assert rows[1]["confidence"] == 0.9


def test_list_respects_limit(tmp_path):
    connection = database.connect(tmp_path / "history.db")
    for i in range(5):
        database.save_prediction(connection, f"{i}.jpg", "fake", "glass", 0.5)

    assert len(database.list_predictions(connection, limit=2)) == 2

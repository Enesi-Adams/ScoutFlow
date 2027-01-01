from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from app.core.localdatabase import LocalDatabaseError, SQLiteLocal


def test_save_and_pull_single_document(tmp_path: Path) -> None:
    db_file = tmp_path / "test.db"
    store = SQLiteLocal("leads", {"company": "Acme", "country": "US"}, db_path=db_file)

    ids = store.save_data()
    assert len(ids) == 1

    rows = SQLiteLocal("leads", db_path=db_file).pull_data()
    assert len(rows) == 1
    assert rows[0]["company"] == "Acme"
    assert rows[0]["_id"] == ids[0]


def test_save_batch_and_collection_isolation(tmp_path: Path) -> None:
    db_file = tmp_path / "test.db"
    store = SQLiteLocal("jobs", db_path=db_file)

    store.save_data(
        [
            {"title": "Python Scraper", "source": "x"},
            {"title": "FastAPI Fix", "source": "upwork"},
        ]
    )
    store.save_data({"source": "geoapify", "city": "Lagos"}, collection="businesses")

    jobs = store.pull_data("jobs")
    businesses = store.pull_data("businesses")

    assert len(jobs) == 2
    assert len(businesses) == 1
    assert businesses[0]["city"] == "Lagos"


def test_pull_with_filter_and_limit(tmp_path: Path) -> None:
    db_file = tmp_path / "test.db"
    store = SQLiteLocal("leads", db_path=db_file)
    store.save_data(
        [
            {"name": "A", "country": "UK"},
            {"name": "B", "country": "NG"},
            {"name": "C", "country": "UK"},
        ]
    )

    uk_leads = store.pull_data(filter_match={"country": "UK"})
    assert [r["name"] for r in uk_leads] == ["A", "C"]

    limited = store.pull_data(limit=1)
    assert len(limited) == 1


def test_upsert_same_id_updates_document(tmp_path: Path) -> None:
    db_file = tmp_path / "test.db"
    store = SQLiteLocal("leads", db_path=db_file)

    store.save_data({"_id": "lead-1", "status": "new"})
    store.save_data({"_id": "lead-1", "status": "contacted"})

    rows = store.pull_data()
    assert len(rows) == 1
    assert rows[0]["status"] == "contacted"


def test_multiple_concurrent_calls_are_safe(tmp_path: Path) -> None:
    db_file = tmp_path / "concurrent.db"

    def worker(i: int) -> str:
        db = SQLiteLocal("events", db_path=db_file)
        return db.save_data({"seq": i})[0]

    with ThreadPoolExecutor(max_workers=8) as pool:
        ids = list(pool.map(worker, range(40)))

    assert len(ids) == 40
    rows = SQLiteLocal("events", db_path=db_file).pull_data()
    assert len(rows) == 40


def test_error_cases(tmp_path: Path) -> None:
    db_file = tmp_path / "errors.db"

    with pytest.raises(LocalDatabaseError):
        SQLiteLocal("", db_path=db_file)

    store = SQLiteLocal("leads", db_path=db_file)

    with pytest.raises(LocalDatabaseError):
        store.save_data(None)

    with pytest.raises(LocalDatabaseError):
        store.save_data({"bad": object()})  # type: ignore[dict-item]

    with pytest.raises(LocalDatabaseError):
        store.pull_data(limit=-1)
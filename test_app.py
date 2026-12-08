import os
os.environ["MOCK_AI"] = "true"

from fastapi.testclient import TestClient
from main import AGENT_LOGS, ITEMS, MATCHES, app

client = TestClient(app)


def setup_function():
    ITEMS.clear()
    MATCHES.clear()
    AGENT_LOGS.clear()


def test_health():
    res = client.get("/api/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"


def test_invalid_report_type():
    res = client.post(
        "/api/reports",
        data={
            "report_type": "stolen",
            "description": "Black leather wallet",
            "location": "Hall 15",
            "event_time": "2026-12-08T10:30",
        },
    )
    assert res.status_code == 400


def test_full_lost_found_verify_flow():
    lost = client.post(
        "/api/reports",
        data={
            "report_type": "lost",
            "description": "Black wallet near desk",
            "location": "Hall 15",
            "event_time": "2026-12-08T10:00",
        },
    )
    assert lost.status_code == 200

    found = client.post(
        "/api/reports",
        data={
            "report_type": "found",
            "description": "Found a black wallet with metro card",
            "location": "Hall 15",
            "event_time": "2026-12-08T11:00",
        },
    )
    assert found.status_code == 200
    matches = found.json()["matches"]
    assert len(matches) == 1
    match_id = matches[0]["id"]

    bad = client.post("/api/verify", json={"match_id": match_id, "answers": ["", "no"]})
    assert bad.status_code == 200
    assert bad.json()["verified"] is False

    good = client.post("/api/verify", json={"match_id": match_id, "answers": ["Metro card inside", "Near front desk"]})
    assert good.status_code == 200
    assert good.json()["verified"] is True
    assert good.json()["recovery"]["pickup_code"].startswith("PW-")

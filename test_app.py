import io
import os
os.environ["MOCK_AI"] = "true"

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image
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


def _sample_png_bytes() -> bytes:
    arr = np.zeros((64, 64, 3), dtype=np.uint8)
    arr[12:52, 16:48] = [220, 120, 40]
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def test_opencv_edge_and_blur_unlock():
    img_bytes = _sample_png_bytes()
    lost = client.post(
        "/api/reports",
        data={
            "report_type": "lost",
            "description": "Blue water bottle near desk",
            "location": "Hall 15",
            "event_time": "2026-12-08T10:00",
        },
        files={"image": ("lost.png", img_bytes, "image/png")},
    )
    assert lost.status_code == 200
    lost_item = lost.json()["item"]
    assert lost_item["edge_img"].startswith("data:image/png;base64,")
    assert lost_item["sharpness"] > 0

    found = client.post(
        "/api/reports",
        data={
            "report_type": "found",
            "description": "Found blue bottle near front desk",
            "location": "Hall 15",
            "event_time": "2026-12-08T11:30",
        },
        files={"image": ("found.png", img_bytes, "image/png")},
    )
    assert found.status_code == 200
    match = found.json()["matches"][0]
    blurred_preview = match["preview_img"]
    assert blurred_preview.startswith("data:image/jpeg;base64,")
    assert match["edge_img"].startswith("data:image/png;base64,")
    assert match["sharpness"] > 0

    verified = client.post("/api/verify", json={"match_id": match["id"], "answers": ["Blue cap", "Hall 15 desk"]})
    assert verified.status_code == 200
    assert verified.json()["verified"] is True

    state = client.get("/api/state").json()
    unlocked = state["matches"][0]["preview_img"]
    assert unlocked.startswith("data:image/jpeg;base64,")
    assert unlocked != blurred_preview

    again = client.post("/api/verify", json={"match_id": match["id"], "answers": ["Blue cap", "Hall 15 desk"]})
    assert again.status_code == 200
    assert again.json()["verified"] is True
    assert again.json()["recovery"]["pickup_code"] == verified.json()["recovery"]["pickup_code"]


def test_home_ui_served():
    res = client.get("/")
    assert res.status_code == 200
    assert "Lost &amp; Found Detective" in res.text
    assert "jarvis" not in res.text.lower()
    assert "j.a.r.v.i.s" not in res.text.lower()
    assert "scoreRing" in res.text
    assert "campusMarquee" in res.text
    for img_path in [
        "/static/images/campus_quad.jpg",
        "/static/images/campus_library.jpg",
        "/static/images/demo_bottle.jpg",
    ]:
        assert img_path in res.text
        img_res = client.get(img_path)
        assert img_res.status_code == 200
        assert img_res.headers["content-type"].startswith("image/jpeg")
        assert len(img_res.content) > 10000


def test_real_demo_bottle_opencv_flow():
    with open("static/images/demo_bottle.jpg", "rb") as f:
        bottle_bytes = f.read()

    r1 = client.post(
        "/api/reports",
        data={
            "report_type": "lost",
            "description": "Blue water bottle with white cap",
            "location": "Main Library",
            "event_time": "2026-12-08T10:00",
        },
        files={"image": ("lost.jpg", bottle_bytes, "image/jpeg")},
    )
    assert r1.status_code == 200
    assert r1.json()["item"]["sharpness"] > 0
    assert r1.json()["item"]["edge_img"].startswith("data:image/png;base64,")

    r2 = client.post(
        "/api/reports",
        data={
            "report_type": "found",
            "description": "Found blue water bottle on library desk",
            "location": "Main Library",
            "event_time": "2026-12-08T11:30",
        },
        files={"image": ("found.jpg", bottle_bytes, "image/jpeg")},
    )
    assert r2.status_code == 200
    match = r2.json()["matches"][0]
    assert match["cv_sim"] == 100
    assert match["score"] >= 80
    assert match["preview_img"].startswith("data:image/jpeg;base64,")
    assert match["edge_img"].startswith("data:image/png;base64,")

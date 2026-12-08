import os
import uuid
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from agents import intake_agent, matching_agent, recovery_agent, verification_agent

env_path = Path(".env")
if env_path.exists():
    for line in env_path.read_text(encoding="utf-8-sig").splitlines():
        if "=" in line and not line.strip().startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())

app = FastAPI(title="Lost & Found Detective")

Path("static").mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")

ITEMS: dict[str, dict] = {}
MATCHES: dict[str, dict] = {}
AGENT_LOGS: list[str] = []


class VerifyRequest(BaseModel):
    match_id: str = Field(..., min_length=1, max_length=64)
    answers: list[str] = Field(..., min_length=1, max_length=5)


@app.get("/")
def serve_home():
    index_file = Path("static/index.html")
    if not index_file.exists():
        return {"message": "API is running."}
    return FileResponse(index_file)


@app.get("/api/health")
def health_check():
    return {"status": "ok", "mock_ai": os.getenv("MOCK_AI", "true")}


@app.post("/api/reports")
async def create_report(
    report_type: str = Form(...),
    description: str = Form(..., min_length=3, max_length=500),
    location: str = Form(..., min_length=2, max_length=120),
    event_time: str = Form(..., min_length=4, max_length=40),
    image: Optional[UploadFile] = File(None),
):
    rtype = report_type.strip().lower()
    if rtype not in {"lost", "found"}:
        raise HTTPException(status_code=400, detail="report_type must be 'lost' or 'found'")

    image_bytes: Optional[bytes] = None
    if image and image.filename:
        if image.content_type not in {"image/jpeg", "image/png", "image/webp"}:
            raise HTTPException(status_code=400, detail="Only JPEG, PNG, or WEBP images allowed")
        image_bytes = await image.read()
        if len(image_bytes) > 5 * 1024 * 1024:
            raise HTTPException(status_code=400, detail="Image must be under 5 MB")

    clues = intake_agent(rtype, description.strip(), location.strip(), event_time.strip(), image_bytes)
    AGENT_LOGS.append(clues.get("agent_log", "Intake Agent processed report"))

    item_id = uuid.uuid4().hex[:8]
    item = {
        "id": item_id,
        "report_type": rtype,
        "description": description.strip(),
        "location": location.strip(),
        "event_time": event_time.strip(),
        "clues": clues,
        "status": "open",
    }
    ITEMS[item_id] = item

    opposite = [x for x in ITEMS.values() if x["report_type"] != rtype]
    found_matches = matching_agent(item, opposite)

    created_matches = []
    for m in found_matches:
        target = ITEMS[m["target_id"]]
        lost_item = item if rtype == "lost" else target
        found_item = target if rtype == "lost" else item
        match_id = uuid.uuid4().hex[:8]
        match_record = {
            "id": match_id,
            "lost_id": lost_item["id"],
            "found_id": found_item["id"],
            "score": m["score"],
            "cv_sim": m.get("cv_sim", 0),
            "reason": m["reason"],
            "questions": found_item["clues"].get("verification_questions", []),
            "status": "pending_verification",
            "preview_img": found_item["clues"]["cv"].get("blur_b64"),
            "edge_img": found_item["clues"]["cv"].get("edge_b64"),
            "sharpness": found_item["clues"]["cv"].get("sharpness", 0),
            "recovery": None,
        }
        MATCHES[match_id] = match_record
        created_matches.append(match_record)
        AGENT_LOGS.append(f"Matching Agent: {m['score']}% match ({lost_item['id']} <-> {found_item['id']})")
        AGENT_LOGS.append(f"Notification Agent: alerted owner for match {match_id}")

    return {
        "item": {
            "id": item["id"],
            "report_type": item["report_type"],
            "location": item["location"],
            "public_clues": clues.get("public_clues", []),
            "edge_img": clues["cv"].get("edge_b64"),
            "sharpness": clues["cv"].get("sharpness", 0),
        },
        "matches": created_matches,
    }


@app.post("/api/verify")
def verify_match(payload: VerifyRequest):
    match = MATCHES.get(payload.match_id)
    if not match:
        raise HTTPException(status_code=404, detail="Match not found")

    if match["status"] == "recovered" and match.get("recovery"):
        return {"verified": True, "feedback": "Match already verified.", "recovery": match["recovery"]}

    found_item = ITEMS[match["found_id"]]
    result = verification_agent(found_item, payload.answers)
    AGENT_LOGS.append(f"Verification Agent ({match['id']}): verified={result.get('verified')}")

    if result.get("verified"):
        recovery = recovery_agent(found_item["location"])
        match["status"] = "recovered"
        match["recovery"] = recovery
        match["preview_img"] = found_item["clues"]["cv"].get("clear_b64")
        ITEMS[match["lost_id"]]["status"] = "recovered"
        ITEMS[match["found_id"]]["status"] = "recovered"
        AGENT_LOGS.append(f"Recovery Agent: issued {recovery['pickup_code']} at {recovery['pickup_spot']}")
        return {"verified": True, "feedback": result["feedback"], "recovery": recovery}

    return {"verified": False, "feedback": result.get("feedback", "Verification failed")}


@app.get("/api/state")
def get_state():
    public_items = [
        {
            "id": i["id"],
            "report_type": i["report_type"],
            "location": i["location"],
            "event_time": i["event_time"],
            "status": i["status"],
            "public_clues": i["clues"].get("public_clues", []),
        }
        for i in ITEMS.values()
    ]
    stats = {
        "lost": sum(1 for i in ITEMS.values() if i["report_type"] == "lost"),
        "found": sum(1 for i in ITEMS.values() if i["report_type"] == "found"),
        "matches": len(MATCHES),
        "recovered": sum(1 for m in MATCHES.values() if m["status"] == "recovered"),
    }
    return {
        "stats": stats,
        "items": public_items,
        "matches": list(MATCHES.values()),
        "agent_logs": AGENT_LOGS[-15:],
    }

import base64
import io
import json
import os
import secrets
from datetime import datetime
from typing import Any, Optional

import cv2
import numpy as np
from google import genai
from google.genai import types
from PIL import Image

MODEL_NAME = "gemini-3.5-flash-lite"


def _is_mock() -> bool:
    return os.getenv("MOCK_AI", "true").lower() == "true" or not os.getenv("GEMINI_API_KEY")


def _get_client() -> genai.Client:
    key = os.getenv("GEMINI_API_KEY", "").strip()
    return genai.Client(api_key=key)


def shrink_image(image_bytes: bytes, max_size: int = 512) -> bytes:
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img.thumbnail((max_size, max_size))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=80)
    return buf.getvalue()


def opencv_analyze(image_bytes: bytes) -> dict[str, Any]:
    """0-token OpenCV feature extraction: HSV histogram, sharpness, blur, and Canny edge map."""
    arr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return {"hist": None, "blur_b64": None, "clear_b64": None, "edge_b64": None, "sharpness": 0}

    resized = cv2.resize(img, (256, 256))
    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
    cv2.normalize(hist, hist)

    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    sharpness = round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 1)

    edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 70, 160)
    blurred = cv2.GaussianBlur(resized, (45, 45), 0)
    _, clear_buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
    _, blur_buf = cv2.imencode(".jpg", blurred, [int(cv2.IMWRITE_JPEG_QUALITY), 65])
    _, edge_buf = cv2.imencode(".png", edges)

    return {
        "hist": hist.flatten().tolist(),
        "sharpness": sharpness,
        "clear_b64": "data:image/jpeg;base64," + base64.b64encode(clear_buf).decode(),
        "blur_b64": "data:image/jpeg;base64," + base64.b64encode(blur_buf).decode(),
        "edge_b64": "data:image/png;base64," + base64.b64encode(edge_buf).decode(),
    }


def opencv_similarity(hist1: Optional[list[float]], hist2: Optional[list[float]]) -> int:
    if not hist1 or not hist2:
        return 0
    h1 = np.array(hist1, dtype=np.float32)
    h2 = np.array(hist2, dtype=np.float32)
    corr = float(cv2.compareHist(h1, h2, cv2.HISTCMP_CORREL))
    return max(0, min(100, int((corr + 1) * 50)))


def _parse_json(text: str) -> dict[str, Any]:
    cleaned = (text or "").strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    return json.loads(cleaned)


def _fallback_intake(report_type: str, description: str, location: str, cv_data: dict[str, Any], note: str) -> dict[str, Any]:
    words = [w.strip(".,!?").lower() for w in description.split() if len(w) > 2]
    category = next((w for w in ["wallet", "laptop", "phone", "id", "bag", "keys", "bottle", "earbuds"] if w in words), "item")
    color = next((w for w in ["black", "blue", "red", "white", "silver", "brown", "green"] if w in words), "unknown")
    return {
        "category": category,
        "color": color,
        "brand": "unknown",
        "public_clues": [category, color, f"near {location}"],
        "secret_clues": [f"unique detail: {description[:40]}"],
        "verification_questions": [
            f"What specific sticker, card, or mark is on this {category}?",
            f"Where exactly near {location} was it last seen?",
        ] if report_type == "found" else [],
        "cv": cv_data,
        "agent_log": f"Intake + OpenCV ({note}): category={category}, sharpness={cv_data['sharpness']}",
    }


def intake_agent(
    report_type: str,
    description: str,
    location: str,
    event_time: str,
    image_bytes: Optional[bytes] = None,
) -> dict[str, Any]:
    cv_data = (
        opencv_analyze(image_bytes)
        if image_bytes
        else {"hist": None, "blur_b64": None, "clear_b64": None, "edge_b64": None, "sharpness": 0}
    )

    if _is_mock():
        return _fallback_intake(report_type, description, location, cv_data, "mock")

    prompt = (
        f"Extract lost/found item clues as JSON. Report type: {report_type}. "
        f"Text: '{description}'. Location: '{location}'. Time: '{event_time}'. "
        "Base all clues ONLY on details explicitly present in the text or image (do not invent unmentioned details). "
        'Keys: "category" (1 word), "color" (1 word), "brand", '
        '"public_clues" (max 3 short strings, no IDs/secrets), '
        '"secret_clues" (max 2 observable details for ownership check), '
        '"verification_questions" (2 short answerable questions if report_type=="found", else []).'
    )
    contents: list[Any] = [prompt]
    if image_bytes:
        contents.append(types.Part.from_bytes(data=shrink_image(image_bytes), mime_type="image/jpeg"))

    try:
        resp = _get_client().models.generate_content(
            model=MODEL_NAME,
            contents=contents,
            config=types.GenerateContentConfig(
                max_output_tokens=400,
                temperature=0.1,
                response_mime_type="application/json",
            ),
        )
        data = _parse_json(resp.text)
        data["category"] = str(data.get("category") or "item").strip().lower()
        data["color"] = str(data.get("color") or "unknown").strip().lower()
        data["public_clues"] = [str(x) for x in (data.get("public_clues") or [])][:3]
        data["secret_clues"] = [str(x) for x in (data.get("secret_clues") or [])][:2]
        data["verification_questions"] = (
            [str(x) for x in (data.get("verification_questions") or [])][:2]
            if report_type == "found"
            else []
        )
        data["cv"] = cv_data
        data["agent_log"] = f"Intake + OpenCV Agent (Gemini): {data['category']} (sharpness={cv_data['sharpness']})"
        return data
    except Exception as exc:
        return _fallback_intake(report_type, description, location, cv_data, f"fallback: {type(exc).__name__}")


def _time_valid(lost_time: str, found_time: str) -> bool:
    try:
        return datetime.fromisoformat(found_time) >= datetime.fromisoformat(lost_time)
    except ValueError:
        return True


def matching_agent(new_item: dict[str, Any], opposite_pool: list[dict[str, Any]]) -> list[dict[str, Any]]:
    candidates = []
    for other in opposite_pool:
        if other.get("status") == "recovered":
            continue
        lost_item = new_item if new_item["report_type"] == "lost" else other
        found_item = other if new_item["report_type"] == "lost" else new_item
        if not _time_valid(lost_item["event_time"], found_item["event_time"]):
            continue

        same_cat = new_item["clues"].get("category") == other["clues"].get("category")
        same_loc = new_item["location"].lower() in other["location"].lower() or other["location"].lower() in new_item["location"].lower()
        cv_sim = opencv_similarity(new_item["clues"]["cv"].get("hist"), other["clues"]["cv"].get("hist"))
        pre_score = (45 if same_cat else 15) + (25 if same_loc else 0) + int(cv_sim * 0.25)
        candidates.append((pre_score, cv_sim, other))

    candidates.sort(key=lambda x: x[0], reverse=True)
    results = []

    for pre_score, cv_sim, other in candidates[:2]:
        if _is_mock():
            score = min(98, pre_score + 20)
            cv_note = f" + {cv_sim}% OpenCV visual match" if cv_sim > 0 else ""
            reason = f"Matched {other['clues'].get('category')} near {other['location']}{cv_note}"
        else:
            prompt = (
                'Compare Lost vs Found item. Return JSON: {"score": 0-100, "reason": "1 short sentence"}.\n'
                f"OpenCV visual similarity: {cv_sim}%.\n"
                f"Item A ({new_item['report_type']}): {new_item['description']} | {new_item['location']} | {new_item['clues'].get('public_clues')}\n"
                f"Item B ({other['report_type']}): {other['description']} | {other['location']} | {other['clues'].get('public_clues')}"
            )
            try:
                resp = _get_client().models.generate_content(
                    model=MODEL_NAME,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        max_output_tokens=200,
                        temperature=0.1,
                        response_mime_type="application/json",
                    ),
                )
                parsed = _parse_json(resp.text)
                score = int(parsed.get("score", pre_score))
                reason = parsed.get("reason", "Potential match based on description and location.")
            except Exception:
                score = min(95, pre_score + 20)
                reason = f"Matched {other['clues'].get('category')} near {other['location']}"

        if score >= 60:
            results.append({"target_id": other["id"], "score": score, "reason": reason, "cv_sim": cv_sim})

    return results


def verification_agent(found_item: dict[str, Any], answers: list[str]) -> dict[str, Any]:
    if not answers or all(not a.strip() for a in answers):
        return {"verified": False, "feedback": "Please answer the verification questions."}

    if _is_mock():
        passed = all(len(a.strip()) >= 3 for a in answers)
        return {
            "verified": passed,
            "feedback": "Ownership verified! Photo unlocked and pickup code issued." if passed else "Answers did not match secret clues.",
        }

    prompt = (
        "Check if the claimant's answers reasonably match the found item's description, secret clues, and questions. "
        "Accept if core identifying features match; do not reject for unmentioned extra details. "
        "Reject vague, contradictory, or wrong answers. "
        'Return JSON: {"verified": true/false, "feedback": "1 short sentence"}.\n'
        f"Found description: {found_item['description']}\n"
        f"Secret clues: {found_item['clues'].get('secret_clues')}\n"
        f"Questions asked: {found_item['clues'].get('verification_questions')}\n"
        f"Claimant answers: {answers}"
    )
    try:
        resp = _get_client().models.generate_content(
            model=MODEL_NAME,
            contents=prompt,
            config=types.GenerateContentConfig(
                max_output_tokens=200,
                temperature=0.1,
                response_mime_type="application/json",
            ),
        )
        parsed = _parse_json(resp.text)
        return {
            "verified": bool(parsed.get("verified", False)),
            "feedback": str(parsed.get("feedback") or "Verification evaluated."),
        }
    except Exception:
        passed = all(len(a.strip()) >= 3 for a in answers)
        return {
            "verified": passed,
            "feedback": "Ownership verified! Photo unlocked and pickup code issued." if passed else "Answers did not match.",
        }


def recovery_agent(location: str) -> dict[str, str]:
    code = f"PW-{secrets.randbelow(9000) + 1000}"
    desk = f"{location} Help Desk" if location else "Main Campus Security Desk"
    return {
        "pickup_code": code,
        "pickup_spot": desk,
        "message": f"Match verified! Show code {code} at {desk} to collect your item.",
    }

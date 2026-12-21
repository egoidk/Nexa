import os
import math
import joblib
import json
from pathlib import Path
from datetime import datetime, timezone
from urllib.request import Request, urlopen
from urllib.parse import urlencode

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

app = FastAPI(title="NEXA AI Backend", version="2.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://egoidk.github.io"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_PATH = Path(__file__).with_name("finance_model.joblib")
model = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None

class Expense(BaseModel):
    description: str = Field(min_length=2, max_length=500)
    amount: float = Field(ge=0)

class Prompt(BaseModel):
    prompt: str = Field(min_length=2, max_length=5000)

class LocationCheck(BaseModel):
    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)
    location: str = Field(default="Selected location", max_length=300)
    month: int | None = Field(default=None, ge=1, le=12)
    soil: str | None = Field(default=None, max_length=80)

class FarmBudget(BaseModel):
    area_acres: float = Field(gt=0, le=100000)
    seeds: float = Field(default=0, ge=0)
    inputs: float = Field(default=0, ge=0)
    labour: float = Field(default=0, ge=0)
    irrigation: float = Field(default=0, ge=0)
    other: float = Field(default=0, ge=0)

def get_json(url: str):
    req = Request(url, headers={"User-Agent": "NEXA-Community-Intelligence/2.0"})
    with urlopen(req, timeout=12) as response:
        return json.loads(response.read().decode("utf-8"))

@app.get("/")
def root():
    return {"service": "NEXA AI Backend", "status": "online", "version": "2.0"}

@app.get("/health")
def health():
    return {"status": "ok", "finance_model_loaded": model is not None,
            "features": ["gdacs-disaster-alerts", "seasonal-crop-calendar", "farm-budget", "gemini-helper"]}

@app.post("/predict-expense")
def predict_expense(data: Expense):
    if model is None:
        raise HTTPException(503, "Finance classifier is not installed. Run python train_finance.py first.")
    probabilities = model.predict_proba([data.description])[0]
    classes = model.classes_
    index = int(probabilities.argmax())
    return {"category": str(classes[index]), "confidence": float(probabilities[index]),
            "model": "NEXA TF-IDF + LogisticRegression prototype", "amount": data.amount}


def _distance_km(lat1, lon1, lat2, lon2):
    radius = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * radius * math.asin(math.sqrt(min(1.0, a)))

def _point_from_geometry(geometry):
    if not geometry:
        return None
    coords = geometry.get("coordinates")
    kind = geometry.get("type")
    try:
        if kind == "Point":
            return float(coords[1]), float(coords[0])
        # For non-point geometries, use the first coordinate pair as a locator only.
        while isinstance(coords, list) and coords and isinstance(coords[0], list):
            coords = coords[0]
        if isinstance(coords, list) and len(coords) >= 2:
            return float(coords[1]), float(coords[0])
    except (TypeError, ValueError, IndexError):
        return None
    return None

@app.post("/hazard-assessment")
def hazard_assessment(data: LocationCheck):
    # GDACS is the only hazard data provider used by this endpoint.
    try:
        feed = get_json("https://www.gdacs.org/gdacsapi/api/events/geteventlist/EVENTS4APP")
    except Exception:
        raise HTTPException(502, "GDACS is temporarily unavailable. Please try again shortly.")
    features = feed.get("features", []) if isinstance(feed, dict) else []
    events = []
    for feature in features:
        props = feature.get("properties") or {}
        point = _point_from_geometry(feature.get("geometry"))
        if not point:
            continue
        lat, lon = point
        distance = _distance_km(data.latitude, data.longitude, lat, lon)
        level = str(props.get("alertlevel") or props.get("alertLevel") or "Unknown").title()
        event_type = str(props.get("eventtype") or props.get("eventType") or "Disaster")
        events.append({
            "name": props.get("eventname") or props.get("eventName") or props.get("name") or event_type,
            "event_type": event_type,
            "alert_level": level,
            "country": props.get("country") or props.get("countryname") or "Location not specified",
            "distance_km": round(distance),
            "latitude": lat,
            "longitude": lon,
            "from_date": props.get("fromdate") or props.get("fromDate"),
            "to_date": props.get("todate") or props.get("toDate"),
            "url": props.get("url") or props.get("reportUrl") or props.get("detailsUrl"),
        })
    priority = {"Red": 3, "Orange": 2, "Green": 1}
    events.sort(key=lambda e: (e["distance_km"], -priority.get(e["alert_level"], 0)))
    nearby = [e for e in events if e["distance_km"] <= 500]
    top = max((priority.get(e["alert_level"], 0) for e in nearby), default=0)
    status = {3: "Red alert reported nearby", 2: "Orange alert reported nearby",
              1: "Green alert reported nearby"}.get(top, "No GDACS alert found within 500 km")
    precautions = [
        "Open the linked GDACS event and follow instructions from local authorities.",
        "Do not enter damaged buildings, floodwater or restricted disaster areas.",
        "Keep emergency contacts, medicines, drinking water and essential documents ready.",
        "If officials issue an evacuation order, follow the designated route and shelter."
    ] if nearby else [
        "No GDACS event was found within the 500 km search radius in the current feed.",
        "This does not prove the area is hazard-free; follow local authority alerts and emergency instructions."
    ]
    return {
        "overall_status": status,
        "location": data.location,
        "summary": f"GDACS returned {len(events)} mapped disaster event(s); {len(nearby)} are within 500 km of the selected location.",
        "signals": [
            f'{e["alert_level"]} {e["event_type"]}: {e["name"]} — {e["country"]}, about {e["distance_km"]} km away.'
            for e in nearby[:10]
        ] or ["No mapped GDACS event is currently within 500 km."],
        "precautions": precautions,
        "events": nearby[:25],
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "source": "Global Disaster Alert and Coordination System (GDACS)",
        "radius_km": 500,
        "limitations": "GDACS reports disaster events and alert areas; distance is measured from event geometry and is not a street-level risk or evacuation-zone determination."
    }

@app.post("/crop-calendar")
def crop_calendar(data: LocationCheck):
    month = data.month or datetime.now().month
    # Broad Bihar / eastern Indo-Gangetic seasonal guidance. Not a district-level sowing prescription.
    kharif = [6, 7, 8, 9]
    rabi = [10, 11, 12, 1, 2]
    zaid = [3, 4, 5]
    if month in kharif:
        season = "Kharif / monsoon season"
        recs = [
            {"crop": "Rice / paddy", "window": "Nursery/transplanting commonly June–July; adjust to rainfall and irrigation", "reason": "Major regional monsoon crop; needs reliable water and suitable field preparation."},
            {"crop": "Maize", "window": "Monsoon sowing commonly June–July", "reason": "Can suit well-drained fields; avoid waterlogging."},
            {"crop": "Pigeon pea / arhar", "window": "Often June–July", "reason": "Longer-duration pulse option; choose locally recommended varieties."}
        ]
    elif month in rabi:
        season = "Rabi / winter season"
        recs = [
            {"crop": "Wheat", "window": "Commonly November–December sowing", "reason": "A major winter crop; timely sowing and irrigation scheduling matter."},
            {"crop": "Mustard", "window": "Commonly October–November sowing", "reason": "A winter oilseed option; match variety and sowing date to local advice."},
            {"crop": "Chickpea / gram", "window": "Commonly October–November sowing", "reason": "Pulse option for suitable, well-drained soils."}
        ]
    else:
        season = "Zaid / pre-monsoon summer season"
        recs = [
            {"crop": "Moong / green gram", "window": "Often February–March sowing", "reason": "Short-duration pulse option where irrigation is available."},
            {"crop": "Summer maize", "window": "Often February–March sowing", "reason": "Needs dependable irrigation and heat-aware management."},
            {"crop": "Seasonal vegetables", "window": "Crop-specific; plan around heat and water availability", "reason": "Choose varieties recommended for the local district and market."}
        ]
    return {
        "region": "Bihar / eastern Indo-Gangetic Plains (broad guidance)",
        "season": season,
        "recommendations": recs,
        "note": f"Selected location: {data.location}. Soil entry: {data.soil or 'not provided'}.",
        "caution": "These are broad seasonal windows, not live market or district-specific agronomy advice. Check Bihar agricultural university/KVK advisories, seed availability, soil test, irrigation and current monsoon conditions before sowing."
    }

@app.post("/farm-budget")
def farm_budget(data: FarmBudget):
    items = {
        "Seeds": data.seeds, "Fertiliser / soil inputs": data.inputs,
        "Labour": data.labour, "Irrigation / fuel": data.irrigation, "Other": data.other
    }
    total = sum(items.values())
    largest = max(items, key=items.get) if total else "No costs entered"
    return {"total_cost": round(total, 2), "cost_per_acre": round(total / data.area_acres, 2),
            "area_acres": data.area_acres, "largest_cost": largest, "cost_breakdown": items}

@app.post("/gemini")
def gemini(data: Prompt):
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        raise HTTPException(503, "Set GEMINI_API_KEY in the backend environment first.")
    try:
        from google import genai
        client = genai.Client(api_key=key)
        system_note = (
            "You are NEXA AI Helper. Help with hazard preparedness, farming and practical budgeting. "
            "Separate verified data from estimates. Never claim a weather signal is an official warning, "
            "never invent nearby affected areas or shelters, and direct urgent hazard decisions to official "
            "IMD, NDMA and local administration. For crop advice, state regional uncertainty and recommend "
            "local KVK/agriculture department confirmation. For finance, explain calculations and avoid "
            "guaranteed returns or personalised investment recommendations. Keep answers concise and actionable."
        )
        response = client.models.generate_content(
            model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
            contents=system_note + "\n\nUser question:\n" + data.prompt
        )
        return {"answer": response.text or "No text response returned."}
    except Exception as exc:
        raise HTTPException(502, f"Gemini request failed: {exc}")


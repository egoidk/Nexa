import math
import joblib
import json
import re
import xml.etree.ElementTree as ET
from email.utils import parsedate_to_datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from datetime import datetime, timezone, timedelta
from urllib.request import Request, urlopen

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

app = FastAPI(title="NEXA AI Backend", version="2.1.0")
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
    return {"service": "NEXA AI Backend", "status": "online", "version": "2.1.0"}

@app.get("/health")
def health():
    return {"status": "ok", "finance_model_loaded": model is not None,
            "features": ["multi-source-hazard-events", "USGS-earthquakes", "NASA-EONET-natural-events", "IMD-CAP-weather-alerts", "GDACS-disaster-events", "seasonal-crop-calendar", "farm-budget", "finance-classifier"]}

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

def _first_point(geometry):
    point = _point_from_geometry(geometry)
    return point

def _normalise_event(source, title, event_type, date_value, lat=None, lon=None,
                    url=None, description="", alert_level="Reported", severity=None):
    if not date_value:
        return None
    try:
        dt = datetime.fromisoformat(str(date_value).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        dt = dt.astimezone(timezone.utc)
    except Exception:
        try:
            dt = parsedate_to_datetime(str(date_value)).astimezone(timezone.utc)
        except Exception:
            return None
    now = datetime.now(timezone.utc)
    if dt < now - timedelta(hours=24) or dt > now + timedelta(minutes=10):
        return None
    return {
        "id": f"{source}:{title}:{dt.isoformat()}", "title": str(title or event_type or "Hazard event"),
        "type": str(event_type or "other").lower(), "date": dt.isoformat(),
        "time_ms": int(dt.timestamp() * 1000), "latitude": lat, "longitude": lon,
        "source": source, "sources": [source], "url": url, "description": str(description or ""),
        "alert_level": str(alert_level or "Reported"), "severity": severity,
        "record_kind": "event"
    }

def _gdacs_feed():
    feed = get_json("https://www.gdacs.org/gdacsapi/api/events/geteventlist/EVENTS4APP")
    out = []
    for feature in (feed.get("features", []) if isinstance(feed, dict) else []):
        props = feature.get("properties") or {}
        point = _first_point(feature.get("geometry"))
        if not point:
            continue
        lat, lon = point
        raw_type = str(props.get("eventtype") or props.get("eventType") or "Other").upper()
        typ = {"EQ":"earthquake", "FL":"flood", "TC":"cyclone", "WF":"wildfire", "VO":"volcano", "DR":"drought"}.get(raw_type, raw_type.lower())
        ev = _normalise_event("GDACS", props.get("eventname") or props.get("eventName") or props.get("name") or "GDACS event", typ,
            props.get("fromdate") or props.get("fromDate"), lat, lon,
            props.get("url") or props.get("reportUrl") or props.get("detailsUrl"),
            "Affected area: " + str(props.get("affectedareas") or props.get("affectedAreas") or props.get("country") or props.get("countryname") or "Not specified by GDACS"),
            str(props.get("alertlevel") or props.get("alertLevel") or "Unknown").title())
        if ev: out.append(ev)
    return out

def _usgs_feed():
    feed = get_json("https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/all_day.geojson")
    out = []
    for feature in (feed.get("features", []) if isinstance(feed, dict) else []):
        props = feature.get("properties") or {}
        coords = (feature.get("geometry") or {}).get("coordinates") or []
        if len(coords) < 2: continue
        ms = props.get("time")
        date_value = datetime.fromtimestamp(ms / 1000, timezone.utc).isoformat() if isinstance(ms, (int, float)) else None
        mag = props.get("mag")
        detail = f"Magnitude {mag}" if mag is not None else "Magnitude not supplied"
        if props.get("tsunami") == 1: detail += " · USGS tsunami flag set; check official tsunami authorities"
        ev = _normalise_event("USGS", props.get("title") or "Earthquake", "earthquake", date_value,
            float(coords[1]), float(coords[0]), props.get("url"), detail,
            "USGS alert: " + str(props.get("alert") or "not supplied"), mag)
        if ev: out.append(ev)
    return out

def _eonet_feed():
    feed = get_json("https://eonet.gsfc.nasa.gov/api/v3/events?status=open&days=3&limit=200")
    out = []
    for item in (feed.get("events", []) if isinstance(feed, dict) else []):
        geoms = item.get("geometry") or []
        if not geoms: continue
        latest = max(geoms, key=lambda g: str(g.get("date") or ""))
        point = _first_point(latest.get("coordinates") and {"type":"Point", "coordinates": latest.get("coordinates")} if latest.get("type") == "Point" else latest)
        if not point:
            # EONET can return polygon/line geometry; use first coordinate only as a map locator.
            point = _first_point(latest)
        lat, lon = point if point else (None, None)
        categories = item.get("categories") or []
        cat = categories[0].get("title", "Natural event") if categories else "Natural event"
        raw_cat = cat.lower()
        typ = ("wildfire" if "wildfire" in raw_cat else "cyclone" if "cyclone" in raw_cat else "storm" if "storm" in raw_cat else "volcano" if "volcano" in raw_cat else "flood" if "flood" in raw_cat else "landslide" if "landslide" in raw_cat else "drought" if "drought" in raw_cat else "other")
        ev = _normalise_event("NASA EONET", item.get("title") or cat, typ, latest.get("date"), lat, lon,
            item.get("link"), item.get("description") or "NASA-curated natural event; see source for details.", "Reported")
        if ev: out.append(ev)
    return out

def _imd_cap_feed():
    # IMD Common Alerting Protocol RSS mirror. Alerts are kept distinct from observed events.
    url = "https://cap-sources.s3.amazonaws.com/in-imd-en/rss.xml"
    req = Request(url, headers={"User-Agent": "NEXA-Community-Intelligence/3.0"})
    with urlopen(req, timeout=12) as response:
        raw = response.read()
    root = ET.fromstring(raw)
    out = []
    for item in root.iter():
        if item.tag.split("}")[-1].lower() not in ("item", "entry"):
            continue
        fields = {child.tag.split("}")[-1].lower(): (child.text or "").strip() for child in list(item)}
        title = fields.get("title") or "IMD weather alert"
        date_value = fields.get("pubdate") or fields.get("published") or fields.get("updated")
        link = fields.get("link")
        if not link:
            link_node = next((c for c in list(item) if c.tag.split("}")[-1].lower() == "link"), None)
            link = link_node.attrib.get("href") if link_node is not None else None
        desc = re.sub(r"<[^>]+>", " ", fields.get("description") or fields.get("summary") or "")
        ev = _normalise_event("IMD CAP", title, "official weather warning", date_value, None, None, link, desc,
                              "Official warning · severity details in source")
        if ev:
            ev["record_kind"] = "warning"
            out.append(ev)
    return out

FEED_LOADERS = {
    "GDACS": _gdacs_feed,
    "USGS": _usgs_feed,
    "NASA EONET": _eonet_feed,
    "IMD CAP": _imd_cap_feed,
}

def collect_hazard_events():
    events, statuses = [], {}
    with ThreadPoolExecutor(max_workers=len(FEED_LOADERS)) as pool:
        futures = {pool.submit(loader): name for name, loader in FEED_LOADERS.items()}
        for future in as_completed(futures):
            name = futures[future]
            try:
                rows = future.result()
                events.extend(rows)
                statuses[name] = {"online": True, "count": len(rows), "message": "Connected"}
            except Exception as exc:
                statuses[name] = {"online": False, "count": 0, "message": str(exc)[:180]}
    # Deduplicate cross-provider reports when type, time and location strongly overlap.
    merged = []
    for ev in sorted(events, key=lambda x: x["time_ms"], reverse=True):
        match = None
        for old in merged:
            if old["type"] != ev["type"]: continue
            if abs(old["time_ms"] - ev["time_ms"]) > 6 * 3600 * 1000: continue
            if None in (old.get("latitude"), old.get("longitude"), ev.get("latitude"), ev.get("longitude")): continue
            if _distance_km(old["latitude"], old["longitude"], ev["latitude"], ev["longitude"]) <= 30:
                match = old; break
        if match:
            for src in ev.get("sources", []):
                if src not in match["sources"]: match["sources"].append(src)
            if not match.get("url") and ev.get("url"): match["url"] = ev["url"]
            if ev.get("description") and ev["description"] not in match["description"]:
                match["description"] += " · " + ev["description"]
        else:
            merged.append(ev)
    merged.sort(key=lambda x: x["time_ms"], reverse=True)
    return merged, statuses

@app.get("/hazard-events")
def hazard_events():
    events, feeds = collect_hazard_events()
    online = sum(1 for x in feeds.values() if x["online"])
    return {"events": events, "count": len(events), "feeds": feeds,
            "feeds_online": online, "feeds_total": len(FEED_LOADERS),
            "retrieved_at": datetime.now(timezone.utc).isoformat(),
            "window_hours": 24,
            "limitations": "The rolling 24-hour list includes reported event start/observation times and separately labelled official warnings by issue time. Coverage varies by provider; this is not an exhaustive global register or an emergency dispatch service."}

def _first_point(geometry):
    point = _point_from_geometry(geometry)
    return point

def _normalise_event(source, title, event_type, date_value, lat=None, lon=None,
                    url=None, description="", alert_level="Reported", severity=None):
    if not date_value:
        return None
    try:
        dt = datetime.fromisoformat(str(date_value).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        dt = dt.astimezone(timezone.utc)
    except Exception:
        try:
            dt = parsedate_to_datetime(str(date_value)).astimezone(timezone.utc)
        except Exception:
            return None
    now = datetime.now(timezone.utc)
    if dt < now - timedelta(hours=24) or dt > now + timedelta(minutes=10):
        return None
    return {
        "id": f"{source}:{title}:{dt.isoformat()}", "title": str(title or event_type or "Hazard event"),
        "type": str(event_type or "other").lower(), "date": dt.isoformat(),
        "time_ms": int(dt.timestamp() * 1000), "latitude": lat, "longitude": lon,
        "source": source, "sources": [source], "url": url, "description": str(description or ""),
        "alert_level": str(alert_level or "Reported"), "severity": severity,
        "record_kind": "event"
    }

def _gdacs_feed():
    feed = get_json("https://www.gdacs.org/gdacsapi/api/events/geteventlist/EVENTS4APP")
    out = []
    for feature in (feed.get("features", []) if isinstance(feed, dict) else []):
        props = feature.get("properties") or {}
        point = _first_point(feature.get("geometry"))
        if not point:
            continue
        lat, lon = point
        raw_type = str(props.get("eventtype") or props.get("eventType") or "Other").upper()
        typ = {"EQ":"earthquake", "FL":"flood", "TC":"cyclone", "WF":"wildfire", "VO":"volcano", "DR":"drought"}.get(raw_type, raw_type.lower())
        ev = _normalise_event("GDACS", props.get("eventname") or props.get("eventName") or props.get("name") or "GDACS event", typ,
            props.get("fromdate") or props.get("fromDate"), lat, lon,
            props.get("url") or props.get("reportUrl") or props.get("detailsUrl"),
            "Affected area: " + str(props.get("affectedareas") or props.get("affectedAreas") or props.get("country") or props.get("countryname") or "Not specified by GDACS"),
            str(props.get("alertlevel") or props.get("alertLevel") or "Unknown").title())
        if ev: out.append(ev)
    return out

def _usgs_feed():
    feed = get_json("https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/all_day.geojson")
    out = []
    for feature in (feed.get("features", []) if isinstance(feed, dict) else []):
        props = feature.get("properties") or {}
        coords = (feature.get("geometry") or {}).get("coordinates") or []
        if len(coords) < 2: continue
        ms = props.get("time")
        date_value = datetime.fromtimestamp(ms / 1000, timezone.utc).isoformat() if isinstance(ms, (int, float)) else None
        mag = props.get("mag")
        detail = f"Magnitude {mag}" if mag is not None else "Magnitude not supplied"
        if props.get("tsunami") == 1: detail += " · USGS tsunami flag set; check official tsunami authorities"
        ev = _normalise_event("USGS", props.get("title") or "Earthquake", "earthquake", date_value,
            float(coords[1]), float(coords[0]), props.get("url"), detail,
            "USGS alert: " + str(props.get("alert") or "not supplied"), mag)
        if ev: out.append(ev)
    return out

def _eonet_feed():
    feed = get_json("https://eonet.gsfc.nasa.gov/api/v3/events?status=open&days=3&limit=200")
    out = []
    for item in (feed.get("events", []) if isinstance(feed, dict) else []):
        geoms = item.get("geometry") or []
        if not geoms: continue
        latest = max(geoms, key=lambda g: str(g.get("date") or ""))
        point = _first_point(latest.get("coordinates") and {"type":"Point", "coordinates": latest.get("coordinates")} if latest.get("type") == "Point" else latest)
        if not point:
            # EONET can return polygon/line geometry; use first coordinate only as a map locator.
            point = _first_point(latest)
        lat, lon = point if point else (None, None)
        categories = item.get("categories") or []
        cat = categories[0].get("title", "Natural event") if categories else "Natural event"
        ev = _normalise_event("NASA EONET", item.get("title") or cat, cat.lower(), latest.get("date"), lat, lon,
            item.get("link"), item.get("description") or "NASA-curated natural event; see source for details.", "Reported")
        if ev: out.append(ev)
    return out

def _imd_cap_feed():
    # IMD Common Alerting Protocol RSS mirror. Alerts are kept distinct from observed events.
    url = "https://cap-sources.s3.amazonaws.com/in-imd-en/rss.xml"
    req = Request(url, headers={"User-Agent": "NEXA-Community-Intelligence/3.0"})
    with urlopen(req, timeout=12) as response:
        raw = response.read()
    root = ET.fromstring(raw)
    out = []
    for item in root.iter():
        if item.tag.split("}")[-1].lower() not in ("item", "entry"):
            continue
        fields = {child.tag.split("}")[-1].lower(): (child.text or "").strip() for child in list(item)}
        title = fields.get("title") or "IMD weather alert"
        date_value = fields.get("pubdate") or fields.get("published") or fields.get("updated")
        link = fields.get("link")
        if not link:
            link_node = next((c for c in list(item) if c.tag.split("}")[-1].lower() == "link"), None)
            link = link_node.attrib.get("href") if link_node is not None else None
        desc = re.sub(r"<[^>]+>", " ", fields.get("description") or fields.get("summary") or "")
        ev = _normalise_event("IMD CAP", title, "official weather warning", date_value, None, None, link, desc,
                              "Official warning · severity details in source")
        if ev:
            ev["record_kind"] = "warning"
            out.append(ev)
    return out

FEED_LOADERS = {
    "GDACS": _gdacs_feed,
    "USGS": _usgs_feed,
    "NASA EONET": _eonet_feed,
    "IMD CAP": _imd_cap_feed,
}

def collect_hazard_events():
    events, statuses = [], {}
    with ThreadPoolExecutor(max_workers=len(FEED_LOADERS)) as pool:
        futures = {pool.submit(loader): name for name, loader in FEED_LOADERS.items()}
        for future in as_completed(futures):
            name = futures[future]
            try:
                rows = future.result()
                events.extend(rows)
                statuses[name] = {"online": True, "count": len(rows), "message": "Connected"}
            except Exception as exc:
                statuses[name] = {"online": False, "count": 0, "message": str(exc)[:180]}
    # Deduplicate cross-provider reports when type, time and location strongly overlap.
    merged = []
    for ev in sorted(events, key=lambda x: x["time_ms"], reverse=True):
        match = None
        for old in merged:
            if old["type"] != ev["type"]: continue
            if abs(old["time_ms"] - ev["time_ms"]) > 6 * 3600 * 1000: continue
            if None in (old.get("latitude"), old.get("longitude"), ev.get("latitude"), ev.get("longitude")): continue
            if _distance_km(old["latitude"], old["longitude"], ev["latitude"], ev["longitude"]) <= 30:
                match = old; break
        if match:
            for src in ev.get("sources", []):
                if src not in match["sources"]: match["sources"].append(src)
            if not match.get("url") and ev.get("url"): match["url"] = ev["url"]
            if ev.get("description") and ev["description"] not in match["description"]:
                match["description"] += " · " + ev["description"]
        else:
            merged.append(ev)
    merged.sort(key=lambda x: x["time_ms"], reverse=True)
    return merged, statuses

@app.get("/hazard-events")
def hazard_events():
    events, feeds = collect_hazard_events()
    online = sum(1 for x in feeds.values() if x["online"])
    return {"events": events, "count": len(events), "feeds": feeds,
            "feeds_online": online, "feeds_total": len(FEED_LOADERS),
            "retrieved_at": datetime.now(timezone.utc).isoformat(),
            "window_hours": 24,
            "limitations": "The rolling 24-hour list includes reported event start/observation times and separately labelled official warnings by issue time. Coverage varies by provider; this is not an exhaustive global register or an emergency dispatch service."}

@app.get("/gdacs-events")
def gdacs_events():
    # Compatibility endpoint for older frontend versions.
    events, feeds = collect_hazard_events()
    gdacs = [e for e in events if "GDACS" in e.get("sources", [])]
    return {"source": "GDACS", "count": len(gdacs), "events": gdacs,
            "feeds": feeds, "retrieved_at": datetime.now(timezone.utc).isoformat()}

@app.post("/hazard-assessment")
def hazard_assessment(data: LocationCheck):
    events, feeds = collect_hazard_events()
    mapped = []
    for ev in events:
        if ev.get("latitude") is None or ev.get("longitude") is None: continue
        distance = round(_distance_km(data.latitude, data.longitude, ev["latitude"], ev["longitude"]))
        if distance <= 500:
            ev = dict(ev); ev["distance_km"] = distance; mapped.append(ev)
    mapped.sort(key=lambda e: e["distance_km"])
    warnings = [e for e in events if e.get("record_kind") == "warning"]
    precautions = [
        "Open the linked source and follow instructions from the issuing authority.",
        "Do not enter damaged buildings, floodwater or restricted disaster areas.",
        "Keep emergency contacts, medicines, drinking water and essential documents ready.",
        "If officials issue an evacuation order, follow the designated route and shelter."
    ] if mapped or warnings else [
        "No mapped event was found within 500 km in the connected feeds.",
        "This does not prove the area is hazard-free; follow local authority alerts and emergency instructions."
    ]
    return {
        "overall_status": f"{len(mapped)} mapped event(s) within 500 km; {len(warnings)} official warning(s) in the 24-hour feed",
        "location": data.location,
        "summary": f"Connected {sum(1 for v in feeds.values() if v['online'])}/{len(feeds)} hazard feeds. Found {len(mapped)} mapped event(s) within 500 km.",
        "signals": [f"{e['type']}: {e['title']} — about {e['distance_km']} km away · {', '.join(e['sources'])}" for e in mapped[:10]] or ["No mapped event currently appears within 500 km."],
        "precautions": precautions, "events": mapped[:25], "checked_at": datetime.now(timezone.utc).isoformat(),
        "source": "NEXA multi-source hazard aggregation", "radius_km": 500,
        "limitations": "Distances use provider event points and are not street-level risk, flood boundaries or evacuation-zone determinations. Official warnings may not include coordinates."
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


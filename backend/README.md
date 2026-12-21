# NEXA AI Backend v2

## Included
- `main.py`: FastAPI endpoints for live weather-indicator screening, broad Bihar seasonal crop guidance, farm budget arithmetic, expense classification and Gemini assistant.
- `train_finance.py`: creates a small synthetic text expense classifier (prototype only).
- `finance_model.joblib`: generated classifier artifact; its reported test score is from a small synthetic dataset and must not be treated as real-world accuracy.
- `requirements.txt`: Python dependencies.

## Run locally
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux/Colab: source .venv/bin/activate
pip install -r requirements.txt
python train_finance.py
uvicorn main:app --host 0.0.0.0 --port 8000
```
Check `http://127.0.0.1:8000/health`.

## Gemini
Set `GEMINI_API_KEY` as a server environment variable. Never put it in the public HTML or GitHub repository. Default model is `gemini-2.5-flash`; set `GEMINI_MODEL` if your AI Studio account uses another available model.

## Deploy
GitHub Pages hosts only the frontend. Deploy this backend folder to a Python host and set the frontend Backend URL to its public HTTPS address. Before public launch, replace `allow_origins=["*"]` in `main.py` with your exact GitHub Pages origin.

## Important limitations
- Hazard screening uses Open-Meteo forecast values for rain, temperature and wind. It does not provide flood depth, exact affected streets, evacuation zones or official warnings. Existing USGS/NASA event feeds in the website are separate sourced event feeds.
- Crop suggestions are broad seasonal windows for Bihar/eastern Indo-Gangetic Plains, not district-specific sowing prescriptions. Confirm with local KVK/agriculture authorities, soil testing and current conditions.
- Farm budget is arithmetic based only on entered expenses. It does not estimate market price, yield or profit.
- Finance classifier uses a small synthetic dataset and is a demonstration, not a reliable financial adviser or bank connection.
- Gemini answers can be wrong; verify high-impact decisions.


## Hazard data source
The `/hazard-assessment` endpoint uses only the public GDACS Events4App GeoJSON feed. It reports mapped events within 500 km of the selected coordinates and attributes GDACS. Distance is a proximity indicator, not a street-level risk model or official evacuation boundary. If GDACS returns no event, this must not be interpreted as proof of safety. Source: https://www.gdacs.org/ (Global Disaster Awareness and Coordination System, GDACS).

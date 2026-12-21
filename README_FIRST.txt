NEXA INTEGRATED BUILD

Package contents
- index.html: existing NEXA website with integrated crop model, live weather-indicator hazard check, seasonal crop planner, farm budget helper and shared Gemini helper UI.
- crop_model/: trained TensorFlow.js GraphModel, all three weight shards and 38 class labels.
- backend/: FastAPI app, requirements, synthetic finance training script and generated finance_model.joblib.

GitHub Pages frontend
1. Put index.html in the repository root.
2. Put the entire crop_model folder beside index.html (not inside backend).
3. GitHub Pages serves the website and crop model files. The model is loaded from ./crop_model/model.json.

Backend
1. Deploy the backend folder to a Python hosting service that supports FastAPI.
2. Install requirements.txt and start with:
   uvicorn main:app --host 0.0.0.0 --port $PORT
3. Set GEMINI_API_KEY as a secret/environment variable on the host. Never put it in index.html or GitHub.
4. In AI Model Laboratory, set Backend URL to the backend's public HTTPS URL.
5. Before public launch, restrict CORS in backend/main.py to your GitHub Pages origin.

Limitations
- Hazard screening checks forecast rain, temperature and wind. It does not map exact affected streets or provide official warnings, flood depth or evacuation orders.
- Seasonal crop windows are broad Bihar/eastern Indo-Gangetic guidance, not district-specific sowing prescriptions.
- Finance classifier was trained on a small synthetic dataset. Its evaluation score is not real-world accuracy.
- Farm budget totals only the costs entered; it does not forecast yield, sale price or profit.
- Gemini needs a valid backend API key and can make mistakes.
- Crop model was trained on PlantVillage; real field performance can differ. Use expert confirmation.

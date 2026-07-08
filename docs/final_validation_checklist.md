# Final Validation Checklist

## Lightweight Validation Commands

Run these commands from the project root:

```bash
python -m compileall src dashboard api
python dashboard/validate_dashboard_data.py
python -m compileall api
streamlit run dashboard/app.py
uvicorn api.main:app --reload
```

## Manual Checks

- Dashboard pages load cleanly
- Dashboard metric cards are readable
- Dashboard debug sections stay hidden unless explicitly enabled
- API docs open at `/docs`
- `GET /health` works
- `GET /summary/executive` works
- `POST /forecast/predict` works with a full lag and rolling feature payload
- Route cluster labels display as airport-linked, downtown connector, and
  short-hop Manhattan route families

## Before GitHub Upload

- confirm screenshots are added under `reports/screenshots/`
- confirm `README.md` is current
- confirm `api/README_API.md` is current
- confirm no local-only secrets or environment files are included

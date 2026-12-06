from pathlib import Path

from fastapi.responses import HTMLResponse

from api import app

INDEX = Path(__file__).resolve().parent.parent / "frontend" / "index.html"


@app.get("/", response_class=HTMLResponse)
def index():
    return HTMLResponse(INDEX.read_text(encoding="utf-8"), headers={"Cache-Control": "no-cache, must-revalidate"})

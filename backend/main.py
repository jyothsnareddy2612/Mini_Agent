# backend/main.py

from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
import shutil
import os
from dotenv import load_dotenv

from ingest import ingest
from graph import graph
from agent import ask_agent

load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)


@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    try:
        safe_name = os.path.basename(file.filename)
        path = os.path.join(UPLOAD_DIR, safe_name)

        with open(path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        msg = ingest(path)

        return {"message": msg}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/chat")
def chat(
    q: str = Query(..., min_length=1),
    mode: str = Query("agent"),
    context_url: str | None = Query(default=None),
):
    try:
        selected = mode.lower().strip()
        if selected == "rag":
            result = graph.invoke({"question": q})
            return {"answer": result.get("answer", "No answer generated."), "mode": "rag"}

        answer = ask_agent(q, context_url=context_url)
        return {"answer": answer or "No answer generated.", "mode": "agent"}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

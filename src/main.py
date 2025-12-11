# src/main.py

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from src.endpoints_therapy import router as therapy_router
from src.endpoints_ml import router as ml_router

app = FastAPI()

# -------------------------------------------------------
# ⭐ FIXED CORS — Works 100%
# -------------------------------------------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # allow frontend
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Simple test
@app.get("/")
def home():
    return {"message": "API running"}

# Register Routers
app.include_router(therapy_router, prefix="/api")
app.include_router(ml_router, prefix="/api")

# -------------------------------------------------------
# ⭐ GLOBAL EXCEPTION LOGGER (shows errors in console)
# -------------------------------------------------------
import traceback
from fastapi.responses import PlainTextResponse

@app.exception_handler(Exception)
async def all_exception_handler(request: Request, exc: Exception):
    print("\n🔥🔥 BACKEND ERROR 🔥🔥")
    traceback.print_exc()
    return PlainTextResponse(str(exc), status_code=500)

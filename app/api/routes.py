# app/api/routes.py
from fastapi import FastAPI, File, UploadFile, HTTPException  # pyright: ignore[reportMissingImports]
from fastapi.responses import JSONResponse  # pyright: ignore[reportMissingImports]
from starlette.middleware.cors import CORSMiddleware  # pyright: ignore[reportMissingImports]
from .utils import allowed_file, read_imagefile, predict_from_pil, load_model_and_classes

app = FastAPI(title="Garment Sorting API", version="1.0")

# Allow CORS for frontend during development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.on_event("startup")
def startup_event():
    # Warm up model and class names
    load_model_and_classes()

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    filename = file.filename or ""
    if not allowed_file(filename):
        raise HTTPException(status_code=400, detail="Unsupported file type")
    contents = await file.read()
    try:
        img = read_imagefile(contents)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid image file")
    class_name, index, probability, probabilities = predict_from_pil(img)
    return JSONResponse({
        "class": class_name,
        "index": index,
        "probability": probability,
        "probabilities": probabilities
    })

@app.post("/predict_batch")
async def predict_batch(files: list[UploadFile] = File(...)):
    results = []
    for file in files:
        filename = file.filename or ""
        if not allowed_file(filename):
            results.append({"filename": filename, "error": "unsupported file type"})
            continue
        contents = await file.read()
        try:
            img = read_imagefile(contents)
            class_name, index, probability, probabilities = predict_from_pil(img)
            results.append({
                "filename": filename,
                "class": class_name,
                "index": index,
                "probability": probability,
                "probabilities": probabilities
            })
        except Exception:
            results.append({"filename": filename, "error": "invalid image"})
    return JSONResponse({"results": results})
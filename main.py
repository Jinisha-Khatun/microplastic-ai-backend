import os

# 🚨 Force TensorFlow to use CPU (Render has no GPU)
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from supabase import create_client
from dotenv import load_dotenv
from model_utils import predict_image
from PIL import Image
import io
import uuid

# --------------------------------------------------
# Load environment variables
# --------------------------------------------------
load_dotenv()

SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")

if not SUPABASE_URL or not SUPABASE_KEY:
    raise RuntimeError("SUPABASE_URL or SUPABASE_KEY missing")

# --------------------------------------------------
# Supabase client
# --------------------------------------------------
supabase = create_client(SUPABASE_URL, SUPABASE_KEY)

# --------------------------------------------------
# FastAPI app
# --------------------------------------------------
app = FastAPI(title="Microplastic Detection AI")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # allow Vercel frontend
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --------------------------------------------------
# Health check
# --------------------------------------------------
@app.get("/")
def root():
    return {"status": "Microplastic AI backend running"}

# --------------------------------------------------
# Prediction endpoint
# --------------------------------------------------
@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        # Read uploaded image
        contents = await file.read()

        # Open image safely (TIFF, PNG, JPG all supported)
        image = Image.open(io.BytesIO(contents)).convert("RGB")

        # Save temp file
        temp_filename = f"{uuid.uuid4()}.jpg"
        temp_path = f"/tmp/{temp_filename}"
        image.save(temp_path)

        # Run model
        label, confidence = predict_image(temp_path)

        # Contamination level
        if confidence > 0.75:
            level = "High"
        elif confidence > 0.5:
            level = "Medium"
        else:
            level = "Low"

        # Upload to Supabase storage
        with open(temp_path, "rb") as f:
            supabase.storage.from_("microplastic-images").upload(temp_filename, f)

        image_url = supabase.storage.from_("microplastic-images").get_public_url(temp_filename)

        # Save to Supabase database
        supabase.table("predictions").insert({
            "image_url": image_url,
            "predicted_type": label,
            "confidence": float(confidence),
            "contamination_level": level
        }).execute()

        # Remove temp file
        os.remove(temp_path)

        return {
            "type": label,
            "confidence": float(confidence),
            "contamination_level": level,
            "image_url": image_url
        }

    except Exception as e:
        return HTTPException(status_code=500, detail=str(e))

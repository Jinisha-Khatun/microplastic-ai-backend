from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from supabase import create_client
from dotenv import load_dotenv
from model_utils import predict_image
from PIL import Image
import io
import os
import uuid

# --------------------------------------------------
# 1️⃣ Load .env
# --------------------------------------------------
load_dotenv(dotenv_path=".env", override=True)

SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")

if not SUPABASE_URL or not SUPABASE_KEY:
    raise RuntimeError("SUPABASE_URL or SUPABASE_KEY missing in .env")

# --------------------------------------------------
# 2️⃣ Supabase Client
# --------------------------------------------------
supabase = create_client(SUPABASE_URL, SUPABASE_KEY)

# --------------------------------------------------
# 3️⃣ FastAPI App
# --------------------------------------------------
app = FastAPI(title="Microplastic Detection AI")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# --------------------------------------------------
# 4️⃣ Health Check
# --------------------------------------------------
@app.get("/")
def root():
    return {"status": "Backend running"}

# --------------------------------------------------
# 5️⃣ Prediction API
# --------------------------------------------------
@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        # 1️⃣ Read uploaded image
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")

        # 2️⃣ Save temporarily for AI model
        temp_filename = f"{uuid.uuid4()}.jpg"
        temp_path = f"temp_{temp_filename}"
        image.save(temp_path)

        # 3️⃣ Run AI model
        label, confidence = predict_image(temp_path)

        # 4️⃣ Decide contamination level
        if confidence > 0.75:
            level = "High"
        elif confidence > 0.5:
            level = "Medium"
        else:
            level = "Low"

        # 5️⃣ Upload to Supabase Storage
        with open(temp_path, "rb") as f:
            supabase.storage.from_("microplastic-images").upload(temp_filename, f)

        image_url = supabase.storage.from_("microplastic-images").get_public_url(temp_filename)

        # 6️⃣ Save result to database
        supabase.table("predictions").insert({
            "image_url": image_url,
            "predicted_type": label,
            "confidence": float(confidence),
            "contamination_level": level
        }).execute()

        # 7️⃣ Delete temp file
        os.remove(temp_path)

        return {
            "type": label,
            "confidence": float(confidence),
            "contamination_level": level,
            "image_url": image_url
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

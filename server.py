from fastapi import FastAPI, APIRouter, HTTPException
from dotenv import load_dotenv
from starlette.middleware.cors import CORSMiddleware
import os
import logging
from pathlib import Path
from pydantic import BaseModel, Field
from typing import List, Optional
import uuid
from datetime import datetime
import base64
from openai import OpenAI   # ✅ official OpenAI SDK
import requests             # ✅ for downloading generated image

ROOT_DIR = Path(__file__).parent
load_dotenv(ROOT_DIR / '.env')


# Create the main app
app = FastAPI()

# Create a router with the /api prefix
api_router = APIRouter(prefix="/api")

# Initialize OpenAI client
openai_client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

# In-memory storage (instead of MongoDB)
moodboards_storage = {}
status_checks_storage = {}

# Define Models
class MoodboardCreate(BaseModel):
    title: str
    mood: str
    style: str
    colors: List[str]
    elements: List[str]
    description: Optional[str] = ""
    user_name: Optional[str] = "Anonymous"

class Moodboard(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    title: str
    mood: str
    style: str
    colors: List[str]
    elements: List[str]
    description: Optional[str] = ""
    user_name: Optional[str] = "Anonymous"
    image_base64: Optional[str] = ""
    prompt: str
    created_at: datetime = Field(default_factory=datetime.utcnow)

class StatusCheck(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    client_name: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)

class StatusCheckCreate(BaseModel):
    client_name: str

# Utility function
def create_detailed_prompt(moodboard_data: MoodboardCreate) -> str:
    colors_str = ", ".join(moodboard_data.colors) if moodboard_data.colors else "vibrant colors"
    elements_str = ", ".join(moodboard_data.elements) if moodboard_data.elements else "creative elements"
    
    prompt = f"""Create a beautiful moodboard in {moodboard_data.style} style with a {moodboard_data.mood} mood. 
The moodboard should feature {colors_str} as the primary color palette. 
Include these elements: {elements_str}. 
{moodboard_data.description}

The moodboard should be artistic, well-composed, and visually appealing with good balance and harmony. 
Arrange elements in an aesthetically pleasing collage format suitable for design inspiration."""
    
    return prompt

# =====================
# API Routes
# =====================
@api_router.get("/")
async def root():
    return {"message": "MoodAI API - Create Beautiful Moodboards with AI"}

# Status Endpoints
@api_router.post("/status", response_model=StatusCheck)
async def create_status_check(input: StatusCheckCreate):
    status_obj = StatusCheck(**input.dict())
    status_checks_storage[status_obj.id] = status_obj
    return status_obj

@api_router.get("/status", response_model=List[StatusCheck])
async def get_status_checks():
    return list(status_checks_storage.values())

# Moodboard Endpoints
@api_router.post("/moodboards", response_model=Moodboard)
async def create_moodboard(moodboard_data: MoodboardCreate):
    try:
        logger.info(f"Creating moodboard: {moodboard_data.title}")
        
        # Create prompt
        prompt = create_detailed_prompt(moodboard_data)
        logger.info(f"Generated prompt: {prompt[:100]}...")
        
        # Generate image with OpenAI
        logger.info("Generating image with OpenAI...")
        response = openai_client.images.generate(
            model="gpt-image-1",
            prompt=prompt,
            size="512x512"
        )
        image_url = response.data[0].url
        img_bytes = requests.get(image_url).content
        image_base64 = base64.b64encode(img_bytes).decode("utf-8")
        logger.info("Image generated and encoded successfully")
        
        # Create moodboard object
        moodboard = Moodboard(**moodboard_data.dict(), image_base64=image_base64, prompt=prompt)
        moodboards_storage[moodboard.id] = moodboard
        logger.info(f"Moodboard saved with ID: {moodboard.id}")
        
        return moodboard
    except Exception as e:
        logger.error(f"Error creating moodboard: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to create moodboard: {str(e)}")

@api_router.get("/moodboards", response_model=List[Moodboard])
async def get_moodboards():
    return list(moodboards_storage.values())

@api_router.get("/moodboards/{moodboard_id}", response_model=Moodboard)
async def get_moodboard(moodboard_id: str):
    moodboard = moodboards_storage.get(moodboard_id)
    if not moodboard:
        raise HTTPException(status_code=404, detail="Moodboard not found")
    return moodboard

@api_router.delete("/moodboards/{moodboard_id}")
async def delete_moodboard(moodboard_id: str):
    if moodboard_id not in moodboards_storage:
        raise HTTPException(status_code=404, detail="Moodboard not found")
    moodboards_storage.pop(moodboard_id)
    return {"message": "Moodboard deleted successfully"}

# =====================
# Include router & middleware
# =====================
app.include_router(api_router)

app.add_middleware(
    CORSMiddleware,
    allow_credentials=True,
    allow_origins=os.environ.get('CORS_ORIGINS', '*').split(','),
    allow_methods=["*"],
    allow_headers=["*"],
)

# Logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Shutdown event (nothing to close now)
@app.on_event("shutdown")
async def shutdown_event():
    logger.info("Server shutdown - no DB client to close")

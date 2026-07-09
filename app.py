from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from openai import OpenAI
from dotenv import load_dotenv
import os

# Load environment variables
load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")

if not api_key:
    raise RuntimeError("OPENAI_API_KEY not found in .env")

client = OpenAI(api_key=api_key)

app = FastAPI(
    title="Image QA API",
    version="1.0.0"
)

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------- Models ----------

class ImageRequest(BaseModel):
    image_base64: str
    question: str


class ImageResponse(BaseModel):
    answer: str


# ---------- Endpoint ----------

@app.get("/")
def home():
    return {"status": "running"}


@app.post("/answer-image", response_model=ImageResponse)
async def answer_image(req: ImageRequest):
    try:
        response = client.responses.create(
            model="gpt-4.1",
            input=[
                {
                    "role": "system",
                    "content": [
                        {
                            "type": "input_text",
                            "text": (
                                "You are an expert OCR and document understanding assistant.\n"
                                "Answer the user's question using only the information in the image.\n"
                                "If the answer is numeric, return ONLY the number.\n"
                                "Do not include units, currency symbols, commas, or explanations.\n"
                                "Always return only the final answer."
                            )
                        }
                    ]
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": req.question
                        },
                        {
                            "type": "input_image",
                            "image_url": f"data:image/png;base64,{req.image_base64}"
                        }
                    ]
                }
            ]
        )

        answer = response.output_text.strip()

        return {
            "answer": answer
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )
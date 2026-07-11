from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv
from google import genai
import os

load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ImageRequest(BaseModel):
    image_base64: str
    question: str


class ImageResponse(BaseModel):
    answer: str


@app.get("/")
def home():
    return {"status": "running"}


@app.post("/answer-image", response_model=ImageResponse)
async def answer_image(req: ImageRequest):

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=[
            {
                "role": "user",
                "parts": [
                    {
                        "inline_data": {
                            "mime_type": "image/png",
                            "data": req.image_base64,
                        }
                    },
                    {
                        "text":
                        f"""
                        {req.question}

                        Return ONLY the answer.

                        If it is numeric return only the number.

                        No explanation.
                        """
                    },
                ],
            }
        ],
    )

    return {
        "answer": response.text.strip()
    }

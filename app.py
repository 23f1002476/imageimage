from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from google import genai
import os

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])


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
                "parts": [
                    {
                        "inline_data": {
                            "mime_type": "image/png",
                            "data": req.image_base64,
                        }
                    },
                    {
                        "text": f"""
Answer this question about the image:

{req.question}

Rules:
- Return ONLY the final answer.
- If the answer is a number, return only the number.
- No explanations.
"""
                    },
                ]
            }
        ],
    )

    return {"answer": response.text.strip()}

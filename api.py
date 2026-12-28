
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from chatbot import generate_response

app = FastAPI()

# CORS Configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "https://personal-ai-chatbot-frontends-6y7iuhr84-harshilc-projects7.vercel.app",
        "https://personal-ai-chatbot-frontends.vercel.app"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)


# Request Model
class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: str


@app.get("/")
def home():
    return {
        "message": "Welcome to Harshil's Chatbot!"
    }


# Streaming Chat Endpoint
@app.post("/chat")
def chat(request: ChatRequest):

    try:
        return StreamingResponse(
            generate_response(request.message)
        )

    except Exception as e:
        print("Error:", e)

        raise HTTPException(
            status_code=500,
            detail="Something went wrong while generating the AI response."
        )

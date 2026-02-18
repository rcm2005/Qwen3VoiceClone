from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from TTsEntity import VoiceCloner

app = FastAPI()
cloner = VoiceCloner()  # carrega 1x

class TtsRequest(BaseModel):
    voice_id: str
    text: str
    language: str = "Portuguese"
    output_format: str = "wav"

@app.post("/tts/generate")
def tts_generate(req: TtsRequest):
    try:
        out_path = cloner.generate_audio(
            voice_id=req.voice_id,
            text=req.text,
            language=req.language,
            output_format=req.output_format
        )
        media_type = "audio/mpeg" if req.output_format.lower() == "mp3" else "audio/wav"
        return FileResponse(path=str(out_path), media_type=media_type, filename=out_path.name)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

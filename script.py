import time
import torch
import numpy as np
import soundfile as sf
from qwen_tts import Qwen3TTSModel

MODEL_ID = "Qwen/Qwen3-TTS-12Hz-0.6B-Base"

text = "" #Texto que quer que seja narrado
ref_audio = "/home/schwarzer/Desktop/ttsmodel/ref_clean.wav"
ref_text  = "" #texto do que está sendo dito no ref.wav
print("Carregando modelo...")
model = Qwen3TTSModel.from_pretrained(
    MODEL_ID,
    device_map="cuda:0",
    dtype=torch.bfloat16,
    attn_implementation="sdpa",
)

print("Gerando voice clone...")
t0 = time.time()
wavs, sr = model.generate_voice_clone(
    text=text,
    language="Portuguese",
    ref_audio=ref_audio,
    ref_text=ref_text,
    do_sample=False,
    max_new_tokens=384,
    non_streaming_mode=True,
)
torch.cuda.synchronize()
print(f"Tempo geração: {time.time()-t0:.2f}s | sr={sr}")

audio = wavs[0]
if isinstance(audio, torch.Tensor):
    audio = audio.detach().cpu().float().numpy()
audio = np.asarray(audio, dtype=np.float32).squeeze().reshape(-1)

peak = float(np.max(np.abs(audio))) if audio.size else 0.0
rms  = float(np.sqrt(np.mean(audio**2))) if audio.size else 0.0
dur  = audio.size / int(sr)
print(f"[DEBUG] dur={dur:.2f}s peak={peak:.6f} rms={rms:.6f}")

sf.write("clone_clean_FLOAT.wav", audio, int(sr), subtype="FLOAT")
print("Salvo: clone_clean_FLOAT.wav")

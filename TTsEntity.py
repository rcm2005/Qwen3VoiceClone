import os
import time
import torch
import numpy as np
import soundfile as sf
from qwen_tts import Qwen3TTSModel
from pathlib import Path
from typing import Optional
import uuid


MODEL_ID = "Qwen/Qwen3-TTS-12Hz-0.6B-Base"

VOICES_DIR = Path("Voices")
VOICES_DIR.mkdir(exist_ok = True)

class VoiceCloner:
    def __init__(self, model_id: str = MODEL_ID, device: str = "cuda:0" if torch.cuda.is_available() else "cpu"):
        print("Carregando o modelo Qwen3-TTS... (pode demorar na primeira vez)")
        self.model = Qwen3TTSModel.from_pretrained(
            model_id,
            device_map=device,
            dtype=torch.bfloat16, #mais rapido e usa menos vram
            attn_implementation="sdpa",  #ou flash_attention_2 se você tiver flash-attn instalado
        )
        print("Modelo carregado!")

    def create_voice(self, audio_path: str | Path, ref_text: str, voice_name: str = "minha_voz") -> str:
        """
        Cria uma voz clonada a partir de um audio de referencia + texto exato falado nele
        Retorna o voice_id para usar depois]
        """
        voice_id = f"{voice_name}_{uuid.uuid4().hex[:8]}"
        vdir = VOICES_DIR / voice_id
        vdir.mkdir(parents=True, exist_ok = True)

        clean_path = vdir / "ref-clean.wav"
        text_path = vdir / "ref_text.txt"


        # Aqui você precisaria dos preprocess (converte para WAV 16KHz mono)
        # Por enquanto assumimos que o audio_path já está bom senão adicione sox depois
        # Exemplo simples (sem sox por enquanto):

        import shutil 
        shutil.copy(audio_path, clean_path) # copia direto (melhorar depois)

        text_path.write_text(ref_text.strip(), encoding="utf-8")
        print(f'Voz criada! ID {voice_id}')
        return voice_id
    
    def generate_audio(
            self,
            voice_id: str,
            text: str,
            language: str = "Portuguese",
            output_format: str = "wav",
            max_new_tokens: int = 512,
    ) -> Path:
        """
        Gera áudio com a voz clonada.
        Retorna o caminho com o arquivo gerado
        """

        vdir = VOICES_DIR / voice_id
        ref_audio = vdir /"ref_clean.wav"
        ref_text_path = vdir / "ref_text.txt"

        if not ref_audio.exists() or not ref_text_path.exists():
            raise ValueError(f"Voz {voice_id} não encontrada!")
        
        ref_text = ref_text_path.read_text(Encoding = "utf-8").strip()

        print(f"Gerando áudio com voz {voice_id}: '{text}'")
        wavs, sr = self.model.generate_voice_clone(
            text = text,
            language = language,
            ref_audio=str(ref_audio),    #caminho do áudio de referencia
            ref_text = ref_text,
            do_sample = False,           #mais determinístico (menos ruído aleatório)
            max_new_tokens = max_new_tokens,
            non_streaming_mode = True    #gera tudo de uma vez
        )

        #Converte o output (geralmente lista de torch.Tensor para numpy)
        audio_np = wavs[0].detach().cpu().float().numpy().squeeze()

        out_id = uuid.uudi4().hex[:10]
        out_path = Path("outputs") / f'{out_id}.{output_format}'
        out_path.parent.mkdir(exist_ok=True)

        sf.write(str(out_path), audio_np, int(sr), subtype="FLOAT" if output_format == "wav" else None)


        #se quiser MP3, adicione ffmpeg aqui (como no código original)
        if output_format.lower() == "mp3":
            import subprocess
            mp3_path = out_path.with_suffix(".mp3")
            subprocess.run(["ffmpeg", "-y", "-i", str(out_path), "-codec:a", "libmp3lame", "-qscale:a", "2", str(mp3_path)], check=True)
            out_path.unlink() #apaga o wav temporário
            out_path = mp3_path

            print(f"Audio gerado em: {out_path}")
            return out_path
        


#Exemplo de uso 
if __name__ == "__main__":
    cloner = VoiceCloner()  # Carrega o modelo uma vez

    # 1. Crie uma voz (substitua pelo seu áudio real e texto exato!)
    # voice_id = cloner.create_voice("seu_audio_referencia.wav", "Texto exato que foi falado no áudio.")

    # 2. Gere áudio com ela
    # audio_file = cloner.generate_audio(voice_id, "Olá, isso é um teste da voz clonada em português!", language="Portuguese")
    # print("Pronto! Arquivo:", audio_file)
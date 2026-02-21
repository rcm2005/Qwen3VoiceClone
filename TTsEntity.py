import torch
# soundfile (pysoundfile) é ótimo, mas no mac às vezes exige libsndfile.
# Vamos deixar como opcional e ter fallback sem depender dele.
try:
    import soundfile as sf  # type: ignore
except Exception:
    sf = None  # fallback será usado

import numpy as np
from qwen_tts import Qwen3TTSModel
from pathlib import Path
import uuid
import shutil

MODEL_ID = "Qwen/Qwen3-TTS-12Hz-0.6B-Base"

# ✅ fixa paths no diretório do arquivo (NUNCA no cwd)
BASE_DIR = Path(__file__).resolve().parent
VOICES_DIR = BASE_DIR / "Voices"
OUTPUTS_DIR = BASE_DIR / "outputs"

VOICES_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

# ✅ nomes centralizados pra nunca mais ter bug de hífen/underscore
REF_AUDIO_NAME = "ref_clean.wav"
REF_TEXT_NAME = "ref_text.txt"


class VoiceCloner:
    def __init__(self, model_id: str = MODEL_ID, device: str | None = None):
        if device is None:
            device = "cuda:0" if torch.cuda.is_available() else "cpu"

        print("Carregando o modelo Qwen3-TTS... (pode demorar na primeira vez)")
        self.model = Qwen3TTSModel.from_pretrained(
            model_id,
            device_map=device,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
        print("Modelo carregado!")

    def create_voice(self, audio_path: str | Path, ref_text: str, voice_name: str = "minha_voz") -> str:
        """
        Cria uma voz clonada a partir de um áudio de referência + texto exato falado nele.
        Retorna o voice_id para usar depois.
        """
        audio_path = Path(audio_path)

        if not audio_path.exists():
            raise FileNotFoundError(f"Áudio de referência não encontrado: {audio_path.resolve()}")

        voice_id = f"{voice_name}_{uuid.uuid4().hex[:8]}"
        vdir = VOICES_DIR / voice_id
        vdir.mkdir(parents=True, exist_ok=True)

        clean_path = vdir / REF_AUDIO_NAME
        text_path = vdir / REF_TEXT_NAME

        # Copia o áudio (por enquanto sem preprocess)
        shutil.copy(audio_path, clean_path)

        # Salva texto
        text_path.write_text(ref_text.strip(), encoding="utf-8")

        # ✅ valida que realmente existe (debug útil)
        if not clean_path.exists() or not text_path.exists():
            raise RuntimeError(
                f"Falha ao criar voz. Esperado:\n- {clean_path}\n- {text_path}"
            )

        print(f"Voz criada! ID {voice_id}")
        print(f"Arquivos salvos em: {vdir}")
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
        Retorna o caminho do arquivo gerado.
        """
        vdir = VOICES_DIR / voice_id
        ref_audio = vdir / REF_AUDIO_NAME
        ref_text_path = vdir / REF_TEXT_NAME

        if not ref_audio.exists() or not ref_text_path.exists():
            # ✅ erro agora mostra exatamente onde ele procurou
            raise ValueError(
                f"Voz {voice_id} não encontrada!\n"
                f"Procurando em:\n"
                f"- {ref_audio} (exists={ref_audio.exists()})\n"
                f"- {ref_text_path} (exists={ref_text_path.exists()})\n"
                f"BASE_DIR={BASE_DIR}\n"
                f"VOICES_DIR={VOICES_DIR}"
            )

        ref_text = ref_text_path.read_text(encoding="utf-8").strip()

        print(f"Gerando áudio com voz {voice_id}: '{text}'")
        wavs, sr = self.model.generate_voice_clone(
            text=text,
            language=language,
            ref_audio=str(ref_audio),
            ref_text=ref_text,
            do_sample=False,
            max_new_tokens=max_new_tokens,
            non_streaming_mode=True
        )

        audio_np = wavs[0].detach().cpu().float().numpy().squeeze()

        out_id = uuid.uuid4().hex[:10]
        output_format = output_format.lower().strip()

        # Sempre gera WAV primeiro (compatível)
        wav_path = OUTPUTS_DIR / f"{out_id}.wav"

        # Preferir soundfile quando disponível (melhor suporte a formatos/subtypes)
        if sf is not None:
            sf.write(str(wav_path), audio_np, int(sr), subtype="PCM_16")
        else:
            # Fallback: escrever WAV PCM16 via scipy (sem precisar de libsndfile)
            try:
                from scipy.io import wavfile
            except Exception as e:
                raise RuntimeError(
                    "Dependência para salvar WAV não encontrada. Instale UMA das opções:\n"
                    "- pip install soundfile  (e no mac: brew install libsndfile)\n"
                    "OU\n"
                    "- pip install scipy\n"
                    f"Erro original: {e}"
                )

            # Converte float [-1,1] -> int16
            audio_f = np.asarray(audio_np, dtype=np.float32)
            audio_f = np.clip(audio_f, -1.0, 1.0)
            audio_i16 = (audio_f * 32767.0).astype(np.int16)
            wavfile.write(str(wav_path), int(sr), audio_i16)

        if output_format == "mp3":
            import subprocess
            mp3_path = OUTPUTS_DIR / f"{out_id}.mp3"
            subprocess.run(
                ["ffmpeg", "-y", "-i", str(wav_path), "-codec:a", "libmp3lame", "-qscale:a", "2", str(mp3_path)],
                check=True
            )
            wav_path.unlink(missing_ok=True)
            out_path = mp3_path
        else:
            out_path = wav_path

        print(f"Audio gerado em: {out_path}")
        return out_path


if __name__ == "__main__":
    cloner = VoiceCloner()

    voice_id = cloner.create_voice(
        "ref.wav",
        "semana que vem, eu vou com a marisa numa jamanta, com a janja numa jamanta dessa..."
    )

    audio_file = cloner.generate_audio(
        voice_id,
        "Olá, isso é um teste da voz clonada em português!",
        language="Portuguese",
        output_format="wav"
    )

    print("Pronto! Arquivo:", audio_file)


# Qwen3 Voice Clone (PT-BR)

Script simples em Python para **clonagem de voz** usando o modelo:
**Qwen/Qwen3-TTS-12Hz-0.6B-Base**

Você fornece:
- `text`: texto que deseja que o modelo fale
- `ref_audio`: áudio de referência da voz
- `ref_text`: transcrição EXATA do que é falado no áudio de referência

O script gera um arquivo:
`clone_clean_FLOAT.wav`

---

## Requisitos

- Ubuntu (recomendado)
- Python 3.10+
- GPU NVIDIA (recomendado)
- CUDA configurado
- ffmpeg
- sox

Instalar dependências do sistema:

```bash
sudo apt update
sudo apt install -y ffmpeg sox libsox-fmt-all
```

---

## Instalação

Criar ambiente virtual:

```bash
python -m venv .venv
source .venv/bin/activate
```

Instalar dependências Python:

```bash
pip install -U pip
pip install torch transformers accelerate numpy soundfile qwen-tts
```

---

## Preparar áudio de referência

O áudio deve ter:

- 8 a 15 segundos
- ambiente silencioso
- voz clara
- transcrição exata no `ref_text`

Converter para formato ideal:

```bash
sox ref.wav -c 1 -r 16000 -b 16 ref_clean.wav gain -n -3
```

---

## Uso

Editar no script:

```python
text = "Texto que será narrado"
ref_audio = "/caminho/ref_clean.wav"
ref_text = "Transcrição exata do áudio"
```

Executar:

```bash
python script.py
```

Saída:

```
clone_clean_FLOAT.wav
```

---

## Troubleshooting

### Saiu ruído
- `ref_text` não corresponde ao áudio
- áudio de referência muito curto
- áudio com eco/ruído
- volume muito baixo

### CUDA crash
Reinicie o processo Python e execute novamente.

---

## Licença
O modelo Qwen3-TTS é distribuído sob licença Apache 2.0.

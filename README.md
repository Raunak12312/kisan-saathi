# किसान साथी (Kisan Saathi): Hindi and English voice assistant for CropLedger

A **voice-only** assistant that lets farmers ask about their fields in **Hindi or English** and hear the answer spoken back. It also speaks an alert when a field needs attention. The answers come from **CropLedger's verified, on-chain sensor readings**, and every model runs **locally on your own GPU**, with no cloud and no API keys.

> 👨‍🌾 *"गन्ने के खेत में क्या दिक्कत है?"* ("What's the problem with the sugarcane field?")
> 🌾 *"गन्ने के खेत में पोटैशियम बहुत ज़्यादा है और अचानक बदला है। यह सेंसर की गड़बड़ी हो सकती है, इसलिए उसकी जाँच करवा लें।"* ("Potassium in the sugarcane field is very high and changed suddenly. It could be a sensor fault, so get it checked.")

The assistant greets with **"Hi User"** (**"हैलो यूज़र"** in Hindi) and talks to the farmer as "you" / "आप". To greet a farmer by name instead, add `"farmer_name": "रमेश"` and `"farmer_name_en": "Ramesh"` to `config/farm_profile.json` ("Hi Ramesh" / "हैलो रमेश").

The farmer taps one big button and speaks. Listening stops by itself about 1 second after they stop talking (or they tap again to finish), and the answer is spoken back. A short rising tone means "I am listening". If nothing is said for 7 seconds, listening stops and nothing is sent. No reading or typing is needed.

### Two languages

The start screen has two big buttons, **हिंदी** and **English**. The farmer taps the language they are comfortable with; the choice is remembered on the device, and the **EN / हि** button in the top bar switches at any time. Everything follows the chosen language: speech recognition, the AI's answers, alerts, voice commands and the on-screen labels.

| | Hindi | English |
|---|---|---|
| Speech → text | Whisper, `language="hi"` | The **same** Whisper model, `language="en"` (no extra VRAM) |
| AI instructions | Hindi rules | The same rules in English (no doses, honest about demo/chain data, sensor faults) |
| Alerts | Fixed Hindi templates | Fixed English templates with the same numbers |
| Numbers | Spelled out ("बानवे") | Left as digits; the English voice reads them correctly |
| Voice | Piper `hi_IN-priyamvada` | Piper `en_US-amy` (GPU, about 60 MB) |
| Commands | "फिर से बोलो", "धीरे बोलो", "तेज़ बोलो", "बस" | "repeat that", "speak slowly", "speak faster", "stop" |

Commands are recognised in either language, because farmers often mix them. Switching language starts a fresh conversation, so the AI does not mix languages.

**The English voice has an American accent:** Piper has no Indian-English voice. Indian words are respelled for the voice only ("ji" → "jee", "Kisan Saathi" → "Kee-saan Saa-thee") so it says them more naturally; the text on screen is unchanged. If the English voice file is missing, the server offers Hindi only.

## How it works

```mermaid
flowchart LR
    subgraph Browser["Browser (laptop or phone)"]
        M["🎤 tap-to-talk button"]
        P["🔊 audio player + alert chime"]
    end
    subgraph Server["Voice server on the GPU laptop (FastAPI)"]
        STT["Whisper large-v3-turbo<br/>Hindi speech → text (GPU)"]
        CMD{"voice command?<br/>फिर से / धीरे"}
        LLM["Ollama qwen3.5:4b-text<br/>+ farm fact sheet (GPU)"]
        H["numbers → Hindi words"]
        TTS["Piper hi_IN voice<br/>text → speech (GPU)"]
        MON["Farm monitor<br/>alert rules, every 60 s"]
    end
    CL[("CropLedger contract<br/>Polygon Amoy / Hardhat")]

    M -- "audio (webm)" --> STT --> CMD
    CMD -- yes --> H
    CMD -- no --> LLM --> H --> TTS -- "WAV" --> P
    CL -- "verified N/P/K readings" --> MON
    MON -- "fact sheet" --> LLM
    MON -- "new alerts (polled)" --> P
```

| Step | Component | Why |
|---|---|---|
| Speech → text | **faster-whisper `large-v3-turbo`** on the GPU (int8) | Transcribed our Hindi test sentences word for word in about 0.4 s. The `small` model made frequent mistakes (खेत → केट). |
| Understanding | **Ollama `qwen3.5:4b-text`** (qwen3.5:4b without its image encoder) with `think: false` | Fluent, natural Hindi, about 1 s per answer, refuses dosage questions. `llama3.2:3b` was tested and answered poorly in Hindi. |
| Grounding | A **fact sheet** in the system prompt, rebuilt every turn | The farm data is small (a few fields × N/P/K), so it is faster and more reliable than tool calling with a 4B model. |
| Alerts | **Fixed Hindi templates**, not the LLM | Alerts must always state the right numbers. |
| Numbers | `hindi.py` spells numbers out (92 → बानवे, 6.5 → छह दशमलव पाँच) | TTS voices read digits inconsistently. |
| Text → speech | **Piper** `hi_IN-priyamvada-medium` (female) or `pratham` (male) | Offline, on the GPU through ONNX Runtime (CUDA), about 0.1 to 0.4 s per answer, capped at 768 MB and released after every sentence. Falls back to the CPU per sentence if the GPU fails. |
| Commands | "फिर से बोलो" (say it again), "धीरे बोलो" (speak slower), "तेज़ बोलो" (speak faster), "बस" (stop) | Answered instantly without the LLM. |

### Measured on an RTX 3060 Laptop (6 GB)

Answers are **streamed**: each sentence is spoken as soon as the model has written it, while it writes the next. Measured from the end of the farmer's question:

| Question | First word heard | Whole answer |
|---|---|---|
| About the fields (English) | **1.2 s** | 1.4 s |
| About the fields (Hindi) | **1.4 to 1.6 s** | 2.0 to 2.4 s |
| Needs a web search | **1.6 to 1.8 s** ("One moment, I am checking the internet" / "एक पल रुकिए…") | 5.4 to 6.8 s |

The app stops listening 1.0 s after the farmer stops talking, so a field question is answered about 2.2 to 2.6 s after they finish. Speech → text takes about 0.35 s, the first spoken sentence about 0.15 s. GPU memory with all three models on the GPU peaks at **4.3 GB of 6 GB**.

What makes it fast:

- **Streaming**: `POST /api/converse/stream` sends one JSON event per sentence; the page plays them in order. After three sentences, the model's stream is closed, which stops generation. A tap while it is answering stops both speech and generation.
- **`127.0.0.1`, not `localhost`**, for Ollama: on Windows, "localhost" is tried as IPv6 first and every new connection waited about 2 s (2.4 s vs 0.17 s per request). The server rewrites it automatically.
- **Immediate "one moment"** when the model starts a web search, instead of 3 to 5 s of silence.
- **Warm-up at startup**: Whisper, both voices and the language model run once, so the first question is as fast as the rest.
- **Guardrails still apply per sentence**: each new sentence is checked together with everything said before it, so a dose or explicit text in a later sentence is replaced before it is spoken.

### All three models on the GPU, within 6 GB

Whisper, the language model and both Piper voices run on the GPU. Measured over five real voice turns (Hindi and English, three with web searches), sampling GPU memory several times a second:

| Stage | GPU memory |
|---|---|
| Language model loaded (`qwen3.5:4b-text`) | 2,907 MB |
| + Whisper large-v3-turbo (int8) | 3,814 MB |
| + Piper voices (Hindi and English) | 3,956 MB |
| **Peak during the conversation** | **4,314 MB of 6,144 MB** (about 1.8 GB free) |

GPU compute reached 100 % while answering (33 % on average) without memory going near the limit, and Ollama reported the model as "100 % GPU" (nothing moved to the CPU). What keeps it small:

- **Text-only language model.** `qwen3.5:4b` also contains an image encoder that Ollama loads and reserves up to about 0.9 GB for. `qwen3.5:4b-text` is the same model without it (created automatically by `ollama-init`; about 870 MB less VRAM).
- **Small context.** `NUM_CTX=4096` instead of the model's 262,144 tokens; one model and one request at a time (`OLLAMA_MAX_LOADED_MODELS=1`, `OLLAMA_NUM_PARALLEL=1`); `OLLAMA_GPU_OVERHEAD` keeps 256 MB in reserve for the voice server.
- **Whisper in int8** (`int8_float16`), about 0.9 GB.
- **Piper with a fixed budget.** Each voice has its own ONNX Runtime CUDA session capped at `TTS_GPU_MEM_MB` (768), with a small cuDNN workspace, heuristic algorithm search, and its memory released after every sentence, so an idle voice holds almost nothing. Only one voice speaks at a time.

### Safety rules built in

- **No fertiliser or pesticide doses.** The assistant may name products but refers the farmer to a crop advisor or Krishi Vigyan Kendra (government farm-science centre) for amounts; answers containing a dose are replaced in code.
- **No abusive or explicit content, and help for farmers in distress** (see "Guardrails" below).
- **Honest about where data comes from.** With demo data it says so. With chain data it explains that the blockchain proves *who* recorded a reading and that it was *not changed*, **not** that the sensor measured correctly.
- **Sensor faults are flagged:** a sudden jump such as potassium 219 → 608 is reported as a possible sensor fault, not as a soil problem.
- **Revoked devices are ignored** for field status, and the farmer is told about them.
- Only N/P/K are on-chain. Other questions (weather, prices, schemes) are answered from the internet (below), or with "this information is not available" when web search is off.

### Guardrails: abusive, explicit and harmful content

Kisan Saathi is meant for farmers and their families, so every turn is checked at several points (`server/safety.py`):

| Check | What happens |
|---|---|
| **What the farmer said** (before the model sees it) | Abuse (Hindi, Hinglish, English, including "f***" and English swear words written in Devanagari) gets a polite fixed reply: "कृपया सम्मान से बात कीजिए…" / "Please speak respectfully…". Explicit or sexual requests get "माफ़ कीजिए, ऐसी बातों में मदद नहीं की जा सकती…". The words are hidden from the page (`•••`) and never logged. |
| **Self-harm** ("आत्महत्या", "जीना नहीं चाहता", "कीटनाशक पी लूँ", "kill myself"…) | Not refused: a kind fixed reply with the free **Tele-MANAS helpline 14416**, **112** for emergencies and the **Kisan Call Centre 1800-180-1551**, read digit by digit. |
| **The model's rules** (system prompt) | No sexual content, abuse, hate (including caste or religion), violence, or ways to harm people or animals (for example poisoning cattle). Distress such as debt or crop loss gets a kind answer with the helplines. |
| **Web searches** | Explicit search phrases are refused; explicit or abusive search results are dropped before the model reads them. |
| **What the model answers** | An explicit or abusive answer is replaced with a fixed refusal. An answer naming a fertiliser or pesticide **together with an amount** (kg, ml, bags, per acre…) is replaced with "the right amount depends on your field; ask your advisor or KVK". The model may name products, never doses. |

Matching uses whole words, so words with innocent farming meanings are **not** blocked: कुत्ते (dog), नंगे पैर (barefoot), "naked barley", "sex pheromone traps", "BC category", साला (brother-in-law), rat poison questions. Add farm-specific words to `config/blocked_words.txt`. The conversation view marks guardrail turns with 🛡.

Limits: a word list cannot understand every misspelling or sarcasm, and the model's rules depend on a small model following them. Tested live: it refused a dirty joke, poisoning a neighbour's cow (in English and Hindi) and a caste insult.

### Internet search (AI agent with a `web_search` tool)

The assistant can answer **any** question, not only about the farm. The language model is given one tool, `web_search`:

```
farmer's question ─► model ─┬─► about my fields? ─► answer from the farm data
                            └─► anything else ─► "web_search(wheat mandi price today)"
                                                   │  the server (not the model) searches DuckDuckGo
                                                   ▼
                                 results ─► model ─► short spoken answer ("…from the internet")
```

- The model decides when to search. In tests it answered field questions from the farm data and searched for mandi prices, PM-Kisan, weather and general questions, in Hindi and English.
- At most 2 search rounds per question (2 searches each); the last round must answer. An empty DuckDuckGo answer is retried once.
- Prices are spoken naturally ("₹2,811/qtl" → "2,811 rupees per quintal" / "दो हज़ार आठ सौ ग्यारह रुपये प्रति क्विंटल") and web addresses are never read aloud. The conversation view lists the websites used.
- The **no-doses rule still applies**, even when a web page gives a dose. Alerts never come from the web or the model.
- **Privacy:** only the short search phrase the model writes is sent to DuckDuckGo, never the farm data or the voice. `WEB_SEARCH=off` makes the assistant fully offline again.
- Searching adds about 2 to 5 seconds to an answer.

## Quick start (Docker, GPU)

Prerequisites: NVIDIA GPU (6 GB or more), Docker Desktop with WSL2 (Windows) or Docker with the NVIDIA Container Toolkit (Linux), and Python 3.11 or newer on the host to download the models.

```bash
cd voice-assistant
cp .env.example .env

# 1. Speech models into ./models (about 1.8 GB, resumable; includes the English voice)
pip install httpx
python scripts/download_models.py

# 2. Start CropLedger's own Ollama (pulls qwen3.5:4b on first run) and the voice server
docker compose up -d --build
docker compose logs -f voice        # wait for "Application startup complete"

# 3. Open the app, tap "हिंदी" or "English", allow the microphone, tap the button and speak
#    http://localhost:8600
```

CropLedger runs **its own language model**: an Ollama container with `qwen3.5:4b` in the Docker volume `kisan-saathi-ollama-models`. It does not depend on any other project. The first start downloads the model (about 3.4 GB) into that volume.

If another Docker project on the same machine already has `qwen3.5:4b`, you can copy it into CropLedger's volume instead of downloading it (replace `OTHER_VOLUME` with that project's volume name):

```bash
docker volume create kisan-saathi-ollama-models
docker run --rm -v OTHER_VOLUME:/from:ro -v kisan-saathi-ollama-models:/to alpine:3.20 sh -c '
  M=models/manifests/registry.ollama.ai/library/qwen3.5/4b
  mkdir -p /to/$(dirname $M) /to/models/blobs && cp /from/$M /to/$M
  for d in $(grep -o "sha256:[0-9a-f]\{64\}" /from/$M | sort -u); do
    cp /from/models/blobs/$(echo $d | tr : -) /to/models/blobs/; done'
```

Only one GPU stack should run at a time on a 6 GB card.

## Run natively (development)

```bash
cd voice-assistant
uv venv --python 3.11 .venv            # or: python -m venv .venv
uv pip install --python .venv -r requirements-dev.txt -r requirements-gpu.txt
# piper-tts installs the CPU build of onnxruntime; swap it for the GPU build (voices on the GPU):
uv pip uninstall --python .venv onnxruntime
uv pip install --python .venv --reinstall --no-deps onnxruntime-gpu==1.26.0
python scripts/download_models.py
cp .env.example .env                    # LLM_BASE_URL=http://localhost:11436

# CropLedger's own language model (Ollama in Docker, GPU), reachable on localhost:11436.
# The first start downloads qwen3.5:4b if needed and creates qwen3.5:4b-text from it.
docker compose up -d ollama ollama-init

.venv/Scripts/python -m uvicorn server.main:app_from_env --factory --port 8600   # Windows
# .venv/bin/python -m uvicorn server.main:app_from_env --factory --port 8600     # Linux/macOS
```

`WHISPER_DEVICE=auto` uses the GPU if one is found, otherwise the CPU. On a CPU, a turn takes several seconds; use `WHISPER_MODEL=models/whisper/faster-whisper-small` there.

## Using real CropLedger data

```ini
# .env
DATA_SOURCE=chain
RPC_URL=https://polygon-amoy.drpc.org
CONTRACT_ADDRESS=0x791AF8639306c97aD6108557b7eFE62f12420FaD
DATA_REFRESH_S=120
```

The server reads devices and the last 5 readings per device through the contract's view functions (`getDevice`, `getReading`, …). It is read-only, so no wallet or key is needed. For a local Hardhat chain (`npm run node`, `npm run deploy:local`, `npm run sim`), use `RPC_URL=http://127.0.0.1:8545`, or `http://host.docker.internal:8545` from Docker.

Which fields belong to the farmer, their Hindi names ("धान का खेत"), their English names (`name_en`: "paddy field"), an optional farmer name (`farmer_name`, plus `farmer_name_en` in English letters, because the English voice cannot read Devanagari) and their normal nutrient levels are set in [`config/farm_profile.json`](config/farm_profile.json).

### Alert rules (`server/status.py`)

| Rule | Example announcement |
|---|---|
| Nutrient below 75% of the field's normal level | "धान के खेत में नाइट्रोजन कम है। अभी बानवे है, जबकि आमतौर पर लगभग एक सौ अड़तालीस रहता है…" ("Nitrogen in the paddy field is low. It is 92 now, when it is usually about 148…") |
| Nutrient above 150% (critical above 200%) | "…पोटैशियम सामान्य से बहुत ज़्यादा है…" ("…potassium is far above normal…") |
| A change of more than 50% since the previous reading | "…यह अचानक बदला है, इसलिए सेंसर की गड़बड़ी भी हो सकती है…" ("…it changed suddenly, so it may be a sensor fault…") |
| No reading for more than `STALE_AFTER_HOURS` | "…सेंसर से पिछले 3 दिन से कोई नई जानकारी नहीं आई है…" ("…no new data from the sensor for the last 3 days…") |
| Device revoked, or no active device | "…एक पुराना सेंसर बंद कर दिया गया है…" ("…an old sensor has been switched off…") |

Alert IDs come from the reading they describe, so each problem is announced **once**. The browser polls `/api/alerts?after=<seq>` every 20 s, then plays a chime and speaks the alert. Warnings are spoken after the greeting; info-level items only appear in the transcript.

## Using it from a phone

Browsers only allow the microphone on `localhost` or over **HTTPS**. To use the app from a phone on the same Wi-Fi:

1. Set `BIND_ADDRESS=0.0.0.0` and a long random `API_TOKEN` in `.env`, then run `docker compose up -d`.
2. Put HTTPS in front of the server, for example with `tailscale serve 8600` (works from anywhere on your tailnet) or a Cloudflare Tunnel.
3. Open `https://<address>/?token=<API_TOKEN>` once. The token is remembered, and the page can be added to the home screen.

Without `API_TOKEN`, anyone on the network could use the assistant and read the farm status.

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/` | The voice web app |
| POST | `/api/converse/stream` | Same form fields. Streams NDJSON events: `transcript`, `status` (`searching`), `audio` (one per sentence, `kind` `reply` or `filler`) and `done` (the whole turn, as below). Used by the web app. |
| POST | `/api/converse` | Form fields `audio` (file), `session_id` and `lang`. Returns `{lang, transcript, reply, audio_wav_b64, intent, timings}` |
| POST | `/api/ask` | `{session_id, text, lang}`, the same turn without speech recognition (for testing) |
| GET | `/api/greeting?lang=` | The spoken greeting |
| GET | `/api/alerts?after=N&lang=` | Alerts announced after sequence number N, in that language |
| GET | `/api/alerts/{id}/audio?lang=` | One alert as WAV |
| GET | `/api/health`, `/api/status` | Component status (including the available `languages`) and field status (JSON) |

`lang` is `hi` or `en`; without it, `DEFAULT_LANGUAGE` is used. A language whose voice is not installed returns 400.

When `API_TOKEN` is set, `/api/*` needs an `X-API-Token` header or a `?token=` parameter.

## Configuration

Everything lives in `.env`; see [`.env.example`](.env.example). The most useful settings:

| Variable | Default | Notes |
|---|---|---|
| `DATA_SOURCE` | `demo` | `demo` or `chain` |
| `LLM_BACKEND` / `LLM_MODEL` | `ollama` / `qwen3.5:4b-text` | `openai` works with any OpenAI-compatible API (`LLM_BASE_URL`, `LLM_API_KEY`) |
| `WHISPER_MODEL` | `models/whisper/faster-whisper-large-v3-turbo` | A local folder or a model name |
| `PIPER_VOICE` / `VOICE_GENDER` | priyamvada / `female` | Keep them consistent: Hindi verbs follow the speaker's gender |
| `TTS_DEVICE` / `TTS_GPU_MEM_MB` | `auto` / `768` | Voices on the GPU when onnxruntime-gpu works (else CPU); GPU memory cap per voice |
| `PIPER_VOICE_EN` | `models/piper/en_US-amy-medium.onnx` | English voice; English is offered only if this file exists. `ryan` is male. |
| `DEFAULT_LANGUAGE` | `hi` | Used only by API calls that name no language (older name: `STT_LANGUAGE`) |
| `SPEECH_RATE` | `1.0` | Larger is slower; farmers can also say "धीरे बोलो" (speak slower) |
| `STALE_AFTER_HOURS` | `72` | `0` disables the no-new-data alert |
| `API_TOKEN` | empty | Required whenever the server is reachable from other devices |
| `WEB_SEARCH` | `duckduckgo` | `off` = no internet, answers only from the farm data |
| `SEARCH_REGION` / `SEARCH_MAX_RESULTS` | `in-en` / `4` | DuckDuckGo region and results per search |

## Development

```bash
cd voice-assistant
.venv/Scripts/python -m ruff check . && .venv/Scripts/python -m ruff format --check .
.venv/Scripts/python -m pytest          # 187 tests, no models or GPU needed
```

The tests replace Whisper, the LLM and Piper with fakes, replace the contract with an in-memory double, and use FastAPI's `TestClient`. One test checks that the embedded view ABI still matches `../abi/CropLedger.json`. CI runs ruff and pytest in the `voice-assistant` job of `.github/workflows/ci.yml`.

```
voice-assistant/
├── server/
│   ├── main.py          FastAPI app, endpoints, background refresh
│   ├── assistant.py     one voice turn: STT → command or LLM → TTS; sessions
│   ├── stt.py           faster-whisper (CUDA DLL setup on Windows, vocabulary hint)
│   ├── llm.py           Ollama and OpenAI-compatible clients (with tool calling)
│   ├── search.py        web_search tool: DuckDuckGo search and result formatting
│   ├── safety.py        guardrails: abuse, explicit content, self-harm, dose check
│   ├── tts.py           Piper
│   ├── language.py      Hindi/English fixed phrases, English speech clean-up
│   ├── hindi.py         numbers → Hindi words, speech clean-up, oblique case
│   ├── datasource.py    CropLedger contract reader + demo data
│   ├── status.py        field status and alert rules (Hindi and English templates)
│   ├── monitor.py       latest snapshot and the alert announcement sequence
│   ├── context.py       LLM system prompt and fact sheet (Hindi and English)
│   ├── farm.py          farm profile (fields, Hindi and English names, baselines)
│   └── config.py        settings from the environment
├── web/                 index.html, app.js, style.css (no build step)
├── config/farm_profile.json
├── scripts/download_models.py
├── tests/               pytest (fakes for every model)
├── Dockerfile, docker-compose.yml, .env.example
```

## Troubleshooting

| Problem | Fix |
|---|---|
| `download_models.py` fails with "connection reset" and huggingface.co won't open | Some ISPs' DNS blocks huggingface.co. Switch your DNS to 1.1.1.1 or 8.8.8.8, or set `HF_ENDPOINT` to a mirror. Downloads resume where they stopped. |
| "माइक नहीं चल सकता" (the mic cannot work) or no mic prompt | Use Chrome or Edge on `http://localhost:8600`. From another device you need HTTPS (see above). |
| The first answer is slow (about 4 to 10 s) | The LLM is loading into VRAM. `OLLAMA_KEEP_ALIVE=30m` keeps it loaded afterwards. |
| `Could not load library cudnn…` (native Windows run) | Install `requirements-gpu.txt`. The server adds the pip CUDA DLL folders to the search path itself. |
| Out of GPU memory | Stop other GPU stacks (for example other Ollama containers). Check that `LLM_MODEL=qwen3.5:4b-text` (not `qwen3.5:4b`). If still tight, use `WHISPER_MODEL=…small`, `TTS_DEVICE=cpu` or `WHISPER_DEVICE=cpu`. |
| The voices run on the CPU (`"tts_device": "cpu"` in `/api/health`) | The CPU build of onnxruntime is installed. Run the two `onnxruntime` swap commands from "Run natively". With an NVIDIA driver older than CUDA 12.6, set `TTS_DEVICE=cpu`. |
| Very slow answers on a laptop | Plug in the charger. On battery, the GPU drops to a low power state. |
| Speech recognised wrongly | Speak after the tone, when the button turns orange, and keep background noise low. In a noisy place listening may not stop by itself: tap the button again when you finish. Crop names from `farm_profile.json` are passed to Whisper as hints. |

## Limitations

- On-chain data has only N, P and K. Moisture, temperature and pH from the simulator payload are not stored on-chain, so the assistant can't answer about them.
- The demo uses one farmer profile. Several farmers would need login and a profile per user.
- Hindi and English only. Adding another language (for example Marathi) means a Whisper language code, a Piper voice, and translations in `server/language.py`, `status.py` and `context.py`.
- The English voice has a US accent and still mispronounces some Indian words.
- Whisper's Hindi recognition is good but not perfect with strong accents or field noise. No real farmers have tested it yet.
- Answers from the internet are only as good as the search results **and** the small (4B) model's reading of them. It can misread results: in one test it found the right pages for "Who won the last cricket world cup?" but answered with the wrong team. Important information (prices, schemes) should be checked with an official source.

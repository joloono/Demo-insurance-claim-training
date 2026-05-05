# Demo Use Case: LoRA-Finetuning für FNOL→JSON-Extraktion auf der ThinkStation PGX (GB10)

**Datum:** 2026-05-05
**Projekt-Pfad:** `./lora-finetuning-demo/`
**Resultat:** Qwen2.5-7B-Instruct in 4:52 Minuten auf strukturierte Schadensmeldungs-Extraktion fine-getuned. 5/5 unbekannte Eval-Samples liefern valides JSON mit korrektem Schema.

---

## 1. Worum geht es?

**FNOL** = *First Notice of Loss*: die erste, unstrukturierte Schadensmeldung eines Versicherten. Beispiele:

> *„Ein Baum ist auf unseren Carport gefallen, Dorfstraße 9, Meppen. Dach komplett eingedrückt. Gebäude-Police 123-GEB."*

**Ziel:** Ein lokales LLM beizubringen, jede solche Meldung in dieses feste JSON-Schema zu übersetzen:

```json
{
  "schaden_kategorie": "Gebäude",
  "datum": "24.04.2026",
  "ort": "Dorfstraße 9, Meppen",
  "kurzbeschreibung": "Baum auf Carport gestürzt",
  "verletzungen_vorhanden": false,
  "policennummer": "123-GEB"
}
```

**Warum LoRA?** Ein 7B-Parameter-Modell hat ~7 GB Gewichte; alle davon zu trainieren wäre teuer. **Low-Rank Adaptation** friert die Basis ein und trainiert nur winzige Adapter-Matrizen (hier: 40 M Parameter = **0.5 %** des Modells). Adapter-Datei: 155 MB. Genug, um stilistische und format-Konventionen zu lehren, zu wenig, um Fakten umzulernen — perfekt für unseren Use-Case.

---

## 2. Hardware-Kontext und warum adaptiert werden musste

| | |
|---|---|
| Maschine | Lenovo ThinkStation PGX |
| Chip | **NVIDIA GB10** Grace Blackwell Superchip |
| Architektur | **aarch64** (ARM, kein x86_64) |
| CUDA | Driver 13.0, Toolkit 13.0 |
| Compute Capability | 12.1 (Blackwell) |
| Unified Memory | 128.5 GB (CPU + GPU geteilt) |

**Problem:** Das ursprüngliche Demo-Skript (`train.py`, `LoRA_Finetuning_Demo.ipynb`) wurde für eine x86_64 + RTX-3060/4090 + CUDA 12.1 + Python 3.10–3.12 + **Unsloth** geschrieben. Davon funktioniert auf dem GB10 **fast nichts** out-of-the-box:

| Komponente | x86 / Consumer-GPU | GB10 / aarch64 |
|---|---|---|
| `unsloth` (Triton-Kernels) | ✅ | ❌ keine ARM-Wheels, Blackwell-Kernels nicht garantiert |
| `xformers<0.0.27` | ✅ | ❌ keine ARM-Wheels, alte Versionen ohne Blackwell-Support |
| `bitsandbytes` < 0.45 | ✅ | ❌ x86-only |
| `bitsandbytes` 0.48+ | ✅ | ✅ (aarch64 + Blackwell ab 0.45) |
| PyTorch `cu121` | ✅ | ❌ x86-only Wheels; Blackwell braucht ≥ cu128 |
| PyTorch `cu130` aarch64 | ✅ | ✅ (offiziell für GB10/DGX-Spark) |

→ **Adaption nötig:** Unsloth-Stack ersetzen durch reinen HuggingFace-Stack (transformers + peft + trl + bitsandbytes 0.48+) auf PyTorch 2.9+cu130.

---

## 3. Vorbereitung — der bereits adaptierte Trainings-Stack

Die richtige Python-Umgebung war schon vor diesem Demo-Lauf am 11.04.2026 installiert:

**Pfad:** `./.venv/`
**Spec:** `./requirements.txt`

```text
torch==2.9.0+cu130          # CUDA 13, ARM64-native
transformers==4.56.1
trl==0.19.1                 # neue SFTTrainer-API (≠ alte <0.9 von Unsloth-Doku)
peft==0.17.1
accelerate==1.10.1
datasets==4.1.0
bitsandbytes==0.48.1        # aarch64 + Blackwell
```

**Bewusst nicht drin:** `unsloth`, `xformers` — die haben (noch) keine ARM/Blackwell-Wheels.

**Smoketest vor dem Lauf** (so prüfst du, ob die venv funktioniert):

```bash
python -c "
import torch
print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available())
print('device:', torch.cuda.get_device_name(0))
print('bf16:', torch.cuda.is_bf16_supported())
import bitsandbytes
a = torch.randn(8, 8, device='cuda', dtype=torch.bfloat16)
print('bnb cuda smoke test: ok')
"
```

⚠️ **Erwartete Warnung:** `Found GPU0 NVIDIA GB10 which is of cuda capability 12.1. Minimum and Maximum cuda capability supported by this version of PyTorch is (8.0) - (12.0)` — ignorierbar, Basis-Kernels funktionieren via PTX-JIT-Fallback.

---

## 4. VRAM-Management — `llama-server` muss weichen

**Problem vor dem Trainings-Start:**

```
PID 2404  llama-server (qwen3.6-35b-a3b)   65.7 GB   ← LAN-Inferenz auf Port 8013
PID 2430  whisper-server                    3.9 GB
                                          --------
                                          ~70 GB belegt → ~58 GB frei
```

7B-LoRA in 4-bit braucht ~12 GB Peak — würde gerade reinpassen, aber Headroom ist knapp und Fragmentierung kann zu OOMs führen.

**Lösung:** Service vor dem Training stoppen, danach wieder starten.

```bash
# Vorher (in einem User-Terminal mit sudo-Rechten):
sudo systemctl stop llama-qwen3.service

# Nach dem Training:
sudo systemctl start llama-qwen3.service
```

→ 92.9 GB frei während des Trainings, Peak VRAM lag bei **12.9 GB**.

---

## 5. Datensatz

**Quelle:** `testdatasets.json` (53 KB, ~50 handkuratierte Schadensmeldungs-Beispiele in Deutsch)
**Aufteilung:** `data_prep.py` macht 80/20-Split → `dataset_train.jsonl` (63 KB) + `dataset_eval.jsonl` (16 KB)

**Format:** Jede Zeile = ein JSON-Objekt mit drei-Rollen-Chat:

```json
{
  "messages": [
    {"role": "system", "content": "Du bist ein präziser Extraktions-Assistent. Antworte ausschließlich in validem JSON gemäß diesem Schema: {schaden_kategorie, datum, ort, kurzbeschreibung, verletzungen_vorhanden, policennummer}."},
    {"role": "user", "content": "Ein Unbekannter hat am 24.04.2026 mein geparktes Auto in der Goethestraße in Kiel zerkratzt!..."},
    {"role": "assistant", "content": "{\"schaden_kategorie\": \"Kfz\", \"datum\": \"24.04.2026\", ...}"}
  ]
}
```

**Lehrreich:** Die System-Rolle definiert das Schema einmal. Das Modell lernt, der system-Anweisung zu folgen — ohne sie hätte es nichts, wogegen es validieren könnte.

---

## 6. Das adaptierte Trainings-Skript

**Datei:** `train_hf.py` (Plain HF/PEFT/TRL — Original `train.py` bleibt unangetastet)
**Pfad:** `./train_hf.py`

### Wichtigste Bausteine

#### a) 4-bit Quantisierung der Basis

```python
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",         # NormalFloat-4: optimal für normalverteilte Gewichte
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,    # spart noch ~0.4 bits/param
)
model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen2.5-7B-Instruct",
    quantization_config=bnb_config,
    device_map="auto",
    torch_dtype=torch.bfloat16,
)
```

Effekt: 7.66 B fp16-Parameter (~15 GB) → ~5 GB resident. Compute weiterhin bf16 (Blackwell-nativ).

#### b) Training-Vorbereitung mit Gradient Checkpointing

```python
model.config.use_cache = False
model.gradient_checkpointing_enable()
model = prepare_model_for_kbit_training(model)
```

`prepare_model_for_kbit_training` aktiviert `requires_grad` auf den richtigen Layer-Typen (LayerNorms, Embedding-Inputs) und disabled Caching. Gradient-Checkpointing tauscht Laufzeit gegen Speicher: Activations werden nicht alle aufbewahrt, sondern bei Bedarf neu berechnet.

#### c) LoRA-Konfiguration

```python
lora_config = LoraConfig(
    r=16, lora_alpha=16, lora_dropout=0,
    bias="none", task_type="CAUSAL_LM",
    target_modules=["q_proj","k_proj","v_proj","o_proj",
                    "gate_proj","up_proj","down_proj"],
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()
# trainable params: 40,370,176 || all params: 7,655,986,688 || trainable%: 0.5273
```

`r=16` = Rang der Adapter-Matrix. Faustregel: r=8 für Stilanpassung, r=16 für Format/Schema-Lernen, r=64+ für Domain-Wissen. Targets: alle Attention- und MLP-Linearlayer von Qwen2.5 (gleiche Namen wie Llama).

#### d) Trainings-Hyperparameter

```python
sft_config = SFTConfig(
    output_dir="outputs",
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,    # effektive batch = 8
    max_steps=60,
    learning_rate=2e-4,
    bf16=True, fp16=False,
    warmup_steps=5,
    lr_scheduler_type="linear",       # linear decay nach warmup
    optim="adamw_8bit",               # bitsandbytes-AdamW, halbiert Optimizer-State
    eval_strategy="steps", eval_steps=10,
    logging_steps=1,
    dataset_text_field="text",
    max_length=2048,
    gradient_checkpointing=True,
    gradient_checkpointing_kwargs={"use_reentrant": False},
)
```

#### e) Live-Transparenz: Sample-Inferenz alle 20 Steps

Eigene Trainer-Callback (`VisualValidationCallback`), die mitten im Training kurz auf Eval-Mode schaltet, ein festes Probe-Beispiel generiert, und zurück auf Train. Du siehst live, wie das Modell lernt:

```
--- Transparency Check (Step 20) ---
Sample Output: {"datum": "25.04.2026", "ort": "Berlin", "verletzungen": false, ...

--- Transparency Check (Step 60) ---
Sample Output: {"datum": "25.04.2026", "ort": "Berlin", "verletzungen": false,
  "polizeiliche_verbindung": "12345", "fahrzeuge": [{"typ": "BMW", "gegenstand": "Baum"}]}
```

(Der Probe-Prompt enthielt absichtlich keine system-Rolle, deshalb improvisiert das Modell ein eigenes Schema — was auch ok ist, das eigentliche Schema wird in System-Prompts erzwungen.)

### Trainings-Lauf

```bash
cd lora-finetuning-demo
python -u train_hf.py > train.log 2>&1
```

---

## 7. Ergebnisse

### Training-Telemetrie

| Metrik | Wert |
|---|---|
| Wall-clock Dauer | **4:52 min** für 60 Steps × 5 Epochen |
| Throughput | 1.64 samples/s, 0.20 steps/s |
| Train-Loss | 2.81 → **0.38** |
| Eval-Loss | 1.08 → 0.73 → 0.65 → 0.62 → 0.61 → **0.62** (Plateau ab Step 50) |
| Token-Accuracy | 62 % → **91 %** |
| Peak VRAM | **12.9 GB** |
| Trainable Params | 40.4 M / 7.66 B (0.5 %) |
| Adapter-Größe | **155 MB** |

### Inferenz auf 5 ungesehenen Eval-Samples

5/5 valides JSON. Auszug:

```
FNOL:      smartwatch am 18.04.2026 in swimmingpool gefallen. nich wasserdicht. display schwarz. versicherung weiss ich nich.
EXPECTED:  {"schaden_kategorie": "Elektronik", "datum": "18.04.2026", "ort": null, ...}
GENERATED: {"schaden_kategorie": "Elektronik", "datum": "18.04.2026", "ort": "Swimmingpool",
            "kurzbeschreibung": "Smartwatch im Wasser gefallen", "verletzungen_vorhanden": false,
            "policennummer": null}
JSON valid: YES
```

Das Modell extrahiert korrekt:
- Kategorie (Elektronik / Kfz / Gebäude)
- Datum (deutsche Schreibweise konsistent)
- Verletzungs-Boolean
- Policennummer (oder `null`, wenn nicht angegeben)

`kurzbeschreibung` paraphrasiert frei — das ist erwartet, bei nur ~50 Trainings-Samples lernt das Modell die Form, aber nicht die exakte Phrasierung.

---

## 8. Inferenz-Skript

**Datei:** `inference_hf.py`
**Pfad:** `./inference_hf.py`

```bash
python inference_hf.py 5    # 5 zufällige Samples
```

Funktion:
1. Lädt Qwen2.5-7B-Instruct in 4-bit
2. Lädt LoRA-Adapter aus `./lora_model` mittels `PeftModel.from_pretrained(...)`
3. Wählt N zufällige Eval-Beispiele
4. Für jedes: schickt **system + user**, generiert greedy, vergleicht mit `assistant`
5. Validiert mit `json.loads()`

⚠️ **Lehrreicher Bug** (im ersten Versuch passiert): nur `messages[0]` (system-prompt) als Input geschickt → das Modell generierte deterministisch denselben Müll. Fix: `messages[:-1]` (system + user) als Prompt, `messages[-1]` als Erwartung.

---

## 9. Datei-Inventar des Demo-Ordners

```
lora-finetuning-demo/
├── README.md                  ← ★ aktualisiert: erklärt den GB10-Pfad
├── demo use case.md           ← dieses Dokument
│
├── data_prep.py               ← 80/20-Split testdatasets.json → train/eval jsonl (stdlib, läuft überall)
├── testdatasets.json          ← 53 KB Roh-Daten
├── dataset_train.jsonl        ← 63 KB Trainings-Set
├── dataset_eval.jsonl         ← 16 KB Eval-Set
│
│   --- GB10/aarch64 Working Path (HuggingFace stack) ---
├── train_hf.py                ← ★ Training (transformers + peft + trl)
├── inference_hf.py            ← ★ Probe N Eval-Samples
├── compare_hf.py              ← ★ Before/After: base vs LoRA-tuned auf gleichem Prompt
├── validate_hf.py             ← ★ volle Eval-Metriken (JSON-Validität, Feld-Accuracy)
├── export_gguf_hf.py          ← ★ Adapter → GGUF via llama.cpp's convert_lora_to_gguf.py
├── train.log                  ← stdout des letzten Trainings-Laufs
├── inference.log              ← stdout des letzten Inferenz-Laufs
│
│   --- Reference / Upstream (Unsloth, x86_64 + RTX) ---
├── train.py                   ← Original Unsloth-Trainings-Skript
├── inference.py               ← Original Unsloth-Inferenz
├── compare.py, validate.py    ← Original Unsloth-Tools
├── export_gguf.py             ← Original Unsloth-GGUF-Export
├── LoRA_Finetuning_Demo.ipynb ← Original Tutorial-Notebook
│
│   --- Generated Artefakte (nach erfolgreichem Training) ---
├── lora_model/                ← trainierter LoRA-Adapter (155 MB)
│   ├── adapter_config.json
│   ├── adapter_model.safetensors
│   ├── chat_template.jinja
│   ├── tokenizer.json, tokenizer_config.json, ...
└── outputs/                   ← Trainer-State pro Checkpoint
    └── checkpoint-60/         ← letzter Checkpoint (für resume)
```

★ = neu/aktualisiert in dieser Adaption. Die Unsloth-Originale bleiben unverändert
als Referenz für x86_64-Maschinen.

---

## 10. Reproduktion

Voraussetzungen: alles in Abschnitt 3 ist installiert, du bist im Demo-Ordner.

```bash
# 1) Service stoppen, der VRAM blockiert
sudo systemctl stop llama-qwen3.service

# 2) Daten vorbereiten (überspringen, wenn dataset_*.jsonl schon existieren)
python data_prep.py

# 3) Training (~5 min)
python -u train_hf.py | tee train.log

# 4) Live-Test mit 5 ungesehenen Samples
python inference_hf.py 5

# 5) Optional: volle Eval-Metriken (JSON-Validität + Feld-Accuracy auf allen ~10 Eval-Samples)
python validate_hf.py

# 6) Optional: Before/After-Vergleich auf einem festen Prompt
python compare_hf.py

# 7) Optional: LoRA → GGUF für llama.cpp / llama-server
python export_gguf_hf.py

# 8) Service zurück
sudo systemctl start llama-qwen3.service
```

---

## 11. Was du daraus mitnimmst

1. **Hardware-Mismatch ist der häufigste „Black-Box-Fehler" beim ML-Setup.** GB10 ist Bleeding-Edge-Hardware; jedes „pip install und los"-Tutorial aus dem Internet ist verdächtig. Immer prüfen: Compute Capability, Architektur (x86 vs aarch64), CUDA-Version, Python-Version, Wheel-Verfügbarkeit.

2. **Unsloth ist eine Optimierungsschicht, kein Pflicht-Stack.** Reines `transformers + peft + trl` macht das Gleiche, ist langsamer, aber portabler. Auf der GB10 ist „langsamer" ohnehin kein Problem — 5 min für 60 Steps.

3. **LoRA ist effizient.** 0.5 % der Parameter, 155 MB Adapter, 5 Epochen → 91 % Token-Accuracy. Der Adapter ist klein genug, um per Git oder Slack rumzuschicken; die Basis-Gewichte bleiben unverändert und können von vielen Adaptern wiederverwendet werden.

4. **Live-Inferenz im Training ist Gold wert.** Der Callback alle 20 Steps macht den Lernfortschritt anschaulich — Loss-Zahlen sind abstrakt, aber ein JSON, das von Halluzination zu valider Struktur „aufklart", überzeugt jeden Stakeholder.

5. **Train-Eval-Gap aufpassen.** Hier: 0.38 vs 0.62 → leichtes Overfit nach 5 Epochen auf nur ~50 Samples. Mit mehr Daten oder weniger Epochen würde sich das schließen. `load_best_model_at_end=True` würde automatisch den besten Eval-Checkpoint behalten.

6. **VRAM-Buchhaltung auf Unified Memory ist tricky.** `torch.cuda.mem_get_info()` zeigt nicht den ganzen Pool. Auf der GB10 immer auch `nvidia-smi --query-compute-apps=...` und `free -h` für die volle Wahrheit nutzen.

---

## 12. Nächste sinnvolle Schritte

- **Mehr Daten:** Ziel sind 300–500 Samples für robustere `kurzbeschreibung`-Phrasen.
- **Strenge JSON-Validierung im Trainings-Loss:** mit `completion_only_loss=True` in `SFTConfig` lernt das Modell nur die assistant-Tokens, nicht den Prompt.
- **GGUF-Export:** `export_gguf_hf.py` ruft `convert_lora_to_gguf.py` aus llama.cpp auf und produziert `lora_model.gguf`, das mit `llama-server --lora ...` zur Basis-GGUF aufgesetzt werden kann.
- **Adapter-Merge:** `model.merge_and_unload()` verschmilzt LoRA in die Basis-Gewichte → standalone-Modell, das ohne PEFT geladen werden kann.
- **Schedule:** Trainings-Run als systemd-Timer einplanen, der den `llama-qwen3.service` automatisch stoppt/startet (analog zu `wifi-watchdog.timer`).

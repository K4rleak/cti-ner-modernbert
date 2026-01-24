from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import pipeline, AutoTokenizer, AutoModelForTokenClassification
import torch
import torch._dynamo

# --- FIX PRO WINDOWS (Stejný jako v app.py) ---
torch._dynamo.config.suppress_errors = True

# Inicializace aplikace
app = FastAPI(title="CTI NER API", description="API pro SecureModernBERT")

# --- DATOVÝ MODEL ---
class AnalysisRequest(BaseModel):
    text: str

# --- GLOBÁLNÍ PROMĚNNÉ ---
nlp_pipeline = None

# --- FUNKCE (Zkopírované z vaší app.py) ---
def load_model():
    print("Načítám model do paměti...")
    device = 0 if torch.cuda.is_available() else -1
    model_name = "attack-vector/SecureModernBERT-NER"
    
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForTokenClassification.from_pretrained(model_name)

    return pipeline(
        "ner", 
        model=model,
        tokenizer=tokenizer,
        aggregation_strategy="simple",
        device=device
    )

def analyze_long_text_batched(pipeline, text, chunk_size=4000, batch_size=8):
    chunks = []
    offsets = []
    for i in range(0, len(text), chunk_size):
        chunk = text[i : i + chunk_size]
        if not chunk.strip(): continue
        chunks.append(chunk)
        offsets.append(i)

    results = []
    # Batch processing
    for i, batch_results in enumerate(pipeline(chunks, batch_size=batch_size)):
        current_offset = offsets[i]
        for entity in batch_results:
            entity['start'] += current_offset
            entity['end'] += current_offset
            results.append(entity)
    return results

def merge_close_entities(results, original_text, max_char_distance=2):
    if not results: return []
    merged = []
    current = results[0].copy()

    for next_entity in results[1:]:
        gap_start = current['end']
        gap_end = next_entity['start']
        if gap_start > gap_end: gap_start = gap_end
        
        gap_text = original_text[gap_start:gap_end]
        
        if (current['entity_group'] == next_entity['entity_group'] and 
            len(gap_text) <= max_char_distance and 
            "." not in gap_text):
            
            current['end'] = next_entity['end']
            current['score'] = float(max(current['score'], next_entity['score']))
        else:
            merged.append(current)
            current = next_entity.copy()

    merged.append(current)
    return merged

# --- STARTUP EVENT (Načte model při startu API) ---
@app.on_event("startup")
async def startup_event():
    global nlp_pipeline
    nlp_pipeline = load_model()
    print("✅ Model připraven k použití na API.")

# --- ENDPOINTY ---

@app.get("/")
def read_root():
    return {"status": "running", "model": "SecureModernBERT"}

@app.post("/analyze")
def analyze_text(request: AnalysisRequest):
    """
    Hlavní endpoint. Pošli JSON {"text": "..."} a dostaneš entity.
    """
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty")
    
    try:
        # 1. Analýza
        raw_results = analyze_long_text_batched(nlp_pipeline, request.text, batch_size=8)
        
        # 2. Slepování
        results = merge_close_entities(raw_results, request.text)
        
        # 3. Formátování výstupu (JSON friendly)
        clean_results = []
        for res in results:
            clean_results.append({
                "entity": request.text[res['start']:res['end']].strip(" .,;:)('\""),
                "type": res['entity_group'],
                "confidence": float(res['score']),
                "start": int(res['start']),
                "end": int(res['end'])
            })
            
        return {"entities": clean_results, "count": len(clean_results)}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
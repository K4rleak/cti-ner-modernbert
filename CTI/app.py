import streamlit as st
from transformers import pipeline, AutoTokenizer, AutoModelForTokenClassification
import torch
import pypdf
import pandas as pd
import torch._dynamo
import re

# --- VIZUALIZACE ---
from streamlit_agraph import agraph, Node, Edge, Config

# --- GLIREL IMPORT ---
from glirel import GLiREL

# Potlačení chyb pro Windows
torch._dynamo.config.suppress_errors = True

st.set_page_config(page_title="CTI Intelligence Suite", page_icon="🛡️", layout="wide")

# ==========================================
# 1. NAČÍTÁNÍ MODELŮ
# ==========================================

@st.cache_resource
def load_ner_model():
    """ Načte SecureModernBERT pro entity. """
    device = 0 if torch.cuda.is_available() else -1
    model_name = "attack-vector/SecureModernBERT-NER"
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForTokenClassification.from_pretrained(model_name)
        pipe = pipeline("ner", model=model, tokenizer=tokenizer, aggregation_strategy="simple", device=device)
        return pipe
    except Exception as e:
        st.error(f"Failed to load NER model: {e}")
        return None

@st.cache_resource
def load_glirel_model():
    """ Načte GLiREL pro vztahy. """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        model = GLiREL.from_pretrained("jackboyla/glirel-large-v0")
        model.to(device)
        model.eval()
        return model
    except Exception as e:
        st.error(f"Nepodařilo se stáhnout model GLiREL: {e}")
        return None

# ==========================================
# 2. LOGIKA ZPRACOVÁNÍ TEXTU
# ==========================================

def extract_text_from_pdf(uploaded_file):
    try:
        pdf_reader = pypdf.PdfReader(uploaded_file)
        text = ""
        for page in pdf_reader.pages:
            t = page.extract_text()
            if t: text += t + "\n\n"
        return text
    except Exception as e:
        st.error(f"Error reading PDF: {e}")
        return ""

def analyze_ner_batched(pipeline, text, batch_size=8):
    """
    Projde CELÝ text po kusech (nezkracuje ho), aby našel všechny entity.
    """
    chunk_size = 4000
    results = []
    
    for i in range(0, len(text), chunk_size):
        chunk = text[i : i + chunk_size]
        if not chunk.strip(): continue
        
        # Analýza kusu
        chunk_results = pipeline(chunk)
        
        # Posun indexů
        for entity in chunk_results:
            entity['start'] += i
            entity['end'] += i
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
            "." not in gap_text and "," not in gap_text):
            current['end'] = next_entity['end']
            current['score'] = max(current['score'], next_entity['score'])
        else:
            merged.append(current)
            current = next_entity.copy()
    merged.append(current)
    return merged

# ==========================================
# 3. FILTRACE VĚT (SMART FILTER)
# ==========================================

def filter_text_smartly(text, ner_results):
    """
    Vezme celý text a výsledky NERu.
    Vrátí pouze ty věty, které obsahují alespoň jednu entitu.
    """
    sentence_spans = []
    for match in re.finditer(r'[^.!?]+[.!?]', text):
        sentence_spans.append((match.start(), match.end(), match.group()))
    
    if not sentence_spans and text:
        sentence_spans.append((0, len(text), text))

    relevant_sentences = []
    
    for s_start, s_end, s_text in sentence_spans:
        has_entity = False
        for ent in ner_results:
            if ent['start'] >= s_start and ent['end'] <= s_end:
                has_entity = True
                break
        
        if has_entity:
            relevant_sentences.append(s_text.strip())

    clean_text = " ".join(relevant_sentences)
    # ZDE JSEM ODSTRANIL LIMIT [:3000], PROTOŽE SLIDING WINDOW ZVLÁDNE VŠE
    return clean_text 

# ==========================================
# 4. GLIREL LOGIKA (SLIDING WINDOW FIX)
# ==========================================

def align_and_predict_relations(glirel_model, text, ner_results, threshold=0.4):
    if not glirel_model or not text.strip(): return []
    
    tokens = text.split()
    token_spans = []
    curr = 0
    for t in tokens:
        start = text.find(t, curr)
        if start == -1: start = curr
        end = start + len(t)
        token_spans.append((start, end))
        curr = end

    global_ner_map = []
    for ent in ner_results:
        c_start, c_end = ent['start'], ent['end']
        full_name = text[c_start:c_end].strip()
        t_start, t_end = -1, -1
        for i, (ts, te) in enumerate(token_spans):
            if ts >= c_start and t_start == -1: t_start = i
            if te <= c_end: t_end = i
        
        if t_start != -1 and t_end >= t_start:
            global_ner_map.append({
                "t_start": t_start, "t_end": t_end,
                "label": ent['entity_group'], "text": full_name
            })

    # === DEFINICE PRAVIDEL (BUSINESS LOGIC) ===
    # Tady říkáme, jaké typy entit (NER tagy) mohou být ZDROJEM (Source) pro daný vztah.
    # Pokud model najde vztah, který toto porušuje, zahodíme ho.
    # Uprav si tagy ('ACTOR', 'MALWARE'...) podle toho, co přesně vrací tvůj NER model.
    LOGIC_RULES = {
        "targets":          ["ACTOR", "MALWARE", "TOOL"],  # Sektor nemůže útočit
        "uses":             ["ACTOR", "MALWARE"],          # Lokace nemůže nic používat
        "communicates_with":["IP", "URL", "DOMAIN", "MALWARE", "ACTOR"],
        "located_at":       ["MALWARE", "FILE", "ACTOR"],  # Kde co leží
        "attributed_to":    ["MALWARE", "TOOL", "CAMPAIGN"], # Co připisujeme komu
        "drops":            ["MALWARE", "ACTOR"],
    }

    WINDOW_SIZE = 250
    OVERLAP = 50
    
    all_found_relations = [] 
    labels = list(LOGIC_RULES.keys()) + ["resolves_to", "variant_of"] # Zbytek bez pravidel

    num_tokens = len(tokens)
    
    for i in range(0, num_tokens, WINDOW_SIZE - OVERLAP):
        window_start = i
        window_end = min(i + WINDOW_SIZE, num_tokens)
        window_tokens = tokens[window_start:window_end]
        if not window_tokens: break

        local_ner = []
        local_idx_to_text = {}
        local_idx_to_label = {} # Nové: Mapování indexu na Typ entity (ACTOR, IP...)

        for ent in global_ner_map:
            if ent["t_start"] >= window_start and ent["t_end"] < window_end:
                local_start = ent["t_start"] - window_start
                local_end = ent["t_end"] - window_start
                local_ner.append([local_start, local_end, ent["label"], ent["text"]])
                
                for tok_idx in range(local_start, local_end + 1):
                    local_idx_to_text[tok_idx] = ent["text"]
                    local_idx_to_label[tok_idx] = ent["label"] # Uložíme si typ

        if not local_ner: continue

        try:
            relations = glirel_model.predict_relations(
                window_tokens, labels, threshold=threshold, ner=local_ner, top_k=3
            )
        except Exception:
            continue

        for rel in relations:
            head_idx = rel['head_pos'][0]
            tail_idx = rel['tail_pos'][0]
            
            head_text = local_idx_to_text.get(head_idx)
            tail_text = local_idx_to_text.get(tail_idx)
            
            # Získáme typy (NER labely) pro kontrolu pravidel
            head_type = local_idx_to_label.get(head_idx, "UNKNOWN")
            tail_type = local_idx_to_label.get(tail_idx, "UNKNOWN")
            relation_name = rel['label']

            # === APLIKACE PRAVIDEL (LOGIC CHECK) ===
            # Pokud máme pravidlo pro tento vztah a typ zdroje v něm NENÍ, přeskočíme to.
            if relation_name in LOGIC_RULES:
                allowed_sources = LOGIC_RULES[relation_name]
                # Kontrola: Je typ zdroje (např. SECTOR) v povoleném seznamu pro 'targets'?
                # Pokud head_type je SECTOR a allowed je [ACTOR, MALWARE], tak to zahodíme.
                is_valid = False
                for allowed in allowed_sources:
                    if allowed in head_type: # Používáme 'in' pro částečnou shodu
                        is_valid = True
                        break
                
                if not is_valid:
                    continue # SKIP - Toto je nelogický vztah

            # Čištění textu
            def clean(val):
                if isinstance(val, list): val = " ".join([str(x) for x in val])
                s = str(val).strip()
                return None if s in ["", "[]", "None", "Unknown"] else s

            head = clean(head_text)
            tail = clean(tail_text)

            if head and tail and head != tail:
                all_found_relations.append({
                    "source": head, 
                    "target": tail, 
                    "relation": relation_name, 
                    "confidence": rel['score']
                })

    return all_found_relations

# ==========================================
# 5. UI APLIKACE
# ==========================================

with st.sidebar:
    st.title("🧭 Navigation")
    page = st.radio("Go to:", ["Analyzer", "Visualizations"])
    st.markdown("---")
    
    if page == "Analyzer":
        st.subheader("⚙️ Settings")
        confidence_threshold = st.slider(
            "Relation Confidence (%)", min_value=0, max_value=100, value=50, 
            help="Zobrazí jen vztahy, kde si je model jistý na více než X %."
        )

if page == "Analyzer":
    st.title("CTI Analyzer")
    
    with st.spinner("Loading models..."):
        ner_pipe = load_ner_model()

    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.subheader("📂 Input")
        uploaded_file = st.file_uploader("Upload PDF Report", type=["pdf"])
        
    with col2:
        default_text = r"""Lazarus Group, often linked to the North Korean government, has been observed targeting the financial sector and cryptocurrency exchanges in Japan. The threat actor uses AppleJeus malware to infiltrate networks. The malware was found located at C:\Windows\Temp\update.exe. Security researchers attributed this campaign to Hidden Cobra. In a recent incident, Lazarus Group also targeted Sony Pictures."""        
        if uploaded_file:
            with st.spinner("Reading PDF..."):
                txt = extract_text_from_pdf(uploaded_file)
                st.info(f"Loaded {len(txt)} characters from PDF.")
                st.text_area("Preview", value=txt[:500] + "...", height=150, disabled=True)
        else:
            txt = st.text_area("Or Paste Text Here", value=default_text, height=150)

    st.divider()
    if st.button("Analyze", type="primary"):
        if not txt.strip():
            st.warning("Please enter some text or upload a PDF.")
        else:
            with st.status("Running analysis...") as status:
                
                # 1. NER
                status.write("1. Scanning full document for Entities...")
                full_raw_ents = analyze_ner_batched(ner_pipe, txt)
                
                # 2. FILTRACE
                status.write("2. Selecting key sentences...")
                optimized_text = filter_text_smartly(txt, full_raw_ents)
                if not optimized_text: optimized_text = txt[:2000]
                
                st.info(f"Text optimized from {len(txt)} to {len(optimized_text)} chars.")

                # 3. RE-ALIGNMENT
                status.write("3. Re-aligning entities...")
                final_raw_ents = analyze_ner_batched(ner_pipe, optimized_text)
                final_ents = merge_close_entities(final_raw_ents, optimized_text)
                
                # 4. GLIREL
                status.write("4. Extracting Relations...")
                glirel = load_glirel_model()
                threshold_float = confidence_threshold / 100.0
                rels = align_and_predict_relations(glirel, optimized_text, final_ents, threshold=threshold_float)
                
                status.update(label="Done!", state="complete")

            # Uložení výsledků
            df_ents = pd.DataFrame([{
                "Entity": optimized_text[e['start']:e['end']], 
                "Type": e['entity_group'], 
                "Confidence": e['score']
            } for e in final_ents])
            
            ner_json = df_ents.to_json(orient="records", indent=4)

            # Tabulka vztahů + ODSTRANĚNÍ DUPLICIT (které vznikly Sliding Window)
            df_rels = pd.DataFrame(rels)
            if not df_rels.empty:
                # 1. Seřadíme podle confidence (nejvyšší nahoře)
                df_rels = df_rels.sort_values(by="confidence", ascending=False)
                
                # 2. Logika pro odstranění obousměrných duplicit
                # (Pokud máme A->B i B->A se stejným vztahem, necháme jen toho silnějšího)
                seen_pairs = set()
                indices_to_keep = []
                
                for idx, row in df_rels.iterrows():
                    src = row['source']
                    tgt = row['target']
                    rel = row['relation']
                    
                    # Vytvoříme klíč, který ignoruje směr (setříděná dvojice)
                    # Takže (Lazarus, Finance) je stejný klíč jako (Finance, Lazarus)
                    pair_key = (frozenset({src, tgt}), rel)
                    
                    if pair_key not in seen_pairs:
                        seen_pairs.add(pair_key)
                        indices_to_keep.append(idx)
                
                # Vyfiltrujeme dataframe
                df_rels = df_rels.loc[indices_to_keep]

            st.session_state['data'] = df_ents
            st.session_state['rels'] = df_rels

            c1, c2 = st.columns(2)
            with c1:
                st.subheader(f"Entities ({len(df_ents)})")
                st.dataframe(df_ents, use_container_width=True)
                
                st.download_button(
                    label="📥 Download NER JSON",
                    data=ner_json,
                    file_name="ner_entities.json",
                    mime="application/json"
                )
                
            with c2:
                st.subheader(f"Relations ({len(df_rels)})")
                st.dataframe(st.session_state['rels'], use_container_width=True)

elif page == "Visualizations":
    st.title("Knowledge Graph")
    if 'data' in st.session_state and not st.session_state['data'].empty:
        nodes, edges = [], []
        added = set()
        
        type_colors = {"MALWARE": "#ff4b4b", "ACTOR": "#ffa421", "TOOL": "#1c83e1", "IP": "#21c354"}
        
        for _, row in st.session_state['data'].iterrows():
            ent = row['Entity']
            if ent not in added:
                color = type_colors.get(row['Type'], "#888")
                nodes.append(Node(id=ent, label=ent, size=20, color=color))
                added.add(ent)
        
        if 'rels' in st.session_state and not st.session_state['rels'].empty:
            for _, row in st.session_state['rels'].iterrows():
                src, tgt = row['source'], row['target']
                
                # Přidání uzlů, pokud ještě nejsou (např. pokud je našel GLiREL ale ne NER)
                if src not in added:
                    nodes.append(Node(id=src, label=src, size=20, color="#888"))
                    added.add(src)
                if tgt not in added:
                    nodes.append(Node(id=tgt, label=tgt, size=20, color="#888"))
                    added.add(tgt)
                    
                edges.append(Edge(
                    source=src, target=tgt, label=row['relation'], 
                    color="red", arrows="to"
                ))

        config = Config(width="100%", height=600, directed=True, physics=True)
        agraph(nodes=nodes, edges=edges, config=config)
    else:
        st.warning("No data found. Please run analysis first.")
import streamlit as st
from transformers import pipeline
import torch
import pypdf  # Knihovna pro práci s PDF

# Nastavení stránky
st.set_page_config(page_title="CTI NER Analyzer", page_icon="🛡️", layout="wide")

st.title("🛡️ CTI NER Analyzesr")
st.markdown("Detekce entit v textu pomocí modelu **attack-vector/SecureModernBERT-NER**.")

# --- Funkce ---

@st.cache_resource
def load_model():
    # Detekce zařízení (CPU/GPU)
    device = 0 if torch.cuda.is_available() else -1
    
    # Načtení pipeline s opravou trhání slov (aggregation_strategy="max")
    pipe = pipeline(
        "ner", 
        model="attack-vector/SecureModernBERT-NER", 
        aggregation_strategy="average",  # Slepí kousky slov dohromady
        device=device
    )
    return pipe

def extract_text_from_pdf(uploaded_file):
    """Vytáhne text z nahraného PDF souboru."""
    try:
        pdf_reader = pypdf.PdfReader(uploaded_file)
        text = ""
        # Iterace přes stránky
        for page in pdf_reader.pages:
            extracted = page.extract_text()
            if extracted:
                text += extracted + "\n\n"
        return text
    except Exception as e:
        st.error(f"Chyba při čtení PDF: {e}")
        return ""

# --- Načtení modelu ---
with st.spinner('Načítám SecureModernBERT model...'):
    try:
        nlp_pipeline = load_model()
    except Exception as e:
        st.error(f"Chyba při načítání modelu: {e}")
        st.stop()

# --- Uživatelské rozhraní (UI) ---

col1, col2 = st.columns([1, 2])

with col1:
    st.subheader("📂 Vstup dat")
    
    # 1. Možnost nahrát PDF
    uploaded_file = st.file_uploader("Nahrajte CTI report (PDF)", type=["pdf"])
    
    # 2. Textové pole (prioritu má PDF, pokud je nahrané)
    manual_text = st.text_area(
        "Nebo vložte text ručně:",
        height=300,
        placeholder="Např.: The APT28 group used XAgent malware...",
        disabled=(uploaded_file is not None) # Zablokuje pole, pokud je nahráno PDF
    )

    # Rozhodovací logika: Co budeme analyzovat?
    text_to_analyze = ""
    if uploaded_file is not None:
        with st.spinner("Extrahuje se text z PDF..."):
            text_to_analyze = extract_text_from_pdf(uploaded_file)
            if text_to_analyze:
                st.success(f"PDF načteno: {len(text_to_analyze)} znaků.")
            else:
                st.warning("Nepodařilo se extrahovat text z PDF (může být naskenované jako obrázek).")
    else:
        text_to_analyze = manual_text

    analyze_button = st.button("Analyzovat text", type="primary")

# --- Analýza ---

with col2:
    if analyze_button:
        if not text_to_analyze.strip():
            st.warning("Prosím vložte text nebo nahrajte PDF.")
        else:
            # Upozornění na délku textu (ModernBERT zvládne hodně, ale na CPU to trvá)
            if len(text_to_analyze) > 10000:
                st.info("⚠️ Text je dlouhý, analýza může chvíli trvat.")

            with st.spinner("Probíhá NER analýza..."):
                # Analýza textu
                # Poznámka: Pokud je text extrémně dlouhý, pipeline si ho sama rozdělí
                results = nlp_pipeline(text_to_analyze)
                
                if not results:
                    st.info("Nebyly nalezeny žádné entity.")
                else:
                    st.subheader("📝 Výsledky")
                    
                    # 1. Vizualizace (Annotated Text style)
                    # Zobrazíme jen prvních 2000 znaků pro náhled, pokud je text obří
                    display_limit = 5000
                    
                    # Příprava HTML pro vizualizaci
                    # (Zjednodušená verze pro Streamlit)
                    entities_display = []
                    last_idx = 0
                    
                    # Filtrujeme entity, které jsou mimo limit zobrazení
                    visible_results = [r for r in results if r['end'] < display_limit]
                    
                    html_string = "<div style='line-height: 2.0; font-family: sans-serif;'>"
                    
                    for entity in visible_results:
                        start = entity['start']
                        end = entity['end']
                        label = entity['entity_group']
                        word = text_to_analyze[start:end]
                        
                        # Text před entitou
                        html_string += text_to_analyze[last_idx:start].replace("\n", "<br>")
                        
                        # Barvičky
                        color_map = {
                            "MALWARE": "#ff4b4b",
                            "ACTOR": "#ffa421",
                            "TOOL": "#1c83e1",
                            "MITRE-TACTIC": "#800080", # Fialová
                            "INDICATOR": "#21c354"
                        }
                        color = color_map.get(label, "#6c757d")
                        
                        # Tag
                        html_string += f"<mark style='background-color: {color}; color: white; border-radius: 4px; padding: 2px 4px;'>{word} <sub style='font-size: 0.6em'>{label}</sub></mark>"
                        
                        last_idx = end
                    
                    # Zbytek textu do limitu
                    html_string += text_to_analyze[last_idx:display_limit].replace("\n", "<br>")
                    if len(text_to_analyze) > display_limit:
                        html_string += "<br><br><i>... (zbytek textu skryt pro přehlednost) ...</i>"
                    
                    html_string += "</div>"
                    st.markdown(html_string, unsafe_allow_html=True)

                    st.divider()

                    # 2. Tabulka (unikátní entity)
                    st.subheader("📊 Přehled nalezených entit")
                    
                    # Dedup a formátování
                    unique_entities = {}
                    for res in results:
                        key = (res['word'], res['entity_group'])
                        if key not in unique_entities:
                            unique_entities[key] = res['score']
                        else:
                            # Necháme si vyšší skóre
                            unique_entities[key] = max(unique_entities[key], res['score'])
                            
                    table_data = [
                        {"Entity": k[0], "Type": k[1], "Confidence": f"{v:.2%}"}
                        for k, v in unique_entities.items()
                    ]
                    # Seřadit podle typu
                    table_data = sorted(table_data, key=lambda x: x['Type'])
                    
                    st.dataframe(table_data, use_container_width=True)
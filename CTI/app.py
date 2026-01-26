import streamlit as st
from transformers import pipeline, AutoTokenizer, AutoModelForTokenClassification
import torch
import pypdf
import os
import pandas as pd
import json
import requests
from tqdm import tqdm

# --- IMPORTY PRO VIZUALIZACI ---
import plotly.express as px
import plotly.graph_objects as go

# --- FIX PRO WINDOWS A MODERNBERT ---
import torch._dynamo
torch._dynamo.config.suppress_errors = True

st.set_page_config(
    page_title="CTI Intelligence Suite", 
    page_icon="🛡️", 
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# 1. GLOBAL FUNCTIONS (Cached & Utilities)
# ==========================================

@st.cache_resource
def load_model():
    device = 0 if torch.cuda.is_available() else -1
    model_name = "attack-vector/SecureModernBERT-NER"
    
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForTokenClassification.from_pretrained(model_name)

    pipe = pipeline(
        "ner", 
        model=model,
        tokenizer=tokenizer,
        aggregation_strategy="simple",
        device=device
    )
    return pipe

def extract_text_from_pdf(uploaded_file):
    try:
        pdf_reader = pypdf.PdfReader(uploaded_file)
        text = ""
        for page in pdf_reader.pages:
            extracted = page.extract_text()
            if extracted: text += extracted + "\n\n"
        return text
    except Exception as e:
        st.error(f"Error reading PDF: {e}")
        return ""

def analyze_long_text_batched(pipeline, text, chunk_size=4000, batch_size=8):
    chunks = []
    offsets = []
    
    for i in range(0, len(text), chunk_size):
        chunk = text[i : i + chunk_size]
        if not chunk.strip(): continue
        chunks.append(chunk)
        offsets.append(i)

    results = []
    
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
            "." not in gap_text and
            "," not in gap_text):
            
            current['end'] = next_entity['end']
            current['score'] = float(max(current['score'], next_entity['score']))
        else:
            merged.append(current)
            current = next_entity.copy()

    merged.append(current)
    return merged

# ==========================================
# 2. NAVIGATION SIDEBAR
# ==========================================

with st.sidebar:
    st.title("🧭 Navigation")
    page_selection = st.radio("Go to:", ["CTI Analyzer", "Visualizations"])
    st.markdown("---")

# ==========================================
# 3. PAGE 1: CTI ANALYZER
# ==========================================

if page_selection == "CTI Analyzer":
    
    with st.sidebar:
        st.subheader("⚙️ Analyzer Configuration")
        api_status = st.empty()
        try:
            r = requests.get("http://localhost:8000/")
            if r.status_code == 200:
                api_status.success("🟢 API System: Online")
                st.caption(f"Model: {r.json().get('model')}")
        except:
            api_status.error("🔴 API System: Offline")

        confidence_threshold = st.slider("Minimum Confidence (%)", 0, 100, 50)
        st.info("ℹ️ Model sensitivity setting for entity detection.")

    st.title("CTI Threat Intelligence Platform")
    st.markdown(f"""
    **Version:** 1.0 | **Engine:** SecureModernBERT
    """)
    st.divider()

    with st.spinner('Loading model...'):
        try:
            nlp_pipeline = load_model()
        except Exception as e:
            st.error(f"Error: {e}")
            st.stop()

    col1, col2 = st.columns([1, 2])

    with col1:
        st.subheader("📂 Data Input")
        uploaded_file = st.file_uploader("Upload PDF", type=["pdf"])
        manual_text = st.text_area("Paste text:", height=300, disabled=(uploaded_file is not None))

        text_to_analyze = ""
        if uploaded_file:
            with st.spinner("Reading PDF..."):
                text_to_analyze = extract_text_from_pdf(uploaded_file)
                if text_to_analyze: st.success(f"PDF loaded: {len(text_to_analyze)} characters.")
        else:
            text_to_analyze = manual_text

        analyze_button = st.button("Analyze", type="primary")

        if torch.cuda.is_available():
            st.caption(f"🚀 GPU Acceleration Active: {torch.cuda.get_device_name(0)}")

    with col2:
        if analyze_button and text_to_analyze.strip():
            progress_bar = st.progress(0, text="Starting analysis...")
            
            try:
                progress_bar.progress(20, text="Running AI model (Batch Processing)...")
                raw_results = analyze_long_text_batched(nlp_pipeline, text_to_analyze, batch_size=8)
                
                progress_bar.progress(80, text="Cleaning results...")
                results = merge_close_entities(raw_results, text_to_analyze)
                
                progress_bar.progress(100, text="Done!")
                progress_bar.empty()

                if not results:
                    st.info("No entities found.")
                else:
                    st.subheader("📝 Results")

                    # --- PREPARE DATA ---
                    unique_entities = {}
                    full_export_data = [] 

                    for res in results:
                        raw_word = text_to_analyze[res['start']:res['end']]
                        clean_word = raw_word.strip(" .,;:)('\"")
                        if len(clean_word) < 2: continue
                        
                        score_float = float(res['score'])

                        key = (clean_word, res['entity_group'])
                        if key not in unique_entities:
                            unique_entities[key] = score_float
                        else:
                            unique_entities[key] = max(unique_entities[key], score_float)
                        
                        full_export_data.append({
                            "Entity": clean_word,
                            "Type": res['entity_group'],
                            "Confidence": score_float
                        })

                    table_data = [
                        {"Entity": k[0], "Type": k[1], "Confidence": v}
                        for k, v in unique_entities.items()
                    ]
                    df_unique = pd.DataFrame(table_data).sort_values(by=["Type", "Entity"])
                    
                    # --- SAVE TO SESSION STATE FOR PAGE 2 ---
                    st.session_state['cti_data'] = df_unique
                    st.session_state['analysis_done'] = True
                    st.toast("Analysis saved! Go to 'Visualizations' tab.", icon="📊")

                    # --- VISUALIZATION (PREVIEW) ---
                    display_limit = 5000
                    st.caption(f"🎨 Colored text preview (first {display_limit} characters):")
                    
                    visible_results = [r for r in results if r['end'] < display_limit]
                    html_string = "<div style='line-height: 2.0; font-family: sans-serif;'>"
                    last_idx = 0
                    
                    for entity in visible_results:
                        start = entity['start']
                        end = entity['end']
                        label = entity['entity_group']
                        word = text_to_analyze[start:end]
                        
                        html_string += text_to_analyze[last_idx:start].replace("\n", "<br>")
                        
                        color_map = {
                            "MALWARE": "#ff4b4b", "ACTOR": "#ffa421", "THREAT-ACTOR": "#ffa421",
                            "TOOL": "#1c83e1", "MITRE-TACTIC": "#800080", "INDICATOR": "#21c354",
                            "FILEPATH": "#6c757d", "DOMAIN": "#21c354", "IP": "#21c354"
                        }
                        color = color_map.get(label, "#6c757d")
                        
                        html_string += f"<mark style='background-color: {color}; color: white; border-radius: 4px; padding: 2px 4px;'>{word} <sub style='font-size: 0.6em'>{label}</sub></mark>"
                        last_idx = end
                    
                    html_string += text_to_analyze[last_idx:display_limit].replace("\n", "<br>")
                    html_string += "</div>"
                    
                    with st.expander("Expand colored preview", expanded=True):
                        st.markdown(html_string, unsafe_allow_html=True)
                    
                    st.divider()

                    # --- TABLE ---
                    df_display = df_unique.copy()
                    df_display["Confidence"] = df_display["Confidence"].apply(lambda x: f"{x:.2%}")
                    st.dataframe(df_display, use_container_width=True)

                    col_exp1, col_exp2 = st.columns(2)
                    with col_exp1:
                        csv = df_unique.to_csv(index=False).encode('utf-8')
                        st.download_button("📥 Download CSV", csv, 'cti_analysis.csv', 'text/csv')
                    with col_exp2:
                        json_str = json.dumps(full_export_data, indent=4)
                        st.download_button("📥 Download JSON", json_str, 'cti_analysis.json', 'application/json')

            except Exception as e:
                st.error(f"Analysis error: {e}")

# ==========================================
# 4. PAGE 2: VISUALIZATIONS (UPDATED)
# ==========================================

elif page_selection == "Visualizations":
    st.title("📊 Intelligence Dashboard")
    
    # Check if data exists
    if 'cti_data' not in st.session_state or st.session_state['cti_data'].empty:
        st.warning("⚠️ No data found. Please go to 'CTI Analyzer' and run an analysis first.")
        st.stop()
        
    df_viz = st.session_state['cti_data']
    
    # --- COLORS MAP ---
    type_colors = {
        "MALWARE": "#ff4b4b", "ACTOR": "#ffa421", "THREAT-ACTOR": "#ffa421",
        "TOOL": "#1c83e1", "MITRE-TACTIC": "#800080", "INDICATOR": "#21c354",
        "IP": "#21c354", "DOMAIN": "#21c354", "FILEPATH": "#6c757d"
    }

    # Prepare Data for Counts
    type_counts = df_viz['Type'].value_counts().reset_index()
    type_counts.columns = ['Type', 'Count']

    st.markdown("### 🕸️ Threat Landscape Overview")
    
    # Rozdělení na dva sloupce pro grafy
    col_viz1, col_viz2 = st.columns(2)

    # --- 1. POLAR BAR CHART (The "Extruded Columns" Look) ---
    with col_viz1:
        st.caption("Distribution of Threat Categories (Frequency)")
        
        # Tento graf dělá ten efekt "vysunutých sloupců" na kruhu
        fig_polar = px.bar_polar(
            type_counts, 
            r="Count", 
            theta="Type", 
            color="Type", 
            template="plotly_dark",
            color_discrete_map=type_colors,
            title="Threat Frequency Radar"
        )
        # Úprava vzhledu
        fig_polar.update_layout(
            polar=dict(
                radialaxis=dict(showticklabels=True, ticks=''),
                angularaxis=dict(showticklabels=True)
            ),
            showlegend=True,
            height=500,
            margin=dict(t=50, b=50, l=50, r=50)
        )
        st.plotly_chart(fig_polar, use_container_width=True)

    # --- 2. ENHANCED SUNBURST (Donut Style) ---
    with col_viz2:
        st.caption("Hierarchical Breakdown (Type -> Entity)")
        
        fig_sun = px.sunburst(
            df_viz, 
            path=['Type', 'Entity'], 
            values='Confidence',  # Size based on confidence or you can use a fixed value like 1
            color='Type',
            color_discrete_map=type_colors,
            title="Entity Hierarchy"
        )
        
        # Uděláme z toho "Donut" Sunburst (díra uprostřed) - vypadá lépe
        fig_sun.update_traces(
            textinfo="label+percent entry", 
            insidetextorientation='radial'
        )
        fig_sun.update_layout(
            margin=dict(t=50, b=50, l=10, r=10),
            height=500
        )
        
        st.plotly_chart(fig_sun, use_container_width=True)

    st.markdown("---")
    
    # --- 3. BAR CHART SUMMARY (Bottom) ---
    st.subheader("📈 Detailed Statistics")
    fig_bar = px.bar(
        type_counts, 
        x='Type', 
        y='Count', 
        color='Type', 
        text='Count',
        color_discrete_map=type_colors,
        template="plotly_dark"
    )
    fig_bar.update_layout(height=400)
    st.plotly_chart(fig_bar, use_container_width=True)
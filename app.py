import streamlit as st
import pickle
import numpy as np
import pandas as pd
import plotly.express as px
from datetime import datetime
import os
from math import radians, sin, cos, atan2, sqrt

# Mapping libs
import folium
from folium.plugins import MarkerCluster
from streamlit_folium import st_folium

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Aarogya Sahayak AI - Smart India Hackathon 2025",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- RICH DARK THEME CSS (background + pattern + cards) ---
st.markdown("""
<style>
:root{
  --bg1:#0b1020; --bg2:#0e1428; --card:#121a33; --accent:#6366f1; --muted:#a5b4fc;
}
html, body, .main {
  background:
    radial-gradient(1200px 800px at 80% -10%, rgba(99,102,241,.12), transparent 40%),
    linear-gradient(160deg, var(--bg1) 0%, var(--bg2) 60%);
}
.main:before{
  content:"";
  position:fixed; inset:0; pointer-events:none; opacity:.08;
  background-image:
    radial-gradient(circle at 15% 20%, #9ae6b4 2px, transparent 2px),
    radial-gradient(circle at 35% 80%, #93c5fd 2px, transparent 2px),
    radial-gradient(circle at 80% 30%, #fda4af 2px, transparent 2px),
    radial-gradient(circle at 60% 60%, #c4b5fd 2px, transparent 2px);
  background-size: 220px 220px, 260px 260px, 300px 300px, 280px 280px;
  z-index:0;
}
.block-container{ z-index:1; position:relative; }
.section-hero{
  margin: 8px 0 14px 0; padding: 14px 16px; border-radius: 14px;
  border:1px solid rgba(255,255,255,.08);
  background: linear-gradient(135deg, rgba(99,102,241,.18), rgba(99,102,241,.05) 45%, rgba(2,6,23,.3) 100%);
  display:flex; gap:12px; align-items:center;
}
.section-hero .icon{
  width:28px; height:28px; display:inline-block; filter: drop-shadow(0 2px 6px rgba(99,102,241,.35));
}
.metric-wrap .stMetric{
  background: var(--card); border-radius:12px; border:1px solid rgba(255,255,255,.06);
}
.stMetric { background: #10162b; border-radius: 8px; padding: 6px 10px; }
.stTabs [data-baseweb="tab-list"] { gap: 8px; }
.stTabs [data-baseweb="tab"] { padding: 8px 12px; border-radius: 8px; }
.expander svg{ vertical-align:middle; margin-right:6px; opacity:.9; }
</style>
""", unsafe_allow_html=True)

# --- INLINE SVG ICONS (no external files) ---
def svg_icon(name:str)->str:
    icons = {
      "assistant": '<svg class="icon" viewBox="0 0 24 24" fill="none"><path d="M12 3a9 9 0 0 0-9 9c0 4.97 4.03 9 9 9 1.99 0 3.83-.65 5.31-1.75L21 21l-1.75-3.69A8.96 8.96 0 0 0 21 12a9 9 0 0 0-9-9Z" stroke="#c7d2fe" stroke-width="1.5"/><path d="M8 12h8M9.5 8.5h5M9.5 15.5h5" stroke="#a5b4fc" stroke-width="1.5" stroke-linecap="round"/></svg>',
      "hospital": '<svg class="icon" viewBox="0 0 24 24" fill="none"><path d="M4 21V7a2 2 0 0 1 2-2h12a2 2 0 0 1 2 2v14" stroke="#c7d2fe" stroke-width="1.5"/><path d="M9 21V4h6v17" stroke="#a5b4fc" stroke-width="1.5"/><path d="M10 8h4M12 6v4" stroke="#a5b4fc" stroke-width="1.5" stroke-linecap="round"/></svg>',
      "emergency": '<svg class="icon" viewBox="0 0 24 24" fill="none"><path d="M12 3l9 5v8l-9 5-9-5V8l9-5Z" stroke="#fecaca" stroke-width="1.5"/><path d="M12 7v10M7 12h10" stroke="#fca5a5" stroke-width="1.5" stroke-linecap="round"/></svg>',
      "analytics": '<svg class="icon" viewBox="0 0 24 24" fill="none"><path d="M4 20h16" stroke="#c7d2fe" stroke-width="1.5"/><rect x="6" y="12" width="3" height="6" rx="1" stroke="#a5b4fc" stroke-width="1.5"/><rect x="11" y="9" width="3" height="9" rx="1" stroke="#a5b4fc" stroke-width="1.5"/><rect x="16" y="6" width="3" height="12" rx="1" stroke="#a5b4fc" stroke-width="1.5"/></svg>',
    }
    return icons.get(name,"")

# --- LOAD ASSETS (model + data) ---
@st.cache_data
def load_assets():
    try:
        with open("disease_predictor_v2.pkl", "rb") as f:
            model, label_encoder = pickle.load(f)
        with open("processed_data_info.pkl", "rb") as f:
            processed_info = pickle.load(f)
        symptom_list = list(processed_info['mlb'].classes_)
        feature_columns = processed_info['feature_columns']
        hospital_df = pd.read_csv("hospitals.csv")
        outbreak_df = pd.read_csv("outbreaks.csv")
        return model, label_encoder, symptom_list, feature_columns, hospital_df, outbreak_df, True
    except Exception:
        demo_symptoms = [
            "abdominal pain","blurred vision","breathlessness","chest pain","cough",
            "fatigue","fever","headache","runny nose","sneezing","vomiting","diarrhea","rash","sore throat","itchy eyes"
        ]
        try:
            hospital_df = pd.read_csv("hospitals.csv")
        except Exception:
            hospital_df = pd.DataFrame()
        try:
            outbreak_df = pd.read_csv("outbreaks.csv")
        except Exception:
            outbreak_df = pd.DataFrame()
        return None, None, demo_symptoms, [], hospital_df, outbreak_df, False

model, label_encoder, symptom_list, feature_columns, hospital_df, outbreak_df, assets_loaded = load_assets()

# --- LOCATION + TRANSLATIONS ---
location_data = {
    "Odisha (ଓଡ଼ିଶା)": {"districts": ["Bhubaneswar (ଭୁବନେଶ୍ୱର)", "Cuttack (କଟକ)", "Puri (ପୁରୀ)", "Rourkela (ରାଉରକେଲା)", "Sambalpur (ସମ୍ବଲପୁର)", "Berhampur (ବ୍ରହ୍ମପୁର)"]},
    "Tamil Nadu": {"districts": ["Chennai","Coimbatore","Madurai","Salem","Tiruchirappalli"]},
    "Kerala": {"districts": ["Kochi","Thiruvananthapuram","Kozhikode","Thrissur"]},
    "Karnataka": {"districts": ["Bengaluru","Mysuru","Mangaluru","Hubli"]},
    "Maharashtra": {"districts": ["Mumbai","Pune","Nagpur","Nashik"]},
}

translations = {
    "English": {"symptom_analysis":"Symptom Analysis","select_symptoms":"Select your symptoms:","analyze_button":"Analyze Symptoms","results_header":"Analysis Results","hospitals_tab":"Find Hospitals","emergency_tab":"Emergency Services"},
    "ଓଡ଼ିଆ (Odia)": {"symptom_analysis":"ଲକ୍ଷଣ ବିଶ୍ଳେଷଣ","select_symptoms":"ଆପଣଙ୍କ ଲକ୍ଷଣ ବାଛନ୍ତୁ:","analyze_button":"ଲକ୍ଷଣ ବିଶ୍ଳେଷଣ କରନ୍ତୁ","results_header":"ବିଶ୍ଳେଷଣ ଫଳାଫଳ","hospitals_tab":"ହସ୍ପିତାଲ ଖୋଜନ୍ତୁ","emergency_tab":"ଜରୁରୀକାଳୀନ ସେବା"},
    "हिंदी (Hindi)": {"symptom_analysis":"लक्षण विश्लेषण","select_symptoms":"अपने लक्षण चुनें:","analyze_button":"लक्षणों का विश्लेषण करें","results_header":"विश्लेषण परिणाम","hospitals_tab":"अस्पताल खोजें","emergency_tab":"आपातकालीन सेवाएं"},
}

# Odisha curated hospitals
odisha_hospitals = {
    "Bhubaneswar (ଭୁବନେଶ୍ୱର)": [
        {"name":"AIIMS Bhubaneswar","address":"Sijua, Patrapada","phone":"0674-2476126","type":"Super Speciality","lat":20.2961,"lon":85.8245},
        {"name":"Capital Hospital","address":"Unit-6","phone":"0674-2536385","type":"Government","lat":20.2700,"lon":85.8400},
        {"name":"Kalinga Hospital","address":"Kalinganagar","phone":"0674-2558020","type":"Multi-Speciality","lat":20.2800,"lon":85.8500}
    ],
    "Cuttack (କଟକ)": [{"name":"SCB Medical College","address":"Mangalabag","phone":"0671-2407646","type":"Govt Medical College","lat":20.4625,"lon":85.8828}],
    "Puri (ପୁରୀ)": [{"name":"District HQ Hospital","address":"Badasankha","phone":"06752-222083","type":"Government","lat":19.7983,"lon":85.8249}],
}

# --- SESSION DEFAULTS ---
def init_state():
    defaults = {
        "selected_symptoms": [],
        "analysis_results": None,
        "selected_language": "English",
        "user_age": 30,
        "user_gender": "Male | ପୁରୁଷ",
        "user_state": "Odisha (ଓଡ଼ିଶା)",
        "user_district": "Bhubaneswar (ଭୁବନେଶ୍ୱର)",
        "_duration_days": 3,
        "_intensity": "Moderate",
        "consent_ok": False
    }
    for k,v in defaults.items():
        if k not in st.session_state: st.session_state[k]=v
init_state()

# --- HELPERS ---
def haversine_km(lat1, lon1, lat2, lon2):
    try:
        R=6371.0
        p1, p2 = radians(lat1), radians(lat2)
        dlat = radians(lat2-lat1)
        dlon = radians(lon2-lon1)
        a = sin(dlat/2)**2 + cos(p1)*cos(p2)*sin(dlon/2)**2
        c = 2*atan2(sqrt(a), sqrt(1-a))
        return R*c
    except Exception:
        return float("inf")

def triage_chip(top_probability, severe_present):
    if severe_present:
        return "Emergency", "#ef4444"
    if top_probability >= 0.80:
        return "Urgent", "#f59e0b"
    if top_probability >= 0.60:
        return "OPD", "#38bdf8"
    return "Home Care", "#10b981"

def analyze_symptoms(symptoms, age, gender):
    if not symptoms:
        return {"error":"No symptoms selected"}
    if assets_loaded and model is not None and feature_columns:
        try:
            row = pd.DataFrame(columns=feature_columns); row.loc[0]=0
            for s in symptoms:
                s_l = s.lower().strip()
                if s_l in row.columns: row.loc[0, s_l]=1
            if "age" in row.columns: row.loc[0,"age"]=age
            if "gender_Male" in row.columns: row.loc[0,"gender_Male"]=1 if gender.lower()=="male" else 0
            probs = model.predict_proba(row[feature_columns])[0]
            idxs = probs.argsort()[-5:][::-1]
            preds=[]
            for i in idxs:
                if probs[i] > 0.01:
                    disease = label_encoder.inverse_transform([i])[0]
                    preds.append({"disease":disease,"probability":float(probs[i])})
            return {"method":"AI Machine Learning Model","predictions":preds,"confidence":float(probs.max()),
                    "age":age,"gender":gender,"count":len(symptoms)}
        except Exception as e:
            return rule_based(symptoms, age, gender) | {"note":f"Model fallback: {e}"}
    return rule_based(symptoms, age, gender)

def rule_based(symptoms, age, gender):
    s=[x.lower() for x in symptoms]
    preds=[]
    if any(x in s for x in ["fever","cough"]):
        p=0.75 + (0.1 if (age>65 or age<5) else 0); preds.append({"disease":"Respiratory Infection (Flu-like)","probability":min(p,0.95)})
    if any(x in s for x in ["chest pain","breathlessness","difficulty breathing"]):
        p=0.80 + (0.1 if (age>50 and gender.lower()=="male") else 0); preds.append({"disease":"Cardiac/Respiratory Concern","probability":min(p,0.95)})
    if any(x in s for x in ["headache","blurred vision"]):
        preds.append({"disease":"Migraine / Vision Issue","probability":0.65})
    if any(x in s for x in ["abdominal pain","vomiting"]):
        preds.append({"disease":"Gastrointestinal Issue","probability":0.70})
    if any(x in s for x in ["runny nose","sneezing"]):
        preds.append({"disease":"Common Cold / Allergies","probability":0.60})
    if not preds: preds.append({"disease":"General Health Check Recommended","probability":0.50})
    return {"method":"Rule-based Clinical Analysis","predictions":preds,"confidence":preds[0]["probability"],
            "age":age,"gender":gender,"count":len(symptoms)}

# ---------------- Classic symptom input (unlimited) ----------------
def symptom_input_classic(symptom_options):
    if "selected_symptoms" not in st.session_state:
        st.session_state.selected_symptoms = []

    st.markdown(f'<div class="section-hero">{svg_icon("assistant")} <div><div style="font-weight:700">Assistant</div><div style="opacity:.8">Explainable triage and local guidance</div></div></div>', unsafe_allow_html=True)
    st.markdown(f"### {translations[st.session_state.selected_language]['select_symptoms']}")
    cols=st.columns(4)
    for i, s in enumerate(symptom_options):
        with cols[i%4]:
            key=f"s_{s}"
            checked = s in st.session_state.selected_symptoms
            if st.checkbox(f"🔸 {s.title()}", value=checked, key=key):
                if s not in st.session_state.selected_symptoms: st.session_state.selected_symptoms.append(s)
            else:
                if s in st.session_state.selected_symptoms: st.session_state.selected_symptoms.remove(s)

    # Custom symptoms merged in (UI unchanged)
    custom = st.text_input("Add custom symptoms (comma‑separated)", placeholder="e.g., chills, loss of taste")
    custom_list = [c.strip().lower() for c in custom.split(",") if c.strip()]
    st.session_state.selected_symptoms = sorted(set(st.session_state.selected_symptoms) | set(custom_list))
    return st.session_state.selected_symptoms

# --- RESULTS & EXPLAINABILITY ---
def show_results(results, lang):
    st.markdown(f"## 📊 {lang['results_header']}")
    if "error" in results:
        st.error(results["error"]); return

    severe = any(s in [x.lower() for x in st.session_state.selected_symptoms]
                 for s in ["chest pain","breathlessness","difficulty breathing"])
    triage, color = triage_chip(results["confidence"], severe)

    st.info("This tool provides informational guidance and is not a medical diagnosis.")

    dur = int(st.session_state.get("_duration_days", 0))
    inten = st.session_state.get("_intensity", "Moderate")
    boost = (0.05 if inten=="Severe" else 0.0) + (0.03 if dur>=7 else 0.0)
    display_conf = min(0.99, max(0.0, results["confidence"] + boost))

    method_label = results.get("method","Analysis")
    st.markdown(
        f"<div style='padding:8px 12px;border-radius:10px;border:1px solid {color};"
        f"display:inline-block;color:{color};font-weight:700;margin-right:10px;'>"
        f"Triage: {triage}</div>"
        f"<div style='padding:8px 12px;border-radius:10px;border:1px solid rgba(99,102,241,.5);"
        f"display:inline-block;color:#c7d2fe;font-weight:700;'>Method: {method_label}</div>",
        unsafe_allow_html=True
    )
    st.caption("Tiers: Emergency (life‑threat), Urgent (24h OPD), OPD (72h), Home Care (self‑care with monitoring).")

    c1,c2,c3 = st.columns(3)
    c1.metric("🔬 Method", method_label)
    c2.metric("🎯 Confidence", f"{display_conf:.1%}")
    c3.metric("📝 Symptoms", results["count"])

    exp_sym = ", ".join([s.title() for s in st.session_state.selected_symptoms])
    st.markdown(
        f"<div style='margin-top:10px;padding:10px 12px;border-radius:12px;"
        f"border:1px dashed rgba(99,102,241,.5);color:#cbd5e1;'>"
        f"Why this result: matched symptoms → {exp_sym}; age/gender modifiers and local alerts considered.</div>",
        unsafe_allow_html=True
    )
    with st.expander("View factors"):
        st.write({
            "Selected symptoms": st.session_state.selected_symptoms,
            "Duration (days)": dur,
            "Intensity": inten,
            "Age": results["age"],
            "Gender": results["gender"]
        })

    if results["predictions"]:
        dist_df = pd.DataFrame(results["predictions"])
        fig = px.bar(dist_df, x="disease", y="probability",
                     title="Probability Distribution",
                     labels={"disease":"Condition","probability":"Probability"},
                     color="probability", color_continuous_scale=["#6366f1","#8b5cf6"])
        fig.update_layout(template="plotly_dark", yaxis=dict(tickformat=".0%"))
        st.plotly_chart(fig, use_container_width=True)

    # Always show advisory banner for selected district
    try:
        if not outbreak_df.empty:
            state = st.session_state.user_state.split("(")[0].strip()
            district = st.session_state.user_district.split("(")[0].strip()
            hits = outbreak_df[
                (outbreak_df["State"].str.contains(state, case=False, na=False)) &
                (outbreak_df["District"].str.contains(district, case=False, na=False))
            ]
            if not hits.empty:
                dis = hits.iloc[0]["Alert_Disease"]
                msg = hits.iloc[0]["Message"]
                with st.expander(f"🛡️ District Advisory: {dis}", expanded=True):
                    st.write(msg)
                low = dis.lower()
                if "dengue" in low: st.markdown("• Use nets/repellent; persistent high fever warrants OPD visit.")
                if "influenza" in low: st.markdown("• Rest, hydrate, mask near others; OPD if fever/cough persist.")
                if "malaria" in low: st.markdown("• Fever with chills → prompt testing recommended.")
    except Exception:
        pass

    st.markdown("### 🧭 Care Pathway (next 24h)")
    top = results["predictions"][0] if results["predictions"] else {"disease":"General Check","probability":0.5}
    if triage == "Emergency":
        plan = ["Call 108 or reach nearest emergency now.","Avoid exertion; keep contacts ready.","Carry prescriptions and ID if available."]
    elif triage == "Urgent":
        plan = ["OPD within 24 hours.","Limit activity; monitor temperature/SPO2 if available.","Prepare symptom timeline and medications."]
    elif triage == "OPD":
        plan = ["Book OPD within 72 hours if symptoms persist.","Home care: hydration, rest, symptom tracking.","Escalate if breathlessness/chest pain/high fever."]
    else:
        plan = ["Home care and monitoring for 24–48 hours.","Hydration, rest; OTC care per local guidance.","Escalate to OPD if symptoms persist/worsen."]
    for s in plan: st.markdown(f"• {s}")

    lang_sel = st.session_state.get("selected_language","English")
    if lang_sel.startswith("ଓଡ଼ିଆ"): st.markdown("• Emergency? Call 108 | ଜରୁରୀ ଅବସ୍ଥାରେ 108 କୁ କଲ୍ କରନ୍ତୁ")
    elif "Hindi" in lang_sel: st.markdown("• Emergency? Call 108 | आपातकाल में 108 डायल करें")

    st.markdown("---")
    st.markdown("### 💡 Recommendations")
    recs = recommendations(top, st.session_state.selected_symptoms, results["age"], results["gender"])
    for r in recs: st.markdown(f"• {r}")

    st.markdown("---")
    st.markdown("### 📝 Feedback")
    reason = st.selectbox("If not helpful, what was missing?", ["—","Wrong risk tier","Missing hospital","Language issue","Other"])
    col_ok, col_no = st.columns(2)
    def _append_feedback(useful: bool):
        row = {
            "ts": datetime.now().isoformat(timespec="seconds"),
            "useful": int(useful),
            "reason": None if useful else (reason if reason!="—" else ""),
            "state": st.session_state.user_state,
            "district": st.session_state.user_district,
            "method": method_label,
            "age": results["age"], "gender": results["gender"],
            "symptoms": "|".join(st.session_state.selected_symptoms),
            "top_disease": top["disease"], "top_prob": float(top.get("probability",0.0)),
            "triage": triage
        }
        fpath = "feedback_log.csv"
        exists = os.path.exists(fpath)
        pd.DataFrame([row]).to_csv(fpath, mode="a", index=False, header=not exists)
    if col_ok.button("👍 Helpful"):
        _append_feedback(True); st.success("Thanks for the feedback!")
    if col_no.button("👎 Not helpful"):
        _append_feedback(False); st.info("Feedback recorded.")

    st.markdown("---")
    st.markdown("### 📤 Share or Save")
    summary = (
        f"Aarogya Sahayak AI Summary\n"
        f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n"
        f"Location: {st.session_state.user_district}, {st.session_state.user_state}\n"
        f"Age/Gender: {results['age']}/{results['gender']}\n"
        f"Duration/Intensity: {st.session_state.get('_duration_days',0)} days / {st.session_state.get('_intensity','Moderate')}\n"
        f"Symptoms: {', '.join(st.session_state.selected_symptoms)}\n"
        f"Top Assessment: {top['disease']} ({top.get('probability',0.0):.0%}) | Triage: {triage}\n"
    )
    st.code(summary, language="text")
    if st.button("💾 Save summary to file"):
        with open("visit_note.txt","w",encoding="utf-8") as f:
            f.write(summary)
        st.success("Saved to visit_note.txt")

def recommendations(top, symptoms, age, gender):
    cond = top["disease"].lower(); rec=[]
    if "respiratory" in cond or "flu" in cond:
        rec += ["Rest and hydrate well","Wear a mask near others","Monitor temperature twice daily","Seek care if symptoms worsen"]
    if "cardiac" in cond or "chest" in cond:
        rec += ["Avoid exertion","Seek medical evaluation promptly","Keep emergency number 108 ready"]
    if "gastro" in cond:
        rec += ["Small, frequent fluids","Bland diet (BRAT)","Avoid oily/spicy foods temporarily"]
    if "migraine" in cond or "vision" in cond:
        rec += ["Rest in dark quiet room","Cold compress on head/neck","Limit screen exposure"]
    if age>65: rec += ["Senior: consider earlier clinical review"]
    return rec or ["Monitor symptoms and consult a clinician if they persist"]

# --- HOSPITALS MAP + NEAREST & ADMIN ACTIONS ---
def render_hospitals_tab(state_label, district_label):
    st.markdown(f'<div class="section-hero">{svg_icon("hospital")} <div><div style="font-weight:700">Hospitals</div><div style="opacity:.8">Nearest-first care access</div></div></div>', unsafe_allow_html=True)
    st.subheader("🏥 Find Hospitals")

    has_alert = False
    try:
        if not outbreak_df.empty:
            s = state_label.split("(")[0].strip()
            d = district_label.split("(")[0].strip()
            hits = outbreak_df[
                (outbreak_df["State"].str.contains(s, case=False, na=False)) &
                (outbreak_df["District"].str.contains(d, case=False, na=False))
            ]
            has_alert = not hits.empty
            if has_alert:
                st.warning("District Advisory active: health alert present for this location.")
    except Exception:
        pass

    st.markdown("### 📍 Map & Nearby Facilities")
    col_ref1, col_ref2, col_ref3 = st.columns([1.2,1,1])
    with col_ref1:
        use_manual = st.checkbox("Use my coordinates", value=False, help="Enter latitude/longitude to sort nearest hospitals first")
    ref_lat = ref_lon = None
    if use_manual:
        with col_ref2:
            ref_lat = st.number_input("Lat", value=20.2961, format="%.6f")
        with col_ref3:
            ref_lon = st.number_input("Lon", value=85.8245, format="%.6f")

    markers = []
    if "Odisha" in state_label:
        od_list = odisha_hospitals.get(district_label, [])
        for h in od_list:
            if h.get("lat") is not None and h.get("lon") is not None:
                markers.append({
                    "name": h["name"], "lat": float(h["lat"]), "lon": float(h["lon"]),
                    "address": h.get("address",""), "phone": h.get("phone",""), "source": "Curated"
                })
    if not hospital_df.empty:
        try:
            s = state_label.split("(")[0].strip()
            d = district_label.split("(")[0].strip()
            filt = hospital_df[
                hospital_df["State"].str.contains(s, case=False, na=False) &
                hospital_df["District"].str.contains(d, case=False, na=False)
            ]
            for _, r in filt.iterrows():
                lat, lon = r.get("lat", None), r.get("lon", None)
                if pd.notna(lat) and pd.notna(lon):
                    markers.append({
                        "name": r.get("Hospital_Name","Hospital"),
                        "lat": float(lat), "lon": float(lon),
                        "address": r.get("Address",""),
                        "phone": r.get("Phone",""),
                        "source": "CSV"
                    })
        except Exception:
            pass

    def priority_key(m):
        nm = (m["name"] or "").lower()
        key = 0
        if has_alert and any(k in nm for k in ["fever","clinic","opd"]): key -= 100
        if use_manual and ref_lat is not None and ref_lon is not None:
            m["dist_km"] = haversine_km(ref_lat, ref_lon, m["lat"], m["lon"])
            key += m["dist_km"]
        return key

    if markers:
        for m in markers:
            if "dist_km" not in m and use_manual and ref_lat is not None and ref_lon is not None:
                m["dist_km"] = haversine_km(ref_lat, ref_lon, m["lat"], m["lon"])
        markers.sort(key=priority_key)

    if markers:
        center_lat = float(np.mean([m["lat"] for m in markers]))
        center_lon = float(np.mean([m["lon"] for m in markers]))
        fmap = folium.Map(location=[center_lat, center_lon], zoom_start=11, tiles="CartoDB positron")
        cluster = MarkerCluster().add_to(fmap)
        for mkr in markers:
            maps_url = f"https://maps.google.com/?q={mkr['lat']},{mkr['lon']}"
            dist_line = f"<br/><i>{mkr.get('dist_km', None):.1f} km away</i>" if mkr.get("dist_km") is not None else ""
            phone_line = f"<br/>{mkr['phone']}" if mkr.get("phone") else ""
            tel_link = f"<br/><a href='tel:{mkr['phone']}'>Call</a>" if mkr.get("phone") else ""
            popup_html = f"""
                <div style='font-size:14px'>
                    <b>{mkr['name']}</b>{dist_line}<br/>
                    {mkr['address']}{phone_line}<br/>
                    <a href="{maps_url}" target="_blank">Open in Google Maps</a>{tel_link}
                </div>
            """
            folium.Marker(location=[mkr["lat"], mkr["lon"]],
                          popup=popup_html,
                          icon=folium.Icon(color="purple", icon="plus-sign")).add_to(cluster)
        st_folium(fmap, height=520, use_container_width=True)
    else:
        st.info("No mappable hospital coordinates found for this location.")

    # Additional facility lists (curated + CSV) with reporting kept the same...
    if "Odisha" in state_label:
        od_list = odisha_hospitals.get(district_label, [])
        if od_list:
            for idx,h in enumerate(od_list):
                with st.expander(f"🏥 {h['name']} — {h['type']}", expanded=(idx==0)):
                    c1,c2,c3 = st.columns([1.2,1,1])
                    with c1:
                        st.write(f"📍 {h['address']}")
                        st.write(f"📞 {h['phone']}")
                    with c2:
                        maps = f"https://maps.google.com/?q={h['lat']},{h['lon']}"
                        st.markdown(f"[🗺️ Open in Google Maps]({maps})" + (f" | [📞 Call](tel:{h['phone']})" if h['phone'] else ""))
                        st.text_input("Copy maps link", value=maps, key=f"copy_cur_{idx}")
                    with c3:
                        issue = st.selectbox("Report facility issue", ["—","Wrong address","Closed","No emergency"], key=f"issue_cur_{idx}")
                        if st.button("Report", key=f"btn_issue_cur_{idx}") and issue!="—":
                            _append_facility_issue(state_label, district_label, h['name'], issue)
                            st.success("Issue reported.")

    if not hospital_df.empty:
        try:
            s = state_label.split("(")[0].strip(); d = district_label.split("(")[0].strip()
            filt = hospital_df[hospital_df["State"].str.contains(s, case=False, na=False) &
                               hospital_df["District"].str.contains(d, case=False, na=False)]
            if not filt.empty:
                st.markdown("### Additional Facilities")
                for i, r in filt.reset_index(drop=True).iterrows():
                    name = r.get("Hospital_Name","Hospital")
                    with st.expander(f"🏥 {name}", expanded=False):
                        lat, lon = r.get("lat", None), r.get("lon", None)
                        addr = r.get("Address","")
                        phone = r.get("Phone","")
                        st.write(f"📍 {addr}")
                        if isinstance(phone,str) and phone.strip():
                            st.write(f"📞 {phone}")
                        if pd.notna(lat) and pd.notna(lon):
                            maps_url = f"https://maps.google.com/?q={lat},{lon}"
                            st.markdown(f"[🗺️ Open in Google Maps]({maps_url})" + (f" | [📞 Call](tel:{phone})" if phone else ""))
                            st.text_input("Copy maps link", value=maps_url, key=f"copy_csv_{i}")
                        issue = st.selectbox("Report facility issue", ["—","Wrong address","Closed","No emergency"], key=f"issue_csv_{i}")
                        if st.button("Report", key=f"btn_issue_csv_{i}") and issue!="—":
                            _append_facility_issue(state_label, district_label, name, issue)
                            st.success("Issue reported.")
        except Exception:
            st.info("Could not display more facilities for this location.")

def _append_facility_issue(state_label, district_label, name, reason):
    row = {
        "ts": datetime.now().isoformat(timespec="seconds"),
        "state": state_label, "district": district_label,
        "hospital_name": name, "reason": reason
    }
    fpath = "hospital_reports.csv"
    exists = os.path.exists(fpath)
    pd.DataFrame([row]).to_csv(fpath, mode="a", index=False, header=not exists)

# --- EMERGENCY ---
def render_emergency_tab():
    st.markdown(f'<div class="section-hero">{svg_icon("emergency")} <div><div style="font-weight:700">Emergency</div><div style="opacity:.8">Dial 108 / 102</div></div></div>', unsafe_allow_html=True)
    st.markdown("## 🚨 Emergency Services")
    st.markdown("""
    <div style="background:linear-gradient(135deg,#dc2626 0%,#ef4444 50%,#f87171 100%);
                padding:18px;border-radius:14px;border:1px solid rgba(255,255,255,.25);
                text-align:center;font-weight:700;">
      MEDICAL EMERGENCY: Call 108 (Ambulance) or 102 (Medical Helpline)
    </div>
    """, unsafe_allow_html=True)
    data = pd.DataFrame({
        "Service":["Ambulance","Medical Helpline","Police","Fire","Women Helpline","Child Helpline","Poison Control","Mental Health"],
        "Number":["108","102","100","101","181","1098","1066","9152987821"],
        "Availability":["24/7"]*8
    })
    st.table(data)

# --- ANALYTICS (Calibration + Demo + Plans) ---
def render_analytics():
    st.markdown(f'<div class="section-hero">{svg_icon("analytics")} <div><div style="font-weight:700">Analytics</div><div style="opacity:.8">Helpfulness calibration & ops</div></div></div>', unsafe_allow_html=True)
    st.markdown("## 📊 Health Analytics")

    overall_rate = "N/A"
    try:
        df = pd.read_csv("feedback_log.csv", on_bad_lines="skip")
        if "useful" in df.columns and len(df) > 0:
            df["useful"] = pd.to_numeric(df["useful"], errors="coerce").fillna(0.0)
            overall_rate = f"{100.0 * df['useful'].mean():.1f}%"
        for col in ["state","district","method"]:
            if col not in df.columns:
                df[col] = "NA"

        by_method = df.groupby("method")["useful"].mean().reset_index()
        by_dist = (df.groupby("district")["useful"].mean()
                     .reset_index().sort_values("useful", ascending=False).head(10))

        cA, cB = st.columns(2)
        cA.metric("👍 Helpful rate (overall)", overall_rate)
        if not by_method.empty:
            cB.dataframe(by_method.rename(columns={"useful":"helpful_rate"}), use_container_width=True)

        if not by_dist.empty:
            st.markdown("#### Helpful rate by District (top 10)")
            fig = px.bar(by_dist, x="district", y=by_dist["useful"]*100,
                         labels={"district":"District","y":"Helpful %"})
            fig.update_layout(template="plotly_dark", yaxis=dict(tickformat=".0f"))
            st.plotly_chart(fig, use_container_width=True)
    except Exception:
        st.info("No feedback data yet; record some feedback to see calibration.")

    if not outbreak_df.empty:
        st.markdown("### Current Health Alerts")
        st.dataframe(outbreak_df, use_container_width=True)

    with st.expander("🎤 Demo Script (1 minute)", expanded=False):
        st.markdown("""
- Load preset: Influenza (Chennai) → Analyze → show triage chip, Method badge, explainability ribbon, advisory banner.
- Hospitals → map, nearest-first list, tel/Maps links, copy link, report facility issue (writes to CSV).
- Cardiac preset (Bhubaneswar) → Emergency tier and 24h pathway; save doctor handoff summary file.
- Analytics → helpful rate and by-method table; path to ≥80% helpfulness with real feedback traces.
        """.strip())

    with st.expander("📲 Channel & Integration Plan", expanded=False):
        st.markdown("""
- WhatsApp mapping: reuse compact recommendations, triage label, and visit summary as quick replies/templates.
- SMS fallback: compact summary + numbered replies; optional short Maps link.
- Deployment path: containerize this UI; add bot connector later without touching clinical logic.
        """.strip())

    with st.expander("🏛️ Governance & Data Sources", expanded=False):
        st.markdown("""
- Advisories: outbreaks.csv (State, District, Alert_Disease, Message) → cutover to authenticated feeds with same schema.
- Facilities: hospitals.csv (lat/lon) → production registry with identical columns.
- Safety & improvement: feedback_log.csv stores method, triage, district, usefulness (no PII) for calibration.
        """.strip())

# --- MAIN (keeps original placements) ---
def render_symptom_analyzer(lang):
    st.markdown(f"## 🩺 {lang['symptom_analysis']}")
    st.caption("Select symptoms and run analysis. This is guidance, not diagnosis.")

    with st.expander("🎬 Quick Demo Presets"):
        preset = st.selectbox("Choose a case", ["—",
            "Influenza (Chennai)","Dengue (Kochi)","Malaria (Mumbai)","Cardiac alert (Bhubaneswar)",
            "Typhoid-like (Pune)","Allergy-rhinitis (Thiruvananthapuram)"])
        if st.button("Load preset"):
            if preset=="Influenza (Chennai)":
                st.session_state.selected_symptoms = ["fever","cough","fatigue"]
                st.session_state.user_state = "Tamil Nadu"; st.session_state.user_district = "Chennai"
            elif preset=="Dengue (Kochi)":
                st.session_state.selected_symptoms = ["fever","headache","vomiting"]
                st.session_state.user_state = "Kerala"; st.session_state.user_district = "Kochi"
            elif preset=="Malaria (Mumbai)":
                st.session_state.selected_symptoms = ["fever","headache"]
                st.session_state.user_state = "Maharashtra"; st.session_state.user_district = "Mumbai"
            elif preset=="Cardiac alert (Bhubaneswar)":
                st.session_state.selected_symptoms = ["chest pain","breathlessness"]
                st.session_state.user_state = "Odisha (ଓଡ଼ିଶା)"; st.session_state.user_district = "Bhubaneswar (ଭୁବନେଶ୍ୱର)"
            elif preset=="Typhoid-like (Pune)":
                st.session_state.selected_symptoms = ["fever","abdominal pain","headache"]
                st.session_state.user_state = "Maharashtra"; st.session_state.user_district = "Pune"
            elif preset=="Allergy-rhinitis (Thiruvananthapuram)":
                st.session_state.selected_symptoms = ["runny nose","sneezing","headache"]
                st.session_state.user_state = "Kerala"; st.session_state.user_district = "Thiruvananthapuram"
            st.success("Preset loaded. Scroll down and click Analyze.")
            st.rerun()

    selected_syms = symptom_input_classic(symptom_list)

    csev1, csev2 = st.columns(2)
    st.session_state["_duration_days"] = csev1.slider("⏱️ Duration (days)", 0, 30, int(st.session_state["_duration_days"]))
    st.session_state["_intensity"] = csev2.select_slider("🌡️ Intensity", options=["Mild","Moderate","Severe"], value=st.session_state["_intensity"])

    if not bool(st.session_state.get("consent_ok", False)):
        st.info("Please provide consent in the left sidebar to enable analysis.")
    if st.session_state.selected_symptoms:
        st.markdown("### 🎯 Selected:")
        st.write(", ".join([x.title() for x in st.session_state.selected_symptoms]))
        btn = st.button(f"🔍 {lang['analyze_button']}", type="primary",
                        disabled=(not bool(st.session_state.get("consent_ok", False))))
        if btn:
            age = int(st.session_state.get("user_age", 30))
            gender = st.session_state.get("user_gender","Male").split("|")[0].strip()
            st.session_state.analysis_results = analyze_symptoms(st.session_state.selected_symptoms, age, gender)
            st.success("Analysis completed.")

    if st.session_state.analysis_results:
        show_results(st.session_state.analysis_results, lang)

    st.markdown("---")
    if st.button("♻️ Clear selection and results"):
        st.session_state.selected_symptoms = []
        st.session_state.analysis_results = None
        st.rerun()

def main():
    st.markdown('<h1 class="main-header">Aarogya Sahayak AI</h1>', unsafe_allow_html=True)
    with st.sidebar:
        st.subheader("🌐 Language | ଭାଷା")
        st.session_state.selected_language = st.selectbox(
            "Choose Language", list(translations.keys()),
            index=list(translations.keys()).index(st.session_state.selected_language)
        )
        lang = translations[st.session_state.selected_language]
        st.caption("Tip: Switch language for local guidance (Odia/Hindi supported).")

        if not assets_loaded or model is None:
            st.info("⚙️ Demo Mode: AI model unavailable, using clinical rules; hospitals and emergency features still work.")

        st.subheader("👤 Your Information")
        st.session_state.user_age = st.number_input("Age | ବୟସ", min_value=1, max_value=120, value=int(st.session_state.user_age))
        st.session_state.user_gender = st.selectbox(
            "Gender | ଲିଙ୍ଗ", ["Male | ପୁରୁଷ","Female | ମହିଳା","Other | ଅନ୍ୟ"],
            index=0 if st.session_state.user_gender.startswith("Male")
                   else 1 if st.session_state.user_gender.startswith("Female") else 2
        )

        st.subheader("📍 Location")
        states = list(location_data.keys())
        st.session_state.user_state = st.selectbox("State | ରାଜ୍ୟ", states, index=states.index(st.session_state.user_state))
        dlist = location_data[st.session_state.user_state]["districts"]
        st.session_state.user_district = st.selectbox("District | ଜିଲ୍ଲା", dlist,
                                                      index=dlist.index(st.session_state.user_district) if st.session_state.user_district in dlist else 0)

        st.subheader("✅ Consent")
        st.session_state.consent_ok = st.checkbox(
            "I understand this is informational and not medical advice",
            value=bool(st.session_state.get("consent_ok", False))
        )

        st.subheader("🛠 System Status")
        st.write(f"🤖 Model: {'Active' if assets_loaded and model is not None else 'Demo Mode'}")

    lang = translations[st.session_state.selected_language]
    tab1,tab2,tab3,tab4,tab5 = st.tabs([
        f"🩺 {lang['symptom_analysis']}",
        "🤖 AI Chatbot",
        f"🏥 {lang['hospitals_tab']}",
        f"🚨 {lang['emergency_tab']}",
        "📊 Analytics"
    ])
    with tab1: render_symptom_analyzer(lang)

    # TAB 2: AI Chatbot (integrated like app.py)
    with tab2:
        st.markdown("## 🤖 AI Health Chatbot")
        st.caption("Ask about symptoms, diseases, treatments, or general health guidance")
        st.components.v1.html("""
        <script>
        (function(){if(!window.chatbase||window.chatbase("getState")!=="initialized"){window.chatbase=(...arguments)=>{if(!window.chatbase.q){window.chatbase.q=[]}window.chatbase.q.push(arguments)};window.chatbase=new Proxy(window.chatbase,{get(target,prop){if(prop==="q"){return target.q}return(...args)=>target(prop,...args)}})}const onLoad=function(){const script=document.createElement("script");script.src="https://www.chatbase.co/embed.min.js";script.id="Dz8_jk3cFEzyMU8gHx0dx";script.domain="www.chatbase.co";document.body.appendChild(script)};if(document.readyState==="complete"){onLoad()}else{window.addEventListener("load",onLoad)}})();
        </script>
        """, height=600)

    with tab3: render_hospitals_tab(st.session_state.user_state, st.session_state.user_district)
    with tab4: render_emergency_tab()
    with tab5: render_analytics()

if __name__ == "__main__":
    main()

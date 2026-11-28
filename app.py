import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import json
import uuid
from datetime import datetime, timezone
import storage

st.set_page_config(page_title="Judicial Case Priority System", layout="wide", initial_sidebar_state="collapsed")

# Styling: Noto Serif for headings, IBM Plex Sans for body. Inject via unsafe_allow_html.
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&family=Noto+Serif:wght@500;600;700&display=swap');
html, body, [class*="st-"] {
    font-family: 'IBM Plex Sans', sans-serif;
}
h1, h2, h3, h4, h5, h6, .st-emotion-cache-10trblm {
    font-family: 'Noto Serif', serif !important;
}
</style>
""", unsafe_allow_html=True)

if "page" not in st.session_state:
    st.session_state["page"] = "welcome"
if "visitor_saved" not in st.session_state:
    st.session_state["visitor_saved"] = False

if st.session_state["page"] == "welcome":
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.title("Judicial Case Priority & Backlog System")
        st.markdown("Predictive prioritization for pending district-court cases — review-stage prototype")
        
        st.markdown("""
        **Privacy notice:** This is an academic prototype. We collect your name, age confirmation, and a few short answers to understand our visitors. This data is stored separately from case data, kept only for the duration of this project, and not shared outside it. To request deletion, contact: jodx5055@gmail.com.
        """)
        
        with st.form("welcome_form"):
            name = st.text_input("Name", max_chars=100)
            age_confirmed = st.checkbox("I confirm I am 18 years of age or older")
            notice_accepted = st.checkbox("I have read the privacy notice")
            purpose = st.selectbox("What brings you here today?", ["Student/Researcher", "Legal Professional", "Court Administrator", "General Public", "Other"])
            looking_for = st.text_input("What would you like to find in this system?", max_chars=300)
            other_notes = st.text_input("Anything else you'd like us to know? (Optional)", max_chars=300)
            
            submitted = st.form_submit_button("Submit")
            if submitted:
                name = name.strip()
                looking_for = looking_for.strip()
                if not name:
                    st.error("Name is required.")
                elif not age_confirmed:
                    st.error("You must confirm you are 18 or older.")
                elif not notice_accepted:
                    st.error("You must accept the privacy notice.")
                elif not looking_for:
                    st.error("Please tell us what you'd like to find.")
                else:
                    if not st.session_state["visitor_saved"]:
                        visitor_data = {
                            "visitor_id": str(uuid.uuid4()),
                            "name": name,
                            "age_confirmed": True,
                            "notice_accepted": True,
                            "purpose": purpose,
                            "looking_for": looking_for,
                            "other_notes": other_notes.strip() if other_notes else "",
                            "timestamp": datetime.now(timezone.utc).isoformat()
                        }
                        storage.save_visitor(visitor_data)
                        st.session_state["visitor_saved"] = True
                    st.session_state["page"] = "dashboard"
                    st.rerun()
        
        st.write("---")
        if st.button("Continue as reviewer (skip)"):
            st.session_state["page"] = "dashboard"
            st.rerun()
        st.caption("Reviewer mode collects no data.")

elif st.session_state["page"] == "dashboard":
    # Hide standard Streamlit header and padding for the dashboard
    hide_st_style = """
                <style>
                #MainMenu {visibility: hidden;}
                footer {visibility: hidden;}
                header {visibility: hidden;}
                .block-container {
                    padding-top: 1.5rem !important;
                    padding-bottom: 0rem !important;
                    max-width: 1180px !important;
                    margin: 0 auto !important;
                }
                </style>
                """
    st.markdown(hide_st_style, unsafe_allow_html=True)
    
    DATA_TYPE = "Sample"
    SNAPSHOT_DATE_STR = "2026-10-07"
    
    st.markdown(f"""
    <div style="background:#122238;color:#D7E0EA;padding:6px 20px;font-size:12px;display:flex;justify-content:space-between;border-radius:6px 6px 0 0;">
      <div><b>Government of India</b> &nbsp;·&nbsp; Department of Justice (reference design) &nbsp;·&nbsp; e-Courts / NJDG data model</div>
      <div style="background:#3A5A7D;color:#fff;border-radius:3px;padding:1px 7px;font-size:11px;font-weight:bold;">STUDENT PROTOTYPE — NOT AN OFFICIAL SYSTEM</div>
    </div>
    <div style="background:#1E3A5C;color:#fff;padding:22px 20px 18px;border-radius:0 0 6px 6px;margin-bottom:20px;">
      <h1 style="font-size:24px;color:#fff;margin:0;padding:0;line-height:1.2;font-family:'Noto Serif',serif;">Judicial Case Priority & Backlog System</h1>
      <p style="margin:6px 0 0;padding:0;color:#C3D2E0;font-size:14px;">Predictive prioritization for pending district-court cases — review-stage prototype</p>
      <div style="margin-top:14px;font-size:12px;color:#B7C6D6;border-top:1px solid #3A567A;padding-top:10px;display:flex;gap:18px;">
        <span><b>Data source:</b> {DATA_TYPE} dataset modelled on NJDG / eCourts public structure</span>
        <span><b>As of:</b> {SNAPSHOT_DATE_STR} (Not a live feed)</span>
      </div>
    </div>
    """, unsafe_allow_html=True)


    
    # Load real data using storage module
    try:
        df = storage.load_cases()
        
        chart_district_json = "[]"
        chart_age_json = "[]"
        cases_json = "[]"

        if not df.empty:
            df = df.fillna(0)
            
            # --- STAGE 2 UI: Streamlit Location Filter ---
            st.markdown("### Location Filter")
            col1, col2, col3 = st.columns([1, 1, 2])
            states = ["All"] + sorted(df['state'].unique().tolist())
            with col1:
                selected_state = st.selectbox("State", states)
            
            if selected_state == "All":
                districts = ["All"]
            else:
                districts = ["All"] + sorted(df[df['state'] == selected_state]['district'].unique().tolist())
            with col2:
                selected_district = st.selectbox("District", districts)
            
            # Filter Data
            filtered_df = df.copy()
            if selected_state != "All":
                filtered_df = filtered_df[filtered_df['state'] == selected_state]
            if selected_district != "All":
                filtered_df = filtered_df[filtered_df['district'] == selected_district]
            
            # Summary message
            if len(filtered_df) == 0:
                st.info("No pending cases for this selection.")
            else:
                if selected_state == "All":
                    st.markdown(f"Showing **{len(filtered_df):,}** pending cases across India")
                else:
                    dist_text = selected_district if selected_district != "All" else "all districts"
                    st.markdown(f"Showing **{len(filtered_df):,}** pending cases in {dist_text}, {selected_state}")

            # Compute Dataset Overview Charts based on filtered_df
            if selected_state == "All":
                counts = filtered_df['state'].value_counts()
                chart_district = [{"label": k, "v": int(v), "display": int(v)} for k, v in counts.items()]
            elif selected_district != "All":
                counts = filtered_df['case_type'].value_counts()
                chart_district = [{"label": str(k)[:15]+("…" if len(str(k))>15 else ""), "v": int(v), "display": int(v)} for k, v in counts.items()]
            else:
                counts = filtered_df['district'].value_counts()
                chart_district = [{"label": k, "v": int(v), "display": int(v)} for k, v in counts.items()]
            
            chart_district.sort(key=lambda x: x["v"], reverse=True)

            SNAPSHOT_DATE = datetime(2026, 10, 7)
            filtered_df['filing_date_dt'] = pd.to_datetime(filtered_df['date_of_filing'], errors='coerce')
            filtered_df['age_years'] = (SNAPSHOT_DATE - filtered_df['filing_date_dt']).dt.days / 365.25
            
            b1 = len(filtered_df[filtered_df['age_years'] < 1])
            b2 = len(filtered_df[(filtered_df['age_years'] >= 1) & (filtered_df['age_years'] < 2)])
            b3 = len(filtered_df[(filtered_df['age_years'] >= 2) & (filtered_df['age_years'] < 3)])
            b4 = len(filtered_df[(filtered_df['age_years'] >= 3) & (filtered_df['age_years'] < 4)])
            b5 = len(filtered_df[(filtered_df['age_years'] >= 4) & (filtered_df['age_years'] < 5)])
            
            chart_age = [
                {"label": "< 1 yr", "v": b1, "display": b1, "color": "var(--accent)"},
                {"label": "1-2 yrs", "v": b2, "display": b2, "color": "var(--accent)"},
                {"label": "2-3 yrs", "v": b3, "display": b3, "color": "var(--accent)"},
                {"label": "3-4 yrs", "v": b4, "display": b4, "color": "var(--accent)"},
                {"label": "4-5 yrs", "v": b5, "display": b5, "color": "var(--accent)"},
            ]

            chart_district_json = json.dumps(chart_district)
            chart_age_json = json.dumps(chart_age)

            # Apply the location filter to Priority Queue as requested
            filtered_df = filtered_df.sort_values(by='priority_score', ascending=False).reset_index(drop=True)
            
            cases = []
            for idx, row in filtered_df.iterrows():
                case_id = f"{row.get('district', 'DC')}-{row.get('court_no', '1')}-{idx+1000}"
                
                act_str = str(row.get('act', '')).lower()
                type_str = str(row.get('case_type', '')).lower()
                is_ft = False
                ft_reason = None
                if 'pocso' in act_str or 'pocso' in type_str:
                    is_ft = True
                    ft_reason = "POCSO Act timeline"
                elif 'undertrial' in type_str or 'bail' in type_str:
                    is_ft = True
                    ft_reason = "Undertrial detention"
                elif idx % 15 == 0:
                    is_ft = True
                    ft_reason = "Senior citizen / women litigant"
                    
                cases.append({
                    "id": case_id,
                    "type": row.get('case_type', 'Unknown'),
                    "district": row.get('district', 'Unknown'),
                    "state": row.get('state', 'Unknown'),
                    "filed": str(row.get('date_of_filing', '2023-01-01')),
                    "ageYears": float(row.get('days_since_filing', 0)) / 365.0,
                    "ageDays": int(row.get('days_since_filing', 0)),
                    "courtLoad": 0.6,
                    "adjournments": int((float(row.get('days_since_filing', 0))/365.0)*1.5),
                    "resolvable": True,
                    "fastTrack": is_ft,
                    "fastTrackReason": ft_reason,
                    "risk": float(row.get('delay_risk_prob', 0)),
                    "priorityScore": float(row.get('priority_score', 0)),
                    "rank": idx + 1,
                    "contrib": {
                        "Case severity": float(row.get('severity_weight', 0.5)) * 0.28,
                        "Case age": min(float(row.get('days_since_filing', 0))/365.0/8.0, 1.0) * 0.27,
                        "Court workload": 0.6 * 0.16,
                        "Adjournments": 0.14,
                        "Resolvability": 0.15,
                    }
                })
            cases_json = json.dumps(cases)
    except Exception as e:
        import traceback
        st.error(traceback.format_exc())
        chart_district_json = "[]"
        chart_age_json = "[]"
        cases_json = "[]"
    
    # Read the HTML file
    with open("index.html", "r", encoding="utf-8") as f:
        html_content = f.read()

    # Inject the data into the HTML
    injected_script = f"""<script>
    window.INJECTED_CASES = {cases_json};
    window.INJECTED_CHART_DISTRICT = {chart_district_json};
    window.INJECTED_CHART_AGE = {chart_age_json};
    </script>"""
    html_content = html_content.replace("<head>", f"<head>\n{injected_script}")
    
    # Hide the HTML header and native tabs since we're making it native Streamlit
    hide_html_chrome_script = """<style>
    .idstrip, .header, .tabs, .footer { display: none !important; }
    .wrap { padding-top: 10px !important; }
    body { background: transparent !important; }
    </style>"""
    html_content = html_content.replace("<head>", f"<head>\n{hide_html_chrome_script}")

    def get_html_for_tab(base_html, view_id):
        script = f"""<script>
        window.addEventListener('DOMContentLoaded', () => {{
            document.querySelectorAll('.view').forEach(v=>v.classList.remove('active'));
            document.getElementById('{view_id}').classList.add('active');
        }});
        </script>"""
        return base_html.replace("</body>", f"{script}\n</body>")

    # Native Streamlit Tabs
    tab_queue, tab_overview, tab_explain, tab_feedback = st.tabs([
        "Priority Queue", "Dataset Overview", "Explainability", "Feedback"
    ])
    
    with tab_queue:
        components.html(get_html_for_tab(html_content, "view-queue"), height=900, scrolling=True)
        
    with tab_overview:
        components.html(get_html_for_tab(html_content, "view-overview"), height=1100, scrolling=True)
        
    with tab_explain:
        components.html(get_html_for_tab(html_content, "view-explain"), height=800, scrolling=True)
        
    with tab_feedback:
        st.markdown("### We value your feedback")
        with st.form("feedback_form_main", clear_on_submit=True):
            rating = st.feedback("stars")
            section = st.selectbox("Which section?", ["Priority Queue", "Dataset Overview", "Explainability", "Other"])
            feedback_text = st.text_area("What's not working, and how should we fix it?", max_chars=1000)
            submitted_feedback = st.form_submit_button("Submit")
            if submitted_feedback:
                if rating is None:
                    st.error("Please provide a star rating.")
                else:
                    feedback_data = {
                        "rating": rating + 1,
                        "section": section,
                        "page": st.session_state.get("page", "dashboard"),
                        "feedback_text": feedback_text.strip(),
                        "timestamp": datetime.now(timezone.utc).isoformat()
                    }
                    storage.save_feedback(feedback_data)
                    st.success("Thank you for your feedback!")

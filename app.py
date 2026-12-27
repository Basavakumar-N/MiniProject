import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import json
import uuid
from datetime import date, datetime, timezone
import scoring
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

    @st.cache_resource
    def get_scoring_model():
        return scoring.load_model()

    dataset_meta = storage.load_dataset_meta()
    added_count = storage.get_added_case_count()
    if dataset_meta.get("mode") == "custom":
        DATA_TYPE = f"Uploaded dataset ({dataset_meta.get('dataset_name', 'custom.csv')})"
        if added_count:
            DATA_TYPE += f" + {added_count} added case(s)"
        SNAPSHOT_DATE_STR = f"{dataset_meta.get('cutoff_date', date.today().isoformat())} (Reference date)"
    else:
        DATA_TYPE = f"Synthetic + {added_count} added case(s)" if added_count else "Synthetic"
        SNAPSHOT_DATE_STR = "2020-12-31 (Dataset cutoff)"

    st.markdown(f"""
    <div style="background:#122238;color:#D7E0EA;padding:6px 20px;font-size:12px;display:flex;justify-content:space-between;border-radius:6px 6px 0 0;">
      <div><b>Government of India</b> &nbsp;·&nbsp; Department of Justice (reference design) &nbsp;·&nbsp; e-Courts / NJDG data model</div>
      <div style="background:#3A5A7D;color:#fff;border-radius:3px;padding:1px 7px;font-size:11px;font-weight:bold;">STUDENT PROTOTYPE — NOT AN OFFICIAL SYSTEM</div>
    </div>
    <div style="background:#1E3A5C;color:#fff;padding:22px 20px 18px;border-radius:0 0 6px 6px;margin-bottom:20px;">
      <h1 style="font-size:24px;color:#fff;margin:0;padding:0;line-height:1.2;font-family:'Noto Serif',serif;">Judicial Case Priority & Backlog System</h1>
      <p style="margin:6px 0 0;padding:0;color:#C3D2E0;font-size:14px;">Predictive prioritization for pending district-court cases — review-stage prototype</p>
      <div style="margin-top:14px;font-size:12px;color:#B7C6D6;border-top:1px solid #3A567A;padding-top:10px;display:flex;gap:18px;flex-wrap:wrap;">
        <span><b>Data source:</b> {DATA_TYPE}</span>
        <span><b>As of:</b> {SNAPSHOT_DATE_STR}</span>
      </div>
    </div>
    """, unsafe_allow_html=True)

    if st.session_state.get("last_added_notice"):
        st.success(st.session_state.pop("last_added_notice"))

    # Load active cases (default or uploaded custom dataset + any added cases)
    try:
        df = storage.load_active_cases()
        shap_payload = storage.load_active_shap_payload()
        shap_per_case = shap_payload.get("per_case", {})
        shap_global_json = json.dumps(shap_payload.get("global_top", []))

        # --- Add Case / Upload Dataset Panel ---
        existing_states = sorted(df["state"].dropna().astype(str).unique().tolist()) if not df.empty else [
            "Delhi", "Karnataka", "Maharashtra", "Uttar Pradesh"
        ]
        existing_districts = sorted(df["district"].dropna().astype(str).unique().tolist()) if not df.empty else [
            "Bengaluru Urban", "Mumbai", "New Delhi", "Pune"
        ]

        header_col, reset_col = st.columns([4, 1])
        with header_col:
            expander_label = "➕ Add New Case or Upload Dataset to Prioritize"
        with reset_col:
            if storage.has_custom_or_added_data():
                if st.button("Reset to Default Dataset", use_container_width=True):
                    storage.reset_custom_data()
                    st.session_state["last_added_notice"] = "Restored the default 1,891-case synthetic dataset."
                    st.rerun()

        with st.expander(expander_label, expanded=False):
            add_tab, upload_tab = st.tabs(["Add Single Case", "Upload Dataset (CSV)"])

            with add_tab:
                with st.form("add_single_case_form", clear_on_submit=False):
                    c1, c2, c3 = st.columns(3)
                    with c1:
                        case_id_input = st.text_input("Case ID (Optional)", placeholder="Auto-generated if blank")
                        state_choice = st.selectbox("State", existing_states + ["Other (custom)"])
                        custom_state = st.text_input("Custom State (if Other)", placeholder="e.g., Tamil Nadu")
                    with c2:
                        district_choice = st.selectbox("District", existing_districts + ["Other (custom)"])
                        custom_district = st.text_input("Custom District (if Other)", placeholder="e.g., Chennai")
                        court_no_input = st.number_input("Court No.", min_value=1, max_value=100, value=1, step=1)
                    with c3:
                        case_type_options = [
                            "Criminal Case",
                            "Writ Petition",
                            "Family Dispute",
                            "Civil Suit",
                            "Motor Accident Claim",
                            "Other (custom)",
                        ]
                        case_type_choice = st.selectbox("Case Type", case_type_options)
                        custom_case_type = st.text_input("Custom Case Type (if Other)", placeholder="e.g., Commercial Suit")
                        act_options = [
                            "IPC",
                            "Motor Vehicles Act",
                            "Hindu Marriage Act",
                            "Negotiable Instruments Act",
                            "POCSO Act",
                            "Unknown",
                            "Other (custom)",
                        ]
                        act_choice = st.selectbox("Act", act_options)
                        custom_act = st.text_input("Custom Act (if Other)", placeholder="e.g., NDPS Act")

                    d1, d2, d3 = st.columns(3)
                    with d1:
                        section_input = st.text_input("Section", value="Sec_100", help="Use e.g. Sec_302 or 302 for IPC sections.")
                    with d2:
                        default_filing = date(2019, 6, 15) if dataset_meta.get("mode") == "default" else date.today()
                        filing_date_input = st.date_input(
                            "Date of Filing",
                            value=default_filing,
                            min_value=date(2010, 1, 1),
                            max_value=date.today(),
                        )
                    with d3:
                        default_ref = scoring.DEFAULT_CUTOFF_DATE if dataset_meta.get("mode") == "default" else date.today()
                        ref_date_input = st.date_input(
                            "Reference / As-Of Date",
                            value=default_ref,
                            min_value=date(2010, 1, 1),
                            max_value=date.today(),
                            help="Pending duration is computed up to this date (auto-switches to today if filing date is after 2020-12-31).",
                        )

                    statutory_ft = st.checkbox(
                        "Statutorily mandated fast-track (e.g., Senior Citizen / Court-ordered urgent listing)"
                    )
                    submitted_case = st.form_submit_button("Add Case & Prioritize", type="primary")

                    if submitted_case:
                        final_state = custom_state.strip() if state_choice == "Other (custom)" else state_choice
                        final_district = custom_district.strip() if district_choice == "Other (custom)" else district_choice
                        final_case_type = custom_case_type.strip() if case_type_choice == "Other (custom)" else case_type_choice
                        final_act = custom_act.strip() if act_choice == "Other (custom)" else act_choice

                        if not final_state or not final_district or not final_case_type:
                            st.error("State, District, and Case Type are required.")
                        else:
                            eff_ref = ref_date_input
                            if filing_date_input > eff_ref:
                                eff_ref = max(date.today(), filing_date_input)

                            case_payload = {
                                "case_id": case_id_input.strip(),
                                "state": final_state,
                                "district": final_district,
                                "court_no": int(court_no_input),
                                "case_type": final_case_type,
                                "act": final_act or "Unknown",
                                "section": section_input.strip() or "Unknown",
                                "date_of_filing": filing_date_input.isoformat(),
                                "statutory_fast_track": bool(statutory_ft),
                            }
                            with st.spinner("Scoring and prioritizing case..."):
                                model = get_scoring_model()
                                scored_row, shap_reasons = scoring.score_single_case(
                                    case_payload, reference_date=eff_ref, model=model
                                )
                                saved_rows = storage.append_added_cases(scored_row, {"0": shap_reasons})
                                new_cid = saved_rows.iloc[0]["case_id"]

                                # Compute rank in the updated active queue
                                updated_df = storage.load_active_cases()
                                ft_res = updated_df.apply(scoring.classify_fast_track, axis=1)
                                updated_df["fast_track"] = [r[0] for r in ft_res]
                                updated_df = updated_df.sort_values(
                                    by=["fast_track", "priority_score", "days_since_filing"],
                                    ascending=[False, False, False],
                                ).reset_index(drop=True)
                                match_idx = updated_df.index[updated_df["case_id"] == new_cid].tolist()
                                new_rank = (match_idx[0] + 1) if match_idx else 1

                                row0 = scored_row.iloc[0]
                                cat_label = (
                                    f"Fast-track ({row0['fast_track_reason']})"
                                    if bool(row0["fast_track"])
                                    else "Standard"
                                )
                                st.session_state["last_added_notice"] = (
                                    f"Added & prioritized case **{new_cid}** — "
                                    f"Rank **#{new_rank:,} of {len(updated_df):,}** | "
                                    f"Priority Score: **{row0['priority_score']:.1f} / 100** | "
                                    f"Delay Risk: **{row0['delay_risk_prob'] * 100:.0f}%** | "
                                    f"Category: **{cat_label}**"
                                )
                            st.rerun()

            with upload_tab:
                st.markdown(
                    "Upload a CSV containing cases with columns: "
                    "`state`, `district`, `court_no`, `case_type`, `date_of_filing` "
                    "(plus optional `act`, `section`, `date_of_decision`, `case_id`). "
                    "If `date_of_decision` is included, only pending rows (empty decision date) are prioritized."
                )
                sample_csv = (
                    "case_id,state,district,court_no,case_type,act,section,date_of_filing,date_of_decision\n"
                    "NEW-CR-101,Maharashtra,Pune,4,Criminal Case,IPC,Sec_302,2019-08-14,\n"
                    "NEW-PO-102,Karnataka,Bengaluru Urban,2,Criminal Case,POCSO Act,Sec_4,2020-02-10,\n"
                    "NEW-WR-103,Delhi,New Delhi,7,Writ Petition,Constitution,Art_226,2019-11-05,\n"
                    "NEW-CV-104,Uttar Pradesh,Lucknow,3,Civil Suit,Unknown,Sec_9,2020-06-20,\n"
                    "DEC-CL-105,Maharashtra,Mumbai,1,Motor Accident Claim,Motor Vehicles Act,Sec_166,2018-03-11,2020-09-01\n"
                )
                st.download_button(
                    "Download Sample CSV Template",
                    data=sample_csv,
                    file_name="sample_court_cases.csv",
                    mime="text/csv",
                )
                uploaded_file = st.file_uploader("Upload CSV dataset", type=["csv"], key="dataset_csv_uploader")
                import_mode = st.radio(
                    "Import mode",
                    [
                        "Append pending cases to current queue",
                        "Replace dashboard dataset with uploaded CSV",
                    ],
                    horizontal=True,
                )
                auto_cutoff = st.checkbox(
                    "Auto-detect reference date (2020-12-31 for historical data up to 2020, today for newer filings)",
                    value=True,
                )
                manual_cutoff = None
                if not auto_cutoff:
                    manual_cutoff = st.date_input(
                        "Reference / As-Of Date",
                        value=date.today(),
                        min_value=date(2010, 1, 1),
                        max_value=date.today(),
                    )

                if st.button("Upload & Prioritize Dataset", type="primary", disabled=(uploaded_file is None)):
                    try:
                        raw_upload_df = pd.read_csv(uploaded_file)
                        with st.spinner("Validating, scoring with ML model, and computing SHAP explanations..."):
                            prepared_df, prep_summary = scoring.normalize_and_prepare_cases(
                                raw_upload_df, reference_date=manual_cutoff
                            )
                            model = get_scoring_model()
                            scored_upload_df = scoring.score_cases(prepared_df, model=model)
                            shap_upload = scoring.compute_shap_explanations(
                                scored_upload_df, model=model, max_per_case=2500
                            )

                            if import_mode.startswith("Replace"):
                                meta = {
                                    "mode": "custom",
                                    "dataset_name": uploaded_file.name,
                                    "cutoff_date": prep_summary["reference_date"],
                                    "pending_rows": prep_summary["pending_rows"],
                                    "decided_rows": prep_summary["decided_rows"],
                                }
                                storage.save_custom_dataset(scored_upload_df, meta, shap_upload)
                                top_row = scored_upload_df.iloc[0]
                                st.session_state["last_added_notice"] = (
                                    f"Loaded & prioritized **{prep_summary['pending_rows']:,}** pending case(s) "
                                    f"from `{uploaded_file.name}` "
                                    f"(skipped {prep_summary['decided_rows']:,} decided, "
                                    f"{prep_summary['invalid_date_rows']:,} invalid-date row(s)). "
                                    f"Top priority: **{top_row['case_type']}** in **{top_row['district']}** "
                                    f"(Score: **{top_row['priority_score']:.1f} / 100**)."
                                )
                            else:
                                storage.append_added_cases(scored_upload_df, shap_upload["per_case"])
                                top_row = scored_upload_df.iloc[0]
                                st.session_state["last_added_notice"] = (
                                    f"Appended & prioritized **{prep_summary['pending_rows']:,}** pending case(s) "
                                    f"from `{uploaded_file.name}` "
                                    f"(skipped {prep_summary['decided_rows']:,} decided row(s)). "
                                    f"Highest-scored added case: **{top_row['case_type']}** in **{top_row['district']}** "
                                    f"(Score: **{top_row['priority_score']:.1f} / 100**)."
                                )
                        st.rerun()
                    except Exception as upload_err:
                        st.error(f"Could not process uploaded dataset: {upload_err}")

        chart_district_json = "[]"
        chart_age_json = "[]"
        cases_json = "[]"
        cases = []

        if not df.empty:
            df = df.copy()
            df['row_idx'] = df.index
            df = df.fillna({'act': 'Unknown', 'section': 'Unknown'})

            # Court-level pending backlog across full dataset
            court_loads = df.groupby(['state', 'district', 'court_no']).size().to_dict()

            # Statutory / policy fast-track classification
            ft_results = df.apply(scoring.classify_fast_track, axis=1)
            df['fast_track'] = [r[0] for r in ft_results]
            df['fast_track_reason'] = [r[1] for r in ft_results]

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

            SNAPSHOT_DATE = datetime(2020, 12, 31)
            if 'days_since_filing' in filtered_df.columns:
                filtered_df['age_years'] = pd.to_numeric(filtered_df['days_since_filing'], errors='coerce').fillna(0) / 365.25
            else:
                filtered_df['filing_date_dt'] = pd.to_datetime(filtered_df['date_of_filing'], errors='coerce')
                filtered_df['age_years'] = (SNAPSHOT_DATE - filtered_df['filing_date_dt']).dt.days / 365.25
            
            b1 = len(filtered_df[filtered_df['age_years'] < 1.0])
            b2 = len(filtered_df[(filtered_df['age_years'] >= 1.0) & (filtered_df['age_years'] < 1.5)])
            b3 = len(filtered_df[(filtered_df['age_years'] >= 1.5) & (filtered_df['age_years'] <= 2.0)])
            b4 = len(filtered_df[(filtered_df['age_years'] > 2.0) & (filtered_df['age_years'] <= 3.0)])
            b5 = len(filtered_df[filtered_df['age_years'] > 3.0])
            
            chart_age = [
                {"label": "< 1 yr", "v": b1, "display": b1, "color": "var(--accent)"},
                {"label": "1-1.5 yrs", "v": b2, "display": b2, "color": "var(--accent)"},
                {"label": "1.5-2 yrs", "v": b3, "display": b3, "color": "var(--accent)"},
                {"label": "2-3 yrs", "v": b4, "display": b4, "color": "var(--accent)"},
                {"label": "> 3 yrs", "v": b5, "display": b5, "color": "var(--accent)"},
            ]

            chart_district_json = json.dumps(chart_district)
            chart_age_json = json.dumps(chart_age)

            # Fast-track cases first, then priority_score descending, then age descending
            filtered_df = filtered_df.sort_values(
                by=['fast_track', 'priority_score', 'days_since_filing'],
                ascending=[False, False, False]
            ).reset_index(drop=True)
            
            for idx, row in filtered_df.iterrows():
                raw_cid = row.get('case_id')
                case_id = (
                    str(raw_cid).strip()
                    if pd.notna(raw_cid) and str(raw_cid).strip()
                    else f"{row.get('district', 'DC')}-{row.get('court_no', '1')}-{int(row['row_idx'])+1000}"
                )
                court_no_val = int(pd.to_numeric(row.get('court_no', 1), errors='coerce') or 1)
                c_load = int(court_loads.get((row.get('state'), row.get('district'), row.get('court_no')), 1))
                days_pending = int(pd.to_numeric(row.get('days_since_filing', 0), errors='coerce') or 0)
                risk_prob = float(row.get('delay_risk_prob', 0))
                norm_days = float(row.get('normalized_days', 0))
                sev_weight = float(row.get('severity_weight', 0.5))
                shap_key = str(row.get('_shap_key', int(row['row_idx'])))

                cases.append({
                    "id": case_id,
                    "type": row.get('case_type', 'Unknown'),
                    "act": str(row.get('act', 'Unknown')),
                    "section": str(row.get('section', 'Unknown')),
                    "courtNo": court_no_val,
                    "district": row.get('district', 'Unknown'),
                    "state": row.get('state', 'Unknown'),
                    "filed": str(row.get('date_of_filing', '2019-01-01')),
                    "ageYears": float(days_pending) / 365.25,
                    "ageDays": days_pending,
                    "courtLoad": c_load,
                    "fastTrack": bool(row['fast_track']),
                    "fastTrackReason": row['fast_track_reason'],
                    "risk": risk_prob,
                    "priorityScore": float(row.get('priority_score', 0)),
                    "rank": idx + 1,
                    "isAdded": (row.get('_source') == 'added'),
                    "contrib": {
                        "Delay risk (40%)": round(risk_prob * 0.40, 4),
                        "Pending duration (30%)": round(norm_days * 0.30, 4),
                        "Case severity (30%)": round(sev_weight * 0.30, 4),
                    },
                    "shapReasons": shap_per_case.get(shap_key, []),
                })
            cases_json = json.dumps(cases)
    except Exception as e:
        import traceback
        st.error(traceback.format_exc())
        chart_district_json = "[]"
        chart_age_json = "[]"
        cases_json = "[]"
        shap_global_json = "[]"
        cases = []
    
    # Read the HTML file
    with open("index.html", "r", encoding="utf-8") as f:
        html_content = f.read()

    # Inject the data into the HTML
    injected_script = f"""<script>
    window.INJECTED_CASES = {cases_json};
    window.INJECTED_CHART_DISTRICT = {chart_district_json};
    window.INJECTED_CHART_AGE = {chart_age_json};
    window.INJECTED_SHAP_GLOBAL = {shap_global_json};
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
        with st.expander("Administrator Override Log — Record Scheduling Decision", expanded=False):
            if cases:
                case_options = [f"#{c['rank']} | {c['id']} ({c['type']})" for c in cases[:150]]
                selected_label = st.selectbox("Select Case (Top 150 in current view)", case_options, key="override_case_select")
                selected_idx = case_options.index(selected_label)
                selected_case = cases[selected_idx]
                action = st.selectbox(
                    "Override Action",
                    [
                        "Accept recommended priority",
                        "Move up — hearing requested urgently",
                        "Move down — adjournment requested",
                        "Reassign to another bench",
                    ],
                    key="override_action_select",
                )
                reason = st.text_input("Reason / Judicial Note (Optional)", max_chars=250, key="override_reason_input")
                if st.button("Log Override Decision", key="save_override_btn"):
                    storage.save_override({
                        "override_id": str(uuid.uuid4()),
                        "case_id": selected_case["id"],
                        "recommended_rank": selected_case["rank"],
                        "action": action,
                        "reason": reason.strip(),
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                    })
                    st.success(f"Override logged for {selected_case['id']}.")
                existing_overrides = storage.load_overrides()
                if not existing_overrides.empty:
                    st.markdown("**Recent Logged Overrides**")
                    st.dataframe(existing_overrides.tail(10).iloc[::-1], use_container_width=True, hide_index=True)
            else:
                st.info("No cases available to override in the current filter.")
        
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

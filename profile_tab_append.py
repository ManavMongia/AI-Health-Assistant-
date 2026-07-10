
# This file is just a staging script — actual content appended below
PROFILE_TAB_CODE = '''

# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 – PROFILE
# ══════════════════════════════════════════════════════════════════════════════
with tab_profile:
    ap_full = active_profile()

    # ── Back button ────────────────────────────────────────────────────────────
    st.markdown(\'<div class="back-wrap">\', unsafe_allow_html=True)
    if st.button("←  Back to Chat", key="back_profile"):
        st.session_state.go_to_chat = True
        st.rerun()
    st.markdown(\'</div>\', unsafe_allow_html=True)

    # ── Page header ────────────────────────────────────────────────────────────
    bmi_val = round(ap_full["weight"] / ((ap_full["height"]/100)**2), 1)
    bmi_cat = ("Underweight" if bmi_val < 18.5
               else "Normal" if bmi_val < 25
               else "Overweight" if bmi_val < 30
               else "Obese")
    bmi_color = ("#34d399" if bmi_val < 25 else "#fbbf24" if bmi_val < 30 else "#f87171")

    st.markdown(f"""
    <div style=\'display:flex;align-items:center;gap:1.5rem;margin-bottom:2rem;
                 background:linear-gradient(135deg,rgba(255,255,255,.05),rgba(255,255,255,.02));
                 border:1px solid rgba(255,255,255,.08);border-radius:20px;padding:1.5rem 2rem;\'>
        <div style=\'width:72px;height:72px;border-radius:50%;
                    background:linear-gradient(135deg,#06b6d4,#6366f1);
                    display:flex;align-items:center;justify-content:center;
                    font-size:2rem;flex-shrink:0;\'>
            👤
        </div>
        <div style=\'flex:1;\'>
            <div style=\'font-family:Outfit,sans-serif;font-size:1.5rem;font-weight:700;color:#f5f5f7;\'>{ap_full["name"]}</div>
            <div style=\'font-size:.85rem;color:rgba(255,255,255,.45);margin-top:.2rem;\'>
                {ap_full["gender"]} · {ap_full["age"]} yrs · {ap_full["weight"]} kg · {ap_full["height"]} cm
            </div>
        </div>
        <div style=\'text-align:center;background:rgba(255,255,255,.05);
                    border:1px solid rgba(255,255,255,.08);border-radius:14px;padding:.8rem 1.4rem;\'>
            <div style=\'font-size:1.6rem;font-weight:800;color:{bmi_color};\'>{bmi_val}</div>
            <div style=\'font-size:.65rem;color:rgba(255,255,255,.35);letter-spacing:.06em;\'>BMI · {bmi_cat}</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Edit form ──────────────────────────────────────────────────────────────
    BLOOD_TYPES = ["", "A+", "A−", "B+", "B−", "AB+", "AB−", "O+", "O−"]

    with st.form("full_profile_form", clear_on_submit=False):
        st.markdown("### 🧍 Personal Details")
        c1, c2 = st.columns(2)
        with c1:
            f_name   = st.text_input("Full Name", value=ap_full["name"])
            f_age    = st.number_input("Age", 10, 100, int(ap_full["age"]))
            f_weight = st.number_input("Weight (kg)", 30.0, 250.0, float(ap_full["weight"]), 0.5)
        with c2:
            f_gender = st.selectbox("Gender", ["Male", "Female"],
                                    index=0 if ap_full["gender"] == "Male" else 1)
            f_height = st.number_input("Height (cm)", 100.0, 250.0, float(ap_full["height"]), 0.5)
            f_blood  = st.selectbox("Blood Type", BLOOD_TYPES,
                                    index=BLOOD_TYPES.index(ap_full.get("blood_type",""))
                                    if ap_full.get("blood_type","") in BLOOD_TYPES else 0)

        st.markdown("---")
        st.markdown("### 🏋️ Fitness & Goals")
        c3, c4 = st.columns(2)
        with c3:
            f_activity = st.selectbox("Activity Level", ACTIVITY_OPTIONS,
                                      index=ACTIVITY_OPTIONS.index(ap_full["activity"]))
        with c4:
            goal_opts  = GOAL_OPTIONS[f_gender]
            f_goal     = st.selectbox("Fitness Goal", goal_opts,
                                      index=goal_opts.index(ap_full["goal"])
                                      if ap_full["goal"] in goal_opts else 0)

        st.markdown("---")
        st.markdown("### 🏥 Medical Information")
        f_conditions  = st.text_area("Medical Conditions / Diagnoses",
                                     value=ap_full.get("conditions",""),
                                     placeholder="e.g. Type 2 Diabetes, Hypertension, Asthma…",
                                     height=90)
        f_allergies   = st.text_area("Allergies",
                                     value=ap_full.get("allergies",""),
                                     placeholder="e.g. Penicillin, Peanuts, Latex…",
                                     height=70)
        f_medications = st.text_area("Current Medications",
                                     value=ap_full.get("medications",""),
                                     placeholder="e.g. Metformin 500 mg, Lisinopril 10 mg…",
                                     height=90)
        f_notes       = st.text_area("Additional Medical Notes",
                                     value=ap_full.get("notes",""),
                                     placeholder="Previous surgeries, family history, lifestyle notes…",
                                     height=90)

        st.markdown("---")
        st.markdown("### 📞 Emergency & Doctor Contact")
        ce1, ce2 = st.columns(2)
        with ce1:
            f_ename  = st.text_input("Emergency Contact Name", value=ap_full.get("emergency_name",""))
            f_dname  = st.text_input("Doctor\'s Name", value=ap_full.get("doctor_name",""))
        with ce2:
            f_ephone = st.text_input("Emergency Phone", value=ap_full.get("emergency_phone",""))
            f_dphone = st.text_input("Doctor\'s Phone / Clinic", value=ap_full.get("doctor_phone",""))

        st.markdown("")
        save_col, _ = st.columns([1, 3])
        with save_col:
            submitted = st.form_submit_button("💾  Save Profile", use_container_width=True, type="primary")

        if submitted:
            ap_full.update({
                "name":           f_name,
                "age":            f_age,
                "weight":         f_weight,
                "height":         f_height,
                "gender":         f_gender,
                "blood_type":     f_blood,
                "activity":       f_activity,
                "goal":           f_goal,
                "conditions":     f_conditions,
                "allergies":      f_allergies,
                "medications":    f_medications,
                "notes":          f_notes,
                "emergency_name": f_ename,
                "emergency_phone":f_ephone,
                "doctor_name":    f_dname,
                "doctor_phone":   f_dphone,
            })
            # Persist back into session state
            for i, p in enumerate(st.session_state.profiles):
                if p["id"] == ap_full["id"]:
                    st.session_state.profiles[i] = ap_full
                    break
            st.success("✅ Profile saved! Your medical AI responses are now personalised.")
            st.rerun()

    # ── Medical summary card ───────────────────────────────────────────────────
    has_medical = any(ap_full.get(k,"") for k in ["conditions","allergies","medications","blood_type"])
    if has_medical:
        st.markdown("---")
        st.markdown("### 📋 Medical Summary")
        rows = []
        if ap_full.get("blood_type"):
            rows.append(("🩸 Blood Type", ap_full["blood_type"]))
        if ap_full.get("conditions"):
            rows.append(("🏥 Conditions", ap_full["conditions"]))
        if ap_full.get("allergies"):
            rows.append(("⚠️ Allergies", ap_full["allergies"]))
        if ap_full.get("medications"):
            rows.append(("💊 Medications", ap_full["medications"]))
        if ap_full.get("emergency_name"):
            rows.append(("🆘 Emergency", f"{ap_full['emergency_name']} — {ap_full.get('emergency_phone','')}"))
        if ap_full.get("doctor_name"):
            rows.append(("👨‍⚕️ Doctor", f"{ap_full['doctor_name']} — {ap_full.get('doctor_phone','')}"))
        cards_html = ""
        for label, val in rows:
            cards_html += f"""
            <div style=\'display:flex;gap:1rem;align-items:flex-start;padding:.75rem 1rem;
                        background:rgba(255,255,255,.03);border:1px solid rgba(255,255,255,.07);
                        border-radius:12px;margin-bottom:.5rem;\'>
                <span style=\'font-size:.9rem;min-width:130px;color:rgba(255,255,255,.45);\'>{label}</span>
                <span style=\'color:#f5f5f7;font-size:.88rem;line-height:1.5;\'>{val}</span>
            </div>"""
        st.markdown(cards_html, unsafe_allow_html=True)

    st.markdown("""
    <p style=\'font-size:.7rem;color:rgba(255,255,255,.2);margin-top:2rem;\'>
        ⚕️ Your profile is stored locally in this browser session.
        Medical information is used only to personalise MediBot\'s responses — never shared externally.
    </p>""", unsafe_allow_html=True)
'''

# Append to medibot.py
with open('/Users/manav/medical chat bot /medibot.py', 'a') as f:
    f.write(PROFILE_TAB_CODE)
print("Profile tab appended successfully")

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

BASE = Path(__file__).parent
FEATURES = ["age", "horizon", "wealth_ratio", "risk_tolerance", "alt_interest"]

# Plan descriptions are inferred from how the training rule weights the features
# (longer horizon, higher risk tolerance and alt interest -> higher plan). Edit to match your report.
PLANS = {
    "Plan A": "แผนระมัดระวัง: เน้นความมั่นคง สภาพคล่องสูง",
    "Plan B": "แผนสมดุล: ผสมสินทรัพย์การเงินเป็นหลัก",
    "Plan C": "แผนเติบโต: รับความเสี่ยงได้มากขึ้น มีสินทรัพย์ระยะยาว",
    "Plan D": "แผนเติบโตและสินทรัพย์ทางเลือก: สนใจสินทรัพย์สะสม/ทางเลือก",
}

st.set_page_config(page_title="OmniWealth Multi-Asset Analyzer", page_icon="📊")


@st.cache_resource
def load_model():
    return joblib.load(BASE / "model.joblib")


@st.cache_data
def load_info():
    with open(BASE / "model_info.json", encoding="utf-8") as f:
        return json.load(f)


model = load_model()
info = load_info()

st.title("OmniWealth Multi-Asset Investment Analyzer")
st.caption("โมเดลแนะนำแผนลงทุน 4 แผน จากโปรไฟล์ผู้ลงทุน (ข้อมูลฝึกเป็นข้อมูลจำลอง ไม่ใช่คำแนะนำทางการเงินจริง)")

# Sidebar: ranges match the training data
st.sidebar.header("โปรไฟล์ผู้ลงทุน")
age = st.sidebar.slider("อายุ (ปี)", 22, 67, 40)
horizon = st.sidebar.slider("ระยะเวลาลงทุน (ปี)", 1, 15, 7)
wealth_ratio = st.sidebar.slider("สัดส่วนเงินลงทุนต่อความมั่งคั่ง", 0.05, 0.75, 0.30, 0.01)
risk_tolerance = st.sidebar.slider("ความเสี่ยงที่รับได้ (1=ต่ำ, 5=สูง)", 1, 5, 3)
alt_interest = st.sidebar.slider("ความสนใจสินทรัพย์ทางเลือก (1–5)", 1, 5, 3)

x = pd.DataFrame([[age, horizon, wealth_ratio, risk_tolerance, alt_interest]], columns=FEATURES)

pred = model.predict(x)[0]
st.subheader(f"แผนที่แนะนำ: {pred}")
st.write(PLANS.get(pred, ""))

if hasattr(model, "predict_proba"):
    proba = pd.Series(model.predict_proba(x)[0], index=model.classes_, name="ความน่าจะเป็น")
    st.bar_chart(proba)
    top = proba.sort_values(ascending=False)
    if top.iloc[0] - top.iloc[1] < 0.15:
        st.warning(f"โมเดลลังเลระหว่าง {top.index[0]} และ {top.index[1]} (ต่างกันน้อยกว่า 15 จุด) ควรใช้วิจารณญาณเพิ่ม")

with st.expander("ข้อมูลโมเดลและข้อจำกัด"):
    st.write(f"โมเดล: **{info['best_model']}** | ความแม่นยำบน test set: **{info['best_test_accuracy_pct']}%**")
    base = next(r for r in info["model_comparison"] if r["model"].startswith("Baseline"))
    st.write(f"Baseline (เดาคลาสที่พบบ่อยสุด): {base['test_accuracy_pct']}%")
    if "fairness_by_age_group" in info:
        st.write("ความแม่นยำแยกตามกลุ่มอายุ:")
        st.dataframe(pd.DataFrame(info["fairness_by_age_group"]).T)
    st.write(
        "ข้อจำกัด: ข้อมูลฝึกเป็นข้อมูลจำลอง เป้าหมายสร้างจากกฎ + noise "
        "ผลที่ได้ใช้สาธิตกระบวนการ ไม่ใช่คำแนะนำลงทุนจริง ไม่มีการเก็บข้อมูลส่วนบุคคล"
    )

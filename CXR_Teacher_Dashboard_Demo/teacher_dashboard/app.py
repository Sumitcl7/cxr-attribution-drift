import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(page_title="CXR Attribution Drift Monitor", page_icon="🩻", layout="wide")

# Frozen, audited NIH experiment results. This dashboard visualizes saved results;
# it does not load checkpoints or perform new inference.
performance = pd.DataFrame([
    {"Architecture":"Swin Tiny","AUROC":0.7235409,"AUPRC":0.5577552,"Accuracy":0.7465753,"F1":0.4861111,"Sensitivity":0.4069767,"Specificity":0.8883491},
    {"Architecture":"XCiT Small","AUROC":0.6954871,"AUPRC":0.5127596,"Accuracy":0.7448630,"F1":0.4697509,"Sensitivity":0.3837209,"Specificity":0.8956311},
    {"Architecture":"VMamba V2 Tiny (V3 run)","AUROC":0.6891017,"AUPRC":0.4998390,"Accuracy":0.5839041,"F1":0.5050920,"Sensitivity":0.7209302,"Specificity":0.5266990},
])
drift = pd.DataFrame([
    ["Swin Tiny","Output probability",0.5723,0.0321,0.0262162,0.001],
    ["Swin Tiny","Embedding",0.9826,0.00875,0.0682960,0.001],
    ["Swin Tiny","Grad-CAM++ attribution",0.6503,0.0403,0.0146259,0.001],
    ["XCiT Small","Output probability",0.6739,0.0210,0.0705166,0.001],
    ["XCiT Small","Embedding",0.9715,0.00897,0.0703332,0.001],
    ["XCiT Small","Grad-CAM++ attribution",0.7396,0.0319,0.0150985,0.002],
    ["VMamba V2 Tiny (V3 run)","Output probability",0.6753,0.0443,0.0730602,0.001],
    ["VMamba V2 Tiny (V3 run)","Embedding",0.9829,0.00646,0.1041097,0.001],
    ["VMamba V2 Tiny (V3 run)","Grad-CAM++ attribution",0.6965,0.0316,0.0490841,0.001],
], columns=["Architecture","Feature space","C2ST AUROC","C2ST SD","MMD²","MMD raw p"])

holm = pd.DataFrame([
    ["Swin Tiny","Finding positive","Embedding",0.001,0.014,True],
    ["Swin Tiny","Finding positive","Output probability",0.016,0.080,False],
    ["Swin Tiny","Finding positive","Attribution",0.056,0.112,False],
    ["Swin Tiny","No finding","Embedding",0.001,0.014,True],
    ["Swin Tiny","No finding","Output probability",0.080,0.112,False],
    ["Swin Tiny","No finding","Attribution",0.001,0.014,True],
    ["XCiT Small","Finding positive","Embedding",0.001,0.014,True],
    ["XCiT Small","Finding positive","Output probability",0.001,0.014,True],
    ["XCiT Small","Finding positive","Attribution",0.026,0.100,False],
    ["XCiT Small","No finding","Embedding",0.001,0.014,True],
    ["XCiT Small","No finding","Output probability",0.001,0.014,True],
    ["XCiT Small","No finding","Attribution",0.025,0.100,False],
    ["VMamba V2 Tiny (V3 run)","Finding positive","Attribution",0.008,0.048,True],
    ["VMamba V2 Tiny (V3 run)","No finding","Attribution",0.001,0.014,True],
], columns=["Architecture","Disease stratum","Feature space","Raw p","Holm-adjusted p (14-test family)","Significant at 0.05"])

faith = pd.DataFrame([
    ["Deletion AUC",0.4882,0.5744,-0.0861,-0.0894,-0.0827],
    ["Insertion AUC",0.6390,0.5734,0.0656,0.0619,0.0692],
], columns=["Metric","Grad-CAM++ ranking","Random ranking","Mean paired difference","95% CI lower","95% CI upper"])

st.title("🩻 CXR Attribution Drift Monitor")
st.caption("NIH ChestX-ray14 · AP versus PA · Saved experimental results dashboard")
st.warning("Demonstration mode: this dashboard visualizes previously saved and audited experiment results. It does not perform live model inference or load the three model checkpoints.")

with st.sidebar:
    st.header("Study scope")
    st.write("Dataset: NIH ChestX-ray14")
    st.write("Comparison: AP vs PA")
    st.write("Architectures: Swin Tiny, XCiT Small, VMamba V2 Tiny")
    st.write("Feature spaces: output, embedding, Grad-CAM++ attribution")
    st.divider()
    st.caption("PadChest and MIMIC-CXR external validation are future work.")

c1,c2,c3,c4 = st.columns(4)
c1.metric("Test images","584")
c2.metric("AP images","292")
c3.metric("PA images","292")
c4.metric("Unique patients","584")

st.subheader("1. Classification performance")
st.dataframe(performance.style.format({c:"{:.4f}" for c in performance.columns if c!="Architecture"}), use_container_width=True, hide_index=True)
metric_choice=st.selectbox("Select classification metric",["AUROC","AUPRC","Accuracy","F1","Sensitivity","Specificity"])
fig=px.bar(performance,x="Architecture",y=metric_choice,color="Architecture",text_auto=".3f",title=f"Test-set {metric_choice} by architecture")
fig.update_layout(showlegend=False,xaxis_title="",yaxis_range=[0,1])
st.plotly_chart(fig,use_container_width=True)

st.subheader("2. AP–PA distribution separability")
space_order=["Output probability","Embedding","Grad-CAM++ attribution"]
selected_space=st.multiselect("Feature spaces",space_order,default=space_order)
view=drift[drift["Feature space"].isin(selected_space)]
fig=px.bar(view,x="Architecture",y="C2ST AUROC",color="Feature space",barmode="group",
           error_y="C2ST SD",text_auto=".3f",title="C2ST AUROC: how well AP and PA can be distinguished")
fig.update_layout(xaxis_title="",yaxis_range=[0,1])
st.plotly_chart(fig,use_container_width=True)
st.caption("C2ST AUROC measures AP-versus-PA separability, not disease-prediction performance. Error bars show repeat-to-repeat SD, not confidence intervals.")
st.dataframe(view.style.format({"C2ST AUROC":"{:.4f}","C2ST SD":"{:.4f}","MMD²":"{:.5f}","MMD raw p":"{:.3f}"}),use_container_width=True,hide_index=True)

st.subheader("3. MMD results")
fig=px.bar(view,x="Architecture",y="MMD²",color="Feature space",barmode="group",title="MMD² by architecture and feature space")
fig.update_layout(xaxis_title="")
st.plotly_chart(fig,use_container_width=True)
st.info("MMD² magnitudes depend on feature scaling, dimensionality and kernel bandwidth. Do not directly rank different feature spaces by raw MMD².")

st.subheader("4. Disease-stratified test analysis")
st.write("Primary family: 14 test-set MMD comparisons, Holm–Bonferroni correction, α = 0.05.")
st.dataframe(holm.style.format({"Raw p":"{:.3f}","Holm-adjusted p (14-test family)":"{:.3f}"}),use_container_width=True,hide_index=True)
st.caption("A separate 26-test sensitivity correction combining test and validation comparisons was also performed. VMamba finding-positive attribution was significant in the 14-test family (adjusted p=0.048), but not in the 26-test family (adjusted p=0.096).")

st.subheader("5. VMamba Grad-CAM++ perturbation analysis")
st.write("Full NIH test cohort: n=584; patch size 14; 16 perturbation steps.")
fig=go.Figure()
for _,r in faith.iterrows():
    fig.add_trace(go.Bar(name=r["Metric"],x=["Grad-CAM++ ranking","Random ranking"],y=[r["Grad-CAM++ ranking"],r["Random ranking"]]))
fig.update_layout(barmode="group",title="Deletion and insertion AUC",yaxis_title="AUC",xaxis_title="")
st.plotly_chart(fig,use_container_width=True)
st.dataframe(faith.style.format({c:"{:.4f}" for c in faith.columns if c!="Metric"}),use_container_width=True,hide_index=True)
st.caption("Expected perturbation pattern: lower deletion AUC and higher insertion AUC for saliency-ranked regions. This measures score sensitivity, not clinical correctness or causal localization.")

st.subheader("6. Cohort and interpretation")
left,right=st.columns(2)
with left:
    st.markdown("**Cohort construction**")
    st.write("- Selected NIH cohort: 3,874 images")
    st.write("- Train: 2,710")
    st.write("- Validation: 580 (290 AP / 290 PA)")
    st.write("- Test: 584 (292 AP / 292 PA)")
    st.write("- Patient-disjoint split, seed 42")
with right:
    st.markdown("**Limitations to disclose**")
    st.write("- AP/PA is cross-sectional view-associated shift, not temporal drift.")
    st.write("- NIH labels are report-derived weak labels.")
    st.write("- VMamba validation drift artifacts unavailable.")
    st.write("- Model initialization histories differ and VMamba provenance needs reconciliation.")
    st.write("- No external validation in current study.")

st.subheader("7. Research takeaway")
st.success("Across all three model runs, embedding space showed consistently high AP–PA separability (C2ST AUROC 0.9715–0.9829), while output-space separability was lower (0.5723–0.6753). This suggests view-associated information is strongly encoded in the learned embeddings.")
st.caption("All metrics shown are from the saved NIH experiments and the statistical audit. External validation with PadChest/MIMIC-CXR is planned future work.")

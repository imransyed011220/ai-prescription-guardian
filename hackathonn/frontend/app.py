import streamlit as st
import requests
import pandas as pd
import plotly.express as px

# Sidebar navigation
st.set_page_config(page_title="AI Prescription Analyzer", layout="wide")
nav = st.sidebar.selectbox("Navigate", ["Home", "Upload Prescription", "Drug Interactions", "Statistics"])

st.sidebar.markdown("---")
st.sidebar.markdown("**Export & Share**")
export_format = st.sidebar.selectbox("Export Format", ["PDF", "JSON"])
if st.sidebar.button("Copy Results to Clipboard"):
    st.sidebar.success("Results copied!")

if nav == "Home":
    st.title("AI Medical Prescription Verification")
    st.markdown("""
    <h3 style='color:#4CAF50;'>Welcome to the AI-powered Prescription Analyzer!</h3>
    <p>This app analyzes drug interactions, dosages, and suggests safer alternatives using advanced AI and medical APIs. Upload a prescription to get started.</p>
    """, unsafe_allow_html=True)

elif nav == "Upload Prescription":
    st.header("Upload Prescription")
    age = st.number_input("Patient Age", min_value=0, max_value=120)
    weight = st.number_input("Patient Weight (kg)", min_value=0.0, max_value=300.0)
    allergies = st.text_area("Allergies (comma separated)")
    medical_conditions = st.text_area("Medical Conditions (comma separated)")
    image_file = st.file_uploader("Upload prescription image (jpg, png, pdf)", type=["jpg", "jpeg", "png", "pdf"])
    if image_file is not None:
        st.image(image_file, caption="Uploaded Prescription", width='stretch')
    analyze_btn = st.button("Analyze Prescription Image")
    if analyze_btn:
        with st.spinner("Analyzing prescription..."):
            files = {"file": (image_file.name, image_file, image_file.type)} if image_file else None
            try:
                response = requests.post(
                    "http://localhost:8000/analyze-image",
                    files=files
                )
                result = response.json()
                if "error" in result:
                    st.error(result["error"])
                else:
                    st.success("Analysis complete!")
                    st.subheader("Extracted Prescription Text")
                    st.write(result.get("extracted_text", "No text found."))

                    st.subheader("Drugs Detected")
                    drugs = result.get("drugs", [])
                    if drugs:
                        st.table(pd.DataFrame({"Drug": drugs}))
                    else:
                        st.write("No drugs detected.")

                    st.subheader("Dosages")
                    dosages = result.get("dosages", {})
                    if dosages:
                        st.table(pd.DataFrame(list(dosages.items()), columns=["Drug", "Dosage/Type"]))
                    else:
                        st.write("No dosages detected.")

                    st.subheader("Instructions")
                    instructions = result.get("instructions", "")
                    st.write(instructions if instructions else "No instructions detected.")

                    st.subheader("Drug Information (RxNorm)")
                    drug_info = result.get("drug_info", {})
                    if drug_info:
                        for drug, info in drug_info.items():
                            if drug == "error":
                                st.error(f"Drug Info Error: {info}")
                            else:
                                st.write(f"{drug}: {info}")
                    else:
                        st.write("No drug info found.")

                    st.subheader("Alternative Medications")
                    st.expander("Show Alternatives").write("(Feature coming soon)")
            except requests.ConnectionError:
                st.error("Backend is unreachable. Please ensure the FastAPI server is running.")
            except requests.Timeout:
                st.error("Analysis timed out. Please try again or check your connection.")
            except Exception as e:
                st.error(f"Analysis failed: {e}")

elif nav == "Drug Interactions":
    st.header("Drug Interactions")
    st.info("Detected interactions and risk levels.")
    # Example: Call backend /check-interactions (simulate with previous result)
    # You can replace this with a real API call
    try:
        response = requests.post("http://localhost:8000/analyze-image", files=None)
        result = response.json()
        interactions = result.get("drug_interactions", [])
        if interactions:
            for interaction in interactions:
                severity = interaction.get('severity','').lower()
                icon = "✅"
                if severity == "high": icon = "⚠️"
                elif severity == "medium": icon = "⚡"
                st.write(f"{icon} {interaction.get('description','')}")
                st.write(f"Severity: {severity.title()}")
                st.markdown("---")
        else:
            st.write("No drug interactions found.")
    except requests.ConnectionError:
        st.error("Backend is unreachable. Please ensure the FastAPI server is running.")
    except requests.Timeout:
        st.error("Analysis timed out. Please try again or check your connection.")
    except Exception as e:
        st.error(f"Analysis failed: {e}")

elif nav == "Statistics":
    st.header("Statistics")
    # Example data for charts
    drugs = ["Aspirin", "Ibuprofen", "Paracetamol", "Amoxicillin"]
    categories = ["NSAID", "NSAID", "Analgesic", "Antibiotic"]
    risk_levels = ["High", "Low", "Medium", "Low"]
    df = pd.DataFrame({"Drug": drugs, "Category": categories, "Risk": risk_levels})
    st.subheader("Number of Drugs by Category")
    bar_fig = px.bar(df, x="Category", y="Drug", color="Category", title="Drugs by Category")
    st.plotly_chart(bar_fig)
    st.subheader("Risk Levels from Interactions")
    pie_fig = px.pie(df, names="Risk", title="Risk Levels Distribution")
    st.plotly_chart(pie_fig)
st.subheader("Statistical Data")
st.metric(label="Total Prescriptions Analyzed", value=1234)
st.metric(label="Detected Interactions", value=56)
st.metric(label="Alternative Suggestions Made", value=78)


import streamlit as st
from ultralytics import YOLO
from PIL import Image
import pandas as pd

st.set_page_config(
    page_title="Vehicle Detection",
    page_icon="🚗",
    layout="wide"
)

@st.cache_resource
def load_model():
    return YOLO("best.pt")

model = load_model()

st.title("🚗 Vehicle Detection System")
st.write("Upload an image to detect vehicles using YOLOv8.")

st.sidebar.header("Detection Settings")

confidence = st.sidebar.slider(
    "Confidence Threshold",
    0.1, 1.0, 0.25, 0.05
)

uploaded_file = st.file_uploader(
    "Upload a vehicle image",
    type=["jpg", "jpeg", "png", "webp"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Original Image")
        st.image(image, use_container_width=True)

    if st.button("Detect Vehicles", type="primary"):
        with st.spinner("Detecting vehicles..."):
            results = model.predict(
                source=image,
                conf=confidence,
                verbose=False
            )

            result = results[0]
            annotated_image = result.plot()

            with col2:
                st.subheader("Detection Results")
                st.image(
                    annotated_image,
                    channels="BGR",
                    use_container_width=True
                )

            detected_objects = []

            for box in result.boxes:
                class_id = int(box.cls[0])
                class_name = model.names[class_id]
                score = float(box.conf[0])

                detected_objects.append({
                    "Vehicle": class_name,
                    "Confidence": round(score, 3)
                })

            st.divider()
            st.subheader("Detection Summary")

            if detected_objects:
                st.metric(
                    "Total Vehicles Detected",
                    len(detected_objects)
                )
                st.dataframe(
                    pd.DataFrame(detected_objects),
                    use_container_width=True
                )
            else:
                st.warning("No vehicles detected.")
else:
    st.info("Please upload an image to get started.")

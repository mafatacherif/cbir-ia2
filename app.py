import streamlit as st
import cv2
import numpy as np
from PIL import Image
from cbir_engine import rechercher_images_similaires

st.title("Application CBIR - Recherche d'images")

uploaded_file = st.file_uploader("Choisir une image", type=["jpg", "jpeg", "png"])
top_k = st.slider("Nombre d'images similaires", 1, 10, 5)
methode = st.selectbox("Choisir la distance", ["euclidean", "canberra", "cosine"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    image_np = np.array(image)
    image_bgr = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)

    chemin_temp = "uploads/image_requete.jpg"
    cv2.imwrite(chemin_temp, image_bgr)

    st.image(image, caption="Image requête", use_container_width=True)

    resultats = rechercher_images_similaires(chemin_temp, top_k=top_k, methode=methode)

    if resultats is not None:
        st.subheader("Images similaires trouvées")
        cols = st.columns(top_k)

        for i, (path, dist) in enumerate(resultats):
            img_result = Image.open(path)
            with cols[i]:
                st.image(img_result, caption=f"Dist = {dist:.2f}", use_container_width=True)
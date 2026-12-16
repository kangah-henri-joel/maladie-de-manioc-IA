import os
import json
import cv2
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

st.set_page_config(
    page_title="Agba🌿n'gna",
    page_icon="🌿",
    layout="centered"
)

# Chemins relatifs à la racine du dépôt GitHub
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "efficientnetb0_final_best.keras")
CONFIG_PATH = os.path.join(BASE_DIR, "config_production.json")

@st.cache_resource
def charger_modele_et_config():
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    return model, cfg

model, cfg = charger_modele_et_config()
IMG_SIZE = cfg["img_size"]
MULTIPLICATEURS = np.array(cfg["multiplicateurs_classes"], dtype=np.float32)

INFOS_CLASSES = {
    0: (
        "Bactériose du manioc (CBB)",
        "⚠️ Maladie détectée",
        "Éliminer les plants fortement atteints, utiliser des boutures saines et désinfecter les outils de coupe."
    ),
    1: (
        "Striure brune du manioc (CBSD)",
        "⚠️ Maladie détectée",
        "Arracher et détruire les plants infectés dès l'apparition des symptômes ; privilégier des variétés tolérantes."
    ),
    2: (
        "Marbrure verte du manioc (CGM)",
        "⚠️ Maladie détectée",
        "Contrôler les populations d'aleurodes (mouches blanches) et sélectionner des boutures indemnes."
    ),
    3: (
        "Mosaïque du manioc (CMD)",
        "⚠️ Maladie détectée",
        "Utiliser des boutures certifiées résistantes, éliminer les repousses malades et limiter la propagation par mouches blanches."
    ),
    4: (
        "Feuille saine (Healthy)",
        "✅ Plant sain",
        "Aucun symptôme pathologique détecté. Maintenir une surveillance régulière de la parcelle."
    )
}

def verifier_feuille_verte(img_rgb):
    """Filtre garde-fou anti-hors-sujet : vérifie la présence minimale de feuillage vert (ExG > 0.10)."""
    img_norm = img_rgb.astype(np.float32) / 255.0
    exg = 2.0 * img_norm[:, :, 1] - img_norm[:, :, 0] - img_norm[:, :, 2]
    return float(np.mean(exg > 0.10))

def generer_gradcam(img_resized, class_idx):
    backbone = model.layers[1]
    grad_model = tf.keras.Model(
        inputs=backbone.input,
        outputs=[backbone.get_layer("top_conv").output, backbone.output]
    )
    head_layers = model.layers[2:]
    img_tensor = tf.expand_dims(tf.cast(img_resized, tf.float32), axis=0)

    with tf.GradientTape() as tape:
        conv_outputs, feat_out = grad_model(img_tensor, training=False)
        x = feat_out
        for layer in head_layers:
            x = layer(x, training=False)
        loss = x[:, class_idx]

    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    heatmap = tf.squeeze(conv_outputs[0] @ pooled_grads[..., tf.newaxis])
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
    heatmap_resized = cv2.resize(heatmap.numpy(), (IMG_SIZE, IMG_SIZE))
    heatmap_color = cv2.cvtColor(
        cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET),
        cv2.COLOR_BGR2RGB
    )
    return np.uint8(0.6 * img_resized + 0.4 * heatmap_color)

def analyser_image(fichier):
    image = Image.open(fichier).convert("RGB")
    img_np = np.array(image)
    st.image(img_np, caption="Image analysée", use_container_width=True)

    # 1. Garde-fou hors sujet (taux de vert ExG)
    taux_vert = verifier_feuille_verte(img_np)
    if taux_vert < 0.05:
        st.error(
            f"🚫 Image rejetée (hors sujet détecté : taux de feuillage vert = {taux_vert*100:.1f} %). "
            "Veuillez photographier une feuille de manioc."
        )
        return

    # 2. Prétraitement et prédiction calibrée
    img_resized = cv2.resize(img_np, (IMG_SIZE, IMG_SIZE))
    img_batch = np.expand_dims(img_resized.astype(np.float32), axis=0)

    probs_brutes = model.predict(img_batch, verbose=0)[0]
    probs_cal = probs_brutes * MULTIPLICATEURS
    probs_cal = probs_cal / np.sum(probs_cal)

    classe_pred = int(np.argmax(probs_cal))
    confiance = float(probs_cal[classe_pred])

    st.subheader("Résultat du diagnostic")
    if confiance < 0.45:
        st.warning(
            f"⚠️ Diagnostic incertain (confiance : {confiance*100:.1f} % < seuil 45 %). "
            "Reprenez une photo plus nette et bien éclairée."
        )
    else:
        nom, statut, conseil = INFOS_CLASSES[classe_pred]
        if classe_pred == 4:
            st.success(f"{statut} : **{nom}** (Confiance : {confiance*100:.1f} %)")
        else:
            st.warning(f"{statut} : **{nom}** (Confiance : {confiance*100:.1f} %)")
        st.info(f"**Recommandation :** {conseil}")

    # 3. Carte d'attention Grad-CAM
    st.subheader("🔍 Zone analysée par l'IA (Grad-CAM)")
    cam = generer_gradcam(img_resized, classe_pred)
    st.image(cam, caption="Zones rouges = symptômes ayant guidé la décision", use_container_width=True)

    # 4. Probabilités détaillées
    st.subheader("📊 Probabilités par classe")
    for i in range(5):
        st.write(f"**{INFOS_CLASSES[i][0]}** : {probs_cal[i]*100:.1f} %")
        st.progress(float(probs_cal[i]))

# --- INTERFACE PRINCIPALE ---
st.title("🌿 Diagnostic Foliaire du Manioc")
st.write("Analysez une feuille de manioc par caméra ou depuis votre galerie.")

tab_cam, tab_gal = st.tabs(["📸 Prendre une photo", "🖼️ Galerie / Fichier"])

with tab_cam:
    photo_cam = st.camera_input("Cadrez la feuille de manioc")
    if photo_cam is not None:
        analyser_image(photo_cam)

with tab_gal:
    photo_gal = st.file_uploader("Choisir une image (JPG, PNG)", type=["jpg", "jpeg", "png"])
    if photo_gal is not None:
        analyser_image(photo_gal)
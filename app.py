"""
Agba🌿n'gna — Diagnostic IA du Manioc
Application Streamlit mobile-first de diagnostic foliaire (Pipeline 2 étages :
Gardien MobileNetV2 + EfficientNetB0 + Grad-CAM).
"""

import base64
import hashlib
import html
import io
import json
import os
import urllib.parse
from datetime import datetime

import cv2
import numpy as np
import streamlit as st
import streamlit.components.v1 as components
import tensorflow as tf
from fpdf import FPDF
from fpdf.enums import XPos, YPos
from PIL import Image
from tensorflow.keras.applications.efficientnet import preprocess_input

try:  # Coller une image depuis le presse-papiers
    from streamlit_paste_button import paste_image_button
    PASTE_DISPONIBLE = True
except Exception:  # pragma: no cover
    PASTE_DISPONIBLE = False

try:  # Logo vectoriel + rendu Pillow (même géométrie que logo_agbangna.png)
    from generate_logo import construire_svg, dessiner_logo
except Exception:  # pragma: no cover
    construire_svg, dessiner_logo = None, None

# ==========================================================================
# CHEMINS & IDENTITÉ
# ==========================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "efficientnetb0_final_best.keras")
CONFIG_PATH = os.path.join(BASE_DIR, "config_production.json")
GUARD_MODEL_PATH = os.path.join(BASE_DIR, "manioc_vs_autre.keras")
GUARD_CONFIG_PATH = os.path.join(BASE_DIR, "config_gardien.json")
LOGO_PNG_PATH = os.path.join(BASE_DIR, "logo_agbangna.png")
LOGO_SVG_PATH = os.path.join(BASE_DIR, "logo_agbangna.svg")

APP_NOM = "Agba🌿n'gna"
APP_SOUS_TITRE = "Diagnostic IA du Manioc"
APP_VERSION = "1.1.0"


def _url_application():
    """URL publique de l'app (Streamlit Cloud) : secrets > variable d'env > défaut."""
    try:
        if "APP_URL" in st.secrets:
            return str(st.secrets["APP_URL"])
    except Exception:
        pass
    return os.environ.get("APP_URL", "https://agbangna.streamlit.app")


APP_URL = _url_application()


def _charger_logo_png():
    if os.path.exists(LOGO_PNG_PATH):
        return Image.open(LOGO_PNG_PATH).convert("RGBA")
    if dessiner_logo is not None:
        return dessiner_logo(512)
    return Image.new("RGBA", (512, 512), "#0F3D1E")


def _charger_logo_svg():
    if construire_svg is not None:
        return construire_svg()
    if os.path.exists(LOGO_SVG_PATH):
        with open(LOGO_SVG_PATH, "r", encoding="utf-8") as f:
            return f.read()
    return ""


LOGO_PIL = _charger_logo_png()
LOGO_SVG = _charger_logo_svg()
LOGO_SVG_B64 = base64.b64encode(LOGO_SVG.encode("utf-8")).decode("ascii")

st.set_page_config(
    page_title="Agba🌿n'gna — Diagnostic IA du Manioc",
    page_icon=LOGO_PIL,
    layout="centered",
    initial_sidebar_state="collapsed",
)

# ==========================================================================
# MODÈLES & CONFIGURATION
# ==========================================================================
@st.cache_resource(show_spinner="🧠 Chargement des modèles IA…")
def charger_modele_et_config():
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    guard_model = tf.keras.models.load_model(GUARD_MODEL_PATH, compile=False)
    with open(GUARD_CONFIG_PATH, "r", encoding="utf-8") as f:
        guard_cfg = json.load(f)

    return model, cfg, guard_model, guard_cfg


model, cfg, guard_model, guard_cfg = charger_modele_et_config()
IMG_SIZE = cfg["img_size"]
MULTIPLICATEURS = np.array(cfg["multiplicateurs_classes"], dtype=np.float32)

GUARD_IMG_SIZE = tuple(guard_cfg.get("img_size", [224, 224]))
SEUIL_MANIOC = float(guard_cfg.get("seuil_manioc", 0.65))

SEUIL_VERT = 0.05        # taux minimal de pixels végétaux (ExG > 0.10)
SEUIL_CONFIANCE = 0.45   # en dessous : diagnostic incertain

# Index identiques à config_production.json -> noms_classes
INFOS_CLASSES = {
    0: {
        "nom": "Bactériose (CBB)",
        "nom_long": "Bactériose vasculaire du manioc",
        "code": "CBB",
        "agent": "Bactérie Xanthomonas axonopodis pv. manihotis",
        "emoji": "🦠",
        "sain": False,
        "gravite": "Élevée en saison des pluies",
        "transmission": "Boutures infectées, outils de coupe, éclaboussures de pluie, insectes.",
        "symptomes": [
            "Taches angulaires d'aspect huileux ou translucide sur les folioles.",
            "Brûlures foliaires qui s'étendent puis flétrissement des feuilles.",
            "Exsudat gommeux sur les tiges et dessèchement de l'apex (dépérissement).",
        ],
        "actions": [
            "Arracher et brûler les plants fortement atteints, hors de la parcelle.",
            "Utiliser uniquement des boutures saines issues de parcelles indemnes.",
            "Désinfecter les outils de coupe (eau de Javel diluée ou alcool) entre chaque plant.",
            "Éviter de travailler dans la parcelle quand le feuillage est mouillé.",
            "Pratiquer une rotation des cultures et privilégier des variétés tolérantes.",
        ],
        "produits": [
            ("Eau de Javel diluée (10 %) ou alcool à 70°", "Désinfecte les machettes et sécateurs entre chaque plant pour bloquer la transmission."),
            ("Fongicide/bactéricide cuprique (Hydroxyde ou Oxychlorure de cuivre)", "Protège le feuillage sain et freine la propagation bactérienne en saison des pluies."),
        ],
    },
    1: {
        "nom": "Striure brune (CBSD)",
        "nom_long": "Maladie de la striure brune du manioc",
        "code": "CBSD",
        "agent": "Virus CBSV / UCBSV (Ipomovirus)",
        "emoji": "🟤",
        "sain": False,
        "gravite": "Très élevée (pourriture des racines)",
        "transmission": "Boutures infectées et aleurodes (mouches blanches Bemisia tabaci).",
        "symptomes": [
            "Jaunissement plumeux le long des nervures secondaires des feuilles âgées.",
            "Stries ou lésions brunes allongées sur les jeunes tiges.",
            "Nécrose brune et sèche dans la chair des racines tubéreuses.",
        ],
        "actions": [
            "Arracher et détruire les plants infectés dès les premiers symptômes.",
            "Planter des boutures certifiées de variétés tolérantes.",
            "Récolter précocement les parcelles atteintes pour limiter les pertes.",
            "Lutter contre les aleurodes et ne jamais prélever de boutures sur un plant suspect.",
            "Signaler le cas aux services phytosanitaires / agents de vulgarisation.",
        ],
        "produits": [
            ("Huile de neem ou savon noir potassique", "Réduit et repousse les mouches blanches (aleurodes) qui transmettent le virus."),
            ("Insecticide homologué (ex. Acétamipride, sur avis technique)", "Contrôle les fortes pullulations de vecteurs en pépinière ou jeune plantation."),
        ],
    },
    2: {
        "nom": "Acariens verts (CGM)",
        "nom_long": "Attaque d'acariens verts / marbrure verte",
        "code": "CGM",
        "agent": "Acarien vert du manioc (Mononychellus tanajoa)",
        "emoji": "🕷️",
        "sain": False,
        "gravite": "Modérée à élevée en saison sèche",
        "transmission": "Vent, boutures et matériel végétal infestés, déplacements humains.",
        "symptomes": [
            "Ponctuations chlorotiques jaunâtres (piqûres) donnant un aspect marbré.",
            "Jeunes feuilles apicales réduites, déformées et rugueuses.",
            "Défoliation de l'apex en saison sèche (aspect « chandelle »).",
        ],
        "actions": [
            "Inspecter la face inférieure des jeunes feuilles à la loupe.",
            "Planter tôt en saison des pluies avec des boutures saines.",
            "Favoriser les prédateurs naturels (acarien Typhlodromalus aripo).",
            "Éviter les insecticides à large spectre qui détruisent les auxiliaires.",
            "Choisir des variétés tolérantes (feuilles pubescentes).",
        ],
        "produits": [
            ("Acaricide spécifique homologué (ex. Abamectine)", "Élimine rapidement les acariens verts en cas d'infestation sévère."),
            ("Soufre mouillable ou huile de neem", "Freine le développement des acariens tout en préservant les prédateurs naturels."),
        ],
    },
    3: {
        "nom": "Mosaïque du manioc (CMD)",
        "nom_long": "Maladie de la mosaïque du manioc",
        "code": "CMD",
        "agent": "Bégomovirus (ACMV, EACMV…)",
        "emoji": "🧩",
        "sain": False,
        "gravite": "Très élevée (rabougrissement)",
        "transmission": "Boutures infectées et aleurodes (mouches blanches Bemisia tabaci).",
        "symptomes": [
            "Mosaïque jaune / vert pâle sur les folioles.",
            "Déformation, gaufrage et enroulement des folioles.",
            "Réduction de la taille des feuilles et rabougrissement du plant.",
        ],
        "actions": [
            "Arracher précocement les plants malades et les repousses (« roguing »).",
            "Utiliser des boutures certifiées de variétés résistantes.",
            "Ne jamais prélever de boutures sur des plants présentant une mosaïque.",
            "Limiter les populations d'aleurodes et isoler les nouvelles parcelles.",
        ],
        "produits": [
            ("Huile de neem ou savon insecticide", "Perturbe et réduit les populations de mouches blanches vectrices du virus."),
            ("Insecticide systémique homologué (sur avis d'un agent)", "Protège les jeunes plants sains contre les piqûres d'aleurodes en zone à risque."),
        ],
    },
    4: {
        "nom": "Feuille saine (Healthy)",
        "nom_long": "Feuille de manioc saine",
        "code": "Healthy",
        "agent": "—",
        "emoji": "✅",
        "sain": True,
        "gravite": "Aucune",
        "transmission": "—",
        "symptomes": [
            "Aucun symptôme pathologique détecté : limbe vert homogène, folioles bien formées.",
        ],
        "actions": [
            "Maintenir une surveillance régulière (au moins une fois par semaine).",
            "Ce plant peut servir de source de boutures saines.",
            "Conserver de bonnes pratiques d'hygiène (outils propres, désherbage).",
        ],
        "produits": [
            ("Compost bien décomposé ou engrais NPK équilibré", "Soutient la croissance vigoureuse et la résistance naturelle du manioc."),
            ("Eau de Javel diluée (10 %)", "Désinfecte préventivement les outils de taille et de récolte."),
        ],
    },
}

CONSEILS_PHOTO = [
    "Photographiez une seule feuille, bien à plat, qui remplit le cadre.",
    "Privilégiez la lumière du jour, sans contre-jour ni ombre portée.",
    "Tenez le téléphone stable et faites la mise au point sur les symptômes.",
]

COULEURS_STATUT = {
    "sain": ("#2E7D32", "#E8F5E9"),
    "maladie": ("#E65100", "#FFF3E0"),
    "incertain": ("#6D4C41", "#EFEBE9"),
    "rejete": ("#C62828", "#FFEBEE"),
}


# ==========================================================================
# INFÉRENCE (ExG -> Gardien MobileNetV2 -> EfficientNetB0 + Grad-CAM)
# ==========================================================================
def verifier_feuille_verte(img_rgb):
    """Filtre garde-fou anti-hors-sujet : vérifie la présence minimale de feuillage vert (ExG > 0.10)."""
    img_norm = img_rgb.astype(np.float32) / 255.0
    exg = 2.0 * img_norm[:, :, 1] - img_norm[:, :, 0] - img_norm[:, :, 2]
    return float(np.mean(exg > 0.10))


def verifier_manioc(img_rgb):
    """Gardien binaire MobileNetV2 : 0 = Manioc, 1 = Non_Manioc.
    Le preprocess_input MobileNetV2 est déjà intégré dans manioc_vs_autre.keras.
    """
    img_resized = cv2.resize(img_rgb, GUARD_IMG_SIZE)
    arr = np.expand_dims(img_resized.astype(np.float32), axis=0)
    pred = guard_model.predict(arr, verbose=0)
    proba_manioc = 1.0 - float(pred[0][0])
    return proba_manioc >= SEUIL_MANIOC, proba_manioc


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


def _reduire(img_np, max_cote=900):
    """Copie allégée pour l'affichage / l'historique (n'intervient pas dans l'inférence)."""
    h, w = img_np.shape[:2]
    f = max_cote / max(h, w)
    if f >= 1:
        return img_np
    return cv2.resize(img_np, (int(w * f), int(h * f)), interpolation=cv2.INTER_AREA)


def _maintenant():
    tz_nom = None
    try:
        tz_nom = st.context.timezone
    except Exception:
        pass
    if tz_nom:
        try:
            from zoneinfo import ZoneInfo
            return datetime.now(ZoneInfo(tz_nom))
        except Exception:
            pass
    return datetime.now()


def analyser_image(image_bytes, source):
    """Pipeline complet : ExG -> Gardien Manioc vs Autre -> prédiction calibrée -> Grad-CAM."""
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img_np = np.array(image)
    horodatage = _maintenant()
    affichage = _reduire(img_np)

    res = {
        "id": horodatage.strftime("AGB-%Y%m%d-%H%M%S"),
        "horodatage": horodatage,
        "source": source,
        "image": affichage,
    }

    # 1. Garde-fou hors sujet (taux de vert ExG)
    taux_vert = verifier_feuille_verte(img_np)
    res["taux_vert"] = taux_vert
    if taux_vert < SEUIL_VERT:
        res["statut"] = "rejete"
        res["type_rejet"] = "exg"
        return res

    # 1b. Gardien binaire Manioc vs Autre (MobileNetV2)
    est_manioc, proba_manioc = verifier_manioc(img_np)
    res["proba_manioc"] = proba_manioc
    if not est_manioc:
        res["statut"] = "rejete"
        res["type_rejet"] = "gardien"
        return res

    # 2. Prétraitement et prédiction calibrée (EfficientNetB0)
    img_resized = cv2.resize(img_np, (IMG_SIZE, IMG_SIZE))
    img_batch = preprocess_input(np.expand_dims(img_resized.astype(np.float32), axis=0))

    probs_brutes = model.predict(img_batch, verbose=0)[0]
    probs_cal = probs_brutes * MULTIPLICATEURS
    probs_cal = probs_cal / np.sum(probs_cal)

    classe_pred = int(np.argmax(probs_cal))
    confiance = float(probs_cal[classe_pred])

    # 3. Carte d'attention Grad-CAM (224×224), ré-étirée au cadrage de la photo
    cam = generer_gradcam(img_resized, classe_pred)
    h, w = affichage.shape[:2]
    cam_affichage = cv2.resize(cam, (w, h), interpolation=cv2.INTER_CUBIC)

    if confiance < SEUIL_CONFIANCE:
        statut = "incertain"
    elif INFOS_CLASSES[classe_pred]["sain"]:
        statut = "sain"
    else:
        statut = "maladie"

    res.update({
        "statut": statut,
        "classe": classe_pred,
        "confiance": confiance,
        "probs": [float(p) for p in probs_cal],
        "cam": cam_affichage,
    })
    return res


# ==========================================================================
# PARTAGE & EXPORT PDF
# ==========================================================================
def texte_partage(res):
    info = INFOS_CLASSES[res["classe"]]
    date = res["horodatage"].strftime("%d/%m/%Y à %H:%M")
    lignes = [f"🌿 {APP_NOM} — {APP_SOUS_TITRE}", f"📅 {date}"]
    if res["statut"] == "incertain":
        lignes += [
            f"⚠️ Diagnostic incertain (confiance {res['confiance'] * 100:.1f} % < {SEUIL_CONFIANCE * 100:.0f} %)",
            f"Hypothèse principale : {info['nom']}",
            "➡️ Reprendre une photo plus nette et bien éclairée.",
        ]
    else:
        lignes += [
            f"{info['emoji']} Résultat : {info['nom']}",
            f"📊 Confiance : {res['confiance'] * 100:.1f} %",
            "",
            "📋 Actions recommandées :",
        ]
        lignes += [f"• {a}" for a in info["actions"][:3]]
    lignes += ["", f"🔗 Diagnostiquez vos feuilles de manioc : {APP_URL}"]
    return "\n".join(lignes)


_REMPLACEMENTS_PDF = {
    "’": "'", "‘": "'", "“": '"', "”": '"', "«": '"', "»": '"', "–": "-", "—": "-",
    "…": "...", "œ": "oe", "Œ": "OE", "•": "-", "≥": ">=", "≤": "<=", "→": "->",
    "×": "x", "\u202f": " ", "\u00a0": " ", "🌿": "",
}


def _latin1(texte):
    """Les polices PDF de base ne gèrent que le Latin-1 : on normalise le texte."""
    for a, b in _REMPLACEMENTS_PDF.items():
        texte = texte.replace(a, b)
    return texte.encode("latin-1", "ignore").decode("latin-1")


def _hex_rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


class RapportPDF(FPDF):
    def footer(self):
        self.set_y(-13)
        self.set_font("Helvetica", "I", 7.5)
        self.set_text_color(110, 125, 110)
        self.cell(0, 5, _latin1(
            f"Agba n'gna v{APP_VERSION} - Outil d'aide à la décision : confirmez le diagnostic "
            f"auprès d'un agent agricole. Page {self.page_no()}"), align="C")


def _placer_image(pdf, img_np, x, y, wmax, hmax):
    h, w = img_np.shape[:2]
    r = min(wmax / w, hmax / h)
    W, H = w * r, h * r
    pdf.image(Image.fromarray(img_np), x=x + (wmax - W) / 2, y=y + (hmax - H) / 2, w=W, h=H)


def generer_pdf(res):
    info = INFOS_CLASSES[res["classe"]]
    cle_statut = res["statut"]
    couleur, fond = (_hex_rgb(c) for c in COULEURS_STATUT[cle_statut])

    pdf = RapportPDF(format="A4")
    pdf.set_auto_page_break(True, margin=18)
    pdf.set_margins(15, 15, 15)
    pdf.add_page()

    # --- En-tête : logo + "Agba🌿n'gna" (la feuille est dessinée en image) ---
    pdf.set_fill_color(15, 61, 30)
    pdf.rect(0, 0, 210, 36, "F")
    pdf.image(LOGO_PIL, x=12, y=6, w=24, h=24)
    x0, y0 = 42, 8
    pdf.set_font("Helvetica", "B", 22)
    pdf.set_text_color(255, 255, 255)
    pdf.set_xy(x0, y0)
    w_agba = pdf.get_string_width("Agba")
    pdf.cell(w_agba, 11, "Agba")
    x_suite = x0 + w_agba + 0.5
    if dessiner_logo is not None:
        feuille = dessiner_logo(256, fond=False)
        feuille = feuille.crop(feuille.getbbox())
        hf = 8.0
        wf = hf * feuille.width / feuille.height
        pdf.image(feuille, x=x_suite, y=y0 + 1.2, w=wf, h=hf)
        x_suite += wf + 0.5
    pdf.set_xy(x_suite, y0)
    pdf.cell(0, 11, "n'gna")
    pdf.set_font("Helvetica", "", 10.5)
    pdf.set_text_color(212, 175, 55)
    pdf.set_xy(x0, y0 + 12)
    pdf.cell(0, 6, _latin1("Diagnostic IA du Manioc - Rapport de diagnostic foliaire"))

    # --- Métadonnées ---
    pdf.set_xy(15, 42)
    pdf.set_font("Helvetica", "", 9.5)
    pdf.set_text_color(70, 85, 70)
    date = res["horodatage"].strftime("%d/%m/%Y à %H:%M:%S")
    pdf.cell(0, 6, _latin1(f"Date : {date}     Référence : {res['id']}     Source : {res['source']}"),
             new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    # --- Bloc résultat ---
    y = pdf.get_y() + 2
    pdf.set_fill_color(*fond)
    pdf.set_draw_color(*couleur)
    pdf.set_line_width(0.6)
    pdf.rect(15, y, 180, 27, "DF")
    pdf.set_fill_color(*couleur)
    pdf.rect(15, y, 3, 27, "F")
    pdf.set_xy(22, y + 3)
    pdf.set_text_color(*couleur)
    pdf.set_font("Helvetica", "B", 9)
    libelle = {"sain": "PLANT SAIN", "maladie": "MALADIE DÉTECTÉE",
               "incertain": "DIAGNOSTIC INCERTAIN"}[cle_statut]
    pdf.cell(0, 5, _latin1(libelle), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_x(22)
    pdf.set_font("Helvetica", "B", 16)
    pdf.set_text_color(20, 40, 20)
    prefixe = "Hypothèse : " if cle_statut == "incertain" else ""
    pdf.cell(0, 9, _latin1(prefixe + info["nom"]), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_x(22)
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(60, 70, 60)
    pdf.cell(0, 6, _latin1(f"Confiance du modèle : {res['confiance'] * 100:.1f} %   |   "
                           f"Agent : {info['agent']}"), new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    # --- Images côte à côte ---
    y = y + 32
    _placer_image(pdf, res["image"], 15, y, 87, 68)
    _placer_image(pdf, res["cam"], 108, y, 87, 68)
    pdf.set_font("Helvetica", "", 8.5)
    pdf.set_text_color(90, 100, 90)
    pdf.set_xy(15, y + 69)
    pdf.cell(87, 5, _latin1("Image capturée"), align="C")
    pdf.set_xy(108, y + 69)
    pdf.cell(87, 5, _latin1("Analyse Grad-CAM (zones rouges = attention du modèle)"), align="C")

    # --- Probabilités ---
    pdf.set_xy(15, y + 78)
    pdf.set_font("Helvetica", "B", 11.5)
    pdf.set_text_color(27, 94, 32)
    pdf.cell(0, 7, _latin1("Probabilités par classe"), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    for i in range(5):
        p = res["probs"][i]
        yy = pdf.get_y() + 1
        pdf.set_font("Helvetica", "B" if i == res["classe"] else "", 9.5)
        pdf.set_text_color(40, 50, 40)
        pdf.set_xy(15, yy)
        pdf.cell(62, 5, _latin1(INFOS_CLASSES[i]["nom"]))
        pdf.set_fill_color(232, 240, 232)
        pdf.rect(78, yy + 1, 95, 3.4, "F")
        pdf.set_fill_color(*(couleur if i == res["classe"] else (129, 199, 132)))
        pdf.rect(78, yy + 1, max(0.4, 95 * p), 3.4, "F")
        pdf.set_xy(175, yy)
        pdf.cell(20, 5, f"{p * 100:.1f} %", align="R", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    # --- Recommandations, mesures à prendre et produits ---
    pdf.ln(4)
    pdf.set_font("Helvetica", "B", 11.5)
    pdf.set_text_color(27, 94, 32)
    if cle_statut == "incertain":
        pdf.cell(0, 7, _latin1(
            f"Confiance {res['confiance'] * 100:.1f} % < seuil {SEUIL_CONFIANCE * 100:.0f} % - "
            "Mesures préventives suggérées"), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    else:
        pdf.cell(0, 7, _latin1("Recommandations agronomiques"), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.set_font("Helvetica", "B", 9.5)
        pdf.set_text_color(40, 50, 40)
        pdf.cell(0, 5.5, _latin1("Symptômes caractéristiques :"), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.set_font("Helvetica", "", 9.5)
        for s in info["symptomes"]:
            pdf.set_x(19)
            pdf.multi_cell(176, 5.2, _latin1("- " + s), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.ln(1)

    pdf.set_font("Helvetica", "B", 9.5)
    pdf.set_text_color(40, 50, 40)
    pdf.cell(0, 5.5, _latin1("Mesures à prendre :"), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 9.5)
    for k, a in enumerate(info["actions"], 1):
        pdf.set_x(19)
        pdf.multi_cell(176, 5.2, _latin1(f"{k}. {a}"), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(1)
    pdf.set_font("Helvetica", "B", 9.5)
    pdf.cell(0, 5.5, _latin1("Produits recommandés et rôle :"), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    for prod, role in info["produits"]:
        pdf.set_x(19)
        pdf.set_font("Helvetica", "B", 9.5)
        pdf.write(5.2, _latin1(f"- {prod} : "))
        pdf.set_font("Helvetica", "", 9.5)
        pdf.write(5.2, _latin1(role + "\n"))

    pdf.ln(3)
    pdf.set_font("Helvetica", "I", 8)
    pdf.set_text_color(110, 120, 110)
    pdf.multi_cell(0, 4.5, _latin1(
        f"Modèle : EfficientNetB0 calibré - exactitude test {cfg.get('exactitude_test', 0) * 100:.1f} %, "
        f"F1-macro {cfg.get('f1_macro_test', 0) * 100:.1f} %. Application : {APP_URL}"),
        new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    return bytes(pdf.output())


# ==========================================================================
# STYLE (Design system clinique agritech, mobile-first)
# ==========================================================================
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
:root{--agb-bg:#F6F9F6;--agb-card:#FFFFFF;--agb-border:#DCE6DC;--agb-primary:#2E7D32;--agb-dark:#1B5E20;--agb-forest:#0F3D1E;--agb-gold:#D4AF37;--agb-text:#1E2B1F;--agb-muted:#5F6F60;}
.stApp{background:var(--agb-bg);}
.stApp, .stApp p, .stApp li, .stApp label, .stApp button, .stApp input, .stApp textarea, .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stMarkdown{font-family:'Plus Jakarta Sans','Inter',system-ui,-apple-system,'Segoe UI',Roboto,sans-serif !important;color:var(--agb-text);}
#MainMenu, header[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stDecoration"], [data-testid="stStatusWidget"], [data-testid="stAppDeployButton"], .stDeployButton, footer{display:none !important;visibility:hidden !important;height:0 !important;}
.block-container, [data-testid="stMainBlockContainer"]{padding-top:0.8rem !important;padding-bottom:7.5rem !important;max-width:760px;}
.element-container:has(iframe[height="0"]), [data-testid="stElementContainer"]:has(iframe[height="0"]){display:none !important;}
/* En-tête */
.agb-header{display:flex;align-items:center;gap:14px;background:var(--agb-card);border:1px solid var(--agb-border);border-radius:16px;padding:12px 16px;box-shadow:0 2px 10px rgba(15,61,30,.06);margin-bottom:14px;}
.agb-header img{width:56px;height:56px;border-radius:14px;flex:0 0 auto;box-shadow:0 2px 8px rgba(15,61,30,.25);}
.agb-title{font-size:1.55rem;font-weight:800;color:var(--agb-dark);line-height:1.1;letter-spacing:-.01em;}
.agb-sub{font-size:.9rem;color:var(--agb-muted);font-weight:500;margin-top:2px;}
.agb-chip{margin-left:auto;font-size:.7rem;font-weight:700;color:var(--agb-dark);background:#E8F5E9;border:1px solid #C8E6C9;border-radius:999px;padding:4px 10px;white-space:nowrap;}
@media (max-width:480px){.agb-chip{display:none}.agb-title{font-size:1.35rem}.agb-header img{width:48px;height:48px}}
/* Cartes */
.agb-card{background:var(--agb-card);border:1px solid var(--agb-border);border-radius:16px;padding:16px 18px;box-shadow:0 2px 10px rgba(15,61,30,.05);margin:6px 0 12px 0;}
.agb-card h3{margin:0 0 4px 0;font-size:1.08rem;font-weight:700;color:var(--agb-dark);}
.agb-muted{color:var(--agb-muted);font-size:.9rem;margin:0;}
.agb-section{font-weight:700;color:var(--agb-dark);font-size:1rem;margin:10px 0 6px 0;}
.agb-badge{display:inline-flex;align-items:center;gap:6px;font-weight:700;font-size:.8rem;border-radius:999px;padding:5px 12px;letter-spacing:.02em;}
.agb-diag-name{font-size:1.45rem;font-weight:800;line-height:1.2;margin:10px 0 2px 0;color:var(--agb-text);}
.agb-diag-meta{font-size:.85rem;color:var(--agb-muted);margin-bottom:10px;}
.agb-conf{font-size:2rem;font-weight:800;line-height:1;}
.agb-prob{margin:7px 0;}
.agb-prob-row{display:flex;justify-content:space-between;font-size:.88rem;margin-bottom:3px;}
.agb-bar{height:9px;background:#EDF3ED;border-radius:999px;overflow:hidden;}
.agb-bar > div{height:100%;border-radius:999px;}
.agb-reco{background:#F9FBF7;border:1px solid var(--agb-border);border-left:4px solid var(--agb-gold);border-radius:12px;padding:12px 14px;margin-top:12px;}
.agb-reco ul, .agb-reco ol{margin:4px 0 6px 0;padding-left:20px;}
.agb-reco li{margin:3px 0;font-size:.92rem;}
.agb-reco b{color:var(--agb-dark);}
.agb-img-title{font-weight:700;font-size:.92rem;color:var(--agb-dark);margin:2px 0 6px 2px;}
.agb-hist{display:flex;gap:12px;align-items:center;}
.agb-hist img{width:64px;height:64px;object-fit:cover;border-radius:12px;border:1px solid var(--agb-border);}
/* Boutons larges, lisibles en plein soleil */
.stButton > button, .stDownloadButton > button, .stLinkButton > a{min-height:52px;border-radius:14px !important;font-weight:700 !important;font-size:1rem !important;border:1.5px solid var(--agb-border);transition:transform .05s ease;}
.stButton > button:active, .stDownloadButton > button:active{transform:scale(.98);}
.stButton > button[kind="primary"], [data-testid="stBaseButton-primary"], .stDownloadButton > button{background:var(--agb-primary) !important;border-color:var(--agb-primary) !important;color:#fff !important;}
.stButton > button[kind="primary"] p, [data-testid="stBaseButton-primary"] p, .stDownloadButton > button p{color:#fff !important;}
.stButton > button[kind="secondary"]{background:#fff;color:var(--agb-dark);}
.st-key-reset_haut button, .st-key-reset_bas button{background:#E8F5E9 !important;border:2px solid #2E7D32 !important;color:#1B5E20 !important;min-height:58px;font-size:1.05rem !important;}
.st-key-reset_haut button p, .st-key-reset_bas button p{color:#1B5E20 !important;font-weight:800 !important;}
/* Sélecteur des 3 modes d'acquisition : toujours sur une ligne */
.st-key-modes [data-testid="stHorizontalBlock"]{flex-wrap:nowrap !important;gap:8px !important;}
.st-key-modes [data-testid="stColumn"], .st-key-modes [data-testid="column"]{min-width:0 !important;flex:1 1 0 !important;width:auto !important;}
.st-key-modes .stButton > button{min-height:74px;padding:6px 4px;white-space:normal;line-height:1.2;font-size:.86rem !important;}
[data-testid="stCameraInput"], [data-testid="stFileUploader"] section{border-radius:16px !important;}
[data-testid="stFileUploader"] section{border:2px dashed #A5D6A7 !important;background:#FBFDFB;min-height:120px;}
[data-testid="stCameraInput"] button{min-height:52px;font-weight:700;}
[data-testid="stExpander"]{background:#fff;border:1px solid var(--agb-border) !important;border-radius:16px !important;}
[data-testid="stImage"] img{border-radius:14px;border:1px solid var(--agb-border);}
/* Barre de navigation inférieure */
.st-key-nav_bas{position:fixed !important;left:0;right:0;bottom:0;z-index:1000;background:#FFFFFF;border-top:1px solid var(--agb-border);box-shadow:0 -6px 18px rgba(15,61,30,.08);padding:6px 6px calc(6px + env(safe-area-inset-bottom)) 6px;}
.st-key-nav_bas [role="radiogroup"]{display:flex;flex-wrap:nowrap;justify-content:space-around;gap:4px;max-width:760px;margin:0 auto;}
.st-key-nav_bas [role="radiogroup"] > label{flex:1 1 0;display:flex;justify-content:center;align-items:center;margin:0 !important;padding:8px 2px;min-height:54px;border-radius:12px;cursor:pointer;}
.st-key-nav_bas [role="radiogroup"] > label > div:first-child{display:none !important;}
.st-key-nav_bas [role="radiogroup"] > label p{font-size:.8rem;font-weight:600;text-align:center;white-space:normal;line-height:1.15;color:var(--agb-muted);margin:0;}
.st-key-nav_bas [role="radiogroup"] > label:has(input:checked){background:#E8F5E9;}
.st-key-nav_bas [role="radiogroup"] > label:has(input:checked) p{color:var(--agb-dark);font-weight:800;}
.st-key-nav_bas [data-testid="stWidgetLabel"]{display:none;}
</style>
"""


def injecter_pwa():
    """Balises meta mobiles / PWA injectées dans le document parent (Streamlit ne permet pas d'éditer <head>)."""
    icone = LOGO_PIL.resize((192, 192), Image.LANCZOS)
    buf = io.BytesIO()
    icone.save(buf, "PNG")
    icone_b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    script = """
<script>
(function(){
  const ICON = "data:image/png;base64,__ICON__";
  const docs = [];
  try { docs.push(window.parent.document); } catch(e) {}
  try { if (window.top !== window.parent) docs.push(window.top.document); } catch(e) {}
  docs.forEach(function(d){
    if (!d || d.__agbPwa) return; d.__agbPwa = true;
    function meta(name, content){
      let m = d.head.querySelector('meta[name="'+name+'"]');
      if(!m){ m = d.createElement('meta'); m.setAttribute('name', name); d.head.appendChild(m); }
      m.setAttribute('content', content);
    }
    meta('viewport', 'width=device-width, initial-scale=1, viewport-fit=cover');
    meta('theme-color', '#1B5E20');
    meta('mobile-web-app-capable', 'yes');
    meta('apple-mobile-web-app-capable', 'yes');
    meta('apple-mobile-web-app-status-bar-style', 'black-translucent');
    meta('apple-mobile-web-app-title', "Agba n'gna");
    meta('application-name', "Agba n'gna");
    meta('description', "Agba n'gna - Diagnostic IA du manioc : CMD, CBSD, CBB, CGM.");
    let l = d.createElement('link'); l.rel = 'apple-touch-icon'; l.href = ICON; d.head.appendChild(l);
    try {
      const manifest = {
        name: "Agba n'gna - Diagnostic IA du Manioc", short_name: "Agba n'gna",
        start_url: d.location.href.split('#')[0], display: "standalone",
        background_color: "#F6F9F6", theme_color: "#1B5E20",
        icons: [{src: ICON, sizes: "192x192", type: "image/png", purpose: "any maskable"}]
      };
      const url = URL.createObjectURL(new Blob([JSON.stringify(manifest)], {type: 'application/manifest+json'}));
      let m = d.head.querySelector('link[rel="manifest"]');
      if (!m) { m = d.createElement('link'); m.rel = 'manifest'; d.head.appendChild(m); }
      m.href = url;
    } catch(e) {}
  });
})();
</script>
""".replace("__ICON__", icone_b64)
    components.html(script, height=0)


def bloc_html(contenu):
    """Rend du HTML (lignes compactées pour éviter l'interprétation Markdown)."""
    st.markdown("\n".join(l.strip() for l in contenu.splitlines() if l.strip()),
                unsafe_allow_html=True)


def _png_b64(img_np, cote=128):
    im = Image.fromarray(img_np)
    im.thumbnail((cote, cote))
    buf = io.BytesIO()
    im.convert("RGB").save(buf, "JPEG", quality=80)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def est_application_mobile():
    """Vrai si l'app est ouverte dans le wrapper Android (User-Agent ou ?app=android)."""
    try:
        if st.query_params.get("app") == "android":
            return True
    except Exception:
        pass
    try:
        return "AgbangnaApp" in st.context.headers.get("User-Agent", "")
    except Exception:
        return False


# ==========================================================================
# ÉTAT DE SESSION
# ==========================================================================
PAGES = ["🔬 Scanner", "📊 Analyses", "📚 Fiches Maladies", "ℹ️ À propos"]
MODES = {
    "camera": "📸\nPrendre une photo",
    "galerie": "🖼️\nGalerie / Fichier",
    "coller": "📋\nColler l'image",
}
DEFAUTS = {
    "camera_key": 0,
    "uploader_key": 0,
    "paste_key": 0,
    "resultat": None,
    "historique": [],
    "mode": "camera",
    "dernier_hash": None,
    "page": PAGES[0],
}
for _k, _v in DEFAUTS.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v if not isinstance(_v, list) else list(_v)


def nouvelle_photo():
    """Réinitialise l'analyse et vide les widgets (nouvelles clés dynamiques)."""
    st.session_state.resultat = None
    st.session_state.dernier_hash = None
    st.session_state.camera_key += 1
    st.session_state.uploader_key += 1
    st.session_state.paste_key += 1
    st.session_state.page = PAGES[0]


def choisir_mode(mode):
    st.session_state.mode = mode


def revoir_analyse(index):
    st.session_state.resultat = st.session_state.historique[index]
    st.session_state.page = PAGES[0]


def vider_historique():
    st.session_state.historique = []


def bouton_nouvelle_photo(cle):
    st.button("🔄 Prendre une nouvelle photo", key=cle, on_click=nouvelle_photo,
              use_container_width=True)


# ==========================================================================
# COMPOSANTS D'INTERFACE
# ==========================================================================
def afficher_entete():
    bloc_html(f"""
    <div class="agb-header">
      <img src="data:image/svg+xml;base64,{LOGO_SVG_B64}" alt="Logo Agba n'gna"/>
      <div>
        <div class="agb-title">{APP_NOM}</div>
        <div class="agb-sub">{APP_SOUS_TITRE}</div>
      </div>
      <span class="agb-chip">🧠 EfficientNetB0 · Grad-CAM</span>
    </div>
    """)


def lancer_analyse(image_bytes, source):
    empreinte = hashlib.md5(image_bytes).hexdigest()
    if empreinte == st.session_state.dernier_hash:
        return
    st.session_state.dernier_hash = empreinte
    try:
        with st.spinner("🧠 Analyse de la feuille en cours…"):
            res = analyser_image(image_bytes, source)
    except Exception as e:
        st.error(f"❌ Impossible de lire cette image ({e}). Essayez un autre fichier JPG, PNG ou WEBP.")
        return
    st.session_state.resultat = res
    st.session_state.historique.insert(0, res)
    del st.session_state.historique[20:]
    st.rerun()


def zone_acquisition():
    bloc_html("""
    <div class="agb-card">
      <h3>Analyser une feuille de manioc</h3>
      <p class="agb-muted">Choisissez une méthode : photo directe sur le terrain, image de la galerie,
      ou image copiée dans le presse-papiers.</p>
    </div>
    """)

    with st.container(key="modes"):
        cols = st.columns(3)
        for col, (mode, libelle) in zip(cols, MODES.items()):
            with col:
                st.button(libelle, key=f"mode_{mode}", on_click=choisir_mode, args=(mode,),
                          type="primary" if st.session_state.mode == mode else "secondary",
                          use_container_width=True)

    mode = st.session_state.mode
    if mode == "camera":
        photo = st.camera_input("Cadrez une seule feuille de manioc, à la lumière du jour",
                                key=f"camera_{st.session_state.camera_key}")
        if photo is not None:
            lancer_analyse(photo.getvalue(), "Appareil photo")

    elif mode == "galerie":
        fichier = st.file_uploader("Choisir une image depuis le téléphone ou le PC (JPG, PNG, WEBP)",
                                   type=["jpg", "jpeg", "png", "webp"],
                                   key=f"uploader_{st.session_state.uploader_key}")
        if fichier is not None:
            lancer_analyse(fichier.getvalue(), "Galerie / fichier")

    else:
        bloc_html("""
        <div class="agb-card">
          <p class="agb-muted">💻 <b>PC</b> : copiez une image (clic droit → <i>Copier l'image</i> ou capture d'écran),
          puis touchez le bouton ci-dessous.<br>📱 <b>Mobile</b> : appui long sur une image → <i>Copier</i>,
          puis touchez le bouton et choisissez <i>Coller</i>.</p>
        </div>
        """)
        if PASTE_DISPONIBLE:
            try:
                colle = paste_image_button(
                    "📋 Coller l'image depuis le presse-papiers",
                    text_color="#FFFFFF",
                    background_color="#2E7D32",
                    hover_background_color="#1B5E20",
                    key=f"paste_{st.session_state.paste_key}",
                    errors="ignore",
                )
            except Exception:
                colle = None
                st.warning("Le collage n'est pas disponible sur ce navigateur. Utilisez « Galerie / Fichier ».")
            if colle is not None and getattr(colle, "image_data", None) is not None:
                buf = io.BytesIO()
                colle.image_data.convert("RGB").save(buf, "PNG")
                lancer_analyse(buf.getvalue(), "Presse-papiers")
        else:
            st.info("Composant de collage non installé (streamlit-paste-button). Utilisez « Galerie / Fichier ».")

    with st.expander("💡 Conseils pour une photo fiable"):
        bloc_html("<ul>" + "".join(f"<li>{c}</li>" for c in CONSEILS_PHOTO) + "</ul>")


def carte_rejet(res):
    couleur, fond = COULEURS_STATUT["rejete"]
    st.image(res["image"], caption="Image reçue", use_container_width=True)

    if res.get("type_rejet") == "gardien":
        titre = "Feuille de manioc non reconnue"
        meta = (
            f"Confiance Manioc (gardien IA) : <b>{res['proba_manioc'] * 100:.1f} %</b> "
            f"— minimum requis : {SEUIL_MANIOC * 100:.0f} %"
        )
        message_gras = "Cette image ne semble pas être une feuille de manioc. Veuillez cadrer une feuille palmée de manioc."
    else:
        titre = "Aucune feuille détectée"
        meta = (
            f"Taux de feuillage vert (ExG) : <b>{res['taux_vert'] * 100:.1f} %</b> "
            f"— minimum requis : {SEUIL_VERT * 100:.0f} %"
        )
        message_gras = "Veuillez photographier une feuille de manioc."

    bloc_html(f"""
    <div class="agb-card" style="border-left:5px solid {couleur};">
      <span class="agb-badge" style="color:{couleur};background:{fond};">🚫 Image rejetée</span>
      <div class="agb-diag-name">{titre}</div>
      <div class="agb-diag-meta">{meta}</div>
      <div class="agb-reco"><b>⚠️ {message_gras}</b>
      <ul>{''.join(f'<li>{c}</li>' for c in CONSEILS_PHOTO)}</ul></div>
    </div>
    """)


def carte_diagnostic(res):
    info = INFOS_CLASSES[res["classe"]]
    statut = res["statut"]
    couleur, fond = COULEURS_STATUT[statut]
    badge = {"sain": "✅ Plant sain", "maladie": "⚠️ Maladie détectée",
             "incertain": "❔ Diagnostic incertain"}[statut]
    date = res["horodatage"].strftime("%d/%m/%Y · %H:%M")

    barres = []
    ordre = sorted(range(5), key=lambda i: res["probs"][i], reverse=True)
    for i in ordre:
        p = res["probs"][i]
        c = couleur if i == res["classe"] else "#A5D6A7"
        gras = "font-weight:700;" if i == res["classe"] else ""
        barres.append(
            f'<div class="agb-prob"><div class="agb-prob-row"><span style="{gras}">'
            f'{INFOS_CLASSES[i]["emoji"]} {html.escape(INFOS_CLASSES[i]["nom"])}</span>'
            f'<span style="{gras}">{p * 100:.1f} %</span></div>'
            f'<div class="agb-bar"><div style="width:{max(p * 100, 0.8):.1f}%;background:{c};"></div></div></div>'
        )

    produits_html = "".join(
        f"<li><b>{html.escape(p)}</b> : {html.escape(r)}</li>" for p, r in info["produits"]
    )
    if statut == "incertain":
        titre = f"Hypothèse : {info['nom']}"
        reco = (
            f'<div class="agb-reco"><b>⚠️ Confiance {res["confiance"] * 100:.1f} % &lt; seuil '
            f'{SEUIL_CONFIANCE * 100:.0f} % — Mesures préventives suggérées</b>'
            '<div style="margin-top:6px;font-weight:700;font-size:.88rem;">🚜 Mesures à prendre</div>'
            f'<ol>{"".join(f"<li>{html.escape(a)}</li>" for a in info["actions"])}</ol>'
            '<div style="font-weight:700;font-size:.88rem;">🧪 Produits recommandés et rôle</div>'
            f'<ul>{produits_html}</ul></div>'
        )
    else:
        titre = info["nom"]
        reco = (
            '<div class="agb-reco"><b>📋 Recommandations agronomiques</b>'
            '<div style="margin-top:6px;font-weight:700;font-size:.88rem;">🔎 Symptômes</div>'
            f'<ul>{"".join(f"<li>{html.escape(s)}</li>" for s in info["symptomes"])}</ul>'
            '<div style="font-weight:700;font-size:.88rem;">🚜 Actions terrain immédiates</div>'
            f'<ol>{"".join(f"<li>{html.escape(a)}</li>" for a in info["actions"])}</ol>'
            '<div style="font-weight:700;font-size:.88rem;">🧪 Produits recommandés et rôle</div>'
            f'<ul>{produits_html}</ul></div>'
        )

    bloc_html(f"""
    <div class="agb-card" style="border-top:5px solid {couleur};">
      <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:10px;">
        <div style="min-width:0;">
          <span class="agb-badge" style="color:{couleur};background:{fond};">{badge}</span>
          <div class="agb-diag-name">{info['emoji']} {html.escape(titre)}</div>
          <div class="agb-diag-meta">{html.escape(info['agent'])} · {date}</div>
        </div>
        <div style="text-align:right;flex:0 0 auto;">
          <div class="agb-conf" style="color:{couleur};">{res['confiance'] * 100:.0f}%</div>
          <div class="agb-diag-meta" style="margin:0;">confiance</div>
        </div>
      </div>
      <div class="agb-section">📊 Probabilités des 5 classes</div>
      {''.join(barres)}
      {reco}
    </div>
    """)


def composant_partage(res):
    """Bouton de partage : pont Android natif > Web Share API > copie + lien WhatsApp."""
    texte = texte_partage(res)
    payload = json.dumps({"text": texte, "title": f"{APP_NOM} — Diagnostic"}).replace("</", "<\\/")
    lien_wa = json.dumps("https://wa.me/?text=" + urllib.parse.quote(texte))
    page = """
<style>
  body{margin:0;font-family:'Plus Jakarta Sans',system-ui,-apple-system,'Segoe UI',Roboto,sans-serif;}
  button{width:100%;min-height:52px;border-radius:14px;border:1.5px solid #2E7D32;background:#FFFFFF;
         color:#1B5E20;font-weight:700;font-size:1rem;cursor:pointer;font-family:inherit;}
  button:active{transform:scale(.98);background:#E8F5E9;}
  .s{font-size:.78rem;color:#5F6F60;text-align:center;margin-top:6px;min-height:18px;}
  .s a{color:#1B5E20;font-weight:700;}
</style>
<button id="b">📤 Partager le diagnostic</button>
<div id="s" class="s">WhatsApp · SMS · E-mail</div>
<script>
  const P = __PAYLOAD__;
  const WA = __WA__;
  function fenetres(){ const l=[window]; try{ if(window.parent!==window) l.push(window.parent);}catch(e){}
    try{ if(window.top!==window && window.top!==window.parent) l.push(window.top);}catch(e){} return l; }
  function pont(){ for (const w of fenetres()){ try{ if(w.AgbaBridge) return w.AgbaBridge; }catch(e){} } return null; }
  async function copier(t){
    try{ await navigator.clipboard.writeText(t); return true; }catch(e){}
    try{ const ta=document.createElement('textarea'); ta.value=t; document.body.appendChild(ta); ta.select();
         const ok=document.execCommand('copy'); ta.remove(); return ok; }catch(e){ return false; }
  }
  document.getElementById('b').addEventListener('click', async function(){
    const s = document.getElementById('s');
    const br = pont();
    if (br){ br.postMessage(JSON.stringify({action:'share', text:P.text, title:P.title}));
             s.textContent = 'Ouverture du menu de partage…'; return; }
    for (const w of fenetres()){
      try{
        if (w.navigator && w.navigator.share){
          await w.navigator.share({title:P.title, text:P.text});
          s.textContent = '✅ Diagnostic partagé'; return;
        }
      }catch(e){ if (e && e.name === 'AbortError'){ s.textContent = 'Partage annulé'; return; } }
    }
    const ok = await copier(P.text);
    s.innerHTML = (ok ? '✅ Résumé copié · ' : '') + '<a href="' + WA + '" target="_blank" rel="noopener">Ouvrir WhatsApp ↗</a>';
  });
</script>
""".replace("__PAYLOAD__", payload).replace("__WA__", lien_wa)
    components.html(page, height=84)


def composant_pdf_application(pdf_bytes, nom_fichier):
    """Dans l'APK Android, le téléchargement passe par le pont natif (enregistrement + partage)."""
    b64 = base64.b64encode(pdf_bytes).decode("ascii")
    page = """
<style>
  body{margin:0;font-family:'Plus Jakarta Sans',system-ui,-apple-system,'Segoe UI',Roboto,sans-serif;}
  button{width:100%;min-height:52px;border-radius:14px;border:1.5px solid #2E7D32;background:#2E7D32;
         color:#FFFFFF;font-weight:700;font-size:1rem;cursor:pointer;font-family:inherit;}
  button:active{transform:scale(.98);background:#1B5E20;}
  .s{font-size:.78rem;color:#5F6F60;text-align:center;margin-top:6px;min-height:18px;}
</style>
<button id="b">📄 Exporter le bilan PDF</button>
<div id="s" class="s">Enregistrer · Drive · WhatsApp</div>
<script>
  const DATA = "__B64__", NOM = "__NOM__";
  function pont(){ for (const w of [window, window.parent, window.top]){ try{ if(w && w.AgbaBridge) return w.AgbaBridge; }catch(e){} } return null; }
  document.getElementById('b').addEventListener('click', function(){
    const s = document.getElementById('s'); const br = pont();
    if (br){ br.postMessage(JSON.stringify({action:'pdf', filename:NOM, data:DATA})); s.textContent='📲 PDF prêt…'; return; }
    const a = document.createElement('a'); a.href = 'data:application/pdf;base64,' + DATA; a.download = NOM;
    document.body.appendChild(a); a.click(); a.remove(); s.textContent = '✅ Téléchargement lancé';
  });
</script>
""".replace("__B64__", b64).replace("__NOM__", nom_fichier)
    components.html(page, height=84)


def afficher_resultat(res):
    if res["statut"] == "rejete":
        carte_rejet(res)
        return

    # 1. Comparaison visuelle côte à côte
    col_g, col_d = st.columns(2)
    with col_g:
        bloc_html('<div class="agb-img-title">📷 Image capturée</div>')
        st.image(res["image"], use_container_width=True)
    with col_d:
        bloc_html('<div class="agb-img-title">🔍 Analyse Grad-CAM</div>')
        st.image(res["cam"], use_container_width=True,
                 caption="Zones rouges = symptômes ayant guidé la décision")

    # 2. Carte clinique
    carte_diagnostic(res)

    # 3. Partage & export
    if "pdf" not in res:
        res["pdf"] = generer_pdf(res)
    nom_pdf = f"Agbangna_{res['id']}.pdf"
    col_p, col_e = st.columns(2)
    with col_p:
        composant_partage(res)
    with col_e:
        if est_application_mobile():
            composant_pdf_application(res["pdf"], nom_pdf)
        else:
            st.download_button("📄 Exporter le bilan PDF", data=res["pdf"], file_name=nom_pdf,
                               mime="application/pdf", use_container_width=True,
                               key=f"pdf_{res['id']}")


# ==========================================================================
# PAGES
# ==========================================================================
def page_scanner():
    res = st.session_state.resultat
    if res is None:
        zone_acquisition()
    else:
        bouton_nouvelle_photo("reset_haut")
        afficher_resultat(res)
        bouton_nouvelle_photo("reset_bas")


def page_historique():
    hist = st.session_state.historique
    bloc_html(f"""
    <div class="agb-card"><h3>📊 Analyses de la session</h3>
    <p class="agb-muted">{len(hist)} analyse(s) — l'historique est conservé tant que l'onglet reste ouvert
    (aucune image n'est stockée sur le serveur).</p></div>
    """)
    if not hist:
        st.info("Aucune analyse pour le moment. Rendez-vous dans l'onglet **🔬 Scanner**.")
        return

    malades = sum(1 for r in hist if r["statut"] == "maladie")
    sains = sum(1 for r in hist if r["statut"] == "sain")
    c1, c2, c3 = st.columns(3)
    c1.metric("Analyses", len(hist))
    c2.metric("Saines", sains)
    c3.metric("Malades", malades)

    for i, r in enumerate(hist):
        couleur, fond = COULEURS_STATUT[r["statut"]]
        if r["statut"] == "rejete":
            titre = "🚫 Image rejetée"
            if r.get("type_rejet") == "gardien":
                detail = f"Non-Manioc (confiance {r['proba_manioc'] * 100:.1f} %)"
            else:
                detail = f"Vert ExG {r['taux_vert'] * 100:.1f} %"
        else:
            info = INFOS_CLASSES[r["classe"]]
            titre = f"{info['emoji']} {info['nom']}"
            detail = f"Confiance {r['confiance'] * 100:.1f} %" + (" · incertain" if r["statut"] == "incertain" else "")
        bloc_html(f"""
        <div class="agb-card" style="border-left:5px solid {couleur};padding:12px 14px;margin-bottom:6px;">
          <div class="agb-hist">
            <img src="data:image/jpeg;base64,{_png_b64(r['image'])}" alt="vignette"/>
            <div style="min-width:0;">
              <div style="font-weight:700;">{html.escape(titre)}</div>
              <div class="agb-muted">{detail}</div>
              <div class="agb-muted" style="font-size:.78rem;">{r['horodatage'].strftime('%d/%m/%Y · %H:%M:%S')} · {html.escape(r['source'])}</div>
            </div>
          </div>
        </div>
        """)
        st.button("👁️ Revoir ce diagnostic", key=f"revoir_{i}_{r['id']}", on_click=revoir_analyse,
                  args=(i,), use_container_width=True)

    st.button("🗑️ Effacer l'historique", key="vider_hist", on_click=vider_historique,
              use_container_width=True)


def page_fiches():
    bloc_html("""
    <div class="agb-card"><h3>📚 Fiches maladies du manioc</h3>
    <p class="agb-muted">Reconnaître les symptômes et agir vite sur le terrain.</p></div>
    """)
    for i in range(5):
        info = INFOS_CLASSES[i]
        with st.expander(f"{info['emoji']}  {info['nom']}", expanded=False):
            bloc_html(f"""
            <p class="agb-muted"><b>{html.escape(info['nom_long'])}</b><br>
            Agent : {html.escape(info['agent'])}<br>Gravité : {html.escape(info['gravite'])}<br>
            Transmission : {html.escape(info['transmission'])}</p>
            <div class="agb-reco"><b>🔎 Symptômes</b>
            <ul>{''.join(f'<li>{html.escape(s)}</li>' for s in info['symptomes'])}</ul>
            <b>🚜 Conduite à tenir</b>
            <ol>{''.join(f'<li>{html.escape(a)}</li>' for a in info['actions'])}</ol></div>
            """)


def page_a_propos():
    bloc_html(f"""
    <div class="agb-card">
      <h3>ℹ️ À propos d'{APP_NOM}</h3>
      <p class="agb-muted">{APP_NOM} (« {APP_SOUS_TITRE} ») aide les producteurs, techniciens et
      agents de vulgarisation à identifier rapidement les principales maladies foliaires du manioc à partir
      d'une simple photo : <b>CMD</b>, <b>CBSD</b>, <b>CBB</b>, <b>CGM</b> ou feuille saine.</p>
    </div>
    """)
    c1, c2, c3 = st.columns(3)
    c1.metric("Exactitude (test)", f"{cfg.get('exactitude_test', 0) * 100:.1f} %")
    c2.metric("F1-macro (test)", f"{cfg.get('f1_macro_test', 0) * 100:.1f} %")
    c3.metric("Entrée modèle", f"{IMG_SIZE}×{IMG_SIZE}")

    bloc_html(f"""
    <div class="agb-card">
      <h3>🧠 Comment ça marche ?</h3>
      <ol class="agb-muted" style="padding-left:18px;">
        <li><b>Filtre végétal ExG</b> : les images sans feuillage vert suffisant (&lt; {SEUIL_VERT * 100:.0f} %) sont rejetées.</li>
        <li><b>Gardien MobileNetV2</b> : vérifie que l'image est bien une feuille de manioc (seuil {SEUIL_MANIOC * 100:.0f} %).</li>
        <li><b>EfficientNetB0</b> calibré par classe prédit la maladie.</li>
        <li>Si la confiance est &lt; {SEUIL_CONFIANCE * 100:.0f} %, le diagnostic est signalé comme <b>incertain</b>.</li>
        <li><b>Grad-CAM</b> montre les zones de la feuille qui ont guidé la décision.</li>
      </ol>
    </div>
    <div class="agb-card">
      <h3>📲 Installer l'application sur votre téléphone</h3>
      <p class="agb-muted"><b>Android (Chrome)</b> : menu ⋮ → <i>Ajouter à l'écran d'accueil</i> / <i>Installer l'application</i>.<br>
      <b>iPhone (Safari)</b> : bouton Partager → <i>Sur l'écran d'accueil</i>.<br>
      <b>APK Android</b> : installez le fichier <code>Agba_ngna_v1.0.apk</code> reçu par WhatsApp ou Drive
      (autoriser « sources inconnues » à la première installation).</p>
      <p class="agb-muted">🔗 Lien à partager : <a href="{APP_URL}" target="_blank">{APP_URL}</a></p>
    </div>
    <div class="agb-card">
      <h3>⚠️ Avertissement</h3>
      <p class="agb-muted">Outil d'aide à la décision : en cas de doute ou de forte infestation, faites confirmer
      le diagnostic par un agent agricole ou un laboratoire de phytopathologie. Les images sont traitées en
      mémoire et ne sont pas conservées sur le serveur.</p>
      <p class="agb-muted" style="font-size:.8rem;">Version {APP_VERSION}</p>
    </div>
    """)


# ==========================================================================
# APPLICATION
# ==========================================================================
st.markdown(CSS, unsafe_allow_html=True)
injecter_pwa()
afficher_entete()

with st.container(key="nav_bas"):
    st.radio("Navigation", PAGES, key="page", horizontal=True, label_visibility="collapsed")

page = st.session_state.page
if page == PAGES[0]:
    page_scanner()
elif page == PAGES[1]:
    page_historique()
elif page == PAGES[2]:
    page_fiches()
else:
    page_a_propos()
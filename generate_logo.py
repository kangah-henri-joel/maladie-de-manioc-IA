"""
generate_logo.py — Logo officiel « Agba🌿n'gna » (Diagnostic IA du Manioc)

Feuille palmée de manioc stylisée : 7 folioles vert émeraude (#1B5E20) avec
nervures dorées (#D4AF37) sur un carré aux coins arrondis vert forêt (#0F3D1E).

Le même jeu de paramètres géométriques sert à produire :
  * le SVG vectoriel (en-tête de l'application Streamlit) ;
  * le PNG 512×512 (icône Android .apk / raccourci mobile / PDF), dessiné en
    Pillow pur (aucune dépendance système type Cairo, fonctionne sous Windows).

Usage :
    python generate_logo.py
Produit :
    logo_agbangna.png                       (512×512, icône officielle)
    logo_agbangna.svg                       (vectoriel)
    mobile_apk_flutter/assets/logo_agbangna.png
    mobile_apk_flutter/assets/logo_agbangna_foreground.png  (icône adaptative Android)
"""

import math
import os

from PIL import Image, ImageDraw

# --------------------------------------------------------------------------
# Charte graphique
# --------------------------------------------------------------------------
FOND = "#0F3D1E"          # vert forêt (carré arrondi)
HALO = "#14502A"          # halo discret derrière la feuille
FOLIOLE = "#1B5E20"       # vert émeraude
CONTOUR = "#3E8E41"       # liseré clair pour détacher les folioles du fond
OR = "#D4AF37"            # nervures dorées

TAILLE = 512              # espace de coordonnées de référence (viewBox)
RAYON_COINS = 112
CENTRE = (256.0, 300.0)   # point d'attache des folioles (sommet du pétiole)

# 7 folioles : (angle en degrés depuis la verticale, longueur)
FOLIOLES = [
    (-80, 138),
    (-53, 176),
    (-26, 206),
    (0, 222),
    (26, 206),
    (53, 176),
    (80, 138),
]
LARGEUR_REL = 0.15        # demi-largeur max d'une foliole / longueur


# --------------------------------------------------------------------------
# Géométrie commune
# --------------------------------------------------------------------------
def _controle_foliole(L):
    """Points de contrôle (repère local, foliole pointant vers le haut, base en 0,0)."""
    w = L * LARGEUR_REL
    # forme lancéolée, plus large au-delà du milieu (foliole de manioc)
    droite = [(0.0, 0.0), (w * 0.75, -L * 0.30), (w * 1.30, -L * 0.74), (0.0, -L)]
    gauche = [(0.0, -L), (-w * 1.30, -L * 0.74), (-w * 0.75, -L * 0.30), (0.0, 0.0)]
    return droite, gauche


def _bezier(p0, p1, p2, p3, n=48):
    pts = []
    for i in range(n + 1):
        t = i / n
        a, b, c, d = (1 - t) ** 3, 3 * (1 - t) ** 2 * t, 3 * (1 - t) * t ** 2, t ** 3
        pts.append((a * p0[0] + b * p1[0] + c * p2[0] + d * p3[0],
                    a * p0[1] + b * p1[1] + c * p2[1] + d * p3[1]))
    return pts


def _nervures_laterales(L):
    """Segments (repère local) des nervures secondaires dorées."""
    w = L * LARGEUR_REL
    segs = []
    for t in (0.36, 0.54, 0.72):
        y0 = -L * t
        dx = w * (0.55 if t < 0.7 else 0.50)
        dy = -L * 0.07
        segs.append(((0.0, y0), (dx, y0 + dy)))
        segs.append(((0.0, y0), (-dx, y0 + dy)))
    return segs


def _tourner(pt, angle_deg, origine=CENTRE, echelle=1.0, centre_echelle=(256.0, 256.0)):
    a = math.radians(angle_deg)
    x, y = pt
    xr = x * math.cos(a) - y * math.sin(a) + origine[0]
    yr = x * math.sin(a) + y * math.cos(a) + origine[1]
    # mise à l'échelle optionnelle autour du centre de l'image (icône adaptative)
    xr = centre_echelle[0] + (xr - centre_echelle[0]) * echelle
    yr = centre_echelle[1] + (yr - centre_echelle[1]) * echelle
    return xr, yr


# --------------------------------------------------------------------------
# SVG vectoriel
# --------------------------------------------------------------------------
def construire_svg(taille_affichage=None):
    """Retourne le logo au format SVG (chaîne)."""
    dim = f' width="{taille_affichage}" height="{taille_affichage}"' if taille_affichage else ""
    cx, cy = CENTRE
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {TAILLE} {TAILLE}"{dim} '
        f'role="img" aria-label="Logo Agba n\'gna">',
        f'<rect x="0" y="0" width="{TAILLE}" height="{TAILLE}" rx="{RAYON_COINS}" fill="{FOND}"/>',
        f'<circle cx="{cx}" cy="{cy - 70}" r="190" fill="{HALO}"/>',
        # pétiole doré
        f'<path d="M{cx} {cy} Q {cx + 6} {cy + 80} {cx - 18} {cy + 146}" fill="none" '
        f'stroke="{OR}" stroke-width="11" stroke-linecap="round"/>',
    ]
    for angle, L in FOLIOLES:
        d, g = _controle_foliole(L)
        path = (f"M{d[0][0]:.1f} {d[0][1]:.1f} "
                f"C{d[1][0]:.1f} {d[1][1]:.1f} {d[2][0]:.1f} {d[2][1]:.1f} {d[3][0]:.1f} {d[3][1]:.1f} "
                f"C{g[1][0]:.1f} {g[1][1]:.1f} {g[2][0]:.1f} {g[2][1]:.1f} {g[3][0]:.1f} {g[3][1]:.1f} Z")
        parts.append(f'<g transform="translate({cx} {cy}) rotate({angle})">')
        parts.append(f'<path d="{path}" fill="{FOLIOLE}" stroke="{CONTOUR}" '
                     f'stroke-width="3" stroke-linejoin="round"/>')
        parts.append(f'<line x1="0" y1="{-L * 0.05:.1f}" x2="0" y2="{-L * 0.9:.1f}" '
                     f'stroke="{OR}" stroke-width="5" stroke-linecap="round"/>')
        for (x1, y1), (x2, y2) in _nervures_laterales(L):
            parts.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
                         f'stroke="{OR}" stroke-width="2.6" stroke-linecap="round" opacity="0.85"/>')
        parts.append("</g>")
    parts.append(f'<circle cx="{cx}" cy="{cy}" r="13" fill="{OR}"/>')
    parts.append(f'<circle cx="{cx}" cy="{cy}" r="6" fill="{FOND}"/>')
    parts.append("</svg>")
    return "".join(parts)


# --------------------------------------------------------------------------
# PNG (Pillow pur, anticrénelage par sur-échantillonnage ×4)
# --------------------------------------------------------------------------
def dessiner_logo(taille=512, fond=True, echelle=1.0):
    """
    Dessine le logo et retourne une image PIL RGBA de `taille`×`taille`.
    fond=False  -> feuille seule sur fond transparent (premier plan d'icône adaptative).
    echelle     -> réduction autour du centre (0.62 conseillé pour l'icône adaptative).
    """
    ss = 4
    S = taille * ss
    k = S / TAILLE                      # facteur viewBox -> pixels
    img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    dr = ImageDraw.Draw(img)

    def P(pt):
        return (pt[0] * k, pt[1] * k)

    def tr(pt, angle):
        return P(_tourner(pt, angle, echelle=echelle))

    e = echelle
    if fond:
        dr.rounded_rectangle([0, 0, S - 1, S - 1], radius=RAYON_COINS * k, fill=FOND)
        hx, hy = _tourner((0, -70), 0, echelle=e)
        r = 190 * e
        dr.ellipse([P((hx - r, hy - r)), P((hx + r, hy + r))], fill=HALO)

    # pétiole (courbe quadratique échantillonnée)
    cx, cy = CENTRE
    p0, p1, p2 = (cx, cy), (cx + 6, cy + 80), (cx - 18, cy + 146)
    pet = []
    for i in range(41):
        t = i / 40
        x = (1 - t) ** 2 * p0[0] + 2 * (1 - t) * t * p1[0] + t ** 2 * p2[0]
        y = (1 - t) ** 2 * p0[1] + 2 * (1 - t) * t * p1[1] + t ** 2 * p2[1]
        pet.append(P(_tourner((x - cx, y - cy), 0, echelle=e)))
    lw = max(1, int(11 * k * e))
    dr.line(pet, fill=OR, width=lw, joint="curve")
    for extremite in (pet[0], pet[-1]):
        dr.ellipse([extremite[0] - lw / 2, extremite[1] - lw / 2,
                    extremite[0] + lw / 2, extremite[1] + lw / 2], fill=OR)

    for angle, L in FOLIOLES:
        d, g = _controle_foliole(L)
        contour_local = _bezier(*d) + _bezier(*g)[1:]
        poly = [tr(p, angle) for p in contour_local]
        dr.polygon(poly, fill=FOLIOLE, outline=CONTOUR, width=max(1, int(3 * k * e)))
        # nervure principale
        a, b = tr((0, -L * 0.05), angle), tr((0, -L * 0.9), angle)
        w5 = max(1, int(5 * k * e))
        dr.line([a, b], fill=OR, width=w5)
        for ext in (a, b):
            dr.ellipse([ext[0] - w5 / 2, ext[1] - w5 / 2, ext[0] + w5 / 2, ext[1] + w5 / 2], fill=OR)
        # nervures secondaires
        for s0, s1 in _nervures_laterales(L):
            dr.line([tr(s0, angle), tr(s1, angle)], fill=(212, 175, 55, 220),
                    width=max(1, int(2.6 * k * e)))

    c = P(_tourner((0, 0), 0, echelle=e))
    r1, r2 = 13 * k * e, 6 * k * e
    dr.ellipse([c[0] - r1, c[1] - r1, c[0] + r1, c[1] + r1], fill=OR)
    dr.ellipse([c[0] - r2, c[1] - r2, c[0] + r2, c[1] + r2], fill=FOND)

    return img.resize((taille, taille), Image.LANCZOS)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def main():
    base = os.path.dirname(os.path.abspath(__file__))

    logo = dessiner_logo(512)
    chemin_png = os.path.join(base, "logo_agbangna.png")
    logo.save(chemin_png, "PNG", optimize=True)

    with open(os.path.join(base, "logo_agbangna.svg"), "w", encoding="utf-8") as f:
        f.write(construire_svg())

    assets = os.path.join(base, "mobile_apk_flutter", "assets")
    os.makedirs(assets, exist_ok=True)
    logo.save(os.path.join(assets, "logo_agbangna.png"), "PNG", optimize=True)
    # Premier plan d'icône adaptative Android : feuille seule dans la zone sûre (66 %)
    dessiner_logo(512, fond=False, echelle=0.62).save(
        os.path.join(assets, "logo_agbangna_foreground.png"), "PNG", optimize=True)

    print(f"✅ Logo généré : {chemin_png} (512×512)")
    print("✅ SVG : logo_agbangna.svg")
    print(f"✅ Icônes Flutter copiées dans : {assets}")


if __name__ == "__main__":
    main()

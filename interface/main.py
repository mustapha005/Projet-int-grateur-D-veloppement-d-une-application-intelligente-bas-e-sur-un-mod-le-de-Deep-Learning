"""TileInspect — interface Streamlit de contrôle qualité industriel."""
import base64
import html
import os
import sys
import textwrap
from pathlib import Path
import pandas as pd
import requests
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from interface.api_runtime import ApiRuntime, ApiIndisponible

API = os.getenv("TILE_API_URL", "").strip()
DEMARRE_AUTO = os.getenv("TILE_AUTO_START_API", "1").lower() not in ("0", "false", "non")
LABELS = {"normal": "État normal", "defaut_superficiel": "Défaut superficiel", "defaut_critique": "Défaut critique"}
STATES = {
    "normal": ("#16816A", "#E8F7F2", "Conforme selon le modèle", "Aucun défaut identifié par le modèle."),
    "defaut_superficiel": ("#B66C09", "#FFF4E0", "À inspecter", "Une anomalie superficielle est suspectée."),
    "defaut_critique": ("#B93648", "#FDECEF", "Inspection prioritaire", "Une anomalie critique est suspectée."),
}
NAVIGATION = ["Vue d'ensemble", "Analyse", "Résultats", "Modèle"]
st.set_page_config(page_title="TileInspect | Inspection visuelle", page_icon="🔍", layout="wide", initial_sidebar_state="expanded")
st.markdown("<style>" + (ROOT / "interface/assets/dashboard.css").read_text(encoding="utf-8") + "</style>", unsafe_allow_html=True)

def h(value):
    return html.escape(str(value), quote=True)

def render(markup):
    st.markdown(textwrap.dedent(markup).strip(), unsafe_allow_html=True)

def page_heading(title, subtitle):
    render(f'<div class="ti-heading"><h1>{h(title)}</h1><p>{h(subtitle)}</p></div>')

def section_heading(title, subtitle=""):
    render(f'<div class="ti-section"><h2>{h(title)}</h2><p>{h(subtitle)}</p></div>')

def summary_card(label, value, detail="", accent="#087F78"):
    render(f'<div class="ti-metric" style="--accent:{accent}"><div class="ti-metric-label">{h(label)}</div><div class="ti-metric-value">{h(value)}</div><div class="ti-metric-detail">{h(detail)}</div></div>')

def result_style(classe):
    return STATES.get(classe, ("#586982", "#EEF2F6", "Résultat", "Vérifiez cette prédiction."))

@st.cache_resource(show_spinner=False)
def gestionnaire_api(url, demarrer_auto):
    return ApiRuntime(ROOT, url, demarrer_auto)

def appel(method, path, **kwargs):
    try:
        with st.spinner("Connexion au moteur d'analyse…"):
            url = gestionnaire_api(API, DEMARRE_AUTO).assurer_disponible()
        with requests.Session() as session:
            if not API:
                session.trust_env = False
            response = session.request(method, url + path, timeout=(3, 90), **kwargs)
        if not response.ok:
            try:
                detail = response.json().get("detail", "Erreur du serveur.")
            except ValueError:
                detail = "Erreur du serveur."
            st.error(detail if isinstance(detail, str) else "Requête invalide. Vérifiez le fichier.")
            return None
        return response
    except ApiIndisponible as erreur:
        st.error(str(erreur))
        return None
    except requests.RequestException:
        st.error("Impossible de joindre l'API. Vérifiez que FastAPI est accessible puis réessayez.")
        return None

def goto(page):
    st.session_state["destination"] = page
    st.rerun()

def image_uri(path):
    if not path.exists():
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(path.read_bytes()).decode("ascii")

def start_analysis(name, raw, mime):
    if len(raw) > 10 * 1024 * 1024:
        st.error("Le fichier dépasse la taille maximale de 10 Mo.")
        return
    with st.spinner("Analyse de la surface et génération de Grad-CAM…"):
        response = appel("POST", "/predict", files={"file": (name, raw, mime)})
    if response is not None:
        st.session_state["resultat"] = response.json()
        st.session_state["image_originale"] = raw
        st.session_state["nom_image"] = name
        st.session_state.pop("feedback_message", None)
        goto("Résultats")

if "destination" in st.session_state:
    st.session_state["navigation"] = st.session_state.pop("destination")

with st.sidebar:
    render("""
    <div class="ti-brand"><div class="ti-logo">▦</div><div><div class="ti-brand-name">TileInspect</div><div class="ti-brand-subtitle">Inspection industrielle</div></div></div>
    <div class="ti-nav-label">ESPACE DE TRAVAIL</div>
    """)
    page = st.radio("Navigation", NAVIGATION, key="navigation", label_visibility="collapsed")
    render("""
    <div class="ti-sidebar-divider"></div><div class="ti-sidebar-info"><i></i>Contrôle assisté par IA</div>
    <div class="ti-sidebar-meta">MobileNetV2 + LoRA<br>Classification · Grad-CAM</div>
    <div class="ti-sidebar-divider"></div><div class="ti-nav-label">PROJET INTÉGRATEUR · GROUPE 13C</div>
    <div class="ti-team">AGRIGAH Aya<br>AARAB Mustapha<br>TOUBANI Badr Eddine</div>
    """)

if page == "Vue d'ensemble":
    sample = image_uri(ROOT / "samples/exemple_1.jpg")
    media = f'<div class="ti-hero-media"><img src="{sample}" alt="Surface réelle de tuile magnétique"><div class="ti-scan"></div><div class="ti-hero-caption">Échantillon du dataset Magnetic Tile</div></div>' if sample else ""
    render(f"""
    <div class="ti-hero"><div><div class="ti-eyebrow">VISION PAR ORDINATEUR</div>
    <h1>Inspection visuelle<br>de pièces industrielles.</h1>
    <p>Identifiez les anomalies de surface sur les tuiles magnétiques, puis consultez la classe, la confiance et les zones influençant la prédiction.</p>
    <div class="ti-hero-tags"><span>3 classes reconnues</span><span>Explication Grad-CAM</span></div>
    </div>{media}</div>
    """)
    a, b = st.columns(2)
    with a:
        if st.button("Démarrer une analyse", type="primary", width="stretch"):
            goto("Analyse")
    with b:
        if st.button("Consulter les performances", width="stretch"):
            goto("Modèle")
    section_heading("Classes reconnues", "Trois résultats possibles à l'issue du contrôle.")
    for col, classe, mark, description in zip(st.columns(3), ("normal", "defaut_superficiel", "defaut_critique"), ("✓", "!", "×"), ("Surface sans défaut détecté.", "Anomalie de surface à contrôler.", "Anomalie critique à vérifier en priorité.")):
        color, tint, _, _ = result_style(classe)
        with col:
            render(f'<div class="ti-class-card" style="--state:{color};--tint:{tint}"><div class="ti-class-icon">{mark}</div><h3>{LABELS[classe]}</h3><p>{description}</p><div class="ti-class-line"></div></div>')
    section_heading("Processus d'inspection")
    render('<div class="ti-workflow"><div><strong>Importer</strong><span>Photo de la pièce</span></div><i>→</i><div><strong>Analyser</strong><span>Classification par FastAPI</span></div><i>→</i><div><strong>Interpréter</strong><span>Probabilités et Grad-CAM</span></div></div>')
    with st.expander("Voir des exemples de surfaces et d'anomalies"):
        illustration = ROOT / "interface/assets/illustration.png"
        if illustration.exists():
            st.image(str(illustration), caption="Exemples réels du dataset Magnetic Tile Surface Defects.", width="stretch")
    st.caption("Prototype pédagogique : les résultats doivent être validés par un opérateur humain.")

elif page == "Analyse":
    page_heading("Nouvelle inspection", "Déposez une image de tuile magnétique pour lancer le diagnostic.")
    left, right = st.columns(2, gap="large")
    raw = name = mime = None
    with left:
        with st.container(border=True):
            section_heading("Image à analyser", "JPEG, PNG, WebP ou BMP · 10 Mo maximum")
            source = st.radio("Source de l'image", ["Importer un fichier", "Utiliser un exemple"], horizontal=True)
            if source == "Importer un fichier":
                fichier = st.file_uploader("Déposez votre image", type=["jpg", "jpeg", "png", "webp", "bmp"], label_visibility="collapsed")
                if fichier is not None:
                    raw, name, mime = fichier.getvalue(), fichier.name, fichier.type or "application/octet-stream"
            else:
                samples = sorted((ROOT / "samples").glob("*.jpg"))
                if samples:
                    name = st.selectbox("Image de démonstration", [p.name for p in samples])
                    raw, mime = (ROOT / "samples" / name).read_bytes(), "image/jpeg"
                else:
                    st.info("Aucun exemple disponible.")
            if raw is not None:
                render(f'<div class="ti-file"><strong>{h(name)}</strong><span>{len(raw)/1024:.1f} Ko · Image sélectionnée</span></div>')
                if st.button("Lancer l'analyse", type="primary", width="stretch", key="predict"):
                    start_analysis(name, raw, mime)
            else:
                st.button("Lancer l'analyse", type="primary", width="stretch", disabled=True, key="predict_disabled")
        st.caption("Utilisez une image nette et représentative de la surface de la pièce.")
    with right:
        with st.container(border=True):
            section_heading("Aperçu de la pièce")
            if raw is not None:
                try:
                    st.image(raw, caption=name, width="stretch")
                except Exception:
                    st.warning("Aperçu indisponible ; l'API vérifiera le fichier.")
            else:
                render('<div class="ti-empty"><div class="ti-empty-icon">▧</div><strong>Aucune image sélectionnée</strong><p>L’aperçu de la surface apparaîtra ici.</p></div>')
    render('<div class="ti-process-note"><strong>Traitement automatique</strong><span>Redimensionnement, normalisation, classification et génération de Grad-CAM.</span></div>')

elif page == "Résultats":
    page_heading("Résultats d'inspection", "Consultez le diagnostic, les probabilités et l'explication visuelle.")
    result = st.session_state.get("resultat")
    if result is None:
        with st.container(border=True):
            render('<div class="ti-empty"><strong>Aucune inspection sélectionnée</strong><p>Lancez une analyse pour afficher le diagnostic.</p></div>')
            if st.button("Choisir une image", type="primary"):
                goto("Analyse")
    else:
        classe = result["classe"]
        color, tint, status, note = result_style(classe)
        render(f"""
        <div class="ti-result-banner" style="--state:{color};--tint:{tint}">
          <div class="ti-result-top"><span class="ti-result-pill">{h(status)}</span><span>Inspection #{h(result['id'])}</span></div>
          <div class="ti-result-main"><div><span>CLASSE PRÉDITE</span><h2>{h(LABELS.get(classe, classe))}</h2><p>{h(note)}</p></div>
          <div class="ti-result-numbers"><div><span>Confiance</span><strong>{result['confiance']:.1%}</strong></div><div><span>Temps API</span><strong>{result['temps_ms']:.0f}<small> ms</small></strong></div></div></div>
          <div class="ti-result-file">{h(st.session_state.get("nom_image", "Image analysée"))}</div>
        </div>
        """)
        st.caption("La confiance est issue de la softmax et n'est pas une mesure calibrée de certitude.")
        a, b = st.columns([1, 1.4], gap="large")
        with a:
            with st.container(border=True):
                section_heading("Répartition des probabilités", "Scores du modèle pour chaque classe.")
                for row in result.get("top3", []):
                    k = row["classe"]
                    percentage = max(0.0, min(100.0, float(row["probabilite"]) * 100))
                    bar_color = result_style(k)[0]
                    render(f'<div class="ti-prob"><div><span>{h(LABELS.get(k,k))}</span><b>{percentage:.2f}%</b></div><div class="ti-prob-track"><div style="width:{percentage:.4f}%;background:{bar_color}"></div></div></div>')
                st.caption("La classe qui obtient le score le plus élevé est retenue.")
        with b:
            with st.container(border=True):
                section_heading("Explication visuelle · Grad-CAM", "Image originale et zones influençant la prédiction.")
                x, y = st.columns(2)
                if st.session_state.get("image_originale"):
                    x.image(st.session_state["image_originale"], caption="Image originale", width="stretch")
                if result.get("gradcam_base64"):
                    try:
                        y.image(base64.b64decode(result["gradcam_base64"]), caption="Zones influentes", width="stretch")
                    except (ValueError, TypeError):
                        y.warning("Carte Grad-CAM indisponible.")
                st.caption("Grad-CAM ne constitue pas une segmentation certifiée du défaut.")
        with st.container(border=True):
            section_heading("Validation de l'opérateur", "Votre retour est enregistré dans l'historique.")
            a, b, c = st.columns(3)
            for column, button, value in [(a, "Prédiction correcte", True), (b, "Prédiction incorrecte", False)]:
                if column.button(button, key=f"feedback_{value}", width="stretch"):
                    r = appel("POST", f"/feedback/{result['id']}", json={"correcte": value})
                    if r is not None:
                        st.session_state["feedback_message"] = r.json()["message"]
            if c.button("Nouvelle analyse", type="primary", width="stretch"):
                goto("Analyse")
            if st.session_state.get("feedback_message"):
                st.success(st.session_state["feedback_message"])
    section_heading("Historique des inspections", "Prédictions enregistrées par le serveur.")
    with st.container(border=True):
        hist = appel("GET", "/history")
        if hist is not None:
            df = pd.DataFrame(hist.json())
            if df.empty:
                st.info("Aucune prédiction enregistrée.")
            else:
                a, b, c = st.columns(3)
                with a:
                    summary_card("Inspections", len(df), "Total enregistré")
                with b:
                    summary_card("États normaux", int((df["classe"] == "normal").sum()), "Selon le modèle", "#16816A")
                with c:
                    summary_card("Anomalies détectées", int((df["classe"] != "normal").sum()), "Selon le modèle", "#B66C09")
                affichage = df.drop(columns=["id"], errors="ignore").copy()
                affichage["classe"] = affichage["classe"].map(lambda k: LABELS.get(k,k))
                affichage["confiance"] = (affichage["confiance"] * 100).round(1)
                affichage = affichage.rename(columns={"date":"Date","fichier":"Fichier","classe":"Diagnostic","confiance":"Confiance (%)","temps_ms":"Temps (ms)","retour":"Retour"})
                st.dataframe(affichage, hide_index=True, width="stretch")
                csv = appel("GET", "/history.csv")
                if csv is not None:
                    st.download_button("Exporter l'historique (CSV)", data=csv.content, file_name="historique.csv", mime="text/csv")

else:
    page_heading("Performances du modèle", "Architecture, métriques sur le test et comparaison des modèles.")
    response = appel("GET", "/model-info")
    if response is not None:
        info = response.json()
        m = info["metriques"]
        render(f'<div class="ti-model-banner"><div><span>ARCHITECTURE SÉLECTIONNÉE</span><h2>{h(info["architecture"])}</h2><p>{h(info["framework"])} · {h(info.get("variante", ""))}</p></div><div class="ti-model-input"><span>TAILLE D’ENTRÉE</span><strong>{h(" × ".join(map(str,info["taille_entree"])))}</strong></div></div>')
        a,b,c = st.columns(3)
        with a:
            summary_card("Accuracy", f"{m['accuracy']:.2%}", "Jeu de test")
        with b:
            summary_card("Macro-F1", f"{m['macro_f1']:.2%}", "Jeu de test")
        with c:
            summary_card("Rappel défaut critique", f"{m['rappel_defaut_critique']:.2%}", "Jeu de test", "#B93648")
        section_heading("Comparaison des architectures", "Résultats de test des trois modèles évalués.")
        with st.container(border=True):
            comparison = pd.DataFrame(info["comparaison"])
            chart = comparison[["modele", "test_accuracy", "test_macro_f1", "test_rappel_defaut_critique"]].copy()
            chart = chart.rename(columns={"modele":"Modèle","test_accuracy":"Accuracy","test_macro_f1":"Macro-F1","test_rappel_defaut_critique":"Rappel critique"})
            for col in ["Accuracy", "Macro-F1", "Rappel critique"]:
                chart[col] *= 100
            st.bar_chart(chart, x="Modèle", y=["Accuracy","Macro-F1","Rappel critique"], color=["#087F78","#375C81","#C98638"])
            st.dataframe(chart.round(2), hide_index=True, width="stretch")
            st.caption("Le modèle a été sélectionné à partir de la macro-F1 sur la validation, et non sur le jeu de test.")
        section_heading("Métriques par classe")
        with st.container(border=True):
            by_class = pd.DataFrame(m["par_classe"]).T
            by_class.index = [LABELS.get(k,k) for k in by_class.index]
            by_class = by_class.rename(columns={"precision":"Précision","recall":"Rappel","f1-score":"F1-score","support":"Effectif"})
            st.dataframe(by_class.style.format({"Précision":"{:.2%}","Rappel":"{:.2%}","F1-score":"{:.2%}","Effectif":"{:.0f}"}), width="stretch")
        with st.expander("Prétraitement et limites du modèle", expanded=True):
            st.write(info["normalisation"])
            for item in info.get("limites", []):
                st.markdown("- " + item)
        st.warning("Le modèle reste un prototype d'aide à l'inspection. La validation humaine est nécessaire.")


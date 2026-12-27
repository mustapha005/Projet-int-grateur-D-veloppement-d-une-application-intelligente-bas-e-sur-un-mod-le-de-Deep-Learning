"""Interface Streamlit : uniquement des requêtes HTTP vers FastAPI."""
import base64
import os
import sys
from pathlib import Path
import pandas as pd
import requests
import streamlit as st

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))
from interface.api_runtime import ApiRuntime, ApiIndisponible

API=os.getenv("TILE_API_URL", "").strip()
DEMARRE_AUTO=os.getenv("TILE_AUTO_START_API", "1").lower() not in ("0", "false", "non")
LABELS={"normal":"État normal","defaut_superficiel":"Défaut superficiel","defaut_critique":"Défaut critique"}
st.set_page_config(page_title="TileInspect | Contrôle industriel",page_icon="🔍",layout="wide",
                   initial_sidebar_state="expanded")
st.markdown("""
<style>
[data-testid="stAppViewContainer"] {background:#f4f7fa;}
[data-testid="stSidebar"] {background:#e5edf4;}
.block-container {max-width:1150px;padding-top:2rem;padding-bottom:3rem;}
h1,h2,h3 {color:#12334a;}
div[data-testid="stMetric"] {background:white;border:1px solid #dce5ec;border-radius:12px;padding:15px;}
[data-testid="stImage"] img {border-radius:8px;}
.stButton button {font-weight:600;border-radius:8px;}
</style>
""",unsafe_allow_html=True)

@st.cache_resource(show_spinner=False)
def gestionnaire_api(url, demarrer_auto):
    # Ressource partagée entre les sessions Streamlit : pas un serveur par utilisateur.
    return ApiRuntime(ROOT, url, demarrer_auto)


def appel(method,path,**kwargs):
    try:
        with st.spinner("Connexion à FastAPI…"):
            url=gestionnaire_api(API, DEMARRE_AUTO).assurer_disponible()
        with requests.Session() as session:
            if not API:
                session.trust_env=False
            response=session.request(method,url+path,timeout=(3,90),**kwargs)
        if not response.ok:
            try: detail=response.json().get("detail","Erreur du serveur.")
            except ValueError: detail="Erreur du serveur."
            st.error(detail if isinstance(detail,str) else "Requête invalide. Vérifiez le fichier.")
            return None
        return response
    except ApiIndisponible as erreur:
        st.error(str(erreur))
        return None
    except requests.RequestException:
        st.error("Impossible de joindre l’API. Vérifiez que FastAPI est accessible puis réessayez.")
        return None

def goto(page):
    st.session_state["destination"]=page
    st.rerun()

if "destination" in st.session_state:
    st.session_state["navigation"]=st.session_state.pop("destination")
with st.sidebar:
    st.title("TileInspect")
    st.caption("Contrôle visuel industriel · Groupe 13C")
    page=st.radio("Navigation",["Accueil","Prédiction","Résultats","Informations sur le modèle"],
                  key="navigation",label_visibility="collapsed")
    st.divider()
    st.caption("Prototype pédagogique")
    st.caption("AGRIGAH Aya · AARAB Mustapha · TOUBANI Badr Eddine")

if page=="Accueil":
    st.title("Détecter les anomalies d’une pièce")
    st.markdown("Analysez une image de tuile magnétique avec une intelligence artificielle. "
                "L’application identifie une pièce normale ou un défaut superficiel ou critique.")
    col1,col2=st.columns([.9,1.1],gap="large")
    with col1:
        st.subheader("Contrôle qualité assisté")
        st.write("Pour les opérateurs et techniciens de contrôle qualité : obtenez une classe, "
                 "des probabilités et une visualisation des zones qui influencent la prédiction.")
        st.info("Le résultat reste une aide à l’analyse. Une décision industrielle exige une validation humaine.")
        if st.button("Analyser une image",type="primary",width="stretch"):
            goto("Prédiction")
    with col2:
        illustration=ROOT/"interface"/"assets"/"illustration.png"
        if illustration.exists(): st.image(str(illustration),caption="Exemples réels de tuiles du dataset.")
    st.divider()
    st.subheader("Comment fonctionne l’analyse ?")
    a,b,c=st.columns(3)
    a.markdown("**1. Déposer**\n\nChoisir une photo de la pièce.")
    b.markdown("**2. Analyser**\n\nEnvoyer l’image au serveur FastAPI.")
    c.markdown("**3. Interpréter**\n\nConsulter la classe, la confiance et Grad-CAM.")

elif page=="Prédiction":
    st.title("Analyser une image")
    st.write("Choisissez une image JPEG, PNG, WebP ou BMP de 10 Mo maximum.")
    fichier=st.file_uploader("Déposer une image",type=["jpg","jpeg","png","webp","bmp"])
    if fichier is not None:
        left,right=st.columns(2,gap="large")
        with left:
            try: st.image(fichier,caption="Aperçu de l’image",width="stretch")
            except Exception: st.warning("Aperçu indisponible ; l’API vérifiera le fichier.")
        with right:
            st.write(f"**Fichier :** {fichier.name}")
            st.caption(f"Taille : {fichier.size/1024:.1f} Ko")
            if st.button("Lancer la prédiction",type="primary",width="stretch"):
                if fichier.size>10*1024*1024:
                    st.error("Le fichier dépasse 10 Mo.")
                else:
                    with st.spinner("Analyse en cours…"):
                        response=appel("POST","/predict",files={"file":(fichier.name,fichier.getvalue(),fichier.type)})
                    if response is not None:
                        st.session_state["resultat"]=response.json()
                        st.session_state["image_originale"]=fichier.getvalue()
                        goto("Résultats")

elif page=="Résultats":
    st.title("Résultats de l’analyse")
    result=st.session_state.get("resultat")
    if result is None:
        st.info("Aucune prédiction disponible. Analysez d’abord une image.")
        if st.button("Choisir une image",type="primary"): goto("Prédiction")
    else:
        a,b,c=st.columns(3)
        a.metric("Classe prédite",LABELS.get(result["classe"],result["classe"]))
        b.metric("Confiance",f"{result['confiance']:.1%}")
        c.metric("Traitement API",f"{result['temps_ms']:.1f} ms")
        st.info(result["message"])
        left,right=st.columns(2,gap="large")
        with left:
            st.subheader("Probabilités des trois classes")
            df=pd.DataFrame(result["top3"])
            df["Classe"]=df["classe"].map(LABELS);df["Probabilité (%)"]=df["probabilite"]*100
            st.bar_chart(df,x="Classe",y="Probabilité (%)",color="#216E82")
            st.dataframe(df[["Classe","Probabilité (%)"]].style.format({"Probabilité (%)":"{:.2f}"}),hide_index=True,width="stretch")
        with right:
            st.subheader("Explication Grad-CAM")
            x,y=st.columns(2)
            if st.session_state.get("image_originale"):
                x.image(st.session_state["image_originale"],caption="Image originale",width="stretch")
            if result.get("gradcam_base64"):
                y.image(base64.b64decode(result["gradcam_base64"]),caption="Zones influentes",width="stretch")
            st.caption("Grad-CAM indique les zones influençant la prédiction, pas une segmentation certifiée du défaut.")
        st.subheader("Votre retour")
        x,y=st.columns(2)
        for column,button,value in [(x,"Prédiction correcte",True),(y,"Prédiction incorrecte",False)]:
            if column.button(button,key=button):
                r=appel("POST",f"/feedback/{result['id']}",json={"correcte":value})
                if r is not None:st.success(r.json()["message"])
        if st.button("Nouvelle analyse"):goto("Prédiction")
    st.divider()
    st.subheader("Historique des prédictions")
    hist=appel("GET","/history")
    if hist is not None:
        df=pd.DataFrame(hist.json())
        if df.empty:st.caption("Aucune prédiction enregistrée.")
        else:
            st.dataframe(df.drop(columns=["id"]),hide_index=True,width="stretch")
            csv=appel("GET","/history.csv")
            if csv is not None:st.download_button("Exporter l’historique en CSV",data=csv.content,file_name="historique.csv",mime="text/csv")

else:
    st.title("Informations sur le modèle")
    response=appel("GET","/model-info")
    if response is not None:
        info=response.json();m=info["metriques"]
        st.subheader(info["architecture"]+" · "+info["framework"])
        st.write(f"Entrée : {info['taille_entree']} — {info['normalisation']}")
        a,b,c=st.columns(3)
        a.metric("Accuracy test",f"{m['accuracy']:.2%}")
        b.metric("Macro-F1 test",f"{m['macro_f1']:.2%}")
        c.metric("Rappel défaut critique",f"{m['rappel_defaut_critique']:.2%}")
        st.subheader("Classes reconnues et métriques par classe")
        st.dataframe(pd.DataFrame(m["par_classe"]).T,width="stretch")
        st.subheader("Comparaison des modèles")
        st.dataframe(pd.DataFrame(info["comparaison"]),hide_index=True,width="stretch")
        st.subheader("Limites")
        for item in info["limites"]: st.write("• "+item)
        st.warning("Prédiction produite par une intelligence artificielle. Le contrôle humain reste nécessaire.")


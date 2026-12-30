"""TileInspect — poste d'inspection de tuiles magnétiques."""
import base64
import hashlib
import html
import json
import os
import sys
import textwrap
from io import BytesIO
from pathlib import Path

import pandas as pd
import requests
import streamlit as st
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from interface.api_runtime import ApiRuntime, ApiIndisponible

API = os.getenv("TILE_API_URL", "").strip()
DEMARRE_AUTO = os.getenv("TILE_AUTO_START_API", "1").lower() not in ("0", "false", "non")
LABELS = {"normal":"État normal","defaut_superficiel":"Défaut superficiel","defaut_critique":"Défaut critique"}
STATES = {"normal":("#187544","#E9F6EC"),"defaut_superficiel":("#A15C04","#FFF3DE"),"defaut_critique":("#B62935","#FCEDEF")}
try:
    MODEL_META = json.loads((ROOT / "models/model_info.json").read_text(encoding="utf-8"))
except (OSError, ValueError):
    MODEL_META = {}
INPUT_SHAPE = MODEL_META.get("taille_entree", [320,320,3])
INPUT_SIZE = (int(INPUT_SHAPE[1]),int(INPUT_SHAPE[0]))

st.set_page_config(page_title="TileInspect — Inspection industrielle", page_icon="🔍", layout="wide", initial_sidebar_state="collapsed")
st.markdown("<style>" + (ROOT / "interface/assets/dashboard.css").read_text(encoding="utf-8") + "</style>", unsafe_allow_html=True)

def h(value):
    return html.escape(str(value),quote=True)

def render(markup):
    st.markdown(textwrap.dedent(markup).strip(),unsafe_allow_html=True)

def section(title, subtitle=""):
    render(f'<div class="ti-section"><h2>{h(title)}</h2><p>{h(subtitle)}</p></div>')

def page_heading(title, subtitle):
    render(f'<div class="ti-page-heading"><div><h1>{h(title)}</h1><p>{h(subtitle)}</p></div><span class="ti-prototype">Prototype pédagogique · Non certifié</span></div>')

def metric(label,value,detail=""):
    render(f'<div class="ti-metric"><span>{h(label)}</span><strong>{h(value)}</strong><small>{h(detail)}</small></div>')

def state_style(classe):
    return STATES.get(classe,("#64748B","#F1F5F9"))

@st.cache_resource(show_spinner=False)
def gestionnaire_api(url,demarrer_auto):
    return ApiRuntime(ROOT,url,demarrer_auto)

def appel(method,path,**kwargs):
    try:
        with st.spinner("Connexion à FastAPI…"):
            url = gestionnaire_api(API,DEMARRE_AUTO).assurer_disponible()
        with requests.Session() as session:
            if not API:
                session.trust_env = False
            response = session.request(method,url+path,timeout=(3,90),**kwargs)
        st.session_state["api_status"] = "connected"
        if not response.ok:
            try:
                detail = response.json().get("detail","Erreur du serveur.")
            except ValueError:
                detail = "Erreur du serveur."
            st.error(detail if isinstance(detail,str) else "Requête invalide. Vérifiez le fichier.")
            return None
        return response
    except ApiIndisponible as erreur:
        st.session_state["api_status"] = "offline"
        st.error(str(erreur))
        return None
    except requests.RequestException:
        st.session_state["api_status"] = "offline"
        st.error("Impossible de joindre l'API. Vérifiez FastAPI puis réessayez.")
        return None

def select_sample(name):
    st.session_state["sample_name"] = name
    st.session_state["upload_generation"] = st.session_state.get("upload_generation",0)+1

def analyse(name,raw,mime):
    if not raw or len(raw)>10*1024*1024:
        st.error("Le fichier doit être une image non vide de 10 Mo maximum.")
        return
    with st.spinner("Classification et calcul de Grad-CAM…"):
        response = appel("POST","/predict",files={"file":(name,raw,mime)})
    if response is not None:
        st.session_state["resultat"] = response.json()
        st.session_state["image_hash"] = hashlib.sha256(raw).hexdigest()
        st.session_state.pop("feedback_message",None)
        st.rerun()

def display_image(raw,size=None):
    with Image.open(BytesIO(raw)) as im:
        original = ImageOps.exif_transpose(im).convert("RGB")
        if size:
            original = original.resize(size,Image.Resampling.BILINEAR)
    return original

# Barre supérieure compacte, sans sidebar.
brand,nav,status=st.columns([1.15,1.4,0.7],gap="small",vertical_alignment="center")
with brand:
    render('<div class="ti-brand"><span class="ti-logo">▦</span><strong>TileInspect</strong><span class="ti-brand-meta">Groupe 13C · DL &amp; ML</span></div>')
with nav:
    page=st.segmented_control("Navigation",["Inspection","Historique","Modèle"],default="Inspection",key="navigation_pro",label_visibility="collapsed") or "Inspection"
with status:
    api_status=st.session_state.get("api_status","pending")
    label,cls={"connected":("API connectée","ok"),"offline":("API indisponible","error"),"pending":("API à la demande","idle")}.get(api_status,("API à la demande","idle"))
    render(f'<div class="ti-api"><span class="{cls}"></span>{h(label)}</div>')
render('<div class="ti-navbar-rule"></div>')

if page=="Inspection":
    architecture=MODEL_META.get("architecture","MobileNetV2")
    page_heading("Inspection de tuile magnétique",f"Classification d'anomalies industrielles par {architecture} et visualisation des zones d'influence Grad-CAM.")
    files=sorted((ROOT/"samples").glob("*.jpg"))
    if "sample_name" not in st.session_state:
        st.session_state["sample_name"]=files[-1].name if files else None

    left,right=st.columns([.87,1.30],gap="medium")
    with left:
        with st.container(border=True):
            render('<div class="ti-panel-head"><strong>Source de l’image</strong><span>JPEG · PNG · WEBP · BMP</span></div>')
            fichier=st.file_uploader("Déposer une image de tuile",type=["jpg","jpeg","png","webp","bmp"],key=f"upload_{st.session_state.get('upload_generation',0)}",label_visibility="collapsed")
            st.caption("Taille maximale : 10 Mo · Une image par analyse")
            if files:
                render('<div class="ti-small-label">Échantillons rapides</div>')
                sample_columns=st.columns(len(files),gap="small")
                for col,path in zip(sample_columns,files):
                    with col:
                        a,b=st.columns([.29,.71],gap="small",vertical_alignment="center")
                        a.image(str(path),width="stretch")
                        b.button(path.stem.replace("_"," ").capitalize(),key=f"sample_{path.name}",width="stretch",on_click=select_sample,args=(path.name,),type="secondary")
            if fichier is not None:
                raw,name,mime=fichier.getvalue(),fichier.name,fichier.type or "application/octet-stream"
            elif st.session_state.get("sample_name") and (ROOT/"samples"/st.session_state["sample_name"]).is_file():
                path=ROOT/"samples"/st.session_state["sample_name"]
                raw,name,mime=path.read_bytes(),path.name,"image/jpeg"
            else:
                raw=name=mime=None
            if name:
                render(f'<div class="ti-selected"><span>Image sélectionnée</span><strong>{h(name)}</strong></div>')
            if st.button("Lancer l’analyse",type="primary",width="stretch",disabled=raw is None):
                analyse(name,raw,mime)
        result=st.session_state.get("resultat")
        if raw is None or st.session_state.get("image_hash")!=hashlib.sha256(raw).hexdigest():
            result=None
        with st.container(border=True):
            if result:
                classe=result["classe"]
                color,tint=state_style(classe)
                render(f"""
                <div class="ti-result-top"><span class="ti-chip" style="--state:{color};--tint:{tint}">{h(LABELS.get(classe,classe))}</span><span>{h(name)}</span></div>
                <div class="ti-confidence"><div><span>Confiance softmax</span><strong>{result['confiance']:.2%}</strong></div><div><span>Classe prédite</span><b>{h(classe)}</b><small>{result['temps_ms']:.0f} ms · API</small></div></div>
                """)
                render('<div class="ti-small-label">Distribution des probabilités</div>')
                for row in result.get("top3",[]):
                    k=row["classe"]
                    percent=max(0.0,min(100.0,float(row["probabilite"])*100))
                    bar_color=state_style(k)[0]
                    render(f'<div class="ti-prob"><div><span>{h(LABELS.get(k,k))}</span><b>{percent:.2f} %</b></div><div class="ti-prob-track"><div style="width:{percent:.4f}%;background:{bar_color}"></div></div></div>')
                render('<div class="ti-note">La confiance softmax n’est pas une garantie de certitude. Le diagnostic nécessite une validation humaine.</div>')
            else:
                section("Diagnostic","Les résultats seront affichés après l’analyse.")
                render('<div class="ti-diagnostic-empty"><span>—</span><p>Aucune prédiction pour cette image</p></div>')
        with st.container(border=True):
            render(f'<div class="ti-panel-head"><strong>Retour utilisateur</strong><span>{("ID #"+h(result["id"])) if result else "En attente"}</span></div>')
            st.caption("Valider la prédiction pour l’historique SQLite.")
            a,b=st.columns(2,gap="small")
            for column,label,value in [(a,"✓ Correcte",True),(b,"× Incorrecte",False)]:
                if column.button(label,key=f"feedback_{value}",width="stretch",disabled=result is None):
                    r=appel("POST",f"/feedback/{result['id']}",json={"correcte":value})
                    if r is not None:
                        st.session_state["feedback_message"]=r.json()["message"]
            if result and st.session_state.get("feedback_message"):
                st.success(st.session_state["feedback_message"])
    with right:
        with st.container(border=True):
            title,slider=st.columns([1.2,1],gap="medium",vertical_alignment="center")
            with title:
                section("Comparateur visuel & Grad-CAM","Régions influençant la classification")
            with slider:
                strength=st.slider("Intensité Grad-CAM",0,100,100,5,format="%d %%",disabled=not (result and result.get("gradcam_base64")),key="cam_intensite")
            original=cam=None
            if raw:
                try:
                    if result and result.get("gradcam_base64"):
                        cam=display_image(base64.b64decode(result["gradcam_base64"]))
                        original=display_image(raw,cam.size)
                    else:
                        original=display_image(raw,INPUT_SIZE)
                except (OSError,ValueError,TypeError):
                    st.warning("Aperçu de l'image ou Grad-CAM indisponible.")
            x,y=st.columns(2,gap="medium")
            with x:
                if original:
                    st.image(original,width="stretch")
                    render(f'<div class="ti-image-label"><strong>Image originale</strong><span>RGB · {original.width} × {original.height}</span></div>')
                else:
                    render('<div class="ti-image-placeholder"><span>Image originale</span><small>Importer une image</small></div>')
            with y:
                if original and cam:
                    # Le serveur fournit une superposition ; le curseur ne modifie
                    # que son intensité d'affichage, pas la carte ni la prédiction.
                    blended=Image.blend(original,cam,strength/100)
                    st.image(blended,width="stretch")
                    render('<div class="ti-image-label"><strong>Carte Grad-CAM</strong><span>Zones d’influence</span></div>')
                else:
                    render('<div class="ti-image-placeholder"><span>Grad-CAM</span><small>Lancer l’analyse pour visualiser les zones d’influence</small></div>')
            render("""
            <div class="ti-cam-footer"><div class="ti-color-legend"><span>Faible</span><i></i><span>Forte</span></div><p>Grad-CAM explique les zones d’influence, et non la localisation certaine d’un défaut.</p></div>
            """)
        a,b,c,d=st.columns(4,gap="small")
        with a:
            metric("Architecture",architecture)
        with b:
            metric("Prétraitement",f"{INPUT_SIZE[0]} × {INPUT_SIZE[1]}","RGB · [0,1]")
        with c:
            metric("Endpoint API","POST /predict")
        with d:
            metric("Persistance","SQLite · CSV")
        st.caption("Projet intégrateur · AGRIGAH Aya · AARAB Mustapha · TOUBANI Badr Eddine")

elif page=="Historique":
    page_heading("Historique des inspections","Consultez les diagnostics enregistrés et les retours des opérateurs.")
    hist=appel("GET","/history")
    if hist is not None:
        df=pd.DataFrame(hist.json())
        if df.empty:
            with st.container(border=True):
                st.info("Aucune prédiction enregistrée.")
        else:
            a,b,c=st.columns(3,gap="medium")
            with a:
                metric("Inspections",len(df),"Total enregistré")
            with b:
                metric("États normaux",int((df["classe"]=="normal").sum()),"Selon le modèle")
            with c:
                metric("Anomalies",int((df["classe"]!="normal").sum()),"Selon le modèle")
            with st.container(border=True):
                section("Prédictions enregistrées")
                affichage=df.drop(columns=["id"],errors="ignore").copy()
                affichage["classe"]=affichage["classe"].map(lambda k:LABELS.get(k,k))
                affichage["confiance"]=(affichage["confiance"]*100).round(2)
                affichage=affichage.rename(columns={"date":"Date","fichier":"Fichier","classe":"Diagnostic","confiance":"Confiance (%)","temps_ms":"Temps (ms)","retour":"Retour"})
                st.dataframe(affichage,hide_index=True,width="stretch")
                csv=appel("GET","/history.csv")
                if csv is not None:
                    st.download_button("Exporter l’historique CSV",data=csv.content,file_name="historique.csv",mime="text/csv")

else:
    page_heading("Performances du modèle","Architecture sélectionnée et résultats sur le jeu de test.")
    response=appel("GET","/model-info")
    if response is not None:
        info=response.json(); m=info["metriques"]
        with st.container(border=True):
            section(info["architecture"],info["framework"]+" · "+info.get("variante",""))
            st.caption(f'Entrée : {" × ".join(map(str,info["taille_entree"]))} · {info["normalisation"]}')
        a,b,c=st.columns(3)
        with a:
            metric("Accuracy test",f"{m['accuracy']:.2%}")
        with b:
            metric("Macro-F1 test",f"{m['macro_f1']:.2%}")
        with c:
            metric("Rappel défaut critique",f"{m['rappel_defaut_critique']:.2%}")
        with st.container(border=True):
            section("Comparaison des architectures","Résultats sur le jeu de test, exprimés en pourcentage.")
            comparison=pd.DataFrame(info["comparaison"])[["modele","test_accuracy","test_macro_f1","test_rappel_defaut_critique"]].copy()
            comparison=comparison.rename(columns={"modele":"Modèle","test_accuracy":"Accuracy","test_macro_f1":"Macro-F1","test_rappel_defaut_critique":"Rappel critique"})
            for col in ["Accuracy","Macro-F1","Rappel critique"]:
                comparison[col]*=100
            st.bar_chart(comparison,x="Modèle",y=["Accuracy","Macro-F1","Rappel critique"],color=["#0D4B80","#6489AD","#C98C38"])
            st.dataframe(comparison.round(2),hide_index=True,width="stretch")
            st.caption("La sélection du modèle est réalisée sur la macro-F1 de validation, et non sur le test.")
        with st.container(border=True):
            section("Métriques par classe")
            frame=pd.DataFrame(m["par_classe"]).T
            frame.index=[LABELS.get(k,k) for k in frame.index]
            frame=frame.rename(columns={"precision":"Précision","recall":"Rappel","f1-score":"F1-score","support":"Effectif"})
            st.dataframe(frame.style.format({"Précision":"{:.2%}","Rappel":"{:.2%}","F1-score":"{:.2%}","Effectif":"{:.0f}"}),width="stretch")
        with st.expander("Limites du modèle",expanded=True):
            for item in info.get("limites",[]):
                st.markdown("- "+item)
        st.warning("Ce prototype ne se substitue pas aux procédures de contrôle qualité industriel.")

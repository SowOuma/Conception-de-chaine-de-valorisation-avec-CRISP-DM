import streamlit as st
import joblib
import numpy as np

#mettre le chemin des fichiers
chemin_model = "best_model.pkl"
chemin_scaler = "scaler.pkl"

def load_model():
    model = joblib.load(chemin_model)  # Chargement du modèle
    scaler = joblib.load(chemin_scaler)  # Chargement du scaler
    return model, scaler

def main():
    st.set_page_config(page_title="Prédiction des Notes des Étudiants", layout="wide")
    
    st.title("🎓 Prédiction des Notes des Étudiants 📚")
    
    # Champs pour les trois features 
    social_score = st.number_input("Score social :", min_value=0.0, max_value=1.0, step=0.1)
    temps_etude = st.number_input("Temps d'étude (heures) :", min_value=0.0, max_value=24.0, step=0.5)
    sleep_hours = st.number_input("Temps de sommeil (heures) :", min_value=0.0, max_value=12.0, step=0.5)
    attendance  = st.number_input("Presence au cours (Pourcentage) :", min_value=0.0, max_value=100.0, step=5.0)

    # Barre latérale pour le seuil de risque
    seuil_risque = st.sidebar.slider("Seuil de risque", min_value=0, max_value=100, value=50)
    
    model, scaler = load_model()
    
    if st.button("Prédire la Note 🎯"):
        # Transformation avec le scaler
        X_input = scaler.transform(np.array([[social_score, temps_etude, sleep_hours, attendance]]))
        prediction = model.predict(X_input)[0]
        
        # Détection du risque
        if prediction < seuil_risque:
            st.error("🚨 L'étudiant est à risque !")
            st.markdown("<div style='text-align:center'><span style='color:white; background-color:red; border-radius:50%; padding:20px 30px; font-size:30px'>⚠️</span></div>", unsafe_allow_html=True)
        else:
            st.success("✅ L'étudiant est hors risque !")
            st.markdown("<div style='text-align:center'><span style='color:white; background-color:green; border-radius:50%; padding:20px 30px; font-size:30px'>⭐</span></div>", unsafe_allow_html=True)
        

if __name__ == "__main__":
    main()

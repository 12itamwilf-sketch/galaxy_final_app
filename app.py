import streamlit as st
from fastai.vision.all import *
import pathlib
import PIL.Image
import os
import requests

# --- הגדרות ---
MODEL_FILE = "fastai_classification_model_galaxies_dan_v4.7.pkl"
# שים לב: זה חייב להיות לינק להורדה ישירה (Raw) שמסתיים ב-.pkl
MODEL_URL = "הכנס_כאן_את_הלינק_הישיר_של_המודל" 

# --- פונקציית הורדה וטעינה ---
@st.cache_resource
def load_model():
    # אם הקובץ לא קיים, נוריד אותו
    if not os.path.exists(MODEL_FILE):
        with st.spinner("מוריד את המודל מהענן, זה עלול לקחת רגע..."):
            response = requests.get(MODEL_URL)
            if response.status_code == 200:
                with open(MODEL_FILE, "wb") as f:
                    f.write(response.content)
            else:
                raise Exception(f"הורדת המודל נכשלה! קוד שגיאה: {response.status_code}")
    
    return load_learner(MODEL_FILE)

# --- ממשק האפליקציה ---
st.set_page_config(page_title="Galaxy Morphological Classifier", page_icon="🌌")
st.title("🌌 Galaxy Morphological Classifier")
st.markdown("---")

# טעינת המודל עם טיפול בשגיאות
try:
    learn = load_model()
    st.sidebar.success("המודל נטען בהצלחה!")
except Exception as e:
    st.error(f"שגיאה קריטית בטעינת המודל: {e}")
    st.stop()

# --- ממשק למשתמש ---
tab1, tab2 = st.tabs(["📂 העלאת קובץ", "📷 צילום מהמצלמה"])

img_to_process = None

with tab1:
    uploaded_file = st.file_uploader("בחר תמונה...", type=['png', 'jpg', 'jpeg'])
    if uploaded_file:
        img_to_process = uploaded_file

with tab2:
    camera_file = st.camera_input("צלם את הגלקסיה שלך")
    if camera_file:
        img_to_process = camera_file

# --- עיבוד התוצאה ---
if img_to_process is not None:
    # הצגת התמונה
    img = PIL.Image.open(img_to_process)
    st.image(img, caption="הגלקסיה שנבחרה", use_container_width=True)
    
    # חיזוי
    with st.spinner("מנתח את המבנה של הגלקסיה..."):
        pred, pred_idx, probs = learn.predict(img)
    
    # הצגת תוצאה
    st.markdown("---")
    st.subheader(f"הסוג הוא: :green[{pred}]")
    st.progress(float(probs[pred_idx]))
    st.write(f"**רמת ביטחון: {probs[pred_idx]*100:.2f}%**")

    # פירוט לכל הקטגוריות
    with st.expander("ראה פירוט התוצאות"):
        for i, label in enumerate(learn.dls.vocab):
            st.write(f"{label}: {probs[i]*100:.2f}%")
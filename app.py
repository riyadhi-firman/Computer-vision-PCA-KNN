"""Aplikasi Streamlit klasifikasi buah PCA + KNN."""
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.model_selection import train_test_split

from src.data_loader import load_dataset
from src.evaluate import evaluate_holdout, evaluate_loocv
from src.features import extract_dataset_features, extract_features
from src.pca_knn import build_model
from src.preprocessing import segment_fruit

st.set_page_config(page_title="FruitVision", page_icon="🍓", layout="wide")
st.markdown("""
<style>
.block-container {max-width:1180px}
.hero {padding:1.4rem 0 1.7rem;border-bottom:1px solid #d8cfc0;margin-bottom:1.4rem}
.eyebrow {color:#c65d3a;font-size:.78rem;font-weight:700;letter-spacing:.14em;text-transform:uppercase}
.hero h1 {margin:.25rem 0;color:#203a30;font-family:Georgia,serif;font-size:clamp(2.3rem,5vw,4.6rem);line-height:.98}
.hero p {max-width:650px;color:#796a5c;font-size:1.05rem}
[data-testid="stMetric"] {background:#fffdf8;border:1px solid #d8cfc0;padding:1rem;border-radius:12px}
</style>
""", unsafe_allow_html=True)
st.markdown("""
<div class="hero"><div class="eyebrow">Computer vision · PCA + KNN</div>
<h1>FruitVision</h1><p>Uji klasifikasi jeruk mandarin, jeruk nipis, dan stroberi dari fitur warna, tekstur, dan bentuk.</p></div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## Pengaturan analisis")
    st.caption("Siapkan dataset, pilih metode, lalu jalankan pipeline.")
    dataset_dir = st.text_input("Folder dataset", "dataset", help="Contoh: dataset")
    k = st.slider("Nilai K", 1, 15, 3, 2, help="Jumlah tetangga terdekat.")
    variance = st.slider("Variansi PCA", 0.80, 0.99, 0.95, 0.01)
    mode = st.radio("Metode evaluasi", ["Holdout 20%", "LOOCV"])
    st.divider()
    run = st.button("Jalankan analisis", type="primary", width="stretch")
    st.caption("Kelas dikenali dari nama subfolder dataset.")

if "result" not in st.session_state:
    st.session_state.result = None

if run:
    try:
        with st.spinner("Memuat, mensegmentasi, dan melatih model..."):
            images, labels, files = load_dataset(dataset_dir)
            x, valid = extract_dataset_features(images)
            labels, images, files = labels[valid], images[valid], [files[i] for i in valid]
        if len(set(labels)) < 2:
            raise ValueError("Dataset harus memiliki minimal dua kelas.")
        class_counts = pd.Series(labels).value_counts()
        detail = ", ".join(f"{name}: {count}" for name, count in class_counts.items())
        if class_counts.min() < 2:
            raise ValueError(
                "Setiap kelas butuh minimal 2 citra valid untuk Holdout. "
                f"Jumlah setelah segmentasi: {detail}. "
                "Tambahkan citra atau periksa mask segmentasi pada tab Eksplorasi fitur."
            )
        if mode == "LOOCV" and len(labels) <= k:
            raise ValueError(
                f"LOOCV dengan K={k} membutuhkan jumlah citra lebih besar dari K. "
                f"Citra valid saat ini: {len(labels)}."
            )
        if mode == "Holdout 20%" and len(labels) < 2 * len(class_counts):
            raise ValueError(
                "Holdout membutuhkan minimal 2 citra per kelas. "
                f"Jumlah setelah segmentasi: {detail}. Gunakan LOOCV atau tambahkan citra."
            )
        model = build_model(variance, k)
        if mode == "LOOCV":
            result = evaluate_loocv(model, x, labels)
        else:
            test_size = max(0.2, len(class_counts) / len(labels))
            x_train, x_test, y_train, y_test = train_test_split(
                x, labels, test_size=test_size, stratify=labels, random_state=42)
            result = evaluate_holdout(model, x_train, x_test, y_train, y_test)
        model.fit(x, labels)
        st.session_state.result = (result, model, images, labels, files, x)
        st.success(f"Analisis selesai: {len(labels)} citra valid.")
    except Exception as error:
        st.error(f"Analisis gagal: {error}")

result = st.session_state.result
if result is None:
    st.info("Mulai dengan menyiapkan folder dataset, lalu klik Jalankan analisis.")
    st.markdown("### Struktur folder")
    st.code("dataset/\n├── jeruk_mandarin/\n├── jeruk_nipis/\n└── stroberi/", language="text")
else:
    evaluation, model, images, labels, files, x = result
    st.markdown("### Hasil analisis")
    st.caption("Gunakan tab untuk berpindah dari ringkasan ke inspeksi segmentasi, prediksi, dan evaluasi.")
    tab1, tab2, tab3, tab4 = st.tabs(["Ringkasan", "Eksplorasi fitur", "Prediksi citra", "Evaluasi model"])
    with tab1:
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Akurasi", f"{evaluation['accuracy']:.1%}")
        col2.metric("Citra valid", len(labels))
        col3.metric("Kelas", len(set(labels)))
        col4.metric("Komponen PCA", model.named_steps["pca"].n_components_)
        st.markdown("#### Komposisi dataset")
        st.bar_chart(pd.Series(labels).value_counts(), height=280)
    with tab2:
        st.markdown("#### Periksa kualitas segmentasi")
        index = st.selectbox("Pilih citra", range(len(images)), format_func=lambda i: Path(files[i]).name)
        original, mask, segmented = segment_fruit(images[index])
        col1, col2, col3 = st.columns(3)
        col1.image(original, caption="Citra asli", width="stretch")
        col2.image(mask, caption="Mask segmentasi", width="stretch")
        col3.image(segmented, caption="Objek tersegmentasi", width="stretch")
        st.json({"jumlah_fitur": int(x.shape[1]), "label": labels[index], "file": files[index]})
    with tab3:
        st.markdown("#### Klasifikasikan citra baru")
        uploaded = st.file_uploader("Unggah citra JPG atau PNG", type=["jpg", "jpeg", "png"])
        if uploaded:
            import numpy as np
            from PIL import Image
            image = np.asarray(Image.open(uploaded).convert("RGB"))
            try:
                prediction = model.predict([extract_features(image)])[0]
                st.image(image, caption=f"Prediksi: {prediction}", width=360)
                st.success(f"Kelas terprediksi: **{prediction}**")
            except Exception as error:
                st.error(f"Prediksi gagal: {error}")
    with tab4:
        report = pd.DataFrame(evaluation["report"]).T
        st.markdown("#### Metrik per kelas")
        st.dataframe(report.style.format(precision=3), width="stretch")
        st.markdown("#### Confusion matrix")
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.heatmap(evaluation["confusion_matrix"], annot=True, fmt="d", cmap="YlGn", ax=ax)
        ax.set_xlabel("Prediksi"); ax.set_ylabel("Aktual")
        st.pyplot(fig)

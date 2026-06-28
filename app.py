import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import os

# ==========================================
# 1. PENGATURAN HALAMAN
# ==========================================
st.set_page_config(page_title="Sistem Rekomendasi Wisata", page_icon="🏖️", layout="wide")

# ==========================================
# 2. FUNGSI LOAD DATA
# ==========================================
@st.cache_data
def load_data():
    file_name = "Dataset_Rekomendasi_Pariwisata_Ready.csv"
    if not os.path.exists(file_name):
        return pd.DataFrame(), False, os.getcwd()
    
    try:
        df = pd.read_csv(file_name, sep=";")
        if 'estimasi_biaya' not in df.columns:
            df = pd.read_csv(file_name, sep=",")
            
        df['estimasi_biaya'] = df['estimasi_biaya'].astype(str).str.replace('.', '', regex=False)
        df['estimasi_biaya'] = pd.to_numeric(df['estimasi_biaya'], errors='coerce').fillna(0).astype(int)
        
        df['kategori'] = df['kategori'].fillna("")
        df['deskripsi'] = df['deskripsi'].fillna("Deskripsi belum tersedia.")
        df['fitur_teks'] = df['kategori'] + " " + df['deskripsi']
        
        return df, True, ""
    except Exception as e:
        return pd.DataFrame(), False, str(e)

df, status_ok, info_tambahan = load_data()

# ==========================================
# 3. ANTARMUKA WEBSITE (SIDEBAR)
# ==========================================
st.title("🏖️ Sistem Rekomendasi Wisata Pesisir Barat")

if not status_ok:
    st.error("🚨 File Dataset Tidak Ditemukan!")
    st.warning(f"Pastikan file bernama **Dataset_Rekomendasi_Pariwisata_Ready.csv** diletakkan di:\n`{info_tambahan}`")
    st.stop()

st.sidebar.header("🔍 Filter Pencarian")

list_kecamatan = ["Semua Lokasi"] + sorted(df['kecamatan'].unique().tolist())
pilihan_kecamatan = st.sidebar.selectbox("1. Pilih Kecamatan:", list_kecamatan)

# Mengambil kategori unik
kategori_unik = set()
for k in df['kategori'].dropna():
    for item in str(k).split(','):
        item = item.strip()
        if item:
            kategori_unik.add(item)
list_kategori = ["Pilih Kategori (Opsional)"] + sorted(list(kategori_unik))

pilihan_kategori = st.sidebar.selectbox("2. Rekomendasi Kategori:", list_kategori)
input_kategori_manual = st.sidebar.text_input("3. Ketik Kategori/Suasana Lain:", placeholder="Misal: air terjun, pasir putih...")

jumlah_rombongan = st.sidebar.number_input("4. Jumlah Rombongan (Orang)", min_value=1, value=1, step=1)
budget_total = st.sidebar.number_input("5. Maksimal Budget Total (Rp)", min_value=0, value=50000, step=5000)
jumlah_rekomendasi = st.sidebar.slider("6. Jumlah Rekomendasi (1-10)", 1, 10, 5)

tombol_cari = st.sidebar.button("Cari Rekomendasi", type="primary")
st.divider()

# ==========================================
# 4. LOGIKA TAMPILAN & REKOMENDASI
# ==========================================

# JIKA TOMBOL CARI DIKLIK (TAMPILKAN HASIL FILTER & TF-IDF)
if tombol_cari:
    df_filtered = df.copy()
    
    if pilihan_kecamatan != "Semua Lokasi":
        df_filtered = df_filtered[df_filtered['kecamatan'] == pilihan_kecamatan]
        
    df_filtered = df_filtered[(df_filtered['estimasi_biaya'] * jumlah_rombongan) <= budget_total]
    
    if df_filtered.empty:
        st.error(f"Tidak ada wisata di lokasi ini yang sesuai dengan budget Anda.")
    else:
        kata_kunci = []
        if pilihan_kategori != "Pilih Kategori (Opsional)":
            kata_kunci.append(pilihan_kategori)
        if input_kategori_manual.strip():
            kata_kunci.append(input_kategori_manual.strip())
            
        query_teks = " ".join(kata_kunci)
        
        if not query_teks:
            st.warning("⚠️ Silakan pilih kategori atau ketik kategori yang Anda inginkan agar sistem bisa memberikan rekomendasi.")
        else:
            tfidf = TfidfVectorizer(stop_words='english')
            tfidf_matrix = tfidf.fit_transform(df_filtered['fitur_teks'])
            query_vec = tfidf.transform([query_teks])
            
            sim_scores = cosine_similarity(query_vec, tfidf_matrix).flatten()
            df_filtered['skor'] = sim_scores
            
            hasil = df_filtered[df_filtered['skor'] > 0].sort_values(by="skor", ascending=False).head(jumlah_rekomendasi)
            
            if hasil.empty:
                st.info(f"Tidak ditemukan wisata yang cocok dengan kata pencarian: '{query_teks}'.")
            else:
                st.success(f"✅ Ditemukan **{len(hasil)}** wisata yang memiliki tingkat kemiripan tertinggi untuk **{jumlah_rombongan} orang**!")
                st.caption(f"🔍 *Mencari kecocokan berdasarkan kata kunci:* **{query_teks}**")
                
                for _, row in hasil.iterrows():
                    with st.container():
                        col1, col2 = st.columns([1, 3])
                        with col1:
                            st.image(row['gambar'], use_column_width=True)
                        with col2:
                            st.subheader(row['nama'])
                            st.write(f"📍 **Lokasi:** {row['kecamatan']} | 🏷️ **Kategori:** {row['kategori']}")
                            
                            biaya_per_orang = row['estimasi_biaya']
                            total_biaya = biaya_per_orang * jumlah_rombongan
                            st.write(f"👤 **Biaya per Orang:** Rp {biaya_per_orang:,}".replace(',', '.'))
                            st.write(f"💰 **Total Biaya ({jumlah_rombongan} Orang):** Rp {total_biaya:,}".replace(',', '.'))
                            
                            persen_cocok = row['skor'] * 100
                            st.write(f"🎯 **Tingkat Kemiripan:** {persen_cocok:.1f}%")
                            
                            with st.expander("Baca Deskripsi Wisata"):
                                st.write(row['deskripsi'])
                        st.divider()

# JIKA TOMBOL CARI BELUM DIKLIK (TAMPILKAN SEMUA DATA SEBAGAI KATALOG)
else:
    st.subheader("🌟 Eksplorasi Semua Destinasi Wisata")
    st.write(f"Menampilkan total **{len(df)}** destinasi wisata di Kabupaten Pesisir Barat. Gunakan menu di sebelah kiri untuk mencari rekomendasi spesifik.")
    st.write("") # Spasi kosong
    
    # Menampilkan semua data dari dataset awal (df)
    for _, row in df.iterrows():
        with st.container():
            col1, col2 = st.columns([1, 3])
            with col1:
                st.image(row['gambar'], use_column_width=True)
            with col2:
                st.subheader(row['nama'])
                st.write(f"📍 **Lokasi:** {row['kecamatan']} | 🏷️ **Kategori:** {row['kategori']}")
                
                # Fitur rombongan tetap berjalan secara live meskipun belum dicari!
                biaya_per_orang = row['estimasi_biaya']
                total_biaya = biaya_per_orang * jumlah_rombongan
                st.write(f"👤 **Biaya per Orang:** Rp {biaya_per_orang:,}".replace(',', '.'))
                st.write(f"💰 **Total Biaya ({jumlah_rombongan} Orang):** Rp {total_biaya:,}".replace(',', '.'))
                
                with st.expander("Baca Deskripsi Wisata"):
                    st.write(row['deskripsi'])
            st.divider()
import streamlit as st
import pandas as pd
import numpy as np
import pydeck as pdk
from io import BytesIO
from machine_learning import tampilkan_machine_learning


# =========================================================
# KONFIGURASI HALAMAN
# =========================================================
st.set_page_config(
    page_title="Earthquake Data Analyzer",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================================================
# CSS GLOBAL
# =========================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Pirata+One&family=Lato:wght@400;700&family=IBM+Plex+Mono:wght@400;500&display=swap');

:root{
    --bg:#FCE5E5;
    --surface:#FFFAFA;
    --surface-soft:#FFF1F3;
    --text:#142B45;
    --muted:#40566f;
    --line:#E9C8CF;
    --primary:#B85F78;
    --primary-soft:#F8D8E0;
    --accent:#B76E83;
    --success:#F1F7F1;
}

html, body, [class*="css"]{
    font-family:"Lato", Arial, sans-serif;
    color:var(--text);
}

[data-testid="stAppViewContainer"]{
    background:var(--bg);
    color:var(--text);
}

[data-testid="stHeader"]{
    background:transparent;
}

[data-testid="stSidebar"]{
    background:#F8D9DF;
    border-right:1px solid var(--line);
}

[data-testid="stSidebar"] .block-container{
    padding-top:1.6rem;
}

.block-container{
    max-width:1120px;
    padding-top:1.5rem;
    padding-bottom:3rem;
}

/* FONT JUDUL: Pirata One, termasuk judul Machine Learning */
h1, h2, h3,
[data-testid="stHeadingWithActionElements"] h1,
[data-testid="stHeadingWithActionElements"] h2,
[data-testid="stHeadingWithActionElements"] h3,
[data-testid="stMarkdownContainer"] h1,
[data-testid="stMarkdownContainer"] h2,
[data-testid="stMarkdownContainer"] h3,
.stMarkdown h1,
.stMarkdown h2,
.stMarkdown h3 {
    font-family:"Pirata One", Georgia, serif !important;
    font-weight:400 !important;
    color:var(--text);
    letter-spacing:0 !important;
}

.hero-wrap{
    background:linear-gradient(135deg, #C87991 0%, #B85F78 100%);
    color:#fff;
    padding:1.6rem 1.5rem 1.5rem 1.5rem;
    border-radius:14px;
    border:1px solid rgba(255,255,255,0.12);
    margin-bottom:1.2rem;
    box-shadow:0 10px 30px rgba(40,52,66,0.08);
}

.hero-kicker{
    font-family:"IBM Plex Mono", monospace;
    font-size:0.75rem;
    letter-spacing:0.12em;
    color:#d8e7ef;
    text-transform:uppercase;
    margin-bottom:0.65rem;
}

.hero-title{
    font-family:"Pirata One", Georgia, serif;
    font-size:2.55rem;
    line-height:1.2;
    font-weight:400;
    letter-spacing:0;
    margin:0;
    color:#ffffff;
}

.hero-subtitle{
    font-family:"Lato", Arial, sans-serif;
    font-size:1.2rem;
    line-height:1.55;
    font-weight:400;
    max-width:850px;
    margin-top:0.55rem;
    color:#ebf2f6;
}

.hero-meta{
    font-size:0.92rem;
    color:#d2dde4;
    margin-top:0.8rem;
}

.section-block{
    margin-top:2rem;
    margin-bottom:0.9rem;
}

.section-label{
    font-family:"IBM Plex Mono", monospace;
    color:var(--accent);
    font-size:0.78rem;
    letter-spacing:0.08em;
    text-transform:uppercase;
    margin-bottom:0.25rem;
}

.section-title{
    font-family:"Pirata One", Georgia, serif;
    font-size:1.7rem;
    font-weight:400;
    line-height:1.3;
    letter-spacing:0;
    color:var(--text);
    margin:0;
}

.section-desc{
    font-family:"Lato", Arial, sans-serif;
    color:var(--muted);
    font-size:0.95rem;
    font-weight:400;
    line-height:1.6;
    margin-top:0.25rem;
}

.info-card{
    background:var(--surface);
    border:1px solid var(--line);
    border-radius:10px;
    padding:1rem 1rem;
}

[data-testid="stMetric"]{
    background:var(--surface);
    border:1px solid var(--line);
    border-radius:10px;
    padding:16px 18px;
}

[data-testid="stMetricLabel"]{
    color:var(--muted);
    font-size:0.86rem;
}

[data-testid="stMetricValue"]{
    color:var(--text);
    font-weight:700;
}

[data-testid="stFileUploaderDropzone"]{
    background:var(--surface);
    border:1px dashed #E4BFC8;
    border-radius:10px;
}

[data-testid="stDataFrame"]{
    border:1px solid var(--line);
    border-radius:10px;
    overflow:hidden;
    background:var(--surface);
}

.stDownloadButton button,
.stButton button,
button[kind="primary"]{
    background:var(--primary);
    color:#fff;
    border:1px solid var(--primary);
    border-radius:8px;
    min-height:2.6rem;
    font-weight:600;
}

.stDownloadButton button:hover,
.stButton button:hover,
button[kind="primary"]:hover{
    background:#984A63;
    color:#fff;
    border-color:#984A63;
}

[data-testid="stAlert"]{
    border-radius:9px;
}

.small-note{
    background:var(--surface-soft);
    border:1px solid var(--line);
    border-left:4px solid var(--accent);
    border-radius:8px;
    color:#344b66;
    padding:0.9rem 1rem;
    font-size:0.95rem;
    line-height:1.6;
}

.footer-note{
    color:#40566f;
    text-align:center;
    font-size:0.85rem;
}


.team-section{
    margin-top:2rem;
    margin-bottom:1rem;
}
.team-grid{
    display:grid;
    grid-template-columns:repeat(auto-fit, minmax(190px, 1fr));
    gap:14px;
    margin-top:1rem;
}
.team-card{
    background:var(--surface);
    border:1px solid var(--line);
    border-radius:12px;
    padding:18px;
    min-height:112px;
}
.team-number{
    color:var(--accent);
    font-family:"IBM Plex Mono", monospace;
    font-size:0.75rem;
    letter-spacing:0.06em;
    margin-bottom:0.6rem;
}
.team-name{
    color:#142B45 !important;
    font-family:"Lato", Arial, sans-serif !important;
    font-size:1.02rem;
    font-weight:700;
    line-height:1.4;
}
.team-description{
    color:#40566f !important;
    font-size:0.88rem;
    margin-top:0.35rem;
}

hr{
    border-color:var(--line);
}

@media (max-width:700px){
    .block-container{
        padding-left:1rem;
        padding-right:1rem;
    }
    .hero-wrap{
        padding:1.25rem 1rem;
    }
    .hero-title{
        font-size:2.05rem;
        line-height:1.25;
    }
    .hero-subtitle{
        font-size:1.02rem;
    }
    .section-title{
        font-size:1.4rem;
        line-height:1.3;
    }
}

/* =========================================================
   SIDEBAR: TAMPILAN KHUSUS
========================================================= */
[data-testid="stSidebar"]{
    background:#F8D9DF;
    border-right:1px solid var(--line);
}

[data-testid="stSidebar"] .block-container{
    padding-top:1.6rem;
    padding-left:1.15rem;
    padding-right:1.15rem;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3{
    font-family:"Pirata One", Georgia, serif !important;
    color:var(--text) !important;
    font-weight:400 !important;
    letter-spacing:0 !important;
    line-height:1.3 !important;
}

[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] [data-testid="stCaptionContainer"]{
    font-family:"Lato", Arial, sans-serif;
    color:#344b66;
}

[data-testid="stSidebar"] [data-testid="stNumberInput"] input{
    background:#FFFAFA;
    border:1px solid #E9C8CF;
    border-radius:9px;
    color:var(--text);
}

.sidebar-panel{
    background:#FFF1F3;
    border:1px solid #E9C8CF;
    border-radius:14px;
    padding:16px 15px;
    margin-top:18px;
    margin-bottom:18px;
}

.sidebar-panel-title{
    font-family:"Pirata One", Georgia, serif;
    color:#142B45;
    font-size:1.45rem;
    line-height:1.3;
    margin-bottom:15px;
}

.sidebar-legend-row{
    display:flex;
    align-items:flex-start;
    gap:10px;
    margin:13px 0;
}

.sidebar-legend-dot{
    width:16px;
    height:16px;
    border-radius:50%;
    margin-top:5px;
    flex:0 0 16px;
}

.sidebar-legend-name{
    color:#142B45;
    font-family:"Lato", Arial, sans-serif;
    font-size:1rem;
    font-weight:700;
    line-height:1.35;
}

.sidebar-legend-range{
    color:#40566f;
    font-family:"Lato", Arial, sans-serif;
    font-size:0.94rem;
    line-height:1.4;
    margin-top:2px;
}

@media (max-width:700px){
    [data-testid="stSidebar"] .block-container{
        padding-top:1.25rem;
        padding-left:1rem;
        padding-right:1rem;
    }
    .sidebar-panel{
        padding:14px 13px;
    }
}

/* Pastikan judul dari st.title, st.header, st.subheader,
   termasuk bagian Machine Learning, memakai font yang sama. */
[data-testid="stHeadingWithActionElements"] *,
[data-testid="stMarkdownContainer"] h1,
[data-testid="stMarkdownContainer"] h2,
[data-testid="stMarkdownContainer"] h3 {
    font-family:"Pirata One", Georgia, serif !important;
    font-weight:400 !important;
    letter-spacing:0 !important;
}

/* =========================================================
   WARNA NAVY UNTUK SELURUH TEKS BIASA STREAMLIT
   Judul h1-h3 tetap menggunakan Pirata One.
========================================================= */
[data-testid="stAppViewContainer"] p,
[data-testid="stAppViewContainer"] label,
[data-testid="stAppViewContainer"] li,
[data-testid="stAppViewContainer"] blockquote,
[data-testid="stAppViewContainer"] summary,
[data-testid="stAppViewContainer"] [data-testid="stWidgetLabel"],
[data-testid="stAppViewContainer"] [data-testid="stWidgetLabel"] p,
[data-testid="stAppViewContainer"] [data-testid="stCaptionContainer"],
[data-testid="stAppViewContainer"] [data-testid="stCaptionContainer"] p,
[data-testid="stAppViewContainer"] [data-testid="stMarkdownContainer"] p,
[data-testid="stAppViewContainer"] [data-testid="stAlert"] p,
[data-testid="stAppViewContainer"] [data-testid="stMetricLabel"],
[data-testid="stAppViewContainer"] [data-testid="stMetricLabel"] p,
[data-testid="stAppViewContainer"] [data-testid="stNumberInput"] label,
[data-testid="stAppViewContainer"] [data-testid="stNumberInput"] input,
[data-testid="stAppViewContainer"] [data-testid="stTextInput"] label,
[data-testid="stAppViewContainer"] [data-testid="stTextInput"] input,
[data-testid="stAppViewContainer"] [data-testid="stSelectbox"] label,
[data-testid="stAppViewContainer"] [data-testid="stSlider"] label,
[data-testid="stAppViewContainer"] [data-testid="stCheckbox"] label,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
    color:#142B45 !important;
    font-family:"Lato", Arial, sans-serif !important;
}

/* Angka dan tulisan di dalam kolom input */
[data-testid="stNumberInput"] input,
[data-testid="stTextInput"] input,
[data-testid="stSelectbox"] div[role="combobox"] {
    color:#142B45 !important;
    -webkit-text-fill-color:#142B45 !important;
    font-family:"Lato", Arial, sans-serif !important;
}

/* Teks pada tombol prediksi/form tetap navy */
[data-testid="stFormSubmitButton"] button {
    color:#142B45 !important;
    font-family:"Lato", Arial, sans-serif !important;
}

/* Teks tabel dan keterangan tetap navy */
[data-testid="stDataFrame"],
[data-testid="stTable"],
[data-testid="stExpander"] {
    color:#142B45 !important;
    font-family:"Lato", Arial, sans-serif !important;
}

</style>
""", unsafe_allow_html=True)

# =========================================================
# KONSTANTA
# =========================================================
BANDUNG = (-6.9175, 107.6191)

# =========================================================
# KOMPONEN TAMPILAN
# =========================================================
def section_title(number, title, desc=""):
    desc_html = f'<div class="section-desc">{desc}</div>' if desc else ""
    st.markdown(
        f"""
        <div class="section-block">
            <div class="section-label">{number}</div>
            <div class="section-title">{title}</div>
            {desc_html}
        </div>
        """,
        unsafe_allow_html=True
    )

# =========================================================
# HEADER
# =========================================================
st.markdown("""
<div class="hero-wrap">
    <div class="hero-kicker">Proyek Fisika · Universitas Pendidikan Indonesia</div>
    <div class="hero-title">Earthquake Data Analyzer</div>
    <div class="hero-subtitle">
        Sistem klasifikasi tingkat gempa bumi berdasarkan parameter seismik
        di wilayah Bandung.
    </div>
    <div class="hero-meta">
        Sumber data: BMKG &nbsp; • &nbsp; Wilayah kajian: Bandung
        &nbsp; • &nbsp; Pengolahan data: Python
    </div>
</div>
""", unsafe_allow_html=True)

st.markdown(
    '<div class="small-note">Aplikasi ini digunakan untuk mengolah dataset gempa, '
    'menghitung parameter seismik, menyajikan visualisasi, dan melakukan '
    'klasifikasi tingkat gempa secara terstruktur.</div>',
    unsafe_allow_html=True
)

st.divider()

# =========================================================
# SIDEBAR
# =========================================================
st.sidebar.markdown("## Pengaturan Analisis")
st.sidebar.caption("Atur parameter awal untuk proses penyaringan dan klasifikasi.")

radius = st.sidebar.number_input(
    "Radius Bandung (km)",
    min_value=10,
    max_value=500,
    value=150,
    step=10
)

st.sidebar.markdown("### Kategori Magnitudo")

st.sidebar.markdown("""
🟢 **Micro**  
M < 3,0
""")

st.sidebar.markdown("""
🟡 **Minor**  
3,0 ≤ M < 4,0
""")

st.sidebar.markdown("""
🔴 **Light**  
4,0 ≤ M < 5,0
""")

st.sidebar.markdown("""
⚪ **Di luar kategori**  
M ≥ 5,0
""")

st.sidebar.divider()

st.sidebar.caption("Jarak dihitung dari koordinat referensi Kota Bandung.")


# =========================================================
# FUNGSI UTAMA
# =========================================================
def haversine(lat, lon):
    lat1, lon1 = np.radians(BANDUNG)
    lat2 = np.radians(lat)
    lon2 = np.radians(lon)

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        np.sin(dlat / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    )

    return 2 * 6371 * np.arcsin(np.sqrt(a))


# KLASIFIKASI TINGKAT MAGNITUDO
# Batas kode dibuat 3,0 dan 4,0 agar tidak ada celah di antara kategori.
# Jika magnitudo ditampilkan satu angka desimal:
# Micro < 3,0 | Minor 3,0–3,9 | Light 4,0–4,9
def klasifikasi(m):
    if m < 3:
        return "Micro"
    elif m < 4:
        return "Minor"
    elif m < 5:
        return "Light"
    else:
        return "Di luar kategori"


# WARNA KATEGORI GEMPA
# Format warna: [merah, hijau, biru, transparansi]
def warna_peta(m):
    if m < 3:
        return [34, 139, 34, 200]       # Hijau: Micro
    elif m < 4:
        return [255, 204, 0, 200]       # Kuning: Minor
    elif m < 5:
        return [220, 53, 69, 200]       # Merah: Light
    else:
        return [120, 120, 120, 200]     # Abu-abu: Di luar kategori

# =========================================================
# UPLOAD
# =========================================================
section_title("01", "Unggah Dataset Gempa", "Masukkan data gempa BMKG dalam format CSV atau Excel.")

file = st.file_uploader(
    "Pilih file dataset",
    type=["csv", "xlsx", "xls"],
    help="Dataset minimal memuat kolom waktu, latitude, longitude, magnitude, dan depth."
)

st.caption("Kolom yang dibutuhkan: waktu, latitude, longitude, magnitude, dan depth.")

if file is None:
    st.markdown(
        """
        <div class="small-note">
            <strong>Belum ada file yang diunggah.</strong><br>
            Silakan unggah dataset BMKG untuk memulai pengolahan data, visualisasi,
            dan klasifikasi tingkat gempa.
        </div>
        """,
        unsafe_allow_html=True
    )
else:
    try:
        if file.name.lower().endswith((".xlsx", ".xls")):
            df = pd.read_excel(file)
        else:
            df = pd.read_csv(file)

        df.columns = [str(c).strip().lower() for c in df.columns]

        aliases = {
            "waktu": ["date time (utc)", "time", "waktu", "datetime"],
            "lat": ["latitude", "lat", "lintang"],
            "lon": ["longitude", "lon", "bujur"],
            "mag": ["magnitude", "mag", "magnitudo"],
            "depth": ["depth (km)", "depth", "kedalaman"]
        }

        mapping = {}
        for standard, names in aliases.items():
            found = next((c for c in df.columns if c in names), None)
            if found:
                mapping[found] = standard

        df = df.rename(columns=mapping)
        missing = [c for c in aliases if c not in df.columns]

        if missing:
            st.error("Kolom dataset belum lengkap: " + ", ".join(missing))
            st.stop()

        for c in ["lat", "lon", "mag", "depth"]:
            df[c] = pd.to_numeric(df[c], errors="coerce")

        df["waktu"] = pd.to_datetime(df["waktu"], errors="coerce", utc=True)

        df = df.dropna(subset=["waktu", "lat", "lon", "mag", "depth"])
        df = df.drop_duplicates(subset=["waktu", "lat", "lon", "mag"])

        df = df[
            df["mag"].between(0, 10)
            & (df["depth"] >= 0)
            & df["lat"].between(-90, 90)
            & df["lon"].between(-180, 180)
        ].copy()

        df["jarak_bdg"] = haversine(df["lat"].to_numpy(), df["lon"].to_numpy())
        df = df[df["jarak_bdg"] <= radius].copy()

        if df.empty:
            st.warning("Tidak ada data yang tersisa setelah pembersihan dan penyaringan radius.")
            st.stop()

        df["kelas"] = df["mag"].apply(klasifikasi)
        df["wib"] = df["waktu"].dt.tz_convert("Asia/Jakarta")
        df["energi_J"] = 10 ** (1.5 * df["mag"] + 4.8)
        df = df.sort_values("waktu")

        st.success(f"Dataset berhasil diproses. Jumlah data layak analisis: {len(df)}.")

        # Ringkasan
        section_title("02", "Ringkasan Data", "Statistik umum dari dataset setelah pembersihan dan penyaringan.")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Jumlah gempa", f"{len(df):,}")
        c2.metric("Magnitudo rata-rata", f"{df['mag'].mean():.2f}")
        c3.metric("Magnitudo maksimum", f"{df['mag'].max():.1f}")
        c4.metric("Kedalaman rata-rata", f"{df['depth'].mean():.1f} km")

        # Hasil klasifikasi
        section_title("03", "Hasil Klasifikasi", "Dataset yang telah dibersihkan, dihitung jaraknya, dan dikelompokkan berdasarkan magnitudo.")
        tabel = df[["wib","lat","lon","mag","depth","jarak_bdg","kelas","energi_J"]].rename(columns={
            "wib":"Waktu (WIB)",
            "lat":"Lintang",
            "lon":"Bujur",
            "mag":"Magnitudo",
            "depth":"Kedalaman (km)",
            "jarak_bdg":"Jarak dari Bandung (km)",
            "kelas":"Kategori",
            "energi_J":"Energi (J)"
        })

        st.dataframe(
            tabel,
            use_container_width=True,
            hide_index=True,
            height=400,
            column_config={
                "Waktu (WIB)": st.column_config.DatetimeColumn("Waktu (WIB)", format="DD MMM YYYY, HH:mm"),
                "Lintang": st.column_config.NumberColumn("Lintang", format="%.4f"),
                "Bujur": st.column_config.NumberColumn("Bujur", format="%.4f"),
                "Magnitudo": st.column_config.NumberColumn("Magnitudo", format="%.2f"),
                "Kedalaman (km)": st.column_config.NumberColumn("Kedalaman (km)", format="%.2f"),
                "Jarak dari Bandung (km)": st.column_config.NumberColumn("Jarak dari Bandung (km)", format="%.2f"),
                "Energi (J)": st.column_config.NumberColumn("Energi (J)", format="%.3e")
            }
        )

        # Distribusi
        section_title("04", "Distribusi Tingkat Gempa", "Jumlah kejadian pada masing-masing kategori magnitudo.")
        distribusi = df["kelas"].value_counts().reindex(
    ["Micro", "Minor", "Light", "Di luar kategori"],
    fill_value=0
)
        st.bar_chart(
    distribusi,
    color="#b08b57",
    use_container_width=True
)

        # Magnitudo
        section_title("05", "Perubahan Magnitudo terhadap Waktu", "Grafik menunjukkan magnitudo gempa berdasarkan waktu pencatatan.")
        st.line_chart(
    df.set_index("wib")[["mag"]].rename(
        columns={"mag": "Magnitudo"}
    ),
    color="#29445a",
    use_container_width=True
)
        # =========================================================
        # 06. PETA PERSEBARAN GEMPA BERDASARKAN MAGNITUDO
        # =========================================================
        section_title(
            "06",
            "Sebaran Gempa",
            "Peta lokasi gempa berdasarkan kategori magnitudo."
        )

        # Menyiapkan data lokasi gempa
        peta = df[["lon", "lat", "mag", "depth"]].copy()

        # Menggunakan klasifikasi utama yang sama
        peta["kategori"] = peta["mag"].apply(klasifikasi)

        # Menggunakan warna sesuai kategori
        peta["warna"] = peta["mag"].apply(warna_peta)

        # Membuat lapisan titik pada peta
        layer = pdk.Layer(
            "ScatterplotLayer",
            data=peta,
            get_position="[lon, lat]",
            get_fill_color="warna",
            get_radius=1800,
            pickable=True,
            auto_highlight=True
        )

        # Mengatur posisi awal peta
        view = pdk.ViewState(
            latitude=float(peta["lat"].mean()),
            longitude=float(peta["lon"].mean()),
            zoom=8,
            pitch=0
        )

        # Informasi ketika titik gempa diklik
        tooltip = {
            "html": """
            <b>Magnitudo:</b> {mag}<br/>
            <b>Kategori:</b> {kategori}<br/>
            <b>Kedalaman:</b> {depth} km
            """,
            "style": {
                "backgroundColor": "#243647",
                "color": "white"
            }
        }

        # Menampilkan peta
        st.pydeck_chart(
            pdk.Deck(
                layers=[layer],
                initial_view_state=view,
                tooltip=tooltip
            ),
            use_container_width=True
        )

        # Keterangan warna peta
        st.markdown("""
        🟢 **Micro** — M < 3,0  
        🟡 **Minor** — 3,0 ≤ M < 4,0  
        🔴 **Light** — 4,0 ≤ M < 5,0  
        ⚪ **Di luar kategori** — M ≥ 5,0
        """)


        # Analisis fisika
        section_title("07", "Analisis Fisika", "Estimasi energi seismik dihitung dari hubungan empiris antara magnitudo dan energi.")
        left, right = st.columns([1.15, 1])
        total_energi = df["energi_J"].sum()

        with left:
            st.markdown("**Persamaan energi seismik**")
            st.latex(r"\log_{10} E = 1.5M + 4.8")
            st.caption("E menyatakan estimasi energi seismik dalam Joule, sedangkan M menyatakan magnitudo gempa.")
        with right:
            st.metric("Total estimasi energi seismik", f"{total_energi:.3e} J")

        st.caption("Nilai energi adalah hasil estimasi berdasarkan persamaan empiris, bukan hasil pengukuran energi secara langsung.")

        # Machine learning
        tampilkan_machine_learning(df)


        # =========================================================
        # 09. UNDUH HASIL PENGOLAHAN
        # =========================================================

        section_title(
            "09",
            "Unduh Hasil Pengolahan",
            "Simpan data gempa yang telah diklasifikasikan."
        )

        # Menyiapkan data untuk Excel dan CSV
        data_excel = df.copy()

        # Excel tidak mendukung datetime yang masih memiliki informasi zona waktu.
        # Karena itu, waktu diubah menjadi teks dengan keterangan zona waktunya.
        if "waktu" in data_excel.columns:
            data_excel["waktu"] = data_excel["waktu"].dt.strftime(
                "%Y-%m-%d %H:%M:%S UTC"
            )

        if "wib" in data_excel.columns:
            data_excel["wib"] = data_excel["wib"].dt.strftime(
                "%Y-%m-%d %H:%M:%S WIB"
            )

        data_excel = data_excel.rename(columns={
            "kelas": "Kategori Magnitudo"
        })

        # Menyiapkan keterangan kategori
        keterangan = pd.DataFrame({
            "Kategori": ["Micro", "Minor", "Light", "Di luar kategori"],
            "Rentang Magnitudo": [
                "M < 3",
                "3 ≤ M < 4",
                "4 ≤ M < 5",
                "M ≥ 5"
            ],
            "Warna": ["Hijau", "Kuning", "Merah", "Abu-abu"]
        })

        # Membuat file Excel
        output = BytesIO()

        with pd.ExcelWriter(output, engine="openpyxl") as writer:
            data_excel.to_excel(
                writer,
                index=False,
                sheet_name="Hasil Klasifikasi"
            )

            keterangan.to_excel(
                writer,
                index=False,
                sheet_name="Keterangan"
            )

        st.download_button(
            "Unduh Hasil dalam Excel",
            data=output.getvalue(),
            file_name="Hasil_Klasifikasi_Gempa.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )

        # Unduhan CSV
        data_csv = data_excel.copy()
        hasil = data_csv.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Unduh Hasil dalam CSV",
            data=hasil,
            file_name="hasil_klasifikasi_gempa.csv",
            mime="text/csv"
        )


    except Exception as e:
        st.error(f"Terjadi kesalahan saat memproses dataset: {e}")

st.markdown(
    '''
    <div class="team-section">
        <div class="section-label">10 / Tim Pengembang</div>
        <div class="section-title">Anggota Tim</div>
        <div class="team-grid">
            <div class="team-card">
                <div class="team-number">ANGGOTA 01</div>
                <div class="team-name">Dea Almaoja</div>
                <div class="team-description">Tim Earthquake Data Analyzer</div>
            </div>
            <div class="team-card">
                <div class="team-number">ANGGOTA 02</div>
                <div class="team-name">Alma Sabila Octaviana</div>
                <div class="team-description">Tim Earthquake Data Analyzer</div>
            </div>
            <div class="team-card">
                <div class="team-number">ANGGOTA 03</div>
                <div class="team-name">Davina Rizki Safitri</div>
                <div class="team-description">Tim Earthquake Data Analyzer</div>
            </div>
            <div class="team-card">
                <div class="team-number">ANGGOTA 04</div>
                <div class="team-name">Rima Tazqia Siril Hasanah</div>
                <div class="team-description">Tim Earthquake Data Analyzer</div>
            </div>
        </div>
    </div>
    ''',
    unsafe_allow_html=True
)

st.divider()
st.markdown('<div class="footer-note">Earthquake Data Analyzer · Physics Project · Universitas Pendidikan Indonesia</div>', unsafe_allow_html=True)

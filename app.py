import streamlit as st
import pandas as pd
import numpy as np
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
# TAMPILAN / CSS
# =========================================================
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&display=swap');

    :root {
        --page-bg: #f5f7f9;
        --surface: #ffffff;
        --text-main: #263442;
        --text-muted: #687887;
        --navy: #29465f;
        --navy-dark: #20394f;
        --border: #dfe5ea;
    }

    html, body, [class*="css"] {
        font-family: "IBM Plex Sans", "Segoe UI", Arial, sans-serif;
    }

    [data-testid="stAppViewContainer"] {
        background: var(--page-bg);
        color: var(--text-main);
    }

    [data-testid="stHeader"] {
        background: transparent;
    }

    .block-container {
        max-width: 1180px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    [data-testid="stSidebar"] {
        background: #eef2f5;
        border-right: 1px solid var(--border);
    }

    [data-testid="stSidebar"] .block-container {
        padding-top: 2rem;
    }

    h1, h2, h3, h4 {
        color: var(--text-main);
        font-family: "IBM Plex Sans", "Segoe UI", Arial, sans-serif;
        letter-spacing: -0.025em;
    }

    h1 {
        font-size: clamp(2rem, 4vw, 2.65rem);
        font-weight: 700;
        line-height: 1.15;
        margin-bottom: 0.45rem;
    }

    h2 {
        font-size: 1.35rem;
        font-weight: 600;
    }

    h3 {
        font-size: 1.08rem;
        font-weight: 600;
    }

    p, li, label {
        color: var(--text-main);
        line-height: 1.65;
    }

    .project-kicker {
        color: #637789;
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        margin-bottom: 0.65rem;
    }

    .project-subtitle {
        color: #43586a;
        font-size: 1.12rem;
        font-weight: 500;
        line-height: 1.5;
        max-width: 850px;
        margin-top: 0.35rem;
        margin-bottom: 0.5rem;
    }

    .project-description {
        color: var(--text-muted);
        font-size: 0.96rem;
        max-width: 800px;
        line-height: 1.7;
        margin-top: 0.4rem;
    }

    .project-meta {
        color: var(--text-muted);
        font-size: 0.82rem;
        margin-top: 0.75rem;
    }

    .section-heading {
        display: flex;
        align-items: flex-start;
        gap: 14px;
        margin: 2.15rem 0 1rem;
    }

    .section-number {
        color: #718394;
        font-size: 0.76rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        border-top: 2px solid #9aabb9;
        padding-top: 7px;
        min-width: 35px;
    }

    .section-title {
        color: #263b4d;
        font-size: 1.3rem;
        font-weight: 600;
        line-height: 1.3;
        margin: 0;
    }

    .section-description {
        color: var(--text-muted);
        font-size: 0.88rem;
        margin: 0.25rem 0 0;
        line-height: 1.55;
    }

    [data-testid="stMetric"] {
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: 8px;
        padding: 15px 17px;
    }

    [data-testid="stMetricLabel"] {
        color: var(--text-muted);
        font-size: 0.84rem;
    }

    [data-testid="stMetricValue"] {
        color: #263b4d;
        font-weight: 600;
    }

    [data-testid="stFileUploaderDropzone"] {
        background: #ffffff;
        border: 1px dashed #aebbc6;
        border-radius: 8px;
    }

    [data-testid="stDataFrame"] {
        border: 1px solid var(--border);
        border-radius: 8px;
        overflow: hidden;
    }

    div.stButton > button,
    div.stDownloadButton > button,
    button[kind="primary"] {
        background: var(--navy);
        color: #ffffff;
        border: 1px solid var(--navy);
        border-radius: 6px;
        font-weight: 500;
        min-height: 2.6rem;
    }

    div.stButton > button:hover,
    div.stDownloadButton > button:hover,
    button[kind="primary"]:hover {
        background: var(--navy-dark);
        color: #ffffff;
        border-color: var(--navy-dark);
    }

    [data-testid="stAlert"] {
        border-radius: 7px;
    }

    hr {
        border-color: var(--border);
    }

    .empty-note {
        background: #ffffff;
        border: 1px solid var(--border);
        border-left: 3px solid #8295a5;
        border-radius: 6px;
        padding: 13px 16px;
        color: #526475;
        font-size: 0.9rem;
        line-height: 1.6;
        margin-top: 0.7rem;
    }

    @media (max-width: 700px) {
        .block-container {
            padding-top: 1.25rem;
            padding-left: 1rem;
            padding-right: 1rem;
        }

        h1 {
            font-size: 1.9rem;
        }

        .project-subtitle {
            font-size: 1rem;
        }

        .section-heading {
            margin-top: 1.7rem;
        }
    }
    </style>
    """,
    unsafe_allow_html=True
)


# =========================================================
# TITIK REFERENSI BANDUNG
# =========================================================
BANDUNG = (-6.9175, 107.6191)


# =========================================================
# FUNGSI TAMPILAN BAGIAN
# =========================================================
def judul_bagian(nomor, judul, keterangan=""):
    deskripsi = (
        f'<p class="section-description">{keterangan}</p>'
        if keterangan else ""
    )

    st.markdown(
        f"""
        <div class="section-heading">
            <div class="section-number">{nomor}</div>
            <div>
                <h2 class="section-title">{judul}</h2>
                {deskripsi}
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )


# =========================================================
# HEADER APLIKASI
# =========================================================
st.markdown(
    '<div class="project-kicker">PROYEK FISIKA · UNIVERSITAS PENDIDIKAN INDONESIA</div>',
    unsafe_allow_html=True
)

st.title("Earthquake Data Analyzer")

st.markdown(
    """
    <div class="project-subtitle">
        Sistem klasifikasi tingkat gempa bumi berdasarkan parameter
        seismik di wilayah Bandung.
    </div>
    <div class="project-description">
        Aplikasi untuk mengolah dataset gempa, menghitung parameter
        seismik, menyajikan visualisasi, dan melakukan klasifikasi
        menggunakan metode analisis data.
    </div>
    <div class="project-meta">
        Wilayah kajian: Bandung &nbsp; | &nbsp;
        Sumber data: BMKG &nbsp; | &nbsp;
        Pengolahan: Python
    </div>
    """,
    unsafe_allow_html=True
)

st.divider()


# =========================================================
# PENGATURAN ANALISIS
# =========================================================
st.sidebar.markdown("### Parameter analisis")
st.sidebar.caption(
    "Atur radius wilayah kajian dan batas kategori magnitudo."
)

radius = st.sidebar.number_input(
    "Radius Bandung (km)",
    min_value=10,
    max_value=500,
    value=150,
    step=10
)

b1 = st.sidebar.number_input(
    "Batas Rendah – Sedang",
    min_value=0.0,
    value=2.0,
    step=0.1,
    format="%.1f"
)

b2 = st.sidebar.number_input(
    "Batas Sedang – Kuat",
    min_value=0.1,
    value=3.0,
    step=0.1,
    format="%.1f"
)

st.sidebar.divider()
st.sidebar.caption(
    "Titik referensi perhitungan jarak menggunakan koordinat Kota Bandung."
)

if b1 >= b2:
    st.sidebar.error(
        "Batas Rendah–Sedang harus lebih kecil daripada batas Sedang–Kuat."
    )
    st.stop()


# =========================================================
# FUNGSI PERHITUNGAN JARAK HAVERSINE
# =========================================================
def haversine(lat, lon):
    lat1, lon1 = np.radians(BANDUNG)
    lat2 = np.radians(lat)
    lon2 = np.radians(lon)

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        np.sin(dlat / 2) ** 2
        + np.cos(lat1) * np.cos(lat2)
        * np.sin(dlon / 2) ** 2
    )

    return 2 * 6371 * np.arcsin(np.sqrt(a))


# =========================================================
# FUNGSI KLASIFIKASI MAGNITUDO
# =========================================================
def klasifikasi(m):
    if m < b1:
        return "Rendah"
    elif m < b2:
        return "Sedang"
    return "Kuat"


# =========================================================
# UPLOAD DATASET
# =========================================================
judul_bagian(
    "01",
    "Unggah dataset gempa",
    "Masukkan data kejadian gempa dalam format CSV atau Excel."
)

file = st.file_uploader(
    "Pilih file dataset BMKG",
    type=["csv", "xlsx", "xls"],
    help="File harus memiliki kolom waktu, latitude, longitude, magnitude, dan depth."
)

st.caption(
    "Kolom yang diperlukan: waktu, latitude, longitude, magnitude, dan depth."
)


# =========================================================
# PROSES DATASET
# =========================================================
if file is None:
    st.markdown(
        """
        <div class="empty-note">
            <strong>Belum ada dataset yang diunggah.</strong><br>
            Silakan pilih file BMKG untuk memulai proses pengolahan dan analisis.
        </div>
        """,
        unsafe_allow_html=True
    )

else:
    try:
        # Membaca file
        if file.name.lower().endswith((".xlsx", ".xls")):
            df = pd.read_excel(file)
        else:
            df = pd.read_csv(file)

        # Normalisasi nama kolom
        df.columns = [
            str(c).strip().lower()
            for c in df.columns
        ]

        aliases = {
            "waktu": [
                "date time (utc)", "time",
                "waktu", "datetime"
            ],
            "lat": ["latitude", "lat", "lintang"],
            "lon": ["longitude", "lon", "bujur"],
            "mag": ["magnitude", "mag", "magnitudo"],
            "depth": [
                "depth (km)", "depth", "kedalaman"
            ]
        }

        mapping = {}

        for standard, names in aliases.items():
            found = next(
                (c for c in df.columns if c in names),
                None
            )

            if found:
                mapping[found] = standard

        df = df.rename(columns=mapping)

        missing = [
            c for c in aliases if c not in df.columns
        ]

        if missing:
            st.error(
                "Kolom dataset belum lengkap: "
                + ", ".join(missing)
            )
            st.stop()

        # Pembersihan data
        for c in ["lat", "lon", "mag", "depth"]:
            df[c] = pd.to_numeric(
                df[c], errors="coerce"
            )

        df["waktu"] = pd.to_datetime(
            df["waktu"], errors="coerce", utc=True
        )

        df = df.dropna(
            subset=["waktu", "lat", "lon", "mag", "depth"]
        )

        df = df.drop_duplicates(
            subset=["waktu", "lat", "lon", "mag"]
        )

        df = df[
            df["mag"].between(0, 10)
            & (df["depth"] >= 0)
            & df["lat"].between(-90, 90)
            & df["lon"].between(-180, 180)
        ].copy()

        # Menghitung jarak dari titik referensi Bandung
        df["jarak_bdg"] = haversine(
            df["lat"].to_numpy(),
            df["lon"].to_numpy()
        )

        # Membatasi data berdasarkan radius
        df = df[
            df["jarak_bdg"] <= radius
        ].copy()

        if df.empty:
            st.warning(
                "Tidak ada data gempa yang memenuhi kriteria setelah pembersihan "
                "dan penyaringan radius. Periksa dataset atau sesuaikan radius Bandung."
            )
            st.stop()

        # Klasifikasi magnitudo
        df["kelas"] = df["mag"].apply(klasifikasi)

        # Konversi waktu UTC ke WIB
        df["wib"] = (
            df["waktu"]
            .dt.tz_convert("Asia/Jakarta")
        )

        # Perhitungan energi gempa
        df["energi_J"] = (
            10 ** (1.5 * df["mag"] + 4.8)
        )

        df = df.sort_values("waktu")

        st.success(
            f"Data berhasil diproses. Jumlah kejadian yang memenuhi kriteria: {len(df)}."
        )


        # =================================================
        # RINGKASAN DATA
        # =================================================
        judul_bagian(
            "02",
            "Ringkasan data",
            "Statistik umum dari kejadian gempa yang telah melalui proses penyaringan."
        )

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Jumlah gempa",
            f"{len(df):,}"
        )

        c2.metric(
            "Magnitudo rata-rata",
            f"{df['mag'].mean():.2f}"
        )

        c3.metric(
            "Magnitudo maksimum",
            f"{df['mag'].max():.1f}"
        )

        c4.metric(
            "Kedalaman rata-rata",
            f"{df['depth'].mean():.1f} km"
        )


        # =================================================
        # TABEL HASIL KLASIFIKASI
        # =================================================
        judul_bagian(
            "03",
            "Hasil klasifikasi",
            "Data gempa yang telah dibersihkan, dihitung jaraknya, dan dikelompokkan berdasarkan magnitudo."
        )

        tabel_hasil = df[
            [
                "wib", "lat", "lon",
                "mag", "depth",
                "jarak_bdg", "kelas",
                "energi_J"
            ]
        ].rename(
            columns={
                "wib": "Waktu (WIB)",
                "lat": "Lintang",
                "lon": "Bujur",
                "mag": "Magnitudo",
                "depth": "Kedalaman (km)",
                "jarak_bdg": "Jarak dari Bandung (km)",
                "kelas": "Kategori",
                "energi_J": "Energi (J)"
            }
        )

        st.dataframe(
            tabel_hasil,
            use_container_width=True,
            hide_index=True,
            height=400,
            column_config={
                "Waktu (WIB)": st.column_config.DatetimeColumn(
                    "Waktu (WIB)",
                    format="DD MMM YYYY, HH:mm"
                ),
                "Lintang": st.column_config.NumberColumn(
                    "Lintang",
                    format="%.4f"
                ),
                "Bujur": st.column_config.NumberColumn(
                    "Bujur",
                    format="%.4f"
                ),
                "Magnitudo": st.column_config.NumberColumn(
                    "Magnitudo",
                    format="%.2f"
                ),
                "Kedalaman (km)": st.column_config.NumberColumn(
                    "Kedalaman (km)",
                    format="%.2f"
                ),
                "Jarak dari Bandung (km)": st.column_config.NumberColumn(
                    "Jarak dari Bandung (km)",
                    format="%.2f"
                ),
                "Energi (J)": st.column_config.NumberColumn(
                    "Energi (J)",
                    format="%.3e"
                )
            }
        )


        # =================================================
        # DISTRIBUSI TINGKAT GEMPA
        # =================================================
        judul_bagian(
            "04",
            "Distribusi tingkat gempa",
            "Jumlah kejadian pada setiap kategori magnitudo."
        )

        distribusi = (
            df["kelas"]
            .value_counts()
            .reindex(
                ["Rendah", "Sedang", "Kuat"],
                fill_value=0
            )
        )

        st.bar_chart(
            distribusi,
            use_container_width=True
        )


        # =================================================
        # VISUALISASI MAGNITUDO
        # =================================================
        judul_bagian(
            "05",
            "Perubahan magnitudo terhadap waktu",
            "Grafik menunjukkan nilai magnitudo kejadian gempa berdasarkan waktu pencatatan."
        )

        grafik_magnitudo = (
            df.set_index("wib")[["mag"]]
            .rename(columns={"mag": "Magnitudo"})
        )

        st.line_chart(
            grafik_magnitudo,
            use_container_width=True
        )


        # =================================================
        # PETA SEBARAN GEMPA
        # =================================================
        judul_bagian(
            "06",
            "Peta sebaran gempa",
            "Lokasi episentrum gempa yang berada dalam radius kajian dari titik referensi Bandung."
        )

        peta = df.rename(
            columns={
                "lat": "latitude",
                "lon": "longitude"
            }
        )[["latitude", "longitude"]]

        st.map(
            peta,
            latitude="latitude",
            longitude="longitude"
        )


        # =================================================
        # ANALISIS FISIKA
        # =================================================
        judul_bagian(
            "07",
            "Analisis fisika",
            "Estimasi energi seismik dihitung berdasarkan hubungan empiris antara magnitudo dan energi."
        )

        kolom_rumus, kolom_energi = st.columns([1.2, 1])

        total_energi = df["energi_J"].sum()

        with kolom_rumus:
            st.markdown("**Persamaan energi seismik**")
            st.latex(r"\log_{10} E = 1.5M + 4.8")
            st.caption(
                "E adalah estimasi energi seismik dalam Joule, "
                "sedangkan M adalah magnitudo gempa."
            )

        with kolom_energi:
            st.metric(
                "Total estimasi energi seismik",
                f"{total_energi:.3e} J"
            )

        st.caption(
            "Nilai energi merupakan hasil estimasi dari persamaan empiris, "
            "bukan pengukuran energi secara langsung."
        )


        # =================================================
        # MACHINE LEARNING
        # =================================================
        # Fungsi ini tetap menggunakan modul machine_learning.py
        # yang terpisah agar proses model tidak berubah.
        tampilkan_machine_learning(df)


        # =================================================
        # DOWNLOAD HASIL
        # =================================================
        judul_bagian(
            "09",
            "Unduh hasil pengolahan",
            "Simpan dataset yang telah dibersihkan dan dilengkapi hasil perhitungan."
        )

        hasil = df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Unduh hasil klasifikasi (CSV)",
            data=hasil,
            file_name="hasil_klasifikasi_gempa.csv",
            mime="text/csv"
        )

    except Exception as e:
        st.error(f"Terjadi kesalahan saat memproses dataset: {e}")


# =========================================================
# FOOTER
# =========================================================
st.divider()

st.caption(
    "Earthquake Data Analyzer | Physics Project | Universitas Pendidikan Indonesia"
)

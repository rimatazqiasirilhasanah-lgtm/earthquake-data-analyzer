"""Decision Tree interaktif untuk Earthquake Data Analyzer.

Model menggunakan kedalaman dan jarak episentrum dari Bandung sebagai fitur.
Label target berasal dari kategori magnitudo yang sudah dibuat di app.py.
"""

import pandas as pd

from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)


FEATURES = ["depth", "jarak_bdg"]

# Menyatukan label Indonesia dan Inggris agar model tetap cocok
# dengan beberapa versi app.py yang pernah digunakan.
LABEL_MAP = {
    "mikro": "Micro",
    "micro": "Micro",
    "kecil": "Minor",
    "minor": "Minor",
    "lampu": "Light",
    "light": "Light",
    "di luar kategori": "Di luar kategori",
}

LABEL_ORDER = ["Micro", "Minor", "Light", "Di luar kategori"]


def prepare_data(df):
    """Menyiapkan fitur dan target dari dataframe aplikasi."""
    required = FEATURES + ["kelas"]
    missing = [column for column in required if column not in df.columns]

    if missing:
        raise ValueError(
            "Kolom untuk Machine Learning belum tersedia: "
            + ", ".join(missing)
        )

    data = df[required].copy()
    data["target"] = (
        data["kelas"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map(LABEL_MAP)
    )

    for feature in FEATURES:
        data[feature] = pd.to_numeric(data[feature], errors="coerce")

    data = data.drop(columns=["kelas"])
    data = data.replace([float("inf"), -float("inf")], float("nan"))
    data = data.dropna(subset=FEATURES + ["target"])
    data = data.reset_index(drop=True)

    if data.empty:
        raise ValueError("Tidak ada data valid untuk pelatihan Machine Learning.")

    return data, FEATURES


def split_data_keep_rare_classes(data, test_fraction=0.20, random_state=42):
    """Membagi data per kelas; kelas dengan satu sampel tetap di data latih.

    Kelas yang hanya memiliki satu baris tidak mungkin dibagi ke data latih
    dan data uji sekaligus. Karena itu, satu baris tersebut tetap dipakai
    untuk pelatihan dan tidak dimasukkan ke evaluasi.
    """
    train_parts = []
    test_parts = []

    for _, group in data.groupby("target", sort=False):
        group = group.sample(frac=1, random_state=random_state)

        if len(group) <= 1:
            n_test = 0
        else:
            n_test = max(1, int(round(len(group) * test_fraction)))
            n_test = min(n_test, len(group) - 1)

        if n_test:
            test_parts.append(group.iloc[:n_test])
        train_parts.append(group.iloc[n_test:])

    train_data = pd.concat(train_parts).sample(
        frac=1, random_state=random_state
    ).reset_index(drop=True)

    if test_parts:
        test_data = pd.concat(test_parts).sample(
            frac=1, random_state=random_state
        ).reset_index(drop=True)
    else:
        test_data = data.iloc[0:0].copy()

    return train_data, test_data


def train_model(data, features):
    """Melatih Decision Tree dan mengevaluasi kelas yang memiliki data uji."""
    counts = data["target"].value_counts()

    if len(counts) < 2:
        raise ValueError(
            "Decision Tree membutuhkan minimal dua kategori berbeda."
        )

    train_data, test_data = split_data_keep_rare_classes(data)

    if train_data["target"].nunique() < 2:
        raise ValueError(
            "Data latih belum memiliki minimal dua kategori berbeda."
        )

    model = DecisionTreeClassifier(
        max_depth=4,
        min_samples_leaf=1,
        class_weight="balanced",
        random_state=42,
    )
    model.fit(train_data[features], train_data["target"])

    result = {
        "model": model,
        "X_train": train_data[features],
        "y_train": train_data["target"],
        "X_test": test_data[features],
        "y_test": test_data["target"],
        "labels": [
            label for label in LABEL_ORDER
            if label in data["target"].unique()
        ],
        "class_counts": counts,
        "train_counts": train_data["target"].value_counts(),
        "test_counts": test_data["target"].value_counts(),
    }

    if not test_data.empty:
        predictions = model.predict(test_data[features])
        baseline = DummyClassifier(strategy="most_frequent")
        baseline.fit(train_data[features], train_data["target"])

        result["predictions"] = predictions
        result["accuracy"] = accuracy_score(
            test_data["target"], predictions
        )
        result["macro_f1"] = f1_score(
            test_data["target"],
            predictions,
            average="macro",
            zero_division=0,
        )
        result["baseline_accuracy"] = accuracy_score(
            test_data["target"],
            baseline.predict(test_data[features]),
        )
    else:
        result["predictions"] = []
        result["accuracy"] = None
        result["macro_f1"] = None
        result["baseline_accuracy"] = None

    return result


def tampilkan_machine_learning(df):
    """Menampilkan evaluasi dan formulir prediksi interaktif di Streamlit."""
    import streamlit as st
    st.divider()
    st.header("8. Machine Learning – Decision Tree")
    st.caption(
        "Supervised learning | Fitur: kedalaman dan jarak episentrum "
        "| Kelas langka tetap dimasukkan ke data latih"
    )

    try:
        data, features = prepare_data(df)
    except ValueError as exc:
        st.warning(str(exc))
        return

    result = train_model(data, features)
    model = result["model"]
    counts = result["class_counts"]

    st.info(
        "Model mempelajari pola hubungan antara kedalaman dan jarak episentrum "
        "dengan kategori magnitudo yang sudah tersedia pada dataset. "
        "Model ini bukan alat untuk memprediksi kapan atau di mana gempa terjadi."
    )

    st.write("Jumlah data yang digunakan:", len(data))
    st.write("Fitur masukan:", "Kedalaman (km) dan Jarak dari Bandung (km)")

    summary = pd.DataFrame({
        "Jumlah data": counts
    })
    st.dataframe(summary, use_container_width=True)

    rare_classes = counts[counts < 5]
    if not rare_classes.empty:
        rare_text = ", ".join(
            f"{name}: {count} data"
            for name, count in rare_classes.items()
        )
        st.warning(
            f"Data kategori masih sangat sedikit ({rare_text}). "
            "Data kategori tersebut tetap dimasukkan ke pelatihan, tetapi "
            "tidak semuanya dapat dievaluasi. Prediksi untuk kategori langka "
            "belum dapat dianggap andal. Tambahkan data sebelum menarik "
            "kesimpulan penelitian."
        )

    if result["accuracy"] is not None:
        col1, col2, col3 = st.columns(3)
        col1.metric("Akurasi data uji", f"{result['accuracy']:.1%}")
        col2.metric("F1-score macro", f"{result['macro_f1']:.3f}")
        col3.metric(
            "Akurasi baseline",
            f"{result['baseline_accuracy']:.1%}"
        )

        st.caption(
            f"Data latih: {len(result['X_train'])} | "
            f"Data uji: {len(result['X_test'])}. "
            "Kelas dengan satu data dipertahankan di data latih."
        )

        st.subheader("Laporan Klasifikasi")
        report = classification_report(
            result["y_test"],
            result["predictions"],
            labels=result["labels"],
            output_dict=True,
            zero_division=0,
        )
        st.dataframe(
            pd.DataFrame(report).transpose().round(3),
            use_container_width=True,
        )

        st.subheader("Confusion Matrix")
        st.caption("Baris menunjukkan kelas aktual; kolom menunjukkan kelas prediksi.")
        matrix = confusion_matrix(
            result["y_test"],
            result["predictions"],
            labels=result["labels"],
        )
        st.dataframe(
            pd.DataFrame(
                matrix,
                index=result["labels"],
                columns=result["labels"],
            ),
            use_container_width=True,
        )

        st.subheader("Perbandingan Data Uji")
        comparison = result["X_test"].copy()
        comparison["Aktual"] = result["y_test"].values
        comparison["Prediksi"] = result["predictions"]
        comparison["Hasil"] = (
            comparison["Aktual"] == comparison["Prediksi"]
        ).map({True: "Sesuai", False: "Tidak sesuai"})

        st.dataframe(comparison, use_container_width=True)
        st.download_button(
            "Unduh Hasil Pengujian ML (CSV)",
            data=comparison.to_csv(index=False).encode("utf-8"),
            file_name="hasil_pengujian_machine_learning.csv",
            mime="text/csv",
            key="ml_download_results",
        )
    else:
        st.warning(
            "Data uji belum cukup untuk menghitung metrik evaluasi. "
            "Model tetap dapat dicoba, tetapi hasilnya belum dapat dievaluasi."
        )

    st.subheader("Pengaruh Fitur pada Model")
    importance = pd.Series(
        model.feature_importances_,
        index=features,
        name="Tingkat penggunaan fitur",
    )
    st.bar_chart(importance)
    st.caption(
        "Feature importance menunjukkan seberapa sering fitur digunakan "
        "dalam keputusan pohon, bukan hubungan sebab-akibat."
    )

    with st.expander("Lihat struktur Decision Tree"):
        st.code(
            export_text(model, feature_names=features),
            language="text",
        )

    st.subheader("Coba Prediksi Kategori Gempa")
    st.write(
        "Masukkan kedalaman dan jarak episentrum. Setelah menekan tombol, "
        "model akan memberikan estimasi kategori."
    )

    depth_median = float(result["X_train"]["depth"].median())
    distance_median = float(result["X_train"]["jarak_bdg"].median())

    with st.form("ml_prediction_form"):
        col1, col2 = st.columns(2)

        with col1:
            depth_value = st.number_input(
                "Kedalaman gempa (km)",
                min_value=0.0,
                value=depth_median,
                step=1.0,
                format="%.2f",
            )

        with col2:
            distance_value = st.number_input(
                "Jarak dari Bandung (km)",
                min_value=0.0,
                value=distance_median,
                step=1.0,
                format="%.2f",
            )

        submitted = st.form_submit_button(
            "Prediksi Kategori Gempa",
            use_container_width=True,
        )

    if submitted:
        new_data = pd.DataFrame(
            [{
                "depth": depth_value,
                "jarak_bdg": distance_value,
            }],
            columns=features,
        )

        predicted = model.predict(new_data)[0]

        outside = []
        for feature, value in {
            "depth": depth_value,
            "jarak_bdg": distance_value,
        }.items():
            low = float(result["X_train"][feature].min())
            high = float(result["X_train"][feature].max())
            if value < low or value > high:
                outside.append(feature)

        st.success(f"Hasil prediksi Decision Tree: **{predicted}**")

        if outside:
            st.warning(
                "Ada nilai masukan di luar rentang data latih. "
                "Hasil prediksi perlu ditafsirkan dengan sangat hati-hati."
            )

        if predicted in rare_classes.index:
            st.warning(
                f"Model memprediksi kategori {predicted}, tetapi kategori ini "
                "memiliki sangat sedikit contoh dalam dataset. Hasilnya "
                "belum dapat dianggap andal."
            )

    st.caption(
        "Prediksi ini merupakan hasil eksperimen model berdasarkan dataset "
        "yang diunggah. Model tidak memprediksi waktu, lokasi, atau kejadian "
        "gempa di masa depan dan bukan sistem peringatan dini."
    )

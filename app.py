import ast
import io
import json
import warnings

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import joblib

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, MultiLabelBinarizer
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from sklearn.decomposition import PCA

warnings.filterwarnings("ignore")

st.set_page_config(page_title="IMDb Movie Clustering", page_icon="🎬", layout="wide")

NUMERIC_CANDIDATES = [
    "release_year", "runtime_minutes", "imdb_rating", "imdb_votes",
    "metascore", "award_wins", "award_nominations",
    "country_count", "language_count", "cast_count"
]
IDENTITY_CANDIDATES = ["imdb_id", "title", "original_title", "listing_title"]

def parse_multilabel(value):
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        values = list(value)
    else:
        try:
            if pd.isna(value):
                return []
        except (TypeError, ValueError):
            pass
        s = str(value).strip()
        if not s:
            return []
        try:
            parsed = ast.literal_eval(s)
            values = list(parsed) if isinstance(parsed, (list, tuple, set)) else [s]
        except Exception:
            values = [x.strip() for x in s.split(",")]
    return sorted(set(
        item.strip().title()
        for item in values
        if isinstance(item, str) and item.strip()
    ))

def read_csv(uploaded):
    try:
        return pd.read_csv(uploaded, low_memory=False)
    except UnicodeDecodeError:
        uploaded.seek(0)
        return pd.read_csv(uploaded, encoding="latin-1", low_memory=False)

def prepare_training_data(raw):
    df = raw.copy()
    available_numeric = [c for c in NUMERIC_CANDIDATES if c in df.columns]
    if not available_numeric:
        raise ValueError(
            "Kolom numerik yang dikenali tidak ditemukan. Minimal sediakan salah satu: "
            + ", ".join(NUMERIC_CANDIDATES)
        )

    keep_cols = available_numeric + (["genres"] if "genres" in df.columns else [])
    keep_cols += [c for c in IDENTITY_CANDIDATES if c in df.columns]
    df = df[keep_cols].copy()

    if "imdb_id" in df.columns:
        df = df.drop_duplicates(subset=["imdb_id"], keep="first")
    elif {"title", "release_year"}.issubset(df.columns):
        df = df.drop_duplicates(subset=["title", "release_year"], keep="first")

    for col in available_numeric:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    nonnegative_cols = [
        "runtime_minutes", "imdb_votes", "award_wins", "award_nominations",
        "country_count", "language_count", "cast_count"
    ]
    for col in nonnegative_cols:
        if col in df.columns:
            df.loc[df[col] < 0, col] = np.nan
    if "imdb_rating" in df.columns:
        df.loc[~df["imdb_rating"].between(0, 10), "imdb_rating"] = np.nan
    if "metascore" in df.columns:
        df.loc[~df["metascore"].between(0, 100), "metascore"] = np.nan
    if "release_year" in df.columns:
        df.loc[~df["release_year"].between(1880, 2035), "release_year"] = np.nan
    if "runtime_minutes" in df.columns:
        df.loc[~df["runtime_minutes"].between(1, 1000), "runtime_minutes"] = np.nan
    if "title" in df.columns:
        df = df[df["title"].notna()]
    df = df.dropna(subset=available_numeric, how="all").reset_index(drop=True)

    missing_ratio = df[available_numeric].isna().mean()
    numeric_features = [
        c for c in available_numeric
        if missing_ratio[c] <= 0.50 and c != "genre_count"
    ]
    if not numeric_features:
        raise ValueError("Semua fitur numerik memiliki missing value lebih dari 50%.")

    numeric_raw = df[numeric_features].copy()
    numeric_transformed = numeric_raw.copy()
    log_features = ["imdb_votes"] if "imdb_votes" in numeric_features else []
    for col in log_features:
        numeric_transformed[col] = np.log1p(numeric_transformed[col].clip(lower=0))

    imputer = SimpleImputer(strategy="median")
    numeric_imputed = imputer.fit_transform(numeric_transformed)
    scaler = StandardScaler()
    numeric_scaled = scaler.fit_transform(numeric_imputed)

    genre_col = "genres" if "genres" in df.columns else None
    if genre_col:
        genre_lists = df[genre_col].apply(parse_multilabel)
    else:
        genre_lists = pd.Series([[] for _ in range(len(df))], index=df.index)

    genre_frequency = pd.Series(
        [g for row in genre_lists for g in row], dtype="object"
    ).value_counts()
    common_genres = set(genre_frequency[genre_frequency >= 20].index)
    genre_lists = genre_lists.apply(
        lambda items: [g if g in common_genres else "Other" for g in items]
        if items else ["Unknown"]
    )

    encoder = MultiLabelBinarizer()
    genre_array = encoder.fit_transform(genre_lists)
    genre_names = ["genre_" + str(g).lower().replace(" ", "_") for g in encoder.classes_]
    X = np.concatenate([numeric_scaled, genre_array], axis=1).astype(np.float32)

    feature_columns = list(numeric_features) + genre_names
    config = {
        "numeric_features": numeric_features,
        "genre_column": genre_col,
        "genre_classes": [str(x) for x in encoder.classes_],
        "feature_columns": feature_columns,
        "log1p_features": log_features,
    }
    return raw.copy(), df, X, numeric_features, imputer, scaler, encoder, config

def transform_new_movies(new_data, config, imputer, scaler, encoder):
    data = new_data.copy()
    numeric_cols = config["numeric_features"]
    for col in numeric_cols:
        if col not in data.columns:
            data[col] = np.nan
        data[col] = pd.to_numeric(data[col], errors="coerce")
    for col in config.get("log1p_features", []):
        data[col] = np.log1p(data[col].clip(lower=0))

    numeric_values = imputer.transform(data[numeric_cols])
    numeric_scaled = scaler.transform(numeric_values)
    genre_col = config.get("genre_column")
    if genre_col and genre_col in data.columns:
        genres = data[genre_col].apply(parse_multilabel)
    else:
        genres = pd.Series([["Unknown"]] * len(data), index=data.index)

    known = set(encoder.classes_)
    genres = genres.apply(lambda items: [
        g if g in known else ("Other" if "Other" in known else "Unknown")
        for g in items
    ] if items else ["Unknown"])
    genre_array = encoder.transform(genres)
    X_new = np.concatenate([numeric_scaled, genre_array], axis=1)
    return X_new.astype(np.float32)

def evaluate_labels(labels, X_eval):
    labels = np.asarray(labels)
    if len(np.unique(labels)) < 2 or len(np.unique(labels)) >= len(labels):
        return np.nan, np.nan, np.nan
    return (
        silhouette_score(X_eval, labels),
        davies_bouldin_score(X_eval, labels),
        calinski_harabasz_score(X_eval, labels),
    )

@st.cache_data(show_spinner=False)
def train_models(X, train_limit, eval_limit, random_state):
    n = len(X)
    rng = np.random.default_rng(random_state)
    indices = rng.permutation(n)
    train_size = min(train_limit, int(n * 0.75))
    eval_size = min(eval_limit, n - train_size)
    if train_size < 10 or eval_size < 3:
        raise ValueError("Data terlalu sedikit untuk pembagian train/evaluasi.")
    train_idx = indices[:train_size]
    eval_idx = indices[train_size:train_size + eval_size]
    X_train, X_eval = X[train_idx], X[eval_idx]
    k_values = range(2, min(8, len(X_train) - 1) + 1)
    rows, models = [], {}

    for k in k_values:
        candidates = [
            ("K-Means", KMeans(n_clusters=k, random_state=random_state, n_init=10, max_iter=300)),
            ("MiniBatch K-Means", MiniBatchKMeans(
                n_clusters=k, random_state=random_state, n_init=10,
                batch_size=2048, max_iter=200
            )),
            ("Gaussian Mixture", GaussianMixture(
                n_components=k, covariance_type="diag", random_state=random_state,
                reg_covar=1e-5, max_iter=200, n_init=1
            )),
        ]
        for name, model in candidates:
            model.fit(X_train)
            labels = model.predict(X_eval)
            sil, dbi, chi = evaluate_labels(labels, X_eval)
            rows.append({
                "algorithm": name, "k": k,
                "silhouette": sil, "davies_bouldin": dbi,
                "calinski_harabasz": chi
            })
            models[(name, k)] = model

    results = pd.DataFrame(rows)
    valid = results.dropna(subset=["silhouette", "davies_bouldin"]).copy()
    if valid.empty:
        raise ValueError("Metrik evaluasi tidak valid untuk semua kandidat.")
    valid["silhouette_rank"] = valid["silhouette"].rank(ascending=False, method="average")
    valid["dbi_rank"] = valid["davies_bouldin"].rank(ascending=True, method="average")
    valid["combined_rank"] = valid["silhouette_rank"] + valid["dbi_rank"]
    valid = valid.sort_values(
        ["combined_rank", "silhouette", "davies_bouldin"],
        ascending=[True, False, True]
    ).reset_index(drop=True)
    best = valid.iloc[0]
    model = models[(best["algorithm"], int(best["k"]))]
    eval_labels = model.predict(X_eval)
    return results, valid, model, best.to_dict(), X_eval, eval_labels

def main():
    st.title("🎬 IMDb Movies — Clustering Dashboard")
    st.caption("Analisis pengelompokan film menggunakan alur KDD: preprocessing, K-Means, MiniBatch K-Means, dan Gaussian Mixture Model.")
    with st.sidebar:
        st.header("Pengaturan")
        uploaded = st.file_uploader("Unggah dataset IMDb (CSV)", type=["csv"])
        st.caption("Kolom yang dikenali: release_year, runtime_minutes, imdb_rating, imdb_votes, metascore, award_wins, award_nominations, country_count, language_count, cast_count, genres.")
        train_limit = st.number_input("Maksimum data train", min_value=100, max_value=100000, value=30000, step=1000)
        eval_limit = st.number_input("Maksimum data evaluasi", min_value=100, max_value=20000, value=3000, step=100)
        random_state = st.number_input("Random state", min_value=0, max_value=99999, value=42, step=1)
        run = st.button("🚀 Jalankan clustering", type="primary", use_container_width=True)

    if uploaded is None:
        st.info("Unggah file CSV IMDb dari panel kiri untuk memulai.")
        st.subheader("Alur analisis")
        st.markdown("1. **Selection:** memilih fitur numerik, genre, dan identitas film.  \n2. **Cleaning:** menghapus duplikasi dan memvalidasi nilai.  \n3. **Transformation:** imputasi median, log1p IMDb votes, multi-hot genre, dan standardisasi.  \n4. **Data mining:** membandingkan tiga algoritma untuk K=2 sampai K=8.  \n5. **Evaluation:** Silhouette, Davies–Bouldin, dan Calinski–Harabasz.")
        return

    try:
        raw = read_csv(uploaded)
    except Exception as e:
        st.error(f"Gagal membaca CSV: {e}")
        return

    st.subheader("Pratinjau dataset")
    c1, c2, c3 = st.columns(3)
    c1.metric("Jumlah baris", f"{len(raw):,}")
    c2.metric("Jumlah kolom", len(raw.columns))
    c3.metric("Kolom genre", "Tersedia" if "genres" in raw.columns else "Tidak tersedia")
    st.dataframe(raw.head(10), use_container_width=True)

    if run:
        try:
            with st.spinner("Membersihkan data dan melatih 3 algoritma clustering... proses dapat memerlukan beberapa menit."):
                raw_copy, clean_df, X, numeric_features, imputer, scaler, encoder, config = prepare_training_data(raw)
                if len(X) < 100:
                    raise ValueError("Minimal 100 baris data diperlukan.")
                results, ranking, model, best, X_eval, eval_labels = train_models(
                    X, int(train_limit), int(eval_limit), int(random_state)
                )
                all_labels = model.predict(X)
                result_df = clean_df.copy()
                result_df["cluster"] = all_labels
                st.session_state["analysis"] = {
                    "raw": raw_copy, "clean": clean_df, "X": X,
                    "numeric_features": numeric_features, "imputer": imputer,
                    "scaler": scaler, "encoder": encoder, "config": config,
                    "results": results, "ranking": ranking, "model": model,
                    "best": best, "X_eval": X_eval, "eval_labels": eval_labels,
                    "result_df": result_df
                }
        except Exception as e:
            st.error(f"Analisis gagal: {e}")
            st.exception(e)
            return

    if "analysis" not in st.session_state:
        st.warning("Tekan **Jalankan clustering** setelah dataset diunggah.")
        return

    a = st.session_state["analysis"]
    best = a["best"]
    st.divider()
    st.subheader("Hasil model terbaik")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Algoritma", best["algorithm"])
    m2.metric("Jumlah cluster (K)", int(best["k"]))
    m3.metric("Silhouette", f'{best["silhouette"]:.4f}')
    m4.metric("Davies–Bouldin", f'{best["davies_bouldin"]:.4f}')
    st.caption(f'Calinski–Harabasz: {best["calinski_harabasz"]:.2f}. Model dipilih berdasarkan peringkat gabungan Silhouette dan Davies–Bouldin.')

    tab1, tab2, tab3, tab4 = st.tabs(["Perbandingan model", "Distribusi & profil", "Visualisasi PCA", "Prediksi film baru"])
    with tab1:
        st.markdown("### Perbandingan seluruh kandidat")
        st.dataframe(a["results"].sort_values(["silhouette", "davies_bouldin"], ascending=[False, True]), use_container_width=True)
        fig, ax = plt.subplots(figsize=(9, 4))
        for algo, group in a["results"].groupby("algorithm"):
            ax.plot(group["k"], group["silhouette"], marker="o", label=algo)
        ax.set_xlabel("Jumlah cluster (K)")
        ax.set_ylabel("Silhouette Score")
        ax.set_title("Perbandingan Silhouette Score")
        ax.legend()
        ax.grid(alpha=0.25)
        st.pyplot(fig)
        plt.close(fig)
        st.download_button("⬇️ Unduh tabel perbandingan CSV",
            a["results"].to_csv(index=False).encode("utf-8"),
            "model_comparison.csv", "text/csv")

    with tab2:
        result_df = a["result_df"]
        counts = result_df["cluster"].value_counts().sort_index()
        distribution = pd.DataFrame({
            "jumlah_film": counts,
            "persentase": (counts / len(result_df) * 100).round(2)
        })
        left, right = st.columns([1, 1])
        with left:
            st.markdown("### Distribusi cluster")
            st.dataframe(distribution, use_container_width=True)
            fig, ax = plt.subplots(figsize=(6, 4))
            counts.plot(kind="bar", ax=ax)
            ax.set_xlabel("Cluster")
            ax.set_ylabel("Jumlah film")
            ax.set_title("Jumlah film per cluster")
            st.pyplot(fig)
            plt.close(fig)
        with right:
            st.markdown("### Profil median fitur numerik")
            profile = result_df.groupby("cluster")[a["numeric_features"]].median().round(2)
            st.dataframe(profile, use_container_width=True)
            st.download_button("⬇️ Unduh profil cluster CSV",
                profile.to_csv().encode("utf-8"), "cluster_profile.csv", "text/csv")
        title_col = "title" if "title" in result_df.columns else None
        if title_col:
            st.markdown("### Contoh film per cluster")
            chosen = st.selectbox("Pilih cluster", sorted(result_df["cluster"].unique()))
            st.dataframe(result_df.loc[result_df["cluster"] == chosen].head(30), use_container_width=True)
        st.download_button("⬇️ Unduh semua hasil clustering CSV",
            result_df.to_csv(index=False).encode("utf-8"),
            "clustered_movies.csv", "text/csv")

    with tab3:
        st.markdown("### PCA dua dimensi")
        st.caption("PCA hanya visualisasi proyeksi; tidak mengubah hasil clustering.")
        max_points = min(5000, len(a["X_eval"]))
        rng = np.random.default_rng(42)
        if len(a["X_eval"]) > max_points:
            ix = rng.choice(len(a["X_eval"]), max_points, replace=False)
            X_plot = a["X_eval"][ix]
            labels_plot = a["eval_labels"][ix]
        else:
            X_plot = a["X_eval"]
            labels_plot = a["eval_labels"]
        pca = PCA(n_components=2, random_state=42)
        coords = pca.fit_transform(X_plot)
        fig, ax = plt.subplots(figsize=(9, 5))
        scatter = ax.scatter(coords[:, 0], coords[:, 1], c=labels_plot, s=14, alpha=0.65, cmap="tab10")
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.set_title(f'PCA — {best["algorithm"]}, K={int(best["k"])}')
        fig.colorbar(scatter, ax=ax, label="Cluster")
        st.pyplot(fig)
        plt.close(fig)
        st.write(f"Total variansi yang dijelaskan: **{pca.explained_variance_ratio_.sum():.4f}**")

    with tab4:
        st.markdown("### Prediksi cluster untuk data film baru")
        st.write("Unggah CSV film baru dengan nama kolom yang sama. Kolom fitur yang tidak tersedia akan diisi melalui imputasi median.")
        new_file = st.file_uploader("Unggah CSV film baru", type=["csv"], key="new_movies")
        if new_file:
            try:
                new_df = read_csv(new_file)
                X_new = transform_new_movies(new_df, a["config"], a["imputer"], a["scaler"], a["encoder"])
                new_df["predicted_cluster"] = a["model"].predict(X_new)
                st.dataframe(new_df, use_container_width=True)
                st.download_button("⬇️ Unduh hasil prediksi",
                    new_df.to_csv(index=False).encode("utf-8"),
                    "predicted_movies.csv", "text/csv")
            except Exception as e:
                st.error(f"Gagal memprediksi data baru: {e}")

    st.divider()
    st.caption("Catatan: cluster adalah pola matematis berdasarkan fitur dan preprocessing yang digunakan, bukan kategori resmi IMDb. Interpretasi perlu melihat profil setiap cluster.")

if __name__ == "__main__":
    main()

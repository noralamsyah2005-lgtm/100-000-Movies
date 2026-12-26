APLIKASI STREAMLIT — IMDb Movies Clustering

1. Ekstrak ZIP ini.
2. Buka folder hasil ekstrak di VS Code atau PowerShell.
3. Buat virtual environment (opsional tetapi disarankan):
   py -m venv venv
4. Aktifkan:
   Windows PowerShell: .\venv\Scripts\Activate.ps1
   Jika PowerShell memblokir aktivasi, gunakan:
   Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
   .\venv\Scripts\Activate.ps1
5. Install library:
   python -m pip install -r requirements.txt
6. Jalankan:
   python -m streamlit run app.py
7. Browser akan membuka alamat lokal Streamlit (biasanya http://localhost:8501).
8. Unggah dataset IMDb dalam format CSV, lalu klik "Jalankan clustering".

Kolom yang dikenali mengikuti notebook:
release_year, runtime_minutes, imdb_rating, imdb_votes, metascore,
award_wins, award_nominations, country_count, language_count,
cast_count, genres.
Identitas yang dipertahankan: imdb_id, title, original_title, listing_title.

Aplikasi menjalankan preprocessing dan eksperimen clustering berdasarkan metode
di notebook. Dataset tidak disertakan; unggah CSV IMDb milik Anda melalui aplikasi.

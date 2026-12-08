import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.metrics import mean_absolute_error, mean_squared_error

# ==========================================
# KONFIGURASI HALAMAN
# ==========================================
st.set_page_config(
    page_title="Dashboard Analisis Musik & Mood",
    page_icon="🎧",
    layout="wide"
)

sns.set_theme(style="whitegrid")

# ==========================================
# FUNGSI STATISTIK PENGGANTI STATSMODELS
# ==========================================
def fit_ols_hc3(X_df, y_ser):
    X = X_df.values.astype(float)
    y = y_ser.values.astype(float)
    n, k = X.shape
    df_resid = n - k

    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    fitted = X @ beta
    resid = y - fitted

    # Hat matrix diagonal (leverage)
    h = np.sum((X @ XtX_inv) * X, axis=1)

    # OLS standard error
    s2 = np.sum(resid ** 2) / df_resid
    se_ols = np.sqrt(np.diag(s2 * XtX_inv))

    # HC3 Robust standard error
    u_hc3 = (resid / (1.0 - h)) ** 2
    meat = X.T @ (X * u_hc3[:, None])
    cov_hc3 = XtX_inv @ meat @ XtX_inv
    se_hc3 = np.sqrt(np.diag(cov_hc3))

    z_stat = beta / se_hc3
    p_vals = 2.0 * (1.0 - stats.norm.cdf(np.abs(z_stat)))
    ci_low = beta - 1.959964 * se_hc3
    ci_high = beta + 1.959964 * se_hc3

    # R-squared & F-statistic (Wald test HC3)
    tss = np.sum((y - np.mean(y)) ** 2)
    rss = np.sum(resid ** 2)
    r2 = 1.0 - (rss / tss)
    adj_r2 = 1.0 - (1.0 - r2) * (n - 1) / df_resid

    R = np.eye(k)[1:]
    R_beta = R @ beta
    f_stat = float((R_beta.T @ np.linalg.inv(R @ cov_hc3 @ R.T) @ R_beta) / (k - 1))
    f_pval = float(1.0 - stats.f.cdf(f_stat, k - 1, df_resid))

    # External studentized residuals untuk deteksi pencilan
    s2_i = (rss - (resid ** 2) / (1.0 - h)) / (df_resid - 1)
    stud_resid = resid / np.sqrt(np.maximum(s2_i * (1.0 - h), 1e-12))

    return {
        "cols": list(X_df.columns),
        "params": pd.Series(beta, index=X_df.columns),
        "bse_hc3": pd.Series(se_hc3, index=X_df.columns),
        "z_stat": pd.Series(z_stat, index=X_df.columns),
        "pvalues": pd.Series(p_vals, index=X_df.columns),
        "ci_low": pd.Series(ci_low, index=X_df.columns),
        "ci_high": pd.Series(ci_high, index=X_df.columns),
        "fitted": fitted,
        "resid": resid,
        "rsquared": r2,
        "rsquared_adj": adj_r2,
        "fvalue": f_stat,
        "f_pvalue": f_pval,
        "stud_resid": pd.Series(stud_resid, index=X_df.index),
    }

def uji_breusch_pagan(resid, X_df):
    X = X_df.values.astype(float)
    n, k = X.shape
    u2 = resid ** 2
    u2_norm = u2 / np.mean(u2)
    XtX_inv = np.linalg.inv(X.T @ X)
    fitted_u = X @ (XtX_inv @ X.T @ u2_norm)
    ess = np.sum((fitted_u - np.mean(u2_norm)) ** 2)
    lm = 0.5 * ess
    return float(1.0 - stats.chi2.cdf(lm, k - 1))

def hitung_vif(X_no_const):
    X = X_no_const.values.astype(float)
    vifs = []
    for i in range(X.shape[1]):
        y_i = X[:, i]
        X_other = np.column_stack([np.ones(len(y_i)), np.delete(X, i, axis=1)])
        beta = np.linalg.lstsq(X_other, y_i, rcond=None)[0]
        pred = X_other @ beta
        r2_i = 1.0 - np.sum((y_i - pred) ** 2) / np.sum((y_i - np.mean(y_i)) ** 2)
        vifs.append(1.0 / max(1.0 - r2_i, 1e-12))
    return vifs

# ==========================================
# FUNGSI LOAD & PREPROCESSING DATA (CACHED)
# ==========================================
@st.cache_data
def load_and_process_data():
    df = pd.read_csv("data_bersih_ela.csv")
    
    kolom_dibuang = [
        'Cap waktu',
        'Nama pengguna',
        'Apakah Anda bersedia berpartisipasi dalam survei ini?',
        'Nama Lengkap',
        'NPM/NRP/NIM',
        'Universitas\n(Contoh : UPNVJT/ITS/UNAIR/UNESA/UINSA/UB/TELKOM/UBAYA/dll)',
        'Program Studi \n(Contoh : Sains Data)',
        'Nomor WhatsApp\n(Contoh : 081122334455)'
    ]
    df_model = df.drop(columns=kolom_dibuang)
    
    rename_map = {
        'Seberapa sering Anda memilih musik berdasarkan suasana hati yang sedang Anda rasakan?': 'Frekuensi Pilih Musik (Mood)',
        'Seberapa sulit Anda beraktivitas/bekerja tanpa musik?': 'Sulit Tanpa Musik',
        'Berapa banyak hari dalam satu minggu Anda biasanya mendengarkan musik saat melakukan aktivitas sehari-hari?\n(Contoh : 7)': 'Hari/Minggu',
        'Berapa banyak lagu yang rata-rata Anda dengarkan dalam satu hari? \n(Contoh : 10)': 'Lagu/Hari',
        'Berapa persen aktivitas sehari-hari Anda yang biasanya terasa lebih nyaman ketika ditemani musik?  \n(Contoh : 85)': 'Persen Nyaman (%)',
        'Berapa tahun Anda sudah memiliki kebiasaan mendengarkan musik secara rutin?  \n(Contoh : 1)': 'Lama Kebiasaan (Tahun)',
        'Dari skala 0–10, berapa besar perubahan suasana hati yang biasanya Anda rasakan setelah mendengarkan musik saat beraktivitas? \nKeterangan: 0 = tidak ada perubahan, 10 = perubahan suasana hati sangat besar.\n(Contoh : 7)': 'Perubahan Mood (Y)',
        'Berapa jam rata-rata Anda melakukan aktivitas sehari-hari sambil mendengarkan musik?  \n(Contoh : 3)': 'Durasi (Jam/Hari)',
        'Berapa estimasi durasi (menit) yang dibutuhkan hingga mood terasa membaik setelah mendengarkan musik? \n(Contoh : 30)': 'Waktu Pemulihan (Menit)'
    }
    df_clean = df_model.rename(columns=rename_map)
    
    kolom_kategorik = df_model.select_dtypes(include=['object']).columns.tolist()
    df_encoded = pd.get_dummies(df_model, columns=kolom_kategorik, drop_first=True, dtype=int)
    
    nama_regresi = {
        'Dari skala 0–10, berapa besar perubahan suasana hati yang biasanya Anda rasakan setelah mendengarkan musik saat beraktivitas? \nKeterangan: 0 = tidak ada perubahan, 10 = perubahan suasana hati sangat besar.\n(Contoh : 7)': 'Y_Perubahan_Mood',
        'Berapa persen aktivitas sehari-hari Anda yang biasanya terasa lebih nyaman ketika ditemani musik?  \n(Contoh : 85)': 'X1_Persen_Nyaman',
        'Pada waktu kapan Anda paling sering mendengarkan musik?_Tidak memiliki waktu tertentu': 'X10_Waktu_Bebas'
    }
    df_reg = df_encoded.rename(columns=nama_regresi)
    
    Y = df_reg['Y_Perubahan_Mood']
    X_final = df_reg[['X1_Persen_Nyaman', 'X10_Waktu_Bebas']].copy()
    X_final.insert(0, 'const', 1.0)
    
    # Hapus pencilan (maks 5%, batas studentized residual > 3)
    idx = Y.index
    dibuang = []
    maks_hapus = int(0.05 * len(Y))
    while len(dibuang) < maks_hapus:
        res_temp = fit_ols_hc3(X_final.loc[idx], Y.loc[idx])
        sr = res_temp["stud_resid"]
        terburuk = sr.abs().idxmax()
        if abs(sr[terburuk]) <= 3.0:
            break
        dibuang.append(terburuk)
        idx = idx.drop(terburuk)
        
    return df_clean, Y, X_final, idx, dibuang

try:
    df_clean, Y, X_final, idx_bersih, dibuang = load_and_process_data()
except FileNotFoundError:
    st.error("❌ File `data_bersih_ela.csv` tidak ditemukan! Pastikan file CSV berada di folder yang sama dengan script ini.")
    st.stop()

# Fit Model Final (HC3 Tanpa Pencilan, n=143)
Y_pilih = Y.loc[idx_bersih]
X_pilih = X_final.loc[idx_bersih]
model_final = fit_ols_hc3(X_pilih, Y_pilih)

# ==========================================
# SIDEBAR: SIMULATOR PREDIKSI MOOD
# ==========================================
st.sidebar.header("🎛️ Simulasi Prediksi Mood")
st.sidebar.write(f"Uji model regresi final ($n={len(idx_bersih)}$) dengan memasukkan kebiasaan mendengarkan musik:")

input_nyaman = st.sidebar.slider(
    "Persentase Aktivitas Nyaman dengan Musik (X1 %)",
    min_value=0, max_value=100, value=85, step=5
)

input_waktu = st.sidebar.radio(
    "Kapan biasanya mendengarkan musik? (X10)",
    options=["Waktu Spesifik / Terjadwal (0)", "Waktu Bebas / Tidak Tertentu (1)"]
)
x10_val = 1 if "Bebas" in input_waktu else 0

prediksi_mood = (
    model_final['params']['const']
    + model_final['params']['X1_Persen_Nyaman'] * input_nyaman
    + model_final['params']['X10_Waktu_Bebas'] * x10_val
)
prediksi_mood_clamped = np.clip(prediksi_mood, 0, 10)

st.sidebar.divider()
st.sidebar.metric(
    label="Prediksi Skor Perubahan Mood (0–10)",
    value=f"{prediksi_mood_clamped:.2f} / 10",
    delta=f"{prediksi_mood_clamped - Y_pilih.mean():+.2f} vs rata-rata"
)
st.sidebar.caption(
    f"Persamaan: Ŷ = {model_final['params']['const']:.4f} "
    f"+ {model_final['params']['X1_Persen_Nyaman']:.4f}(X1) "
    f"{model_final['params']['X10_Waktu_Bebas']:+.4f}(X10)"
)

# ==========================================
# HEADER & METRIK UTAMA
# ==========================================
st.title("🎧 Dashboard Analisis Pengaruh Musik terhadap Perubahan Mood")
st.markdown("Analisis Eksploratif (EDA), Uji Asumsi Klasik, dan Pemodelan Regresi Linear Berganda (Robust HC3).")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Responden Awal", f"{len(df_clean)} orang")
col2.metric("Rata-rata Perubahan Mood", f"{df_clean['Perubahan Mood (Y)'].mean():.2f} / 10")
col3.metric("Kenyamanan Bermusik", f"{df_clean['Persen Nyaman (%)'].mean():.1f}%")
col4.metric("R-Squared Model Final", f"{model_final['rsquared']*100:.2f}%", f"n = {len(idx_bersih)} (bersih)")

st.divider()

# ==========================================
# TAB NAVIGASI UTAMA
# ==========================================
tab1, tab2, tab3 = st.tabs([
    "📊 1. Eksplorasi Data (EDA)",
    "📈 2. Model Regresi Final (HC3)",
    "🧪 3. Uji Asumsi Klasik & Diagnostik"
])

# --- TAB 1: EDA ---
with tab1:
    st.subheader("Profil & Kebiasaan Mendengarkan Musik Responden")
    
    c1, c2 = st.columns(2)
    with c1:
        kolom_kat = st.selectbox(
            "Pilih Variabel Kategorik:",
            [
                'Jenis Kelamin',
                'Platform streaming musik utama yang sering Anda gunakan',
                'Pada waktu kapan Anda paling sering mendengarkan musik?',
                'Tujuan utama Anda mendengarkan musik saat beraktivitas'
            ]
        )
        fig, ax = plt.subplots(figsize=(7, 4))
        order = df_clean[kolom_kat].value_counts().index
        sns.countplot(data=df_clean, y=kolom_kat, order=order, ax=ax, palette='Blues_r', hue=kolom_kat, legend=False)
        ax.set_xlabel("Jumlah Responden")
        ax.set_ylabel("")
        for p in ax.patches:
            w = p.get_width()
            ax.annotate(f'{int(w)}', (w + 0.5, p.get_y() + p.get_height()/2.), va='center')
        st.pyplot(fig)

    with c2:
        kolom_num = st.selectbox(
            "Pilih Variabel Numerik (Histogram):",
            [
                'Perubahan Mood (Y)', 'Persen Nyaman (%)', 'Durasi (Jam/Hari)',
                'Lagu/Hari', 'Hari/Minggu', 'Waktu Pemulihan (Menit)'
            ]
        )
        fig2, ax2 = plt.subplots(figsize=(7, 4))
        sns.histplot(df_clean[kolom_num], kde=True, ax=ax2, color='skyblue')
        ax2.set_ylabel("Frekuensi")
        st.pyplot(fig2)

    st.subheader("Heatmap Korelasi Antar Variabel Numerik")
    num_cols = [
        'Frekuensi Pilih Musik (Mood)', 'Sulit Tanpa Musik', 'Hari/Minggu',
        'Lagu/Hari', 'Persen Nyaman (%)', 'Lama Kebiasaan (Tahun)',
        'Perubahan Mood (Y)', 'Durasi (Jam/Hari)', 'Waktu Pemulihan (Menit)'
    ]
    fig_corr, ax_corr = plt.subplots(figsize=(10, 5))
    sns.heatmap(df_clean[num_cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax_corr)
    st.pyplot(fig_corr)

    with st.expander("Lihat Tabel Statistik Deskriptif Lengkap"):
        desc = df_clean[num_cols].describe().T
        desc['skewness'] = df_clean[num_cols].skew()
        desc['kurtosis'] = df_clean[num_cols].kurt()
        st.dataframe(desc.round(3), use_container_width=True)

# --- TAB 2: MODEL REGRESI FINAL ---
with tab2:
    st.subheader(f"Evaluasi Model Regresi Linear Final (HC3 Tanpa Pencilan, n = {len(idx_bersih)})")
    
    y_pred = model_final['fitted']
    mae = mean_absolute_error(Y_pilih, y_pred)
    rmse = np.sqrt(mean_squared_error(Y_pilih, y_pred))
    
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Adjusted R-Squared", f"{model_final['rsquared_adj']:.4f}")
    m2.metric("F-Statistic", f"{model_final['fvalue']:.2f}", f"p = {model_final['f_pvalue']:.2e}")
    m3.metric("MAE", f"{mae:.4f} poin")
    m4.metric("RMSE", f"{rmse:.4f} poin")

    st.markdown("#### Tabel Uji Parsial & Interval Kepercayaan 95%")
    tabel_parsial = pd.DataFrame({
        'Koefisien': model_final['params'],
        'Std Error (HC3)': model_final['bse_hc3'],
        'z-statistic': model_final['z_stat'],
        'P-value': model_final['pvalues'],
        'CI 95% Bawah': model_final['ci_low'],
        'CI 95% Atas': model_final['ci_high'],
        'Status': ['Signifikan (p < 0.05)' if p < 0.05 else 'Tidak Signifikan' for p in model_final['pvalues']]
    })
    st.dataframe(tabel_parsial.round(4), use_container_width=True)

    st.markdown("#### Visualisasi Aktual vs Prediksi & Garis Simulasi Skenario")
    fig_reg, ax_reg = plt.subplots(1, 2, figsize=(13, 4.5))
    
    sns.scatterplot(x=Y_pilih, y=y_pred, alpha=0.7, color='steelblue', ax=ax_reg[0])
    b_min, b_max = min(Y_pilih.min(), y_pred.min()) - 0.5, max(Y_pilih.max(), y_pred.max()) + 0.5
    ax_reg[0].plot([b_min, b_max], [b_min, b_max], 'r--', lw=2, label='Garis Ideal (Y = Ŷ)')
    ax_reg[0].set_title('Aktual vs Prediksi Perubahan Mood')
    ax_reg[0].set_xlabel('Aktual (Y)')
    ax_reg[0].set_ylabel('Prediksi (Ŷ)')
    ax_reg[0].legend()

    x1_grid = np.linspace(10, 100, 100)
    y_tertentu = model_final['params']['const'] + model_final['params']['X1_Persen_Nyaman'] * x1_grid
    y_bebas = y_tertentu + model_final['params']['X10_Waktu_Bebas'] * 1
    ax_reg[1].plot(x1_grid, y_tertentu, label='Waktu Spesifik (X10 = 0)', color='seagreen', lw=2.5)
    ax_reg[1].plot(x1_grid, y_bebas, label='Waktu Bebas (X10 = 1)', color='coral', lw=2.5, ls='--')
    ax_reg[1].set_title('Simulasi Pengaruh Kenyamanan & Waktu')
    ax_reg[1].set_xlabel('Persentase Kenyamanan (X1 %)')
    ax_reg[1].set_ylabel('Prediksi Perubahan Mood')
    ax_reg[1].legend()
    
    plt.tight_layout()
    st.pyplot(fig_reg)

# --- TAB 3: UJI ASUMSI KLASIK ---
with tab3:
    st.subheader("Verifikasi Asumsi Klasik Setelah Pembersihan Pencilan")
    st.info(f"Indeks observasi pencilan yang dibersihkan otomatis: **{dibuang}** (tersisa {len(idx_bersih)} dari {len(Y)} data).")
    
    r = model_final['resid']
    f = model_final['fitted']
    
    shapiro_p = stats.shapiro(r)[1]
    jb_p = stats.jarque_bera(r)[1]
    bp_p = uji_breusch_pagan(r, X_pilih)
    dw_val = float(np.sum(np.diff(r) ** 2) / np.sum(r ** 2))
    vif_vals = hitung_vif(X_pilih.drop(columns='const'))

    ringkas_asumsi = pd.DataFrame({
        'Uji Asumsi Klasik': [
            'Normalitas (Shapiro-Wilk)',
            'Normalitas (Jarque-Bera)',
            'Homoskedastisitas (Breusch-Pagan)',
            'Autokorelasi (Durbin-Watson)',
            'Multikolinearitas (VIF Maks)'
        ],
        'Nilai Statistik / P-value': [
            f"p = {shapiro_p:.4f}",
            f"p = {jb_p:.4f}",
            f"p = {bp_p:.4f}",
            f"DW = {dw_val:.4f}",
            f"VIF = {max(vif_vals):.4f}"
        ],
        'Kriteria': ['p > 0.05', 'p > 0.05', 'p > 0.05', '1.5 - 2.5', '< 10'],
        'Status': [
            '✅ Terpenuhi' if shapiro_p > 0.05 else '❌ Belum',
            '✅ Terpenuhi' if jb_p > 0.05 else '❌ Belum',
            '✅ Terpenuhi' if bp_p > 0.05 else '⚠️ Ditangani HC3',
            '✅ Terpenuhi' if 1.5 <= dw_val <= 2.5 else '❌ Belum',
            '✅ Terpenuhi' if max(vif_vals) < 10 else '❌ Belum'
        ]
    })
    st.table(ringkas_asumsi)

    fig_diag, ax_diag = plt.subplots(1, 3, figsize=(15, 4))
    sns.histplot(r, kde=True, ax=ax_diag[0], color='skyblue')
    ax_diag[0].set_title('Histogram Residual')
    
    # Q-Q Plot manual dengan scipy.stats.probplot
    (osm, osr), (slope, intercept, _) = stats.probplot(r, dist="norm")
    ax_diag[1].scatter(osm, osr, alpha=0.7, color='steelblue')
    ax_diag[1].plot(osm, slope * osm + intercept, 'r--', lw=2)
    ax_diag[1].set_title('Q-Q Plot Residual')
    ax_diag[1].set_xlabel('Theoretical Quantiles')
    ax_diag[1].set_ylabel('Ordered Values')
    
    sns.scatterplot(x=f, y=r, ax=ax_diag[2], alpha=0.7, color='mediumseagreen')
    ax_diag[2].axhline(0, color='red', ls='--')
    ax_diag[2].set_title('Residual vs Fitted')
    ax_diag[2].set_xlabel('Fitted Values')
    ax_diag[2].set_ylabel('Residual')
    
    plt.tight_layout()
    st.pyplot(fig_diag)
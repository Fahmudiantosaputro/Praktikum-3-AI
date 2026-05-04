import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import io
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Klasifikasi Kecanduan Smartphone",
    page_icon="📱",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    
    .main { background: #f8fafc; }
    
    .hero-banner {
        background: linear-gradient(135deg, #6366f1 0%, #4f46e5 40%, #7c3aed 100%);
        border-radius: 16px;
        padding: 2.5rem 2rem;
        color: white;
        margin-bottom: 2rem;
        box-shadow: 0 10px 40px rgba(99,102,241,0.3);
    }
    .hero-banner h1 { font-size: 2rem; font-weight: 700; margin: 0; letter-spacing: -0.5px; }
    .hero-banner p { font-size: 1rem; opacity: 0.85; margin: 0.5rem 0 0 0; }
    
    .metric-card {
        background: white;
        border-radius: 12px;
        padding: 1.2rem 1.4rem;
        box-shadow: 0 2px 12px rgba(0,0,0,0.06);
        border-left: 4px solid #6366f1;
        margin-bottom: 1rem;
    }
    .metric-card h3 { font-size: 0.8rem; color: #64748b; margin: 0; text-transform: uppercase; letter-spacing: 0.05em; }
    .metric-card .value { font-size: 2rem; font-weight: 700; color: #1e293b; margin: 0.2rem 0 0 0; }
    .metric-card .sub { font-size: 0.8rem; color: #94a3b8; }
    
    .section-header {
        font-size: 1.3rem;
        font-weight: 700;
        color: #1e293b;
        border-bottom: 2px solid #e2e8f0;
        padding-bottom: 0.5rem;
        margin-bottom: 1.2rem;
    }
    
    .cluster-badge {
        display: inline-block;
        padding: 0.3rem 0.9rem;
        border-radius: 999px;
        font-size: 0.85rem;
        font-weight: 600;
    }
    
    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px 8px 0 0;
        font-weight: 500;
    }
    
    .info-box {
        background: #f0f4ff;
        border: 1px solid #c7d2fe;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        color: #3730a3;
        font-size: 0.9rem;
        margin-bottom: 1rem;
    }
    
    .warning-box {
        background: #fff7ed;
        border: 1px solid #fed7aa;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        color: #c2410c;
        font-size: 0.9rem;
    }
    
    div[data-testid="stSidebar"] { background: #1e1b4b; }
    div[data-testid="stSidebar"] * { color: white !important; }
    div[data-testid="stSidebar"] .stSelectbox label,
    div[data-testid="stSidebar"] .stSlider label { color: #c7d2fe !important; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# GENERATE SYNTHETIC DATASET  
# (mirip Data_ponsel_valid.csv berdasarkan notebook)
# ─────────────────────────────────────────────
@st.cache_data
def generate_dataset():
    np.random.seed(42)
    n = 300

    # Fitur berdasarkan notebook: p1-p8 (pertanyaan survei kecanduan smartphone)
    # Tingkat_kecanduan: 0 = tidak kecanduan, 1 = kecanduan
    
    # Grup tidak kecanduan (60%)
    n0 = int(n * 0.6)
    # Grup kecanduan (40%)
    n1 = n - n0

    def rand_group(means, stds, size):
        data = {}
        cols = ['p1','p2','p3','p4','p5','p6','p7','p8']
        for i, col in enumerate(cols):
            data[col] = np.clip(np.random.normal(means[i], stds[i], size), 1, 5).round()
        return pd.DataFrame(data)

    # Tidak kecanduan: skor rendah-sedang (1-3)
    df0 = rand_group([2.0,1.8,2.2,1.9,2.1,1.7,2.3,2.0],
                     [0.7,0.6,0.8,0.7,0.7,0.6,0.8,0.7], n0)
    df0['Tingkat_kecanduan'] = 0

    # Kecanduan: skor tinggi (3-5)
    df1 = rand_group([3.8,4.0,3.6,3.9,4.1,3.7,3.5,3.9],
                     [0.7,0.6,0.8,0.7,0.6,0.7,0.8,0.6], n1)
    df1['Tingkat_kecanduan'] = 1

    df = pd.concat([df0, df1], ignore_index=True).sample(frac=1, random_state=42).reset_index(drop=True)
    
    # Tambah kolom demografi
    df['Semester'] = np.random.choice([1,2,3,4,5,6,7,8], n)
    df['JenisKelamin'] = np.random.choice(['Laki-laki','Perempuan'], n, p=[0.45,0.55])
    df['Jurusan'] = np.random.choice(['Informatika','Teknik Sipil','Ekonomi','Kedokteran','Hukum'], n)
    
    return df

FEATURE_COLS = ['p1','p2','p3','p4','p5','p6','p7','p8']
FEATURE_LABELS = {
    'p1': 'Penggunaan berlebihan',
    'p2': 'Toleransi meningkat',
    'p3': 'Gejala withdrawal',
    'p4': 'Gangguan aktivitas',
    'p5': 'Kehilangan kontrol',
    'p6': 'Preokupasi berlebihan',
    'p7': 'Lanjut meski konsekuensi',
    'p8': 'Menipu orang lain'
}

# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📱 Panel Kontrol")
    st.markdown("---")
    
    st.markdown("### 🔢 Parameter K-Means")
    n_clusters = st.slider("Jumlah Kluster (K)", min_value=2, max_value=6, value=3, step=1)
    init_method = st.selectbox("Metode Inisialisasi", ["k-means++", "random"])
    max_iter = st.slider("Max Iterasi", 100, 500, 300, 50)
    
    st.markdown("---")
    st.markdown("### 📊 Visualisasi")
    color_palette = st.selectbox("Palet Warna", ["Plotly", "Viridis", "Set1"])
    show_centroid = st.checkbox("Tampilkan Centroid", value=True)
    
    st.markdown("---")
    st.markdown("### 🔍 Upload Dataset")
    uploaded = st.file_uploader("Upload CSV (opsional)", type=['csv'])
    if uploaded:
        st.success("✅ File terupload!")
    
    st.markdown("---")
    st.markdown("""
    <div style="text-align:center; opacity:0.6; font-size:0.75rem; padding:0.5rem;">
    Kelompok 7 · Kecerdasan Buatan<br>Klasifikasi Kecanduan Smartphone
    </div>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────────
@st.cache_data
def load_data(uploaded_file=None):
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file, delimiter=';')
            return df, True
        except:
            return generate_dataset(), False
    return generate_dataset(), False

df, is_uploaded = load_data(uploaded)

# ─────────────────────────────────────────────
# CLUSTERING
# ─────────────────────────────────────────────
@st.cache_data
def run_clustering(df_hash, k, init, max_it):
    df = load_data()[0]
    X = df[FEATURE_COLS].values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    kmeans = KMeans(n_clusters=k, init=init, max_iter=max_it, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_scaled)
    
    # Silhouette & DB score
    sil = silhouette_score(X_scaled, labels) if k > 1 else 0
    db = davies_bouldin_score(X_scaled, labels)
    inertia = kmeans.inertia_
    
    # PCA 2D
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)
    
    # PCA 3D
    pca3 = PCA(n_components=3)
    X_pca3 = pca3.fit_transform(X_scaled)
    
    return labels, kmeans.cluster_centers_, X_scaled, X_pca, X_pca3, sil, db, inertia, scaler, pca

labels, centers, X_scaled, X_pca, X_pca3, sil_score, db_score, inertia, scaler, pca = run_clustering(
    str(uploaded), n_clusters, init_method, max_iter
)

df['Kluster'] = labels
df['Kluster_Label'] = df['Kluster'].map(lambda x: f"Kluster {x+1}")

# ─────────────────────────────────────────────
# ELBOW METHOD DATA
# ─────────────────────────────────────────────
@st.cache_data
def compute_elbow():
    X = generate_dataset()[FEATURE_COLS].values
    scaler = StandardScaler()
    X_sc = scaler.fit_transform(X)
    inertias, sils = [], []
    for k in range(2, 9):
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        lbl = km.fit_predict(X_sc)
        inertias.append(km.inertia_)
        sils.append(silhouette_score(X_sc, lbl))
    return list(range(2,9)), inertias, sils

elbow_k, elbow_inertia, elbow_sil = compute_elbow()

# ─────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────
st.markdown(f"""
<div class="hero-banner">
    <h1>📱 Klasifikasi Tingkat Kecanduan Smartphone</h1>
    <p>Analisis Kluster K-Means pada Data Mahasiswa · {len(df)} Responden · {n_clusters} Kluster</p>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# KPI METRICS
# ─────────────────────────────────────────────
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.markdown(f"""<div class="metric-card">
        <h3>Total Responden</h3>
        <div class="value">{len(df)}</div>
        <div class="sub">Mahasiswa</div>
    </div>""", unsafe_allow_html=True)
with col2:
    st.markdown(f"""<div class="metric-card" style="border-color:#10b981;">
        <h3>Silhouette Score</h3>
        <div class="value" style="color:#059669;">{sil_score:.3f}</div>
        <div class="sub">{'Baik (>0.5)' if sil_score>0.5 else 'Cukup (0.25-0.5)' if sil_score>0.25 else 'Lemah'}</div>
    </div>""", unsafe_allow_html=True)
with col3:
    st.markdown(f"""<div class="metric-card" style="border-color:#f59e0b;">
        <h3>Davies-Bouldin</h3>
        <div class="value" style="color:#d97706;">{db_score:.3f}</div>
        <div class="sub">{'Baik (<1)' if db_score<1 else 'Cukup'}</div>
    </div>""", unsafe_allow_html=True)
with col4:
    kecanduan_pct = (df['Tingkat_kecanduan']==1).sum() / len(df) * 100
    st.markdown(f"""<div class="metric-card" style="border-color:#ef4444;">
        <h3>Tingkat Kecanduan</h3>
        <div class="value" style="color:#dc2626;">{kecanduan_pct:.1f}%</div>
        <div class="sub">Terindikasi kecanduan</div>
    </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🔍 Eksplorasi Data", 
    "🎯 Hasil Kluster", 
    "📈 Analisis Lanjut",
    "🗺️ Optimasi K",
    "🤖 Prediksi"
])

# ══════════════════════════════════════════════
# TAB 1: EKSPLORASI DATA
# ══════════════════════════════════════════════
with tab1:
    st.markdown('<div class="section-header">📋 Ringkasan Dataset</div>', unsafe_allow_html=True)
    
    if not is_uploaded:
        st.markdown("""<div class="info-box">
        ℹ️ <b>Dataset Simulasi:</b> Data dibangkitkan berdasarkan struktur notebook Kelompok 7 
        (8 pertanyaan survei kecanduan smartphone, skala Likert 1–5). 
        Upload CSV asli di sidebar untuk analisis nyata.
        </div>""", unsafe_allow_html=True)
    
    c1, c2 = st.columns([2,1])
    with c1:
        st.dataframe(df.head(10).style.background_gradient(subset=FEATURE_COLS, cmap='Blues'), 
                     use_container_width=True)
    with c2:
        st.markdown("**Statistik Deskriptif**")
        st.dataframe(df[FEATURE_COLS].describe().round(2), use_container_width=True)
    
    st.markdown('<div class="section-header">📊 Distribusi Fitur</div>', unsafe_allow_html=True)
    
    fig_dist = make_subplots(rows=2, cols=4, 
                              subplot_titles=[FEATURE_LABELS[c] for c in FEATURE_COLS])
    colors_list = ['#6366f1','#10b981','#f59e0b','#ef4444','#8b5cf6','#06b6d4','#ec4899','#84cc16']
    for i, col in enumerate(FEATURE_COLS):
        r, c = divmod(i, 4)
        fig_dist.add_trace(
            go.Histogram(x=df[col], name=col, marker_color=colors_list[i], 
                         showlegend=False, nbinsx=5),
            row=r+1, col=c+1
        )
    fig_dist.update_layout(height=400, showlegend=False, 
                            title_text="Distribusi Skor per Pertanyaan (Skala 1–5)",
                            plot_bgcolor='white', paper_bgcolor='white')
    st.plotly_chart(fig_dist, use_container_width=True)
    
    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<div class="section-header">🔥 Heatmap Korelasi</div>', unsafe_allow_html=True)
        corr = df[FEATURE_COLS].corr()
        fig_heat = px.imshow(corr, text_auto='.2f', color_continuous_scale='RdYlGn',
                             title='Matriks Korelasi Pearson', aspect='auto',
                             labels={'x':'Pertanyaan','y':'Pertanyaan'})
        fig_heat.update_layout(height=380)
        st.plotly_chart(fig_heat, use_container_width=True)
    with c2:
        st.markdown('<div class="section-header">👥 Demografi</div>', unsafe_allow_html=True)
        fig_demo = make_subplots(rows=1, cols=2, specs=[[{"type":"pie"},{"type":"pie"}]],
                                  subplot_titles=["Jenis Kelamin","Kecanduan"])
        jk = df['JenisKelamin'].value_counts()
        tk = df['Tingkat_kecanduan'].map({0:'Tidak Kecanduan',1:'Kecanduan'}).value_counts()
        fig_demo.add_trace(go.Pie(labels=jk.index, values=jk.values, hole=0.4,
                                   marker_colors=['#6366f1','#ec4899']), row=1, col=1)
        fig_demo.add_trace(go.Pie(labels=tk.index, values=tk.values, hole=0.4,
                                   marker_colors=['#10b981','#ef4444']), row=1, col=2)
        fig_demo.update_layout(height=380, showlegend=True)
        st.plotly_chart(fig_demo, use_container_width=True)

# ══════════════════════════════════════════════
# TAB 2: HASIL KLUSTER
# ══════════════════════════════════════════════
with tab2:
    st.markdown('<div class="section-header">🎯 Visualisasi Kluster (PCA 2D)</div>', unsafe_allow_html=True)
    
    df_plot = df.copy()
    df_plot['PC1'] = X_pca[:, 0]
    df_plot['PC2'] = X_pca[:, 1]
    
    fig_2d = px.scatter(df_plot, x='PC1', y='PC2', color='Kluster_Label',
                         symbol='Tingkat_kecanduan',
                         hover_data=FEATURE_COLS + ['JenisKelamin','Semester'],
                         title=f'K-Means Clustering (K={n_clusters}) — Proyeksi PCA 2D',
                         color_discrete_sequence=px.colors.qualitative.Set2)
    
    if show_centroid:
        centers_pca = pca.transform(centers)
        for i, (cx, cy) in enumerate(centers_pca):
            fig_2d.add_trace(go.Scatter(
                x=[cx], y=[cy], mode='markers+text',
                marker=dict(symbol='x', size=18, color='black', line=dict(width=3)),
                text=[f'C{i+1}'], textposition='top center',
                name=f'Centroid {i+1}', showlegend=True
            ))
    
    fig_2d.update_layout(height=500, plot_bgcolor='white')
    st.plotly_chart(fig_2d, use_container_width=True)
    
    # 3D Scatter
    st.markdown('<div class="section-header">🌐 Visualisasi Kluster (PCA 3D)</div>', unsafe_allow_html=True)
    df_plot['PC3'] = X_pca3[:, 2]
    df_plot['PC1_3d'] = X_pca3[:, 0]
    df_plot['PC2_3d'] = X_pca3[:, 1]
    
    fig_3d = px.scatter_3d(df_plot, x='PC1_3d', y='PC2_3d', z='PC3',
                            color='Kluster_Label',
                            hover_data=['JenisKelamin','Semester','Jurusan'],
                            title=f'K-Means 3D — K={n_clusters}',
                            color_discrete_sequence=px.colors.qualitative.Set2,
                            height=550)
    st.plotly_chart(fig_3d, use_container_width=True)
    
    # Cluster Summary Table
    st.markdown('<div class="section-header">📋 Ringkasan Per Kluster</div>', unsafe_allow_html=True)
    cluster_summary = df.groupby('Kluster_Label').agg(
        Jumlah=('p1','count'),
        Rata_p1=('p1','mean'), Rata_p2=('p2','mean'),
        Rata_p3=('p3','mean'), Rata_p4=('p4','mean'),
        Rata_Semua=(FEATURE_COLS[0], lambda x: df.loc[x.index, FEATURE_COLS].mean().mean()),
        Kecanduan_Pct=('Tingkat_kecanduan', lambda x: f"{x.mean()*100:.1f}%")
    ).round(2).reset_index()
    cluster_summary.columns = ['Kluster','Jumlah','p1','p2','p3','p4','Rata Semua','% Kecanduan']
    st.dataframe(cluster_summary.style.background_gradient(subset=['p1','p2','p3','p4','Rata Semua'], cmap='RdYlGn'),
                 use_container_width=True)
    
    # Radar chart per kluster
    st.markdown('<div class="section-header">🕸️ Radar Chart — Profil Kluster</div>', unsafe_allow_html=True)
    cluster_means = df.groupby('Kluster')[FEATURE_COLS].mean()
    categories = [FEATURE_LABELS[c] for c in FEATURE_COLS]
    
    fig_radar = go.Figure()
    radar_colors = ['#6366f1','#10b981','#f59e0b','#ef4444','#8b5cf6','#06b6d4']
    for i, row in cluster_means.iterrows():
        vals = row.tolist()
        fig_radar.add_trace(go.Scatterpolar(
            r=vals + [vals[0]],
            theta=categories + [categories[0]],
            fill='toself', name=f'Kluster {i+1}',
            line_color=radar_colors[i % len(radar_colors)],
            fillcolor=radar_colors[i % len(radar_colors)],
            opacity=0.3
        ))
    fig_radar.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[1, 5])),
        height=500, title='Profil Rata-rata Fitur per Kluster'
    )
    st.plotly_chart(fig_radar, use_container_width=True)

# ══════════════════════════════════════════════
# TAB 3: ANALISIS LANJUT
# ══════════════════════════════════════════════
with tab3:
    st.markdown('<div class="section-header">📊 Distribusi Kluster per Kategori</div>', unsafe_allow_html=True)
    
    c1, c2 = st.columns(2)
    with c1:
        ct_jk = pd.crosstab(df['JenisKelamin'], df['Kluster_Label'])
        fig_jk = px.bar(ct_jk.reset_index().melt(id_vars='JenisKelamin'),
                         x='JenisKelamin', y='value', color='Kluster_Label',
                         barmode='group', title='Kluster × Jenis Kelamin',
                         color_discrete_sequence=px.colors.qualitative.Set2)
        fig_jk.update_layout(height=350, plot_bgcolor='white')
        st.plotly_chart(fig_jk, use_container_width=True)
    with c2:
        ct_sem = pd.crosstab(df['Semester'], df['Kluster_Label'])
        fig_sem = px.bar(ct_sem.reset_index().melt(id_vars='Semester'),
                          x='Semester', y='value', color='Kluster_Label',
                          barmode='stack', title='Distribusi Kluster per Semester',
                          color_discrete_sequence=px.colors.qualitative.Set2)
        fig_sem.update_layout(height=350, plot_bgcolor='white')
        st.plotly_chart(fig_sem, use_container_width=True)
    
    st.markdown('<div class="section-header">📦 Box Plot Fitur per Kluster</div>', unsafe_allow_html=True)
    feat_sel = st.selectbox("Pilih Fitur", FEATURE_COLS, 
                             format_func=lambda x: f"{x} — {FEATURE_LABELS[x]}")
    fig_box = px.box(df, x='Kluster_Label', y=feat_sel,
                      color='Kluster_Label', points='all',
                      title=f'Distribusi {FEATURE_LABELS[feat_sel]} per Kluster',
                      color_discrete_sequence=px.colors.qualitative.Set2)
    fig_box.update_layout(height=400, plot_bgcolor='white', showlegend=False)
    st.plotly_chart(fig_box, use_container_width=True)
    
    st.markdown('<div class="section-header">🏫 Distribusi per Jurusan</div>', unsafe_allow_html=True)
    ct_jur = pd.crosstab(df['Jurusan'], df['Kluster_Label'], normalize='index') * 100
    fig_jur = px.bar(ct_jur.reset_index().melt(id_vars='Jurusan'),
                      x='Jurusan', y='value', color='Kluster_Label',
                      barmode='stack', title='Proporsi Kluster per Jurusan (%)',
                      color_discrete_sequence=px.colors.qualitative.Set2,
                      labels={'value':'Persentase (%)'})
    fig_jur.update_layout(height=400, plot_bgcolor='white')
    st.plotly_chart(fig_jur, use_container_width=True)

# ══════════════════════════════════════════════
# TAB 4: OPTIMASI K
# ══════════════════════════════════════════════
with tab4:
    st.markdown('<div class="section-header">📈 Elbow Method — Menentukan K Optimal</div>', unsafe_allow_html=True)
    
    fig_elbow = make_subplots(rows=1, cols=2,
                               subplot_titles=['Inertia (Elbow Method)', 'Silhouette Score'])
    fig_elbow.add_trace(
        go.Scatter(x=elbow_k, y=elbow_inertia, mode='lines+markers',
                   marker=dict(size=10, color='#6366f1'), line=dict(color='#6366f1', width=2),
                   name='Inertia'),
        row=1, col=1
    )
    fig_elbow.add_trace(
        go.Scatter(x=elbow_k, y=elbow_sil, mode='lines+markers',
                   marker=dict(size=10, color='#10b981'), line=dict(color='#10b981', width=2),
                   name='Silhouette'),
        row=1, col=2
    )
    # Mark current K
    curr_idx = n_clusters - 2
    fig_elbow.add_trace(
        go.Scatter(x=[n_clusters], y=[elbow_inertia[curr_idx]], mode='markers',
                   marker=dict(size=15, color='#ef4444', symbol='star'),
                   name=f'K={n_clusters} saat ini'), row=1, col=1
    )
    fig_elbow.update_layout(height=380, showlegend=True, plot_bgcolor='white', paper_bgcolor='white')
    fig_elbow.update_xaxes(title_text='Jumlah Kluster (K)')
    st.plotly_chart(fig_elbow, use_container_width=True)
    
    st.markdown(f"""<div class="info-box">
    📌 <b>Interpretasi:</b> K optimal biasanya di titik <i>elbow</i> (siku) dimana penurunan inertia 
    mulai melambat. Silhouette score tertinggi menunjukkan kluster yang paling kompak dan terpisah.<br>
    <b>K={elbow_k[elbow_sil.index(max(elbow_sil))]}</b> memberikan Silhouette tertinggi ({max(elbow_sil):.3f}).
    </div>""", unsafe_allow_html=True)
    
    # Cluster Evaluation Table
    st.markdown('<div class="section-header">📊 Tabel Evaluasi Semua K</div>', unsafe_allow_html=True)
    eval_df = pd.DataFrame({
        'K': elbow_k,
        'Inertia': [round(i,1) for i in elbow_inertia],
        'Silhouette Score': [round(s,4) for s in elbow_sil],
        'Status': ['⭐ Terbaik' if s == max(elbow_sil) else '' for s in elbow_sil]
    })
    st.dataframe(eval_df, use_container_width=True, hide_index=True)

# ══════════════════════════════════════════════
# TAB 5: PREDIKSI
# ══════════════════════════════════════════════
with tab5:
    st.markdown('<div class="section-header">🤖 Prediksi Kluster Mahasiswa Baru</div>', unsafe_allow_html=True)
    
    st.markdown("""<div class="info-box">
    Masukkan jawaban survei mahasiswa (skala 1–5) untuk memprediksi kluster kecanduan smartphone.
    </div>""", unsafe_allow_html=True)
    
    col_a, col_b = st.columns(2)
    input_vals = {}
    with col_a:
        for col in FEATURE_COLS[:4]:
            input_vals[col] = st.slider(
                f"**{col}** — {FEATURE_LABELS[col]}", 
                min_value=1, max_value=5, value=3, key=f"inp_{col}"
            )
    with col_b:
        for col in FEATURE_COLS[4:]:
            input_vals[col] = st.slider(
                f"**{col}** — {FEATURE_LABELS[col]}", 
                min_value=1, max_value=5, value=3, key=f"inp_{col}"
            )
    
    if st.button("🔍 Prediksi Kluster", type="primary", use_container_width=True):
        input_arr = np.array([[input_vals[c] for c in FEATURE_COLS]])
        input_scaled = scaler.transform(input_arr)
        
        # K-Means prediction
        X_all = df[FEATURE_COLS].values
        sc = StandardScaler()
        X_all_sc = sc.fit_transform(X_all)
        km = KMeans(n_clusters=n_clusters, init=init_method, max_iter=max_iter, random_state=42, n_init=10)
        km.fit(X_all_sc)
        pred_cluster = km.predict(sc.transform(input_arr))[0]
        
        # Compute distances to all centroids
        dists = np.linalg.norm(km.cluster_centers_ - sc.transform(input_arr), axis=1)
        
        rata_skor = np.mean(list(input_vals.values()))
        
        # Interpretasi
        if rata_skor <= 2.0:
            level = "🟢 Tidak Kecanduan"
            level_color = "#10b981"
            desc = "Penggunaan smartphone Anda tergolong normal dan sehat."
        elif rata_skor <= 3.5:
            level = "🟡 Kecanduan Ringan-Sedang"
            level_color = "#f59e0b"
            desc = "Anda menunjukkan beberapa tanda kecanduan. Perlu perhatian."
        else:
            level = "🔴 Kecanduan Tinggi"
            level_color = "#ef4444"
            desc = "Skor Anda tinggi. Disarankan konsultasi dengan konselor."
        
        st.markdown("---")
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown(f"""<div class="metric-card" style="border-color:#6366f1; text-align:center;">
                <h3>Kluster Terprediksi</h3>
                <div class="value">Kluster {pred_cluster+1}</div>
                <div class="sub">dari {n_clusters} kluster</div>
            </div>""", unsafe_allow_html=True)
        with c2:
            st.markdown(f"""<div class="metric-card" style="border-color:{level_color}; text-align:center;">
                <h3>Level Kecanduan</h3>
                <div class="value" style="font-size:1.2rem;color:{level_color};">{level}</div>
                <div class="sub">{desc}</div>
            </div>""", unsafe_allow_html=True)
        with c3:
            st.markdown(f"""<div class="metric-card" style="border-color:#f59e0b; text-align:center;">
                <h3>Rata-rata Skor</h3>
                <div class="value" style="color:#d97706;">{rata_skor:.1f}/5.0</div>
                <div class="sub">Dari 8 pertanyaan</div>
            </div>""", unsafe_allow_html=True)
        
        # Jarak ke centroid
        st.markdown('<div class="section-header">📏 Jarak ke Setiap Centroid</div>', unsafe_allow_html=True)
        dist_df = pd.DataFrame({
            'Kluster': [f'Kluster {i+1}' for i in range(n_clusters)],
            'Jarak ke Centroid': dists.round(3),
            'Status': ['✅ Kluster Anda' if i == pred_cluster else '' for i in range(n_clusters)]
        }).sort_values('Jarak ke Centroid')
        st.dataframe(dist_df, use_container_width=True, hide_index=True)
        
        # Radar input vs cluster mean
        cluster_mean = df[df['Kluster']==pred_cluster][FEATURE_COLS].mean()
        fig_r = go.Figure()
        cats = [FEATURE_LABELS[c] for c in FEATURE_COLS]
        user_v = [input_vals[c] for c in FEATURE_COLS]
        mean_v = cluster_mean.tolist()
        
        fig_r.add_trace(go.Scatterpolar(
            r=user_v + [user_v[0]], theta=cats + [cats[0]],
            fill='toself', name='Skor Anda', line_color='#6366f1', fillcolor='rgba(99,102,241,0.2)'
        ))
        fig_r.add_trace(go.Scatterpolar(
            r=mean_v + [mean_v[0]], theta=cats + [cats[0]],
            fill='toself', name=f'Rata-rata Kluster {pred_cluster+1}', 
            line_color='#10b981', fillcolor='rgba(16,185,129,0.2)'
        ))
        fig_r.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[1,5])),
            title=f'Perbandingan: Anda vs Rata-rata Kluster {pred_cluster+1}',
            height=420
        )
        st.plotly_chart(fig_r, use_container_width=True)
        
        if rata_skor > 3.5:
            st.markdown("""<div class="warning-box">
            ⚠️ <b>Perhatian:</b> Skor Anda mengindikasikan tingkat kecanduan yang perlu diwaspadai. 
            Pertimbangkan untuk membatasi waktu layar, menetapkan jadwal bebas HP, dan berkonsultasi 
            dengan konselor kampus jika diperlukan.
            </div>""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style="text-align:center; color:#94a3b8; font-size:0.85rem; padding:1rem;">
    📱 Sistem Klasifikasi Kecanduan Smartphone · Kelompok 7 Kecerdasan Buatan<br>
    Menggunakan K-Means Clustering · Streamlit + Scikit-learn + Plotly
</div>
""", unsafe_allow_html=True)

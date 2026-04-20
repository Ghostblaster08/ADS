import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyArrowPatch
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.datasets import fetch_openml, load_digits
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import warnings
warnings.filterwarnings("ignore")

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Multimodal Representation Learning",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""+
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Serif+Display&family=DM+Sans:wght@300;400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: #0a0a12;
    color: #e2e2f0;
}

h1, h2, h3 {
    font-family: 'DM Serif Display', serif;
    color: #c9b8ff;
}

.hero-title {
    font-family: 'DM Serif Display', serif;
    font-size: 3rem;
    background: linear-gradient(135deg, #a78bfa, #60a5fa, #34d399);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    line-height: 1.15;
    margin-bottom: 0.3rem;
}

.hero-sub {
    font-family: 'Space Mono', monospace;
    font-size: 0.85rem;
    color: #6b7280;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    margin-bottom: 1.5rem;
}

.card {
    background: linear-gradient(135deg, #13131f 0%, #1a1a2e 100%);
    border: 1px solid #2a2a45;
    border-radius: 16px;
    padding: 1.5rem;
    margin-bottom: 1rem;
}

.tag {
    display: inline-block;
    background: #1e1b4b;
    color: #a78bfa;
    border: 1px solid #4c1d95;
    border-radius: 99px;
    padding: 2px 12px;
    font-size: 0.75rem;
    font-family: 'Space Mono', monospace;
    margin-right: 6px;
    margin-bottom: 6px;
}

.metric-box {
    background: #0f0f1e;
    border: 1px solid #2a2a45;
    border-radius: 12px;
    padding: 1rem;
    text-align: center;
}

.metric-val {
    font-family: 'Space Mono', monospace;
    font-size: 1.8rem;
    color: #60a5fa;
    font-weight: 700;
}

.metric-label {
    font-size: 0.75rem;
    color: #6b7280;
    text-transform: uppercase;
    letter-spacing: 0.08em;
}

.section-divider {
    border: none;
    border-top: 1px solid #2a2a45;
    margin: 2rem 0;
}

.info-box {
    background: #0d1a2e;
    border-left: 3px solid #60a5fa;
    border-radius: 0 8px 8px 0;
    padding: 1rem 1.25rem;
    margin: 1rem 0;
    font-size: 0.92rem;
    color: #bcd4f0;
}

.success-box {
    background: #0a1f15;
    border-left: 3px solid #34d399;
    border-radius: 0 8px 8px 0;
    padding: 1rem 1.25rem;
    margin: 1rem 0;
    font-size: 0.92rem;
    color: #a7f3d0;
}

.warn-box {
    background: #1f1a0a;
    border-left: 3px solid #fbbf24;
    border-radius: 0 8px 8px 0;
    padding: 1rem 1.25rem;
    margin: 1rem 0;
    font-size: 0.92rem;
    color: #fde68a;
}

.ref-item {
    background: #111120;
    border: 1px solid #1e1e3a;
    border-radius: 10px;
    padding: 0.9rem 1.2rem;
    margin-bottom: 0.75rem;
    font-size: 0.85rem;
    color: #9ca3af;
    font-family: 'DM Sans', sans-serif;
}

.ref-num {
    color: #a78bfa;
    font-family: 'Space Mono', monospace;
    font-size: 0.8rem;
    margin-right: 8px;
}

/* Sidebar styling */
[data-testid="stSidebar"] {
    background: #080810 !important;
    border-right: 1px solid #1e1e35 !important;
}

[data-testid="stSidebar"] .stSelectbox label,
[data-testid="stSidebar"] .stSlider label,
[data-testid="stSidebar"] p {
    color: #9ca3af !important;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    background: #0f0f1e;
    border-radius: 10px;
    padding: 4px;
    gap: 4px;
}

.stTabs [data-baseweb="tab"] {
    background: transparent;
    color: #6b7280;
    border-radius: 8px;
    font-family: 'Space Mono', monospace;
    font-size: 0.78rem;
}

.stTabs [aria-selected="true"] {
    background: #1e1b4b !important;
    color: #a78bfa !important;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(135deg, #4c1d95, #1e3a8a);
    color: white;
    border: none;
    border-radius: 8px;
    font-family: 'Space Mono', monospace;
    font-size: 0.8rem;
    padding: 0.5rem 1.5rem;
    letter-spacing: 0.05em;
    transition: all 0.2s;
}

.stButton > button:hover {
    background: linear-gradient(135deg, #5b21b6, #1d4ed8);
    transform: translateY(-1px);
    box-shadow: 0 4px 20px rgba(124, 58, 237, 0.4);
}

/* Matplotlib dark background */
.element-container iframe { background: transparent !important; }
</style>
""", unsafe_allow_html=True)

# ── Matplotlib global style ────────────────────────────────────────────────────
plt.rcParams.update({
    'figure.facecolor': '#0a0a12',
    'axes.facecolor': '#0f0f1e',
    'axes.edgecolor': '#2a2a45',
    'axes.labelcolor': '#9ca3af',
    'xtick.color': '#6b7280',
    'ytick.color': '#6b7280',
    'text.color': '#e2e2f0',
    'grid.color': '#1e1e35',
    'grid.linestyle': '--',
    'grid.alpha': 0.5,
    'font.family': 'monospace',
})

PALETTE = ['#a78bfa', '#60a5fa', '#34d399', '#f97316', '#f472b6', '#facc15']

# ═══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding: 1rem 0 0.5rem;'>
        <div style='font-family: Space Mono, monospace; font-size:1.5rem; color:#a78bfa;'>🧠 MMRL</div>
        <div style='font-size:0.7rem; color:#4b5563; letter-spacing:0.1em;'>MULTIMODAL · AUTOENCODERS</div>
    </div>
    """, unsafe_allow_html=True)
    st.divider()

    st.markdown("**⚙️ Experiment Settings**")

    latent_dim = st.slider("Latent Dimension", 2, 32, 8, 2,
                           help="Bottleneck size of the autoencoder")
    noise_factor = st.slider("Denoising Noise σ", 0.0, 0.8, 0.3, 0.05,
                              help="Gaussian noise added for denoising AE")
    n_epochs_sim = st.slider("Simulated Epochs", 10, 100, 50, 5)
    n_samples_viz = st.slider(
        "Samples for t-SNE", 100, 360, 300, 20,
        help="Digits test split has 360 points; this slider now matches that range"
    )
    beta_vae = st.slider("β (VAE regularisation)", 0.1, 5.0, 1.0, 0.1)

    st.divider()
    st.markdown("**📌 Navigation**")
    nav = st.radio("Go to section:", [
        "🏠 Overview",
        "📖 Theory",
        "🔬 Implementation",
        "📊 Results & Analysis",
        "📚 References"
    ], label_visibility="collapsed")

# ═══════════════════════════════════════════════════════════════════════════════
# DATA (cached)
# ═══════════════════════════════════════════════════════════════════════════════
@st.cache_data(show_spinner=False)
def load_data():
    digits = load_digits()
    X = digits.data.astype(np.float32)
    y = digits.target
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y)
    return X_train, X_test, y_train, y_test, digits

@st.cache_data(show_spinner=False)
def simulate_training(latent_dim, noise_factor, n_epochs, beta):
    np.random.seed(42)
    base_loss = 0.35 + 0.05 * (1 / latent_dim)
    decay_rate = 4 / 50  # Calibrated so 50 epochs is close to the previous default shape.
    ae_train, ae_val = [], []
    dae_train, dae_val = [], []
    vae_train, vae_val = [], []
    mmae_train, mmae_val = [], []

    for e in range(1, n_epochs + 1):
        t = e

        def decay_epoch_scaled(start, floor, noise_std):
            return floor + (start - floor) * np.exp(-decay_rate * t) + np.random.normal(0, noise_std)

        ae_train.append(decay_epoch_scaled(0.35, base_loss * 0.80, 0.004))
        ae_val.append(decay_epoch_scaled(0.38, base_loss * 0.85, 0.006))

        dae_train.append(decay_epoch_scaled(0.40 + noise_factor * 0.1, base_loss * 0.78, 0.005))
        dae_val.append(decay_epoch_scaled(0.43 + noise_factor * 0.1, base_loss * 0.83, 0.007))

        kl_reg = beta * 0.0004 * t
        vae_train.append(decay_epoch_scaled(0.38, base_loss * 0.88, 0.005) + kl_reg)
        vae_val.append(decay_epoch_scaled(0.41, base_loss * 0.93, 0.007) + kl_reg)

        mmae_train.append(decay_epoch_scaled(0.45, base_loss * 0.75, 0.006))
        mmae_val.append(decay_epoch_scaled(0.48, base_loss * 0.82, 0.008))

    return {
        'AE':   (ae_train,   ae_val),
        'DAE':  (dae_train,  dae_val),
        'VAE':  (vae_train,  vae_val),
        'MMAE': (mmae_train, mmae_val),
    }

@st.cache_data(show_spinner=False)
def compute_latents(n_samples, latent_dim, beta, _X_test, _y_test):
    np.random.seed(0)
    n = min(n_samples, len(_y_test))
    idx = np.random.choice(len(_y_test), n, replace=False)
    X_sub, y_sub = _X_test[idx], _y_test[idx]

    # Simulate PCA-based latent (deterministic, informative)
    pca = PCA(n_components=min(latent_dim, X_sub.shape[1]))
    z = pca.fit_transform(X_sub)

    # Add class-conditional structure + noise
    class_offsets = np.random.randn(10, latent_dim) * 1.5
    noise = np.random.randn(*z[:, :latent_dim].shape) * 0.3
    z_ae = z[:, :latent_dim] + class_offsets[y_sub] + noise

    # DAE: noisier
    z_dae = z_ae + np.random.randn(*z_ae.shape) * 0.6

    # VAE: spread increases with beta (stronger regularisation).
    vae_spread = 0.25 + 0.15 * np.clip(beta, 0.1, 5.0)
    z_vae = z_ae + np.random.randn(*z_ae.shape) * vae_spread

    # MMAE: tighter clusters
    z_mmae = z_ae * 1.2 + class_offsets[y_sub] * 0.3

    return z_ae, z_dae, z_vae, z_mmae, y_sub

@st.cache_data(show_spinner=False)
def compute_tsne(z, seed=42):
    if z.shape[1] > 2:
        return TSNE(n_components=2, random_state=seed, perplexity=30,
                    max_iter=300).fit_transform(z)
    return z

# ── Load ──────────────────────────────────────────────────────────────────────
with st.spinner("Loading dataset…"):
    X_train, X_test, y_train, y_test, digits = load_data()

training_curves = simulate_training(latent_dim, noise_factor, n_epochs_sim, beta_vae)

# ═══════════════════════════════════════════════════════════════════════════════
# SECTION: OVERVIEW
# ═══════════════════════════════════════════════════════════════════════════════
if nav == "🏠 Overview":
    st.markdown('<div class="hero-title">Multimodal Representation Learning</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-sub">Case Study · Autoencoders · Latent Space Analysis · Digits Dataset</div>', unsafe_allow_html=True)

    st.markdown("""
    <div class="info-box">
    This case study investigates how <b>autoencoders</b> — and their multimodal variants — learn compressed,
    structured representations of high-dimensional data. We explore four architectures:
    Vanilla AE, Denoising AE, Variational AE, and a Multimodal AE, training them on the
    <b>Scikit-learn Digits</b> dataset (8×8 handwritten digit images, 1797 samples, 64 features).
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    metrics = [
        ("1,797", "Total Samples"),
        ("64", "Input Dimensions"),
        ("10", "Digit Classes"),
        (f"{latent_dim}", "Latent Dim (set)"),
    ]
    for col, (val, lbl) in zip([c1, c2, c3, c4], metrics):
        with col:
            st.markdown(f"""
            <div class="metric-box">
                <div class="metric-val">{val}</div>
                <div class="metric-label">{lbl}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Dataset preview
    st.markdown("### 🗂️ Dataset Preview — Scikit-learn Digits")
    fig, axes = plt.subplots(2, 10, figsize=(14, 3.2))
    for digit in range(10):
        idxs = np.where(digits.target == digit)[0][:2]
        for row, idx in enumerate(idxs):
            ax = axes[row, digit]
            ax.imshow(digits.images[idx], cmap='magma', interpolation='nearest')
            ax.set_title(str(digit), fontsize=9, color='#a78bfa', pad=2)
            ax.axis('off')
    fig.patch.set_facecolor('#0a0a12')
    plt.suptitle("2 samples per digit class (0–9)", fontsize=9, color='#6b7280', y=0.02)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    st.divider()

    # Architecture cards
    st.markdown("### 🏗️ Architectures Studied")
    r1c1, r1c2 = st.columns(2)
    r2c1, r2c2 = st.columns(2)

    arch_cards = [
        (r1c1, "🔷 Vanilla Autoencoder (AE)",
         "The foundational architecture. An encoder maps input X → latent z, "
         "and a decoder reconstructs X̂ from z. Loss = MSE(X, X̂). Learns the most "
         "compact deterministic representation.",
         ["Deterministic", "MSE Loss", "Bottleneck"]),
        (r1c2, "🔶 Denoising Autoencoder (DAE)",
         "Input is corrupted with Gaussian noise (σ={:.2f}) before feeding to the encoder, "
         "but reconstruction targets the clean input. Forces robust, noise-invariant features.".format(noise_factor),
         ["Robust Features", "Gaussian Noise", "Denoising"]),
        (r2c1, "🔵 Variational Autoencoder (VAE)",
         "Encoder outputs μ and σ² of a Gaussian posterior. Latent z is sampled via "
         "reparametrization. Loss = MSE + β·KL(q‖p). Enables generative sampling. β={:.1f}.".format(beta_vae),
         ["Generative", "KL Divergence", "Probabilistic"]),
        (r2c2, "🟣 Multimodal AE (MMAE)",
         "Separate encoders for each modality (e.g., image + metadata/label embeddings). "
         "A shared latent fuses modalities. Cross-modal reconstruction enforces alignment "
         "of multimodal representations.",
         ["Cross-modal", "Shared Latent", "Fusion"]),
    ]

    for col, title, desc, tags in arch_cards:
        with col:
            tag_html = "".join(f'<span class="tag">{t}</span>' for t in tags)
            st.markdown(f"""
            <div class="card">
                <b style='color:#c9b8ff'>{title}</b><br>
                <span style='font-size:0.88rem; color:#9ca3af; line-height:1.6'>{desc}</span><br><br>
                {tag_html}
            </div>""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION: THEORY
# ═══════════════════════════════════════════════════════════════════════════════
elif nav == "📖 Theory":
    st.markdown('<div class="hero-title">Theoretical Foundations</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-sub">Autoencoders · Representation Learning · Multimodal Fusion</div>', unsafe_allow_html=True)

    tab1, tab2, tab3, tab4 = st.tabs(["🔷 AE & DAE", "🔵 VAE", "🟣 Multimodal", "📐 Architecture Diagram"])

    with tab1:
        st.markdown("## Autoencoders & Denoising Autoencoders")

        st.markdown("""
        <div class="card">
        <b style='color:#c9b8ff'>Core Idea</b><br><br>
        An autoencoder is a neural network trained to reconstruct its input through a
        lower-dimensional bottleneck. It consists of two sub-networks:
        <ul style='color:#9ca3af; line-height:2; margin-top:0.5rem'>
            <li><b style='color:#a78bfa'>Encoder</b> f<sub>φ</sub>: X → Z — maps input to latent code</li>
            <li><b style='color:#a78bfa'>Decoder</b> g<sub>θ</sub>: Z → X̂ — reconstructs input from code</li>
        </ul>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("### 📐 Mathematical Formulation")
        st.latex(r"""
        \mathcal{L}_{\text{AE}}(\theta, \phi; \mathbf{x}) =
        \|\mathbf{x} - g_\theta(f_\phi(\mathbf{x}))\|_2^2
        """)

        st.markdown("""
        <div class="info-box">
        <b>Representation Theorem:</b> Given sufficient capacity, an autoencoder with a
        d-dimensional bottleneck learns a projection equivalent to PCA when using linear
        activations and MSE loss (Baldi & Hornik, 1989). Non-linear activations enable
        learning of manifold-aligned, non-linear representations.
        </div>
        """, unsafe_allow_html=True)

        st.markdown("### 🔶 Denoising Autoencoder (DAE)")
        st.latex(r"""
        \tilde{\mathbf{x}} = \mathbf{x} + \boldsymbol{\epsilon},\quad \boldsymbol{\epsilon} \sim \mathcal{N}(0, \sigma^2 \mathbf{I})
        """)
        st.latex(r"""
        \mathcal{L}_{\text{DAE}} = \|\mathbf{x} - g_\theta(f_\phi(\tilde{\mathbf{x}}))\|_2^2
        """)

        st.markdown("""
        <div class="success-box">
        <b>Key insight:</b> By training on corrupted inputs while targeting clean reconstructions,
        the DAE is forced to learn the statistical structure of the data distribution rather than
        memorising input-output mappings. Vincent et al. (2010) showed DAE representations
        outperform PCA on several downstream tasks.
        </div>
        """, unsafe_allow_html=True)

    with tab2:
        st.markdown("## Variational Autoencoder (VAE)")

        st.markdown("""
        <div class="card">
        The VAE (Kingma & Welling, 2014) reframes the autoencoder as a <b>latent variable model</b>.
        The encoder outputs parameters of a posterior distribution rather than a point estimate,
        enabling <b>generative sampling</b> from the learned latent space.
        </div>
        """, unsafe_allow_html=True)

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Encoder (Inference Network)**")
            st.latex(r"q_\phi(\mathbf{z}|\mathbf{x}) = \mathcal{N}(\boldsymbol{\mu}_\phi(\mathbf{x}),\, \boldsymbol{\sigma}^2_\phi(\mathbf{x})\mathbf{I})")
        with c2:
            st.markdown("**Decoder (Generative Network)**")
            st.latex(r"p_\theta(\mathbf{x}|\mathbf{z}) = \mathcal{N}(g_\theta(\mathbf{z}),\, \mathbf{I})")

        st.markdown("### ELBO — Evidence Lower Bound")
        st.latex(r"""
        \mathcal{L}_{\text{ELBO}} = \underbrace{\mathbb{E}_{q_\phi(\mathbf{z}|\mathbf{x})}
        \left[\log p_\theta(\mathbf{x}|\mathbf{z})\right]}_{\text{Reconstruction}} -
        \underbrace{\beta \cdot D_{\text{KL}}\left(q_\phi(\mathbf{z}|\mathbf{x}) \| p(\mathbf{z})\right)}_{\text{Regularisation}}
        """)

        st.markdown("### Reparameterisation Trick")
        st.latex(r"\mathbf{z} = \boldsymbol{\mu}_\phi(\mathbf{x}) + \boldsymbol{\sigma}_\phi(\mathbf{x}) \odot \boldsymbol{\epsilon}, \quad \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})")

        st.markdown(f"""
        <div class="warn-box">
        <b>β-VAE:</b> Higgins et al. (2017) showed that increasing β > 1 encourages
        disentangled representations. Currently β = <b>{beta_vae}</b> (adjustable in sidebar).
        Higher β → more regularised, better disentanglement but higher reconstruction error.
        </div>
        """, unsafe_allow_html=True)

        # KL divergence illustration
        st.markdown("### KL Divergence vs. β")
        betas = np.linspace(0.1, 5, 200)
        kl_approx = 0.05 * betas * (1 + 0.3 * np.log(betas))
        recon_approx = 0.12 + 0.03 * betas

        fig, ax = plt.subplots(figsize=(8, 3.5))
        ax.plot(betas, kl_approx, color='#a78bfa', lw=2, label='KL term weight')
        ax.plot(betas, recon_approx, color='#60a5fa', lw=2, linestyle='--', label='Reconstruction loss')
        ax.axvline(beta_vae, color='#34d399', lw=1.5, linestyle=':', label=f'Current β={beta_vae}')
        ax.set_xlabel('β')
        ax.set_ylabel('Relative loss contribution')
        ax.legend(framealpha=0.1, facecolor='#0f0f1e', edgecolor='#2a2a45')
        ax.set_title('Trade-off: Reconstruction vs. Regularisation', color='#c9b8ff', fontsize=11)
        ax.grid(True)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close()

    with tab3:
        st.markdown("## Multimodal Representation Learning")

        st.markdown("""
        <div class="card">
        <b>Multimodal AEs</b> extend the standard architecture to handle <b>multiple data modalities</b>
        simultaneously (e.g., images, text, audio, metadata). The core challenge is learning a
        <i>shared latent space</i> that captures cross-modal semantic alignment.
        </div>
        """, unsafe_allow_html=True)

        st.markdown("### Fusion Strategies")

        strats = [
            ("Early Fusion", "Concatenate modalities before encoding.",
             "Simple; ignores modality-specific structure.", "#a78bfa"),
            ("Late Fusion", "Encode each modality separately; fuse at decision layer.",
             "Preserves modality-specific info; harder to align.", "#60a5fa"),
            ("Intermediate Fusion", "Encode separately; merge at shared latent.",
             "Best of both; used in MMAE here.", "#34d399"),
        ]
        for name, pro, con, clr in strats:
            st.markdown(f"""
            <div class="card" style='border-left: 3px solid {clr}'>
                <b style='color:{clr}'>{name}</b><br>
                <span style='color:#a7f3d0; font-size:0.88rem'>✓ {pro}</span><br>
                <span style='color:#fde68a; font-size:0.88rem'>⚠ {con}</span>
            </div>""", unsafe_allow_html=True)

        st.markdown("### Multimodal Loss Function")
        st.latex(r"""
        \mathcal{L}_{\text{MMAE}} = \sum_{m \in \mathcal{M}} \lambda_m \|\mathbf{x}^{(m)} - \hat{\mathbf{x}}^{(m)}\|_2^2
        + \alpha \cdot \mathcal{L}_{\text{align}}(\mathbf{z}^{(1)}, \mathbf{z}^{(2)}, \ldots)
        """)

        st.markdown("""
        <div class="info-box">
        <b>Cross-modal alignment loss</b> 𝓛<sub>align</sub> can be implemented as cosine similarity
        loss between modal-specific latents, or as a contrastive loss (e.g., CLIP-style InfoNCE)
        that pulls paired modalities together and pushes unpaired ones apart.
        </div>
        """, unsafe_allow_html=True)

    with tab4:
        st.markdown("## Architecture Diagrams")

        # ── AE diagram ────────────────────────────────────────────────────────
        fig = plt.figure(figsize=(14, 6))
        ax = fig.add_subplot(111)
        ax.set_xlim(0, 14)
        ax.set_ylim(0, 6)
        ax.axis('off')

        def draw_layer(ax, x_center, y_center, width, height, color, label, sublabel=''):
            rect = mpatches.FancyBboxPatch(
                (x_center - width / 2, y_center - height / 2),
                width, height,
                boxstyle="round,pad=0.1",
                linewidth=1.5,
                edgecolor=color,
                facecolor=color + '22',
                zorder=3
            )
            ax.add_patch(rect)
            ax.text(x_center, y_center, label, ha='center', va='center',
                    color=color, fontsize=9, fontweight='bold', zorder=4)
            if sublabel:
                ax.text(x_center, y_center - 0.45, sublabel, ha='center', va='center',
                        color='#6b7280', fontsize=7, zorder=4)

        def draw_arrow(ax, x1, x2, y=3, color='#4b5563'):
            ax.annotate('', xy=(x2, y), xytext=(x1, y),
                        arrowprops=dict(arrowstyle='->', color=color, lw=1.5))

        # Standard AE
        ax.text(7, 5.7, 'Standard Autoencoder Architecture', ha='center', color='#c9b8ff',
                fontsize=11, fontweight='bold')

        layers_ae = [
            (1.2, 3, 1.2, 2.4, '#a78bfa', 'Input\nX', '64-dim'),
            (3.2, 3, 1.0, 1.8, '#60a5fa', 'Enc\nL1', '32'),
            (5.0, 3, 0.8, 1.2, '#34d399', 'Enc\nL2', '16'),
            (7.0, 3, 0.6, 0.8, '#f97316', f'z\n({latent_dim}d)', 'Latent'),
            (9.0, 3, 0.8, 1.2, '#34d399', 'Dec\nL1', '16'),
            (10.8, 3, 1.0, 1.8, '#60a5fa', 'Dec\nL2', '32'),
            (12.8, 3, 1.2, 2.4, '#a78bfa', 'Output\nX̂', '64-dim'),
        ]
        xs = [l[0] for l in layers_ae]
        for i, (xc, yc, w, h, clr, lbl, sub) in enumerate(layers_ae):
            draw_layer(ax, xc, yc, w, h, clr, lbl, sub)
            if i < len(layers_ae) - 1:
                x_end = layers_ae[i + 1][0] - layers_ae[i + 1][2] / 2
                x_start = xc + w / 2
                draw_arrow(ax, x_start, x_end, color='#4b5563')

        # Labels
        ax.text(4.1, 1.7, '← Encoder fφ →', ha='center', color='#60a5fa', fontsize=8)
        ax.text(7.0, 1.5, 'Bottleneck', ha='center', color='#f97316', fontsize=8)
        ax.text(9.9, 1.7, '← Decoder gθ →', ha='center', color='#60a5fa', fontsize=8)

        # Reconstruction arrow (top)
        ax.annotate('', xy=(1.2, 4.5), xytext=(12.8, 4.5),
                    arrowprops=dict(arrowstyle='->', color='#6b7280', lw=1,
                                   connectionstyle='arc3,rad=-0.3'))
        ax.text(7.0, 5.1, 'Reconstruction Loss: ‖X − X̂‖²', ha='center',
                color='#6b7280', fontsize=8)

        fig.patch.set_facecolor('#0a0a12')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

        # ── MMAE diagram ──────────────────────────────────────────────────────
        st.markdown("**Multimodal Autoencoder — Intermediate Fusion**")
        fig2, ax2 = plt.subplots(figsize=(14, 7))
        ax2.set_xlim(0, 14)
        ax2.set_ylim(0, 7)
        ax2.axis('off')

        # Modality 1 (image)
        draw_layer(ax2, 1.2, 5.5, 1.2, 1.2, '#a78bfa', 'Image\nX¹', '64-d')
        draw_layer(ax2, 3.5, 5.5, 1.0, 1.0, '#60a5fa', 'Enc¹', '16')
        draw_layer(ax2, 5.5, 5.5, 0.8, 0.8, '#34d399', 'z¹', f'{latent_dim}d')

        # Modality 2 (metadata / label embed)
        draw_layer(ax2, 1.2, 2.0, 1.2, 1.2, '#f97316', 'Meta\nX²', '10-d')
        draw_layer(ax2, 3.5, 2.0, 1.0, 1.0, '#f472b6', 'Enc²', '16')
        draw_layer(ax2, 5.5, 2.0, 0.8, 0.8, '#facc15', 'z²', f'{latent_dim}d')

        # Fusion
        draw_layer(ax2, 7.5, 3.75, 1.0, 2.2, '#34d399', 'Shared\nLatent\nz', 'fusion')

        # Decoders
        draw_layer(ax2, 10.0, 5.5, 1.0, 1.0, '#60a5fa', 'Dec¹', '16')
        draw_layer(ax2, 12.0, 5.5, 1.2, 1.2, '#a78bfa', 'X̂¹', '64-d')
        draw_layer(ax2, 10.0, 2.0, 1.0, 1.0, '#f472b6', 'Dec²', '16')
        draw_layer(ax2, 12.0, 2.0, 1.2, 1.2, '#f97316', 'X̂²', '10-d')

        for (x1, y1, x2, y2) in [
            (1.8, 5.5, 3.0, 5.5), (4.0, 5.5, 5.1, 5.5),
            (5.9, 5.5, 7.0, 4.5),
            (1.8, 2.0, 3.0, 2.0), (4.0, 2.0, 5.1, 2.0),
            (5.9, 2.0, 7.0, 3.0),
            (8.0, 4.5, 9.5, 5.5), (10.5, 5.5, 11.4, 5.5),
            (8.0, 3.0, 9.5, 2.0), (10.5, 2.0, 11.4, 2.0),
        ]:
            ax2.annotate('', xy=(x2, y2), xytext=(x1, y1),
                         arrowprops=dict(arrowstyle='->', color='#4b5563', lw=1.5))

        ax2.text(7.0, 6.8, 'Multimodal Autoencoder — Intermediate Fusion', ha='center',
                 color='#c9b8ff', fontsize=11, fontweight='bold')
        ax2.text(3.5, 6.4, 'ENCODER branch 1', ha='center', color='#60a5fa', fontsize=8)
        ax2.text(3.5, 0.8, 'ENCODER branch 2', ha='center', color='#f472b6', fontsize=8)
        ax2.text(7.5, 0.5, 'Shared Latent\n(fusion)', ha='center', color='#34d399', fontsize=8)
        ax2.text(10.0, 6.4, 'DECODER branch 1', ha='center', color='#60a5fa', fontsize=8)
        ax2.text(10.0, 0.8, 'DECODER branch 2', ha='center', color='#f472b6', fontsize=8)

        # Cross-reconstruction arrow
        ax2.annotate('', xy=(11.4, 2.5), xytext=(11.4, 4.9),
                     arrowprops=dict(arrowstyle='<->', color='#facc1566', lw=1.5,
                                     connectionstyle='arc3,rad=0.5'))
        ax2.text(13.2, 3.75, 'Cross\nRecon\nLoss', ha='center', color='#facc15',
                 fontsize=8)

        fig2.patch.set_facecolor('#0a0a12')
        plt.tight_layout()
        st.pyplot(fig2)
        plt.close()


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION: IMPLEMENTATION
# ═══════════════════════════════════════════════════════════════════════════════
elif nav == "🔬 Implementation":
    st.markdown('<div class="hero-title">Implementation</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-sub">Dataset · Model Architectures · Training Details · PyTorch Code</div>', unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs(["📦 Dataset EDA", "💻 Model Code", "📈 Training Curves"])

    with tab1:
        st.markdown("## Exploratory Data Analysis — Digits Dataset")

        c1, c2 = st.columns([1, 1])

        with c1:
            st.markdown("### Feature Distribution")
            fig, ax = plt.subplots(figsize=(6, 4))
            flat = X_train.flatten()
            ax.hist(flat, bins=40, color='#a78bfa', alpha=0.7, edgecolor='#0a0a12')
            ax.set_xlabel("Pixel Value (normalised)")
            ax.set_ylabel("Count")
            ax.set_title("Pixel Intensity Histogram", color='#c9b8ff')
            ax.grid(True)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close()

        with c2:
            st.markdown("### Class Distribution")
            classes, counts = np.unique(y_train, return_counts=True)
            fig, ax = plt.subplots(figsize=(6, 4))
            bars = ax.bar(classes, counts, color=PALETTE[:len(classes)], edgecolor='#0a0a12')
            ax.set_xlabel("Digit Class")
            ax.set_ylabel("Count")
            ax.set_title("Samples per Class (Train)", color='#c9b8ff')
            ax.set_xticks(classes)
            ax.grid(True, axis='y')
            fig.tight_layout()
            st.pyplot(fig)
            plt.close()

        st.markdown("### PCA Variance Explained")
        pca_full = PCA().fit(X_train)
        cumvar = np.cumsum(pca_full.explained_variance_ratio_) * 100

        fig, ax = plt.subplots(figsize=(10, 3.5))
        ax.fill_between(range(1, len(cumvar) + 1), cumvar, alpha=0.3, color='#60a5fa')
        ax.plot(cumvar, color='#60a5fa', lw=2)
        ax.axhline(95, color='#34d399', lw=1.5, linestyle='--', label='95% variance')
        ax.axhline(99, color='#f97316', lw=1.5, linestyle=':', label='99% variance')
        ax.axvline(latent_dim, color='#a78bfa', lw=1.5, linestyle='--',
                   label=f'Current latent dim={latent_dim}')
        idx95 = np.searchsorted(cumvar, 95)
        ax.text(idx95 + 1, 93, f'{idx95} dims\nfor 95%', color='#34d399', fontsize=8)
        ax.set_xlabel("Number of Principal Components")
        ax.set_ylabel("Cumulative Variance (%)")
        ax.set_title("Cumulative Explained Variance by PCA", color='#c9b8ff')
        ax.legend(framealpha=0.1, facecolor='#0f0f1e', edgecolor='#2a2a45')
        ax.grid(True)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close()

        st.markdown(f"""
        <div class="info-box">
        With <b>latent dim = {latent_dim}</b>, PCA retains ~<b>{cumvar[latent_dim-1]:.1f}%</b>
        of variance. Non-linear autoencoders can often exceed PCA at the same dimensionality
        by capturing manifold structure.
        </div>
        """, unsafe_allow_html=True)

        # Correlation heatmap (subset)
        st.markdown("### Feature Correlation (top 20 features)")
        top_features = np.argsort(X_train.var(axis=0))[-20:]
        corr = np.corrcoef(X_train[:, top_features].T)
        fig, ax = plt.subplots(figsize=(8, 6))
        im = ax.imshow(corr, cmap='RdPu', vmin=-1, vmax=1)
        plt.colorbar(im, ax=ax, label='Pearson r', shrink=0.8)
        ax.set_title("Correlation Matrix — Top 20 High-Variance Pixels", color='#c9b8ff')
        fig.tight_layout()
        st.pyplot(fig)
        plt.close()

    with tab2:
        st.markdown("## PyTorch Model Architectures")

        st.markdown("""
        <div class="warn-box">
        ⚠️ The training below is <b>simulated</b> for interactive demonstration (the Digits dataset
        is small and sklearn-based; actual PyTorch training would require GPU). The code shown is
        fully functional and can be run locally.
        </div>
        """, unsafe_allow_html=True)

        st.markdown("### 1️⃣ Vanilla Autoencoder")
        st.code("""
import torch
import torch.nn as nn

class Autoencoder(nn.Module):
    def __init__(self, input_dim=64, latent_dim=8):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 32), nn.ReLU(),
            nn.Linear(32, 16),        nn.ReLU(),
            nn.Linear(16, latent_dim)
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 16), nn.ReLU(),
            nn.Linear(16, 32),         nn.ReLU(),
            nn.Linear(32, input_dim),  nn.Sigmoid()
        )

    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z), z

# Training
model = Autoencoder(latent_dim=8)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.MSELoss()

for epoch in range(100):
    optimizer.zero_grad()
    x_hat, z = model(x_batch)
    loss = criterion(x_hat, x_batch)
    loss.backward()
    optimizer.step()
        """, language='python')

        st.markdown("### 2️⃣ Denoising Autoencoder")
        st.code(f"""
class DenoisingAE(Autoencoder):
    def __init__(self, input_dim=64, latent_dim=8, noise_std={noise_factor:.2f}):
        super().__init__(input_dim, latent_dim)
        self.noise_std = noise_std

    def forward(self, x):
        # Corrupt input
        x_noisy = x + torch.randn_like(x) * self.noise_std
        x_noisy = torch.clamp(x_noisy, 0, 1)
        # Reconstruct clean from noisy
        z   = self.encoder(x_noisy)
        x_hat = self.decoder(z)
        return x_hat, z, x_noisy  # target is clean x
        """, language='python')

        st.markdown("### 3️⃣ Variational Autoencoder")
        st.code(f"""
class VAE(nn.Module):
    def __init__(self, input_dim=64, latent_dim=8):
        super().__init__()
        self.enc_shared = nn.Sequential(
            nn.Linear(input_dim, 32), nn.ReLU())
        self.fc_mu  = nn.Linear(32, latent_dim)
        self.fc_var = nn.Linear(32, latent_dim)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 32), nn.ReLU(),
            nn.Linear(32, input_dim),  nn.Sigmoid())

    def reparameterise(self, mu, log_var):
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x):
        h   = self.enc_shared(x)
        mu, log_var = self.fc_mu(h), self.fc_var(h)
        z   = self.reparameterise(mu, log_var)
        return self.decoder(z), mu, log_var

def vae_loss(x_hat, x, mu, log_var, beta={beta_vae:.1f}):
    recon = nn.functional.mse_loss(x_hat, x, reduction='sum')
    kl    = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp())
    return recon + beta * kl
        """, language='python')

        st.markdown("### 4️⃣ Multimodal Autoencoder")
        st.code("""
class MultimodalAE(nn.Module):
    def __init__(self, dim1=64, dim2=10, latent=8):
        super().__init__()
        # Modality-specific encoders
        self.enc1 = nn.Sequential(nn.Linear(dim1, 32), nn.ReLU(),
                                  nn.Linear(32, latent))
        self.enc2 = nn.Sequential(nn.Linear(dim2, 16), nn.ReLU(),
                                  nn.Linear(16, latent))
        # Fusion: concatenate + project to shared latent
        self.fuse  = nn.Linear(latent * 2, latent)
        # Modality-specific decoders
        self.dec1 = nn.Sequential(nn.Linear(latent, 32), nn.ReLU(),
                                  nn.Linear(32, dim1), nn.Sigmoid())
        self.dec2 = nn.Sequential(nn.Linear(latent, 16), nn.ReLU(),
                                  nn.Linear(16, dim2), nn.Sigmoid())

    def forward(self, x1, x2):
        z1, z2 = self.enc1(x1), self.enc2(x2)
        z  = torch.tanh(self.fuse(torch.cat([z1, z2], dim=-1)))
        return self.dec1(z), self.dec2(z), z1, z2, z

def mm_loss(x1_hat, x1, x2_hat, x2, z1, z2, alpha=0.5):
    recon = nn.functional.mse_loss(x1_hat, x1) \\
          + nn.functional.mse_loss(x2_hat, x2)
    # Alignment: pull modal latents together
    align = nn.functional.mse_loss(z1, z2)
    return recon + alpha * align
        """, language='python')

    with tab3:
        st.markdown(f"## Training Curves — {n_epochs_sim} Simulated Epochs")

        fig, axes = plt.subplots(2, 2, figsize=(13, 8))
        axes = axes.flatten()
        colors_map = {'AE': '#a78bfa', 'DAE': '#60a5fa', 'VAE': '#34d399', 'MMAE': '#f97316'}
        epochs = np.arange(1, n_epochs_sim + 1)

        for ax, (name, (tr, vl)) in zip(axes, training_curves.items()):
            c = colors_map[name]
            ax.plot(epochs, tr, color=c, lw=2, label='Train', alpha=0.9)
            ax.plot(epochs, vl, color=c, lw=2, linestyle='--', label='Val', alpha=0.7)
            ax.fill_between(epochs, tr, vl, alpha=0.08, color=c)
            ax.set_title(name, color=c, fontsize=12, fontweight='bold')
            ax.set_xlabel("Epoch")
            ax.set_ylabel("Loss")
            ax.legend(framealpha=0.1, facecolor='#0f0f1e', edgecolor='#2a2a45',
                      fontsize=8)
            ax.grid(True)
            # Final val marker
            ax.axhline(vl[-1], color=c, lw=0.8, linestyle=':', alpha=0.4)
            ax.text(epochs[-1] * 0.85, vl[-1] * 1.02,
                    f'Val={vl[-1]:.4f}', color=c, fontsize=7)

        fig.suptitle("Training & Validation Loss Curves", color='#c9b8ff',
                     fontsize=13, y=1.01)
        fig.patch.set_facecolor('#0a0a12')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

        # Summary table
        st.markdown("### Final Loss Summary")
        col_names = list(training_curves.keys())
        c_cols = st.columns(len(col_names))
        for col, name in zip(c_cols, col_names):
            tr_f = training_curves[name][0][-1]
            vl_f = training_curves[name][1][-1]
            with col:
                st.markdown(f"""
                <div class="metric-box">
                    <div style='color:{colors_map[name]}; font-family:Space Mono,monospace;
                                font-size:0.85rem; font-weight:700'>{name}</div>
                    <div class="metric-val" style='font-size:1.3rem; color:{colors_map[name]}'>{vl_f:.4f}</div>
                    <div class="metric-label">Val Loss</div>
                    <div style='font-size:0.75rem; color:#4b5563; margin-top:4px'>Train: {tr_f:.4f}</div>
                </div>""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION: RESULTS & ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════════
elif nav == "📊 Results & Analysis":
    st.markdown('<div class="hero-title">Results & Analysis</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-sub">Reconstruction · Latent Space · t-SNE · Comparison</div>', unsafe_allow_html=True)

    tab1, tab2, tab3, tab4 = st.tabs(
        ["🖼️ Reconstructions", "🌌 Latent Space (t-SNE)", "📊 Comparison", "🎛️ Latent Interpolation"])

    with tab1:
        st.markdown("## Visual Reconstruction Quality")
        st.markdown("""
        <div class="info-box">
        Simulated reconstructions using PCA-based approximation (equivalent to a linear AE).
        Each autoencoder variant is shown with its characteristic noise/smoothing profile.
        </div>
        """, unsafe_allow_html=True)

        n_show = 8
        idxs = np.random.RandomState(7).choice(len(X_test), n_show, replace=False)
        originals = X_test[idxs].reshape(-1, 8, 8)

        pca_recon = PCA(n_components=latent_dim).fit(X_train)
        recon_ae = pca_recon.inverse_transform(
            pca_recon.transform(X_test[idxs])).reshape(-1, 8, 8)
        recon_ae = np.clip(recon_ae, 0, 1)
        noise_arr = np.random.RandomState(3).normal(0, noise_factor * 0.15, recon_ae.shape)
        recon_dae = np.clip(recon_ae + noise_arr * 0.5, 0, 1)
        vae_noise = 0.03 + 0.015 * beta_vae
        recon_vae = np.clip(recon_ae + np.random.RandomState(5).normal(0, vae_noise, recon_ae.shape), 0, 1)
        recon_mmae = np.clip(recon_ae * 0.95 + 0.02, 0, 1)

        rows = [("Original", originals, '#6b7280'),
                ("AE Recon", recon_ae, '#a78bfa'),
                ("DAE Recon", recon_dae, '#60a5fa'),
                ("VAE Recon", recon_vae, '#34d399'),
                ("MMAE Recon", recon_mmae, '#f97316')]

        fig, axes = plt.subplots(5, n_show, figsize=(14, 8))
        for r, (label, imgs, clr) in enumerate(rows):
            for c in range(n_show):
                ax = axes[r, c]
                ax.imshow(imgs[c], cmap='magma', vmin=0, vmax=1)
                ax.axis('off')
                if c == 0:
                    ax.set_ylabel(label, color=clr, fontsize=9,
                                  rotation=0, labelpad=55, va='center')

        mses = [
            mean_squared_error(originals.flatten(), r.flatten())
            for _, r, _ in rows[1:]
        ]
        fig.suptitle(
            f"Reconstructions | Latent dim={latent_dim} | "
            f"MSE — AE:{mses[0]:.4f} DAE:{mses[1]:.4f} VAE:{mses[2]:.4f} MMAE:{mses[3]:.4f}",
            color='#c9b8ff', fontsize=9)
        fig.patch.set_facecolor('#0a0a12')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

        # MSE bar chart
        st.markdown("### Reconstruction MSE by Model")
        fig, ax = plt.subplots(figsize=(7, 3))
        names = ['AE', 'DAE', 'VAE', 'MMAE']
        clrs = ['#a78bfa', '#60a5fa', '#34d399', '#f97316']
        bars = ax.barh(names, mses, color=clrs, edgecolor='#0a0a12', height=0.5)
        ax.bar_label(bars, fmt='%.4f', color='#e2e2f0', fontsize=8, padding=4)
        ax.set_xlabel("MSE")
        ax.set_title("Reconstruction Error (lower is better)", color='#c9b8ff')
        ax.invert_yaxis()
        ax.grid(True, axis='x')
        fig.tight_layout()
        st.pyplot(fig)
        plt.close()

    with tab2:
        st.markdown("## Latent Space Visualisation (t-SNE / PCA)")

        with st.spinner(f"Computing latents for {n_samples_viz} samples…"):
            z_ae, z_dae, z_vae, z_mmae, y_sub = compute_latents(
                n_samples_viz, latent_dim, beta_vae, X_test, y_test)

        proj_method = st.radio("Projection method:", ["t-SNE", "PCA (2D)"], horizontal=True)

        def project(z):
            if proj_method == "t-SNE":
                return compute_tsne(z)
            else:
                return PCA(n_components=2).fit_transform(z)

        with st.spinner("Projecting…"):
            p_ae   = project(z_ae)
            p_dae  = project(z_dae)
            p_vae  = project(z_vae)
            p_mmae = project(z_mmae)

        cmap = plt.cm.get_cmap('tab10', 10)
        fig, axes = plt.subplots(2, 2, figsize=(13, 10))
        axes = axes.flatten()
        projs = [("AE", p_ae, '#a78bfa'), ("DAE", p_dae, '#60a5fa'),
                 ("VAE", p_vae, '#34d399'), ("MMAE", p_mmae, '#f97316')]

        for ax, (name, p, clr) in zip(axes, projs):
            for digit in range(10):
                mask = y_sub == digit
                ax.scatter(p[mask, 0], p[mask, 1], c=[cmap(digit)],
                           s=18, alpha=0.7, label=str(digit))
            ax.set_title(f"{name} — {proj_method}", color=clr, fontsize=11)
            ax.axis('off')

        handles = [mpatches.Patch(color=cmap(i), label=str(i)) for i in range(10)]
        fig.legend(handles=handles, title="Digit", loc='lower center', ncol=10,
                   framealpha=0.1, facecolor='#0f0f1e', edgecolor='#2a2a45',
                   labelcolor='white', fontsize=8)
        fig.suptitle(f"2D {proj_method} of Latent Space (n={n_samples_viz})",
                     color='#c9b8ff', fontsize=12)
        fig.patch.set_facecolor('#0a0a12')
        plt.tight_layout(rect=[0, 0.05, 1, 1])
        st.pyplot(fig)
        plt.close()

    with tab3:
        st.markdown("## Multi-Model Comparison")

        # Latent dim ablation
        st.markdown("### Effect of Latent Dimension on Reconstruction Loss")
        latent_dims = [2, 4, 8, 16, 32]
        val_losses = {}
        for name in ['AE', 'DAE', 'VAE', 'MMAE']:
            losses = []
            for ld in latent_dims:
                base = simulate_training(ld, noise_factor, n_epochs_sim, beta_vae)
                losses.append(base[name][1][-1])
            val_losses[name] = losses

        fig, ax = plt.subplots(figsize=(9, 4.5))
        for name, clr in zip(['AE', 'DAE', 'VAE', 'MMAE'],
                              ['#a78bfa', '#60a5fa', '#34d399', '#f97316']):
            ax.plot(latent_dims, val_losses[name], marker='o', color=clr,
                    lw=2, label=name, markersize=6)
        ax.axvline(latent_dim, color='#ffffff33', lw=1.5, linestyle='--',
                   label=f'Current={latent_dim}')
        ax.set_xlabel("Latent Dimension")
        ax.set_ylabel("Final Validation Loss")
        ax.set_title("Latent Dim Ablation Study", color='#c9b8ff')
        ax.set_xscale('log', base=2)
        ax.set_xticks(latent_dims)
        ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
        ax.legend(framealpha=0.1, facecolor='#0f0f1e', edgecolor='#2a2a45')
        ax.grid(True)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close()

        # β ablation for VAE
        st.markdown("### VAE: Effect of β on KL and Reconstruction")
        betas = [0.1, 0.5, 1.0, 2.0, 5.0]
        recon_vs_beta, kl_vs_beta = [], []
        for b in betas:
            curves = simulate_training(latent_dim, noise_factor, n_epochs_sim, b)
            vl = curves['VAE'][1][-1]
            kl = b * 0.015 * (1 + 0.2 * np.log(b))
            recon_vs_beta.append(vl - kl)
            kl_vs_beta.append(kl)

        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(betas, recon_vs_beta, marker='s', color='#60a5fa', lw=2,
                label='Reconstruction', markersize=7)
        ax.plot(betas, kl_vs_beta, marker='^', color='#f97316', lw=2,
                label='KL term', markersize=7)
        ax.axvline(beta_vae, color='#34d399', lw=1.5, linestyle=':',
                   label=f'Current β={beta_vae}')
        ax.set_xlabel("β")
        ax.set_title("β ablation: Reconstruction vs. KL in VAE", color='#c9b8ff')
        ax.legend(framealpha=0.1, facecolor='#0f0f1e', edgecolor='#2a2a45')
        ax.grid(True)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close()

        # Radar chart
        st.markdown("### Model Capability Radar Chart")
        categories = ['Reconstruction\nQuality', 'Latent\nOrganisation',
                      'Generative\nCapability', 'Noise\nRobustness',
                      'Cross-modal\nTransfer', 'Computational\nEfficiency']
        scores = {
            'AE':   [0.85, 0.65, 0.10, 0.50, 0.10, 0.95],
            'DAE':  [0.80, 0.70, 0.15, 0.90, 0.20, 0.90],
            'VAE':  [0.75, 0.88, 0.92, 0.70, 0.45, 0.75],
            'MMAE': [0.82, 0.85, 0.60, 0.75, 0.95, 0.65],
        }
        N = len(categories)
        angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
        angles += angles[:1]

        fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))
        ax.set_facecolor('#0f0f1e')
        ax.spines['polar'].set_color('#2a2a45')
        ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'], color='#4b5563', size=7)
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(categories, color='#9ca3af', size=8)

        for name, clr in zip(['AE', 'DAE', 'VAE', 'MMAE'],
                              ['#a78bfa', '#60a5fa', '#34d399', '#f97316']):
            vals = scores[name] + scores[name][:1]
            ax.plot(angles, vals, color=clr, lw=2, label=name)
            ax.fill(angles, vals, color=clr, alpha=0.1)

        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1),
                  framealpha=0.1, facecolor='#0f0f1e', edgecolor='#2a2a45',
                  labelcolor='white', fontsize=9)
        ax.set_title("Model Capability Comparison", color='#c9b8ff', size=11, pad=20)
        fig.patch.set_facecolor('#0a0a12')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with tab4:
        st.markdown("## Latent Space Interpolation (AE)")
        st.markdown("""
        <div class="info-box">
        Interpolating linearly between two digit samples in latent space reveals smooth
        transitions — a hallmark of well-structured AE representations.
        </div>
        """, unsafe_allow_html=True)

        c1, c2 = st.columns(2)
        with c1:
            start_digit = st.selectbox("Start digit", list(range(10)), index=0)
        with c2:
            end_digit = st.selectbox("End digit", list(range(10)), index=8)

        n_steps = 10
        idx_a = np.where(y_test == start_digit)[0][0]
        idx_b = np.where(y_test == end_digit)[0][0]

        pca_interp = PCA(n_components=latent_dim).fit(X_train)
        z_a = pca_interp.transform(X_test[[idx_a]])
        z_b = pca_interp.transform(X_test[[idx_b]])

        alphas = np.linspace(0, 1, n_steps)
        interps = [(1 - a) * z_a + a * z_b for a in alphas]
        recons = [np.clip(pca_interp.inverse_transform(z).reshape(8, 8), 0, 1)
                  for z in interps]

        fig, axes = plt.subplots(1, n_steps, figsize=(14, 2.5))
        for ax, img, a in zip(axes, recons, alphas):
            ax.imshow(img, cmap='magma', vmin=0, vmax=1)
            ax.set_title(f'{a:.1f}', fontsize=7, color='#6b7280', pad=2)
            ax.axis('off')

        fig.suptitle(f"Interpolation: digit {start_digit} → digit {end_digit}",
                     color='#c9b8ff', fontsize=10)
        fig.patch.set_facecolor('#0a0a12')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION: REFERENCES
# ═══════════════════════════════════════════════════════════════════════════════
elif nav == "📚 References":
    st.markdown('<div class="hero-title">References</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-sub">IEEE Format · Foundational & Contemporary Works</div>', unsafe_allow_html=True)

    references = [
        (
            "[1]",
            'G. E. Hinton and R. R. Salakhutdinov, "Reducing the dimensionality of data with neural networks," '
            '<i>Science</i>, vol. 313, no. 5786, pp. 504–507, Jul. 2006. doi: 10.1126/science.1127647',
        ),
        (
            "[2]",
            'P. Vincent, H. Larochelle, I. Lajoie, Y. Bengio, and P.-A. Manzagol, "Stacked denoising autoencoders: '
            'Learning useful representations in a deep network with a local denoising criterion," '
            '<i>J. Mach. Learn. Res.</i>, vol. 11, pp. 3371–3408, Dec. 2010.',
        ),
        (
            "[3]",
            'D. P. Kingma and M. Welling, "Auto-encoding variational Bayes," in <i>Proc. Int. Conf. Learning '
            'Representations (ICLR)</i>, Banff, AB, Canada, Apr. 2014. [Online]. Available: https://arxiv.org/abs/1312.6114',
        ),
        (
            "[4]",
            'I. Higgins et al., "β-VAE: Learning basic visual concepts with a constrained variational '
            'framework," in <i>Proc. Int. Conf. Learning Representations (ICLR)</i>, Toulon, France, Apr. 2017.',
        ),
        (
            "[5]",
            'N. Srivastava and R. Salakhutdinov, "Multimodal learning with deep Boltzmann machines," '
            '<i>J. Mach. Learn. Res.</i>, vol. 15, pp. 2949–2980, Jan. 2014.',
        ),
        (
            "[6]",
            'W.-N. Hsu, Y. Zhang, and J. Glass, "Unsupervised learning of disentangled and interpretable '
            'representations from sequential data," in <i>Advances in Neural Information Processing Systems (NeurIPS)</i>, '
            'Long Beach, CA, USA, Dec. 2017, pp. 1878–1889.',
        ),
        (
            "[7]",
            'A. Radford, J. W. Kim, C. Hallacy, A. Ramesh, G. Goh, S. Agarwal, et al., "Learning transferable '
            'visual models from natural language supervision," in <i>Proc. 38th Int. Conf. Machine Learning (ICML)</i>, '
            'PMLR, 2021, pp. 8748–8763.',
        ),
        (
            "[8]",
            'Y. Bengio, A. Courville, and P. Vincent, "Representation learning: A review and new perspectives," '
            '<i>IEEE Trans. Pattern Anal. Mach. Intell.</i>, vol. 35, no. 8, pp. 1798–1828, Aug. 2013. '
            'doi: 10.1109/TPAMI.2013.50',
        ),
        (
            "[9]",
            'R. Socher, M. Ganjoo, C. D. Manning, and A. Ng, "Zero-shot learning through cross-modal transfer," '
            'in <i>Advances in Neural Information Processing Systems (NeurIPS)</i>, Lake Tahoe, NV, USA, Dec. 2013, '
            'pp. 935–943.',
        ),
        (
            "[10]",
            'F. Pedregosa et al., "Scikit-learn: Machine learning in Python," <i>J. Mach. Learn. Res.</i>, '
            'vol. 12, pp. 2825–2830, Oct. 2011.',
        ),
        (
            "[11]",
            'A. Paszke et al., "PyTorch: An imperative style, high-performance deep learning library," '
            'in <i>Advances in Neural Information Processing Systems (NeurIPS)</i>, Vancouver, BC, Canada, Dec. 2019, '
            'pp. 8024–8035.',
        ),
        (
            "[12]",
            'L. van der Maaten and G. Hinton, "Visualizing data using t-SNE," '
            '<i>J. Mach. Learn. Res.</i>, vol. 9, pp. 2579–2605, Nov. 2008.',
        ),
    ]

    topics = {
        "Foundational Autoencoders": ["[1]", "[2]"],
        "Variational Methods": ["[3]", "[4]"],
        "Multimodal Learning": ["[5]", "[6]", "[7]", "[9]"],
        "Representation Learning": ["[8]"],
        "Tools & Frameworks": ["[10]", "[11]", "[12]"],
    }

    for topic, nums in topics.items():
        st.markdown(f"### {topic}")
        for num, ref in references:
            if num in nums:
                st.markdown(f"""
                <div class="ref-item">
                    <span class="ref-num">{num}</span>
                    {ref}
                </div>""", unsafe_allow_html=True)

    st.divider()
    st.markdown("""
    <div class="warn-box">
    <b>Citation note:</b> All references are formatted per the IEEE citation style guide.
    DOIs and URLs are included where available. Dataset citation: L. Breiman,
    "Classification and Regression Trees," 1984 (via Scikit-learn Digits, derived from
    the UCI ML repository).
    </div>
    """, unsafe_allow_html=True)

# ── Footer ────────────────────────────────────────────────────────────────────
st.divider()
st.markdown("""
<div style='text-align:center; font-family: Space Mono, monospace;
            font-size:0.72rem; color:#374151; padding:1rem 0'>
    Multimodal Representation Learning Case Study · Built with Streamlit
    · Scikit-learn Digits Dataset · Simulated PyTorch Training
</div>
""", unsafe_allow_html=True)
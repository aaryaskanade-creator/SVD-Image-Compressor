
import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import io

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="SVD Studio | Image Compression Lab",
    page_icon="🔬",
    layout="wide"
)

# --------------------------------------------------
# CUSTOM DESIGN
# --------------------------------------------------

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #0B1120;
    color: #E5E7EB;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1450px;
}

.hero {
    background: linear-gradient(120deg, #172554, #312E81, #1E1B4B);
    padding: 35px;
    border-radius: 18px;
    border: 1px solid #3730A3;
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    font-size: 40px;
    font-weight: 800;
    margin-bottom: 5px;
}

.hero p {
    color: #C7D2FE;
    font-size: 16px;
}

.section-title {
    font-size: 23px;
    font-weight: 700;
    color: #F9FAFB;
    margin-top: 15px;
}

.info-card {
    background: #172033;
    border: 1px solid #263449;
    border-radius: 13px;
    padding: 18px;
    margin-bottom: 12px;
}

.formula {
    background: #172554;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #3730A3;
    text-align: center;
    color: #BFDBFE;
    font-size: 20px;
    margin: 12px 0;
}

div[data-testid="stMetric"] {
    background: #172033;
    padding: 15px;
    border-radius: 12px;
    border: 1px solid #263449;
}

.stButton button {
    border-radius: 9px;
    font-weight: 600;
}

footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# SVD ENGINE
# --------------------------------------------------

@st.cache_data(show_spinner="Calculating SVD for RGB channels...")
def calculate_svd(image_array):

    decompositions = []

    for channel in range(3):

        U, S, VT = np.linalg.svd(
            image_array[:, :, channel],
            full_matrices=False
        )

        decompositions.append((U, S, VT))

    return decompositions


def reconstruct_channel(U, S, VT, k):

    return U[:, :k] @ np.diag(S[:k]) @ VT[:k, :]


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.markdown("""
<div class="hero">

<h1>🔬 SVD STUDIO</h1>

<p>IMAGE COMPRESSION & MATHEMATICAL EXPLORATION LAB</p>

<h3 style="color:white;">
See the mathematics behind every pixel.
</h3>

<p>
Explore Singular Value Decomposition, control image rank,
and understand the mathematics of low-rank approximation.
</p>

</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# IMAGE UPLOAD
# --------------------------------------------------

st.markdown('<div class="section-title">01 / Image Workspace</div>',
            unsafe_allow_html=True)

uploaded_file = st.file_uploader(
    "Upload a photograph to begin",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is None:

    st.info("Upload an image to activate the compression laboratory.")

    st.markdown("""
    <div class="info-card">
    <h3>How this laboratory works</h3>
    <p>1. Convert your RGB image into three matrices.</p>
    <p>2. Apply SVD independently to each channel.</p>
    <p>3. Retain the largest k singular values.</p>
    <p>4. Reconstruct the image and study the difference.</p>
    </div>
    """, unsafe_allow_html=True)

    st.stop()


# --------------------------------------------------
# PROCESS IMAGE
# --------------------------------------------------

image = Image.open(uploaded_file).convert("RGB")

image.thumbnail((500, 500))

original = np.array(image, dtype=float)

height, width, channels = original.shape

decompositions = calculate_svd(original)

max_rank = min(height, width)


# --------------------------------------------------
# RANK CONTROLS
# --------------------------------------------------

st.markdown('<div class="section-title">02 / Compression Controls</div>',
            unsafe_allow_html=True)

control_col, detail_col = st.columns([2, 1])

with control_col:

    k = st.slider(
        "Choose the retained rank (k)",
        min_value=1,
        max_value=max_rank,
        value=min(50, max_rank),
        step=1
    )

    st.caption(
        "Move the slider to see the reconstruction and calculations update."
    )

with detail_col:

    st.metric("Available maximum rank", max_rank)
    st.metric("Selected rank", k)


# --------------------------------------------------
# RECONSTRUCT RGB IMAGE
# --------------------------------------------------

reconstructed_channels = []

for U, S, VT in decompositions:

    channel = reconstruct_channel(U, S, VT, k)

    reconstructed_channels.append(
        np.clip(channel, 0, 255)
    )

compressed = np.stack(
    reconstructed_channels,
    axis=2
).astype(np.uint8)

original_display = original.astype(np.uint8)


# --------------------------------------------------
# MATHEMATICAL STATISTICS
# --------------------------------------------------

original_values = 3 * height * width

reduced_values = 3 * k * (height + width + 1)

representation_reduction = (
    (1 - reduced_values / original_values) * 100
)

rmse = np.sqrt(
    np.mean(
        (original_display.astype(float) -
         compressed.astype(float)) ** 2
    )
)

total_energy = sum(
    np.sum(S ** 2) for U, S, VT in decompositions
)

retained_energy = sum(
    np.sum(S[:k] ** 2) for U, S, VT in decompositions
)

energy_percentage = (
    retained_energy / total_energy * 100
    if total_energy != 0 else 0
)


# --------------------------------------------------
# TABS
# --------------------------------------------------

tab1, tab2, tab3 = st.tabs([
    "🖼️ IMAGE COMPRESSOR",
    "🧮 CALCULATION ARENA",
    "📊 MATHEMATICAL INSIGHTS"
])


# ==================================================
# TAB 1: IMAGE COMPRESSOR
# ==================================================

with tab1:

    st.markdown(
        '<div class="section-title">03 / Visual Reconstruction</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("### Original Image")

        st.image(
            original_display,
            use_container_width=True
        )

    with col2:

        st.markdown("### Reconstructed Image")

        st.image(
            compressed,
            use_container_width=True
        )

    st.divider()

    st.markdown("### Compression Performance")

    a, b, c, d = st.columns(4)

    a.metric("Selected Rank", k)

    b.metric(
        "RMSE",
        f"{rmse:.3f}"
    )

    c.metric(
        "Retained Energy",
        f"{energy_percentage:.2f}%"
    )

    d.metric(
        "Representation Reduction",
        f"{representation_reduction:.2f}%"
    )

    st.markdown("### Storage Comparison")

    st.write(f"Original matrix values: **{original_values:,}**")

    st.write(f"Reduced SVD representation values: **{reduced_values:,}**")

    st.caption(
        "The reduced count includes U, singular values and VT for all "
        "three channels. It is a mathematical storage estimate, not "
        "the actual PNG/JPEG file size."
    )

    buffer = io.BytesIO()

    Image.fromarray(compressed).save(
        buffer,
        format="PNG"
    )

    st.download_button(
        "⬇ Download reconstructed image",
        data=buffer.getvalue(),
        file_name="svd_reconstructed.png",
        mime="image/png"
    )


# ==================================================
# TAB 2: CALCULATION ARENA
# ==================================================

with tab2:

    st.markdown(
        '<div class="section-title">04 / Live SVD Calculation Arena</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Explore the internal matrices generated by SVD. "
        "These values correspond to your uploaded image and selected rank."
    )

    channel_choice = st.selectbox(
        "Select RGB channel",
        ["Red", "Green", "Blue"]
    )

    channel_index = {
        "Red": 0,
        "Green": 1,
        "Blue": 2
    }[channel_choice]

    U, S, VT = decompositions[channel_index]

    st.markdown("### Step A — Original channel matrix")

    st.latex(r"A = U \Sigma V^T")

    st.write(
        f"The {channel_choice} channel is a matrix of "
        f"**{height} × {width}**."
    )

    st.write("First 8 × 8 values of the original channel:")

    st.dataframe(
        np.round(original[:8, :8, channel_index], 2),
        use_container_width=True
    )

    st.divider()

    st.markdown("### Step B — SVD decomposition")

    st.write("The decomposition produces three matrices:")

    x1, x2, x3 = st.columns(3)

    x1.metric("U dimensions", f"{height} × {height}")
    x2.metric("Singular values", len(S))
    x3.metric("VT dimensions", f"{width} × {width}")

    st.latex(
        r"A = U \Sigma V^T"
    )

    st.markdown("### Step C — Rank selection")

    st.write(f"Your selected rank is **k = {k}**.")

    st.latex(
        r"A_k = U_k \Sigma_k V_k^T"
    )

    u_col, s_col, vt_col = st.columns(3)

    with u_col:

        st.markdown("**Reduced U matrix**")

        st.write(f"Dimensions: {height} × {k}")

        st.dataframe(
            np.round(U[:8, :min(k, 8)], 3),
            use_container_width=True
        )

    with s_col:

        st.markdown("**Reduced Sigma matrix**")

        st.write(f"Dimensions: {k} × {k}")

        q = min(k, 8)

        st.dataframe(
            np.round(np.diag(S[:q]), 3),
            use_container_width=True
        )

    with vt_col:

        st.markdown("**Reduced VT matrix**")

        st.write(f"Dimensions: {k} × {width}")

        st.dataframe(
            np.round(VT[:min(k, 8), :8], 3),
            use_container_width=True
        )

    st.caption(
        "Matrix previews display only the first 8 rows and columns "
        "where applicable. The full matrices are used in reconstruction."
    )

    st.divider()

    st.markdown("### Step D — Reconstruction calculation")

    st.latex(
        r"A_k = U[:, :k] \times "
        r"\operatorname{diag}(S[:k]) \times VT[:k, :]"
    )

    st.write(
        f"Number of retained singular values: **{k}**"
    )

    st.write(
        f"First five singular values: **{np.round(S[:5], 3)}**"
    )

    st.divider()

    st.markdown("### Step E — Mathematical error")

    theoretical_error = np.sqrt(
        sum(
            np.sum(S_channel[k:] ** 2)
            for U_channel, S_channel, VT_channel in decompositions
        )
    )

    st.latex(
        r"\|A-A_k\|_F = "
        r"\sqrt{\sum_{i=k+1}^{r}\sigma_i^2}"
    )

    st.metric(
        "Theoretical Frobenius reconstruction error",
        f"{theoretical_error:.3f}"
    )

    st.metric(
        "Actual RGB reconstruction RMSE",
        f"{rmse:.3f}"
    )

    st.info(
        "The theoretical error uses the discarded singular values. "
        "The actual RMSE is calculated from the displayed 8-bit "
        "reconstructed image, so rounding and clipping can cause "
        "a small difference."
    )


# ==================================================
# TAB 3: MATHEMATICAL INSIGHTS
# ==================================================

with tab3:

    st.markdown(
        '<div class="section-title">05 / Mathematical Insights</div>',
        unsafe_allow_html=True
    )

    st.markdown("### Singular Value Distribution")

    fig, ax = plt.subplots(figsize=(10, 4))

    for i, (U, S, VT) in enumerate(decompositions):

        ax.plot(
            np.arange(1, len(S) + 1),
            S,
            label=["Red", "Green", "Blue"][i]
        )

    ax.axvline(
        k,
        linestyle="--",
        label=f"Selected k = {k}"
    )

    ax.set_xlabel("Singular value index")
    ax.set_ylabel("Singular value magnitude")
    ax.set_title("Singular Values of RGB Channels")
    ax.legend()
    ax.grid(alpha=0.25)

    st.pyplot(fig)
    plt.close(fig)

    st.markdown("### Retained Energy")

    energy_values = []

    for rank in range(1, max_rank + 1):

        energy = sum(
            np.sum(S[:rank] ** 2)
            for U, S, VT in decompositions
        )

        energy_values.append(
            100 * energy / total_energy
            if total_energy != 0 else 0
        )

    fig2, ax2 = plt.subplots(figsize=(10, 4))

    ax2.plot(
        np.arange(1, max_rank + 1),
        energy_values
    )

    ax2.axvline(
        k,
        linestyle="--",
        label=f"Current rank = {k}"
    )

    ax2.set_xlabel("Rank (k)")
    ax2.set_ylabel("Retained energy (%)")
    ax2.set_title("Rank vs Retained Image Energy")
    ax2.legend()
    ax2.grid(alpha=0.25)

    st.pyplot(fig2)
    plt.close(fig2)

    st.markdown("### What does this mean?")

    st.write(
        f"At rank **{k}**, the selected singular values retain "
        f"approximately **{energy_percentage:.2f}%** of the "
        "total squared singular-value energy across the RGB channels."
    )

    st.write(
        "Increasing rank generally improves the reconstruction "
        "because more singular-value components are retained."
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.markdown("""
<div style="text-align:center; padding:20px; color:#94A3B8;">

<h4 style="color:#C7D2FE;">SVD STUDIO</h4>

<p>Built to explore the mathematics of image compression.</p>

<p>Singular Value Decomposition · Low-Rank Approximation · Linear Algebra</p>

</div>
""", unsafe_allow_html=True)

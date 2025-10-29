import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import griddata
from scipy.spatial.distance import cdist
import cv2

st.set_page_config(page_title="Transmitter Localization (Prototype)", layout="wide")

st.markdown(
    """
    <style>
    .reportview-container, .is-root .main, .stApp {
        background-color: #0e1117;
        color: #e6eef3;
    }
    .stButton>button {
        background-color: #1f2937;
        color: #e6eef3;
    }
    .css-ffhzg2 {background-color: #0e1117;}
    .sidebar .sidebar-content {
        background-color: #0b0f14;
    }
    .stDataFrame table {
        color: #e6eef3;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("📡 Transmitter Localization Prototype ")
st.write(
    "This simulation demonstrates binary and multi-level image-based transmitter localization "
    "using region-clustering (centroid) localization. "
)

st.sidebar.header("Simulation Controls")

area_size = st.sidebar.slider("Area Size (meters)", 5000, 20000, 10000, step=1000)
num_tx = st.sidebar.slider("Number of Transmitters", 1, 5, 3)
num_sensors = st.sidebar.slider("Number of Sensors", 50, 500, 150, step=10)
threshold = st.sidebar.slider("Binary Threshold (dBm)", -110, -40, -85)
k_bits = st.sidebar.slider("Quantization Bits (k)", 1, 6, 4)
noise_std = st.sidebar.slider("Noise Std Dev (dB)", 0.5, 12.0, 4.0, step=0.5)
grid_res = st.sidebar.slider("Grid resolution (pixels per side)", 100, 400, 200, step=10)
random_seed = st.sidebar.checkbox("Use fixed random seed (reproducible)", value=True)

st.sidebar.markdown("---")
st.sidebar.write("Increase sensors or reduce noise for better localization accuracy.")

Pt = 40.0  
n = 3.0  

if random_seed:
    np.random.seed(42)

tx_positions = np.random.rand(num_tx, 2) * area_size

sensors = np.random.rand(num_sensors, 2) * area_size

data = []
for sx, sy in sensors:
    dists = np.linalg.norm(tx_positions - np.array([sx, sy]), axis=1)
    nearest_idx = np.argmin(dists)
    d = dists[nearest_idx]
    d = max(d, 1.0)
    Pr = Pt - 10 * n * np.log10(d / 1.0) + np.random.normal(0, noise_std)
    data.append([sx, sy, Pr, int(nearest_idx)])

df = pd.DataFrame(data, columns=["x", "y", "power", "nearest_tx"])

grid_x, grid_y = np.mgrid[
    0:area_size:grid_res * 1j, 0:area_size:grid_res * 1j
]  

binary_values = (df["power"] > threshold).astype(int).values
binary_map = griddata((df.x, df.y), binary_values, (grid_x, grid_y), method="nearest")
binary_map = np.nan_to_num(binary_map).astype(int)
levels = max(2 ** int(k_bits), 2)
if df["power"].max() == df["power"].min():
  
    quantized = np.zeros_like(df["power"], dtype=int)
else:
    quantized = pd.cut(df["power"], bins=levels, labels=False, include_lowest=True).astype(int)
df["quantized"] = quantized
multi_map = griddata((df.x, df.y), df["quantized"], (grid_x, grid_y), method="nearest")
multi_map = np.nan_to_num(multi_map).astype(float)
max_val = multi_map.max()
if max_val == 0:
    multi_norm = multi_map.copy()
else:
    multi_norm = (multi_map / max_val)
col1, col2 = st.columns([1, 1])
with col1:
    st.subheader("Binary Coverage Map")
    fig1, ax1 = plt.subplots(figsize=(6, 5))
    ax1.imshow(binary_map.T, cmap="gray", origin="lower", extent=[0, area_size, 0, area_size])
    ax1.scatter(tx_positions[:, 0], tx_positions[:, 1], c="red", marker="x", label="Real Transmitters")
    ax1.set_xlabel("X (m)")
    ax1.set_ylabel("Y (m)")
    ax1.set_title("Binary Detection (1 -> detected)")
    ax1.legend(loc="upper right")
    st.pyplot(fig1)
with col2:
    st.subheader("Multi-Level Heatmap")
    fig2, ax2 = plt.subplots(figsize=(6, 5))
    hm = ax2.imshow(multi_map.T, cmap="viridis", origin="lower", extent=[0, area_size, 0, area_size])
    ax2.scatter(tx_positions[:, 0], tx_positions[:, 1], c="white", marker="x", label="Real Transmitters")
    ax2.set_xlabel("X (m)")
    ax2.set_ylabel("Y (m)")
    ax2.set_title(f"Multi-level (k={k_bits} bits, {levels} levels)")
    ax2.legend(loc="upper right")
    fig2.colorbar(hm, ax=ax2, fraction=0.046, pad=0.04)
    st.pyplot(fig2)

st.subheader("Region-based Cluster Detection (Centroid Localization)")
multi_uint8 = (multi_norm * 255).astype(np.uint8)
thr_val = int(200) 
if multi_uint8.max() < 200:
    thr_val = int(max(50, multi_uint8.mean() + 0.5 * multi_uint8.std()))
_, thresh_img = cv2.threshold(multi_uint8, thr_val, 255, cv2.THRESH_BINARY)
kernel = np.ones((3, 3), np.uint8)
morph = cv2.morphologyEx(thresh_img, cv2.MORPH_OPEN, kernel, iterations=2)

num_labels, labels, stats, centroids_pixels = cv2.connectedComponentsWithStats(morph)
mapping_factor = area_size / grid_res
if num_labels > 1:
        centroids_real = centroids_pixels[1:] * mapping_factor 
else:
    centroids_real = np.empty((0, 2))
fig3, ax3 = plt.subplots(figsize=(6, 5))
ax3.set_title("Estimated Transmitters (Cluster Centroids)")
ax3.set_xlim(0, area_size)
ax3.set_ylim(0, area_size)
ax3.scatter(tx_positions[:, 0], tx_positions[:, 1], c="lime", label="Real TX", s=50)
if centroids_real.shape[0] > 0:
    ax3.scatter(centroids_real[:, 0], centroids_real[:, 1], c="red", marker="x", label="Estimated TX", s=70)
ax3.set_xlabel("X (m)")
ax3.set_ylabel("Y (m)")
ax3.legend(loc="upper right")
st.pyplot(fig3)

st.subheader("Localization Error Metrics")
if centroids_real.shape[0] > 0:
    
    distances = cdist(centroids_real, tx_positions)  
    closest_errors = distances.min(axis=1)
   
    df_errors = pd.DataFrame({
        "Est_X (m)": centroids_real[:, 0],
        "Est_Y (m)": centroids_real[:, 1],
        "Closest_Error_m": closest_errors
    })
    st.dataframe(df_errors)
    st.write(f"Mean localization error (m): **{closest_errors.mean():.2f}**")
    st.write(f"Number of clusters detected: **{centroids_real.shape[0]}**")
else:
    st.write("No clusters detected. Try lowering quantization threshold, increasing sensors, or reducing noise.")

st.subheader("Sensor Readings (sample)")
st.dataframe(df.head(200))

@st.cache_data
def convert_df_to_csv(df_in):
    return df_in.to_csv(index=False).encode("utf-8")

csv_data = convert_df_to_csv(df)
st.download_button("Download sensor data (CSV)", csv_data, "sensor_readings.csv", "text/csv")

st.markdown("---")


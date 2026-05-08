import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from PIL import Image
from torchvision import transforms
import requests
import io

# ─── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="DDPM Face Denoiser",
    page_icon="🎨",
    layout="wide",
)

# ─── Diffusion constants ─────────────────────────────────────────────────────────
T         = 200
device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
beta      = torch.linspace(1e-4, 0.02, T).to(device)
alpha     = 1 - beta
alpha_hat = torch.cumprod(alpha, dim=0)

HF_MODEL_URL = "https://huggingface.co/aneelaBashir22f3414/ddpm-model/resolve/main/model_training.pth"

# ─── Model definition ────────────────────────────────────────────────────────────
class TimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.linear1 = nn.Linear(dim, dim)
        self.linear2 = nn.Linear(dim, dim)

    def forward(self, t):
        half_dim = 32
        emb = torch.exp(torch.arange(half_dim) * -(np.log(10000) / half_dim)).to(device)
        emb = t[:, None] * emb[None, :]
        emb = torch.cat((torch.sin(emb), torch.cos(emb)), dim=1)
        emb = F.relu(self.linear1(emb))
        return self.linear2(emb)


class ResidualBlock(nn.Module):
    def __init__(self, in_c, out_c, time_dim):
        super().__init__()
        self.conv1    = nn.Conv2d(in_c, out_c, 3, padding=1)
        self.conv2    = nn.Conv2d(out_c, out_c, 3, padding=1)
        self.time     = nn.Linear(time_dim, out_c)
        self.act      = nn.ReLU()
        self.shortcut = nn.Conv2d(in_c, out_c, 1) if in_c != out_c else nn.Identity()

    def forward(self, x, t):
        h        = self.act(self.conv1(x))
        time_emb = self.time(t)[:, :, None, None]
        h        = h + time_emb
        h        = self.act(self.conv2(h))
        return h + self.shortcut(x)


class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.time_embed = TimeEmbedding(64)
        self.conv1 = ResidualBlock(3, 64, 64)
        self.down1 = nn.Conv2d(64, 128, 4, 2, 1)
        self.conv2 = ResidualBlock(128, 128, 64)
        self.down2 = nn.Conv2d(128, 256, 4, 2, 1)
        self.conv3 = ResidualBlock(256, 256, 64)
        self.up1   = nn.ConvTranspose2d(256, 128, 4, 2, 1)
        self.conv4 = ResidualBlock(256, 128, 64)
        self.up2   = nn.ConvTranspose2d(128, 64, 4, 2, 1)
        self.conv5 = ResidualBlock(128, 64, 64)
        self.out   = nn.Conv2d(64, 3, 1)

    def forward(self, x, t):
        t  = self.time_embed(t)
        x1 = self.conv1(x, t)
        x2 = self.conv2(self.down1(x1), t)
        x3 = self.conv3(self.down2(x2), t)
        u1 = self.up1(x3)
        u1 = torch.cat([u1, x2], dim=1)
        u1 = self.conv4(u1, t)
        u2 = self.up2(u1)
        u2 = torch.cat([u2, x1], dim=1)
        u2 = self.conv5(u2, t)
        return self.out(u2)


# ─── Load model from HuggingFace (cached across reruns) ─────────────────────────
@st.cache_resource(show_spinner=False)
def load_model_from_hf():
    with st.spinner(" Downloading model from HuggingFace… (only on first load)"):
        response = requests.get(HF_MODEL_URL, timeout=180)
        response.raise_for_status()
        buffer = io.BytesIO(response.content)
        model  = UNet().to(device)
        state  = torch.load(buffer, map_location=device, weights_only=True)
        model.load_state_dict(state)
        model.eval()
    return model


# ─── Helpers ─────────────────────────────────────────────────────────────────────
def tensor_to_pil(t: torch.Tensor) -> Image.Image:
    img = t.squeeze().permute(1, 2, 0).cpu().numpy()
    img = np.clip((img + 1) / 2, 0, 1)
    return Image.fromarray((img * 255).astype(np.uint8))


def forward_diffusion(x0: torch.Tensor, t: torch.Tensor):
    noise          = torch.randn_like(x0)
    sqrt_ah        = torch.sqrt(alpha_hat[t])[:, None, None, None]
    sqrt_one_minus = torch.sqrt(1 - alpha_hat[t])[:, None, None, None]
    return sqrt_ah * x0 + sqrt_one_minus * noise, noise


# ─── UI ──────────────────────────────────────────────────────────────────────────
st.title(" DDPM Face Denoiser")
st.caption("Denoising Diffusion Probabilistic Model · UNet · CelebA-HQ · 128 × 128")

with st.sidebar:
    st.header("⚙️ Settings")
    noise_t = st.slider(
        "Noise level (timestep)",
        min_value=1, max_value=T - 1, value=100,
        help="Higher = more noise added before denoising"
    )
    st.divider()
    st.markdown(f"**Device:** `{device}`")
    st.markdown("**Model:** [HuggingFace ↗](https://huggingface.co/aneelaBashir22f3414/ddpm-model)")

# Load model
try:
    model = load_model_from_hf()
    st.success(" Model loaded successfully")
except Exception as e:
    st.error(f" Failed to load model: {e}")
    st.stop()

# ─── Tabs ────────────────────────────────────────────────────────────────────────
tab_noise, tab_about = st.tabs([" Add & Remove Noise", " About"])

# ── Tab 1 : Add noise → Denoise ──────────────────────────────────────────────────
with tab_noise:
    st.subheader("Upload a face image → add noise → denoise it")
    st.caption("Best results with face images similar to CelebA-HQ.")

    uploaded = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg"])

    if uploaded:
        pil_img = Image.open(uploaded).convert("RGB").resize((128, 128))

        tfm = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5,) * 3, (0.5,) * 3),
        ])
        x0 = tfm(pil_img).unsqueeze(0).to(device)

        # Forward diffusion — add noise
        t_tensor  = torch.tensor([noise_t]).to(device)
        noisy, _  = forward_diffusion(x0, t_tensor)
        noisy_pil = tensor_to_pil(noisy)

        # Preview: original + noisy
        col1, col2 = st.columns(2)
        col1.image(pil_img,   caption=" Original",             use_container_width=True)
        col2.image(noisy_pil, caption=f" Noisy  (t={noise_t})", use_container_width=True)

        st.divider()

        if st.button(" Denoise", type="primary", use_container_width=True):
            recon = noisy.clone()
            bar   = st.progress(0, text="Denoising…")

            with torch.no_grad():
                for step in reversed(range(noise_t + 1)):
                    t_s        = torch.tensor([step], device=device).float()
                    pred_noise = model(recon, t_s)
                    a, a_hat, b = alpha[step], alpha_hat[step], beta[step]
                    noise_r    = torch.randn_like(recon) if step > 0 else torch.zeros_like(recon)
                    recon      = (1 / torch.sqrt(a)) * (
                        recon - ((1 - a) / torch.sqrt(1 - a_hat)) * pred_noise
                    ) + torch.sqrt(b) * noise_r
                    bar.progress((noise_t - step + 1) / (noise_t + 1))

            bar.empty()
            st.subheader("Results")
            c1, c2, c3 = st.columns(3)
            c1.image(pil_img,              caption=" Original", use_container_width=True)
            c2.image(noisy_pil,            caption=" Noisy",    use_container_width=True)
            c3.image(tensor_to_pil(recon), caption=" Denoised", use_container_width=True)

    else:
        st.info(" Upload a face image to get started.")

# ── Tab 2 : About ────────────────────────────────────────────────────────────────
with tab_about:
    st.subheader("About this model")
    st.markdown("""
    This app runs a **Denoising Diffusion Probabilistic Model (DDPM)** trained on the **CelebA-HQ** dataset.

    | Property | Value |
    |---|---|
    | Architecture | UNet with residual blocks & sinusoidal time embedding |
    | Image size | 128 × 128 |
    | Diffusion steps (T) | 200 |
    | β schedule | Linear (1e-4 → 0.02) |
    | Training loss | MSE on predicted noise |
    | Optimizer | Adam (lr = 3e-4) |
    | Trained epochs | 50 |
    | Model hosted | [HuggingFace ↗](https://huggingface.co/aneelaBashir22f3414/ddpm-model) |

    **How it works:**
    - **Forward process** — Gaussian noise is gradually added to an image over T steps.
    - **Reverse process** — The UNet predicts and removes noise step-by-step.
    - **This app** — Takes your image, corrupts it to the chosen timestep, then runs the reverse diffusion to recover it.
    """)

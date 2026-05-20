import streamlit as st
import cv2
import numpy as np
import pandas as pd
from PIL import Image
from predict import predict_image, unet_model, attn_model, device
from streamlit_image_comparison import image_comparison
from gradcam_flood import GradCAM, AttentionMapExtractor, apply_heatmap
import torch

st.set_page_config(
    page_title="Flood Segmentation Comparison",
    layout="wide"
)

st.markdown("""
<style>
.main {padding-top: 2rem;}
.block-container {padding-top: 1rem;}
</style>
""", unsafe_allow_html=True)

st.title("🌊 U-Net vs Attention U-Net Flood Segmentation")
st.caption("Compare segmentation performance on drone imagery")

st.markdown("---")

st.markdown("### 📈 Model Performance Comparison")

metrics_data = {
    "Model":     ["U-Net", "Attention U-Net"],
    "IoU":       [0.4393,  0.7756],
    "Dice":      [0.5644,  0.8658],
    "Precision": [0.8426,  0.8690],
    "Recall":    [0.4815,  0.8798],
}

df = pd.DataFrame(metrics_data).set_index("Model")

st.dataframe(
    df.style
      .highlight_max(axis=0, color="#d4edda")
      .format("{:.4f}"),
    use_container_width=True
)

st.success("✅ Attention U-Net achieves **76.6% improvement in IoU** over standard U-Net!")

st.markdown("---")

st.sidebar.header("⚙️ Settings")

unet_threshold = st.sidebar.slider("U-Net Threshold", 0.1, 0.9, 0.6, 0.05)
attn_threshold = st.sidebar.slider("Attention U-Net Threshold", 0.90, 0.999, 0.98, 0.001)

clean_mask   = st.sidebar.checkbox("🧹 Remove Noise (Recommended)", True)
show_prob    = st.sidebar.checkbox("🧠 Show Probability Maps (Debug)", False)
show_gradcam = st.sidebar.checkbox("🔥 Show Grad-CAM Explainability", False)
show_gates   = st.sidebar.checkbox("🔬 Show Attention Gate Maps", False)

st.sidebar.markdown("### 🎯 Note")
st.sidebar.info(
    "Different models require different thresholds due to probability calibration."
)

def post_process(mask):
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


def run_gradcam_streamlit(image_bgr, show_attention_gates=False):
    unet, attn_unet = unet_model, attn_model
    img_rgb   = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    img       = cv2.resize(img_rgb, (256, 256)).astype(np.float32) / 255.0
    tensor    = torch.from_numpy(img.transpose(2, 0, 1)).unsqueeze(0).to(device)
    img_uint8 = (img * 255).astype(np.uint8)
    results = {}
    gc_unet  = GradCAM(unet, unet.bottleneck.conv, device)
    cam_unet = gc_unet.generate(tensor.clone())
    gc_unet.remove_hooks()
    results["unet_cam"]     = cam_unet
    results["unet_overlay"] = apply_heatmap(img_uint8, cam_unet)
    att_extractor = AttentionMapExtractor(attn_unet) if show_attention_gates else None
    gc_attn  = GradCAM(attn_unet, attn_unet.bottleneck.conv, device)
    cam_attn = gc_attn.generate(tensor.clone())
    gc_attn.remove_hooks()
    results["attn_cam"]     = cam_attn
    results["attn_overlay"] = apply_heatmap(img_uint8, cam_attn)
    diff       = cam_attn.astype(float) - cam_unet.astype(float)
    diff_norm  = ((diff + 1) / 2 * 255).astype(np.uint8)
    diff_color = cv2.applyColorMap(diff_norm, cv2.COLORMAP_COOL)
    results["diff"] = cv2.cvtColor(diff_color, cv2.COLOR_BGR2RGB)
    if att_extractor:
        att_maps = att_extractor.get_resized()
        att_extractor.remove_hooks()
        results["att_maps"] = att_maps
    return results


uploaded_file = st.file_uploader(
    "📤 Upload Drone Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    try:
        image_pil = Image.open(uploaded_file).convert("RGB")
        image     = np.array(image_pil)
        image_cv  = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        with st.spinner("🔍 Running U-Net..."):
            unet_prob = predict_image(image_cv, model_type="unet")

        with st.spinner("🔍 Running Attention U-Net..."):
            attn_prob = predict_image(image_cv, model_type="attention")

        unet_mask = (unet_prob >= unet_threshold).astype(np.uint8)
        attn_mask = (attn_prob >= attn_threshold).astype(np.uint8)

        if clean_mask:
            unet_mask = post_process(unet_mask)
            attn_mask = post_process(attn_mask)

        st.success("✅ Both models completed successfully")

        unet_flood = np.mean(unet_mask) * 100
        attn_flood = np.mean(attn_mask) * 100

        st.markdown("### 📊 Flood Coverage")
        col1, col2 = st.columns(2)
        col1.metric("U-Net", f"{unet_flood:.2f}%")
        col2.metric("Attention U-Net", f"{attn_flood:.2f}%")

        st.markdown("### 🧠 Model Outputs")
        col1, col2, col3 = st.columns(3)
        col1.image(image,           caption="Input",          width=400)
        col2.image(unet_mask * 255, caption="U-Net Mask",     width=400)
        col3.image(attn_mask * 255, caption="Attention Mask", width=400)

        def create_overlay(img, mask):
            colored = np.zeros_like(img)
            colored[:, :, 1] = mask * 255
            overlay = cv2.addWeighted(img, 0.7, colored, 0.3, 0)
            return cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)

        unet_overlay = create_overlay(image_cv, unet_mask)
        attn_overlay = create_overlay(image_cv, attn_mask)

        st.markdown("### 🛰️ Overlay Comparison")
        col1, col2 = st.columns(2)
        col1.image(unet_overlay, caption="U-Net Overlay",     width=400)
        col2.image(attn_overlay, caption="Attention Overlay", width=400)

        st.markdown("### 🔄 Before vs Attention")
        image_comparison(
            img1=image,
            img2=attn_overlay,
            label1="Original",
            label2="Attention U-Net",
            width=900
        )

        if show_gradcam:
            st.markdown("---")
            st.markdown("### 🔥 Grad-CAM Explainability")
            with st.spinner("🔥 Computing Grad-CAM heatmaps..."):
                gradcam_results = run_gradcam_streamlit(image_cv, show_attention_gates=show_gates)

            col1, col2, col3 = st.columns(3)
            col1.image(gradcam_results["unet_overlay"], caption="🔵 U-Net Grad-CAM",            width=400)
            col2.image(gradcam_results["attn_overlay"], caption="🔴 Attention U-Net Grad-CAM",   width=400)
            col3.image(gradcam_results["diff"],         caption="⚖️ Difference (Attn − UNet)",   width=400)

        st.markdown("---")
        _, buffer = cv2.imencode(".png", cv2.cvtColor(attn_overlay, cv2.COLOR_RGB2BGR))
        st.download_button("📥 Download Attention Result", buffer.tobytes(), "flood_result.png", "image/png")
        st.markdown("---")
        st.caption("Built with Streamlit • PyTorch • Grad-CAM")

    except Exception as e:
        st.error(f"❌ Error: {e}")
        st.exception(e)

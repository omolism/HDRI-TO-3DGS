"""
HDRI to 3DGS — 360 Equirectangular Panorama to 3D Gaussian Splatting

Tools:
  1. Views to HDRI: Stitch 4 horizontal views (Front/Right/Back/Left) into equirectangular panorama
  2. HDRI to 3DGS: Convert equirectangular panorama to 3D Gaussian Splats

Usage:
  GUI:     python hdri_to_3d.py
  CLI 3DGS: python hdri_to_3d.py --cli -i input.hdr -o output.ply -q medium
  CLI Stitch: python hdri_to_3d.py --stitch --front f.png --right r.png --back b.png --left l.png -o pano.png
"""

import argparse
import math
import os
import tempfile
import time

import cv2
import numpy as np
import torch
from PIL import Image


# ============================================================
# Quality tiers
# ============================================================

QUALITY_TIERS = {
    "low":    500_000,
    "medium": 2_000_000,
    "high":   4_700_000,
    "ultra":  8_400_000,
}


# ============================================================
# Views to Equirectangular stitching
# ============================================================

def views_to_equirect(front, right, back, left, output_width=4096):
    """Stitch 4 horizontal views (Front/Right/Back/Left) into an equirectangular panorama.

    Each view is assumed to cover ~90 degrees horizontal FOV.
    The 4 views form the side faces of a cubemap.
    Top/bottom poles are filled by stretching the top/bottom edges of the side views.

    Args:
        front, right, back, left: numpy arrays (H, W, 3) uint8 RGB
        output_width: width of output equirectangular image (height = width / 2)

    Returns:
        equirectangular image as numpy array (H, W, 3) uint8 RGB
    """
    # Resize all faces to the same square size
    face_size = front.shape[1]  # use front's width as reference
    faces = {}
    for name, img in [("front", front), ("right", right), ("back", back), ("left", left)]:
        if img.shape[0] != face_size or img.shape[1] != face_size:
            img = cv2.resize(img, (face_size, face_size), interpolation=cv2.INTER_LANCZOS4)
        faces[name] = img

    out_h = output_width // 2
    out_w = output_width

    # Build equirectangular coordinate grid
    # x pixel -> theta (longitude): -pi to pi (left to right)
    # y pixel -> phi (latitude): 0 to pi (top to bottom)
    u = np.linspace(0.5 / out_w, 1.0 - 0.5 / out_w, out_w, dtype=np.float64)
    v = np.linspace(0.5 / out_h, 1.0 - 0.5 / out_h, out_h, dtype=np.float64)
    uu, vv = np.meshgrid(u, v)

    theta = (uu * 2.0 - 1.0) * np.pi   # -pi to pi
    phi = vv * np.pi                     # 0 to pi

    # Convert spherical to 3D direction (Y-up)
    # X = sin(phi) * sin(theta)  (right)
    # Y = cos(phi)               (up)
    # Z = sin(phi) * cos(theta)  (forward)
    dx = np.sin(phi) * np.sin(theta)
    dy = np.cos(phi)
    dz = np.sin(phi) * np.cos(theta)

    output = np.zeros((out_h, out_w, 3), dtype=np.uint8)

    # For each pixel, determine which cubemap face it falls on
    abs_dx = np.abs(dx)
    abs_dy = np.abs(dy)
    abs_dz = np.abs(dz)

    # Determine dominant axis for face selection
    # We only have 4 side faces, so for top/bottom (abs_dy dominant), we
    # project onto the nearest side face instead
    max_side = np.maximum(abs_dx, abs_dz)

    # Front: +Z dominant (dz > 0, dz >= abs_dx)
    is_front = (dz > 0) & (abs_dz >= abs_dx)
    # Back: -Z dominant (dz < 0, abs_dz >= abs_dx)
    is_back = (dz <= 0) & (abs_dz >= abs_dx)
    # Right: +X dominant (dx > 0, abs_dx > abs_dz)
    is_right = (dx > 0) & (abs_dx > abs_dz)
    # Left: -X dominant (dx < 0, abs_dx > abs_dz)
    is_left = (dx <= 0) & (abs_dx > abs_dz)

    # Map each face: compute UV coordinates on the face
    # Face UV ranges from 0 to face_size-1
    fs = float(face_size)

    def _sample_face(img, u_coords, v_coords, mask):
        """Sample pixels from a face image using bilinear interpolation."""
        u_px = np.clip(u_coords * fs, 0, fs - 1).astype(np.float32)
        v_px = np.clip(v_coords * fs, 0, fs - 1).astype(np.float32)
        # Create full-size remap arrays (needed by cv2.remap)
        map_x = np.full((out_h, out_w), -1, dtype=np.float32)
        map_y = np.full((out_h, out_w), -1, dtype=np.float32)
        map_x[mask] = u_px[mask]
        map_y[mask] = v_px[mask]
        sampled = cv2.remap(img, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        output[mask] = sampled[mask]

    # Front face (+Z): u = 0.5 + dx/(2*dz), v = 0.5 - dy/(2*dz)
    with np.errstate(divide="ignore", invalid="ignore"):
        dz_safe = np.where(is_front, np.maximum(dz, 1e-10), 1.0)
        fu = 0.5 + 0.5 * dx / dz_safe
        fv = 0.5 - 0.5 * dy / dz_safe
    _sample_face(faces["front"], fu, fv, is_front)

    # Back face (-Z): u = 0.5 + dz/(2*dx) ... actually:
    # u = 0.5 - 0.5 * dx / abs(dz), v = 0.5 - 0.5 * dy / abs(dz)
    with np.errstate(divide="ignore", invalid="ignore"):
        ndz_safe = np.where(is_back, np.maximum(abs_dz, 1e-10), 1.0)
        bu = 0.5 + 0.5 * dx / ndz_safe
        bv = 0.5 - 0.5 * dy / ndz_safe
    _sample_face(faces["back"], bu, bv, is_back)

    # Right face (+X): u = 0.5 - 0.5 * dz / dx, v = 0.5 - 0.5 * dy / dx
    with np.errstate(divide="ignore", invalid="ignore"):
        dx_safe = np.where(is_right, np.maximum(dx, 1e-10), 1.0)
        ru = 0.5 - 0.5 * dz / dx_safe
        rv = 0.5 - 0.5 * dy / dx_safe
    _sample_face(faces["right"], ru, rv, is_right)

    # Left face (-X): u = 0.5 - 0.5 * dz / abs(dx), v = ...
    with np.errstate(divide="ignore", invalid="ignore"):
        ndx_safe = np.where(is_left, np.maximum(abs_dx, 1e-10), 1.0)
        lu = 0.5 + 0.5 * dz / ndx_safe
        lv = 0.5 - 0.5 * dy / ndx_safe
    _sample_face(faces["left"], lu, lv, is_left)

    return output


def stitch_views(front_path, right_path, back_path, left_path, output_path, output_width=4096):
    """Load 4 view images and stitch into an equirectangular panorama."""
    print("Loading views...")
    front = np.array(Image.open(front_path).convert("RGB"))
    right = np.array(Image.open(right_path).convert("RGB"))
    back = np.array(Image.open(back_path).convert("RGB"))
    left = np.array(Image.open(left_path).convert("RGB"))

    print(f"Stitching {output_width}x{output_width // 2} equirectangular...")
    t0 = time.time()
    pano = views_to_equirect(front, right, back, left, output_width)
    elapsed = time.time() - t0
    print(f"  Done in {elapsed:.1f}s")

    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
    Image.fromarray(pano).save(output_path)
    print(f"Saved: {output_path}")
    return output_path


# ============================================================
# Depth estimation
# ============================================================

def load_midas_model(device, model_type="DPT_Large"):
    """Load MiDaS depth estimation model from torch hub."""
    print(f"Loading MiDaS ({model_type}) on {device}...")
    import ssl
    ssl._create_default_https_context = ssl._create_unverified_context
    model = torch.hub.load("intel-isl/MiDaS", model_type, trust_repo=True)
    model.to(device).eval()
    transforms = torch.hub.load("intel-isl/MiDaS", "transforms", trust_repo=True)
    if model_type in ("DPT_Large", "DPT_Hybrid"):
        transform = transforms.dpt_transform
    else:
        transform = transforms.small_transform
    return model, transform


def estimate_depth(image_rgb, model, transform, device):
    """Estimate relative depth from an RGB image using MiDaS.
    Returns a depth map (H, W) with higher values = farther.
    """
    input_batch = transform(image_rgb).to(device)
    with torch.no_grad():
        prediction = model(input_batch)
        prediction = torch.nn.functional.interpolate(
            prediction.unsqueeze(1),
            size=image_rgb.shape[:2],
            mode="bicubic",
            align_corners=False,
        ).squeeze()
    depth = prediction.cpu().numpy()
    depth = depth.max() - depth + 1e-6
    depth = (depth - depth.min()) / (depth.max() - depth.min() + 1e-8)
    depth = depth * 49.0 + 1.0
    return depth


# ============================================================
# Spherical projection
# ============================================================

def equirect_to_3d_points(image_rgb, depth_map, num_splats):
    """Convert equirectangular panorama + depth -> 3D points."""
    H, W, _ = image_rgb.shape
    total_pixels = H * W

    if num_splats > total_pixels:
        scale_factor = math.sqrt(num_splats / total_pixels)
        new_H = int(H * scale_factor)
        new_W = int(W * scale_factor)
        print(f"  Supersampling: {W}x{H} -> {new_W}x{new_H} (factor {scale_factor:.2f}x)")
        image_up = cv2.resize(image_rgb, (new_W, new_H), interpolation=cv2.INTER_LANCZOS4)
        depth_up = cv2.resize(depth_map, (new_W, new_H), interpolation=cv2.INTER_LINEAR)
        H, W = new_H, new_W
    else:
        image_up = image_rgb
        depth_up = depth_map

    total_pixels = H * W

    if num_splats >= total_pixels:
        stride = 1
    else:
        stride = max(1, int(math.sqrt(total_pixels / num_splats)))

    ys = np.arange(0, H, stride)
    xs = np.arange(0, W, stride)
    xx, yy = np.meshgrid(xs, ys)
    xx = xx.flatten()
    yy = yy.flatten()

    if len(xx) > num_splats:
        rng = np.random.default_rng(42)
        indices = rng.choice(len(xx), size=num_splats, replace=False)
        indices.sort()
        xx = xx[indices]
        yy = yy[indices]

    actual_count = len(xx)
    print(f"  Generating {actual_count:,} splats (target: {num_splats:,}, stride: {stride})")

    theta = (xx.astype(np.float64) / W) * 2 * np.pi - np.pi
    phi = (yy.astype(np.float64) / H) * np.pi

    depths = depth_up[yy, xx].astype(np.float64)
    colors = image_up[yy, xx].astype(np.float32) / 255.0

    X = depths * np.sin(phi) * np.sin(theta)
    Y = -depths * np.cos(phi)
    Z = depths * np.sin(phi) * np.cos(theta)

    positions = np.stack([X, Y, Z], axis=-1).astype(np.float32)
    base_scale = (2.0 * np.pi / W) * stride
    scales = (depths * base_scale).astype(np.float32)

    return positions, colors, scales


# ============================================================
# 3DGS PLY export
# ============================================================

def create_3dgs_ply(positions, colors, scales, output_path):
    """Fast vectorized PLY export using numpy."""
    N = len(positions)
    print(f"  Writing {N:,} Gaussians to {output_path}")

    C0 = 0.28209479177387814
    sh_dc = (colors - 0.5) / C0
    sh_rest_count = 45

    header = f"ply\nformat binary_little_endian 1.0\nelement vertex {N}\n"
    header += "property float x\nproperty float y\nproperty float z\n"
    header += "property float nx\nproperty float ny\nproperty float nz\n"
    header += "property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n"
    for i in range(sh_rest_count):
        header += f"property float f_rest_{i}\n"
    header += "property float opacity\n"
    header += "property float scale_0\nproperty float scale_1\nproperty float scale_2\n"
    header += "property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n"
    header += "end_header\n"

    num_floats = 3 + 3 + 3 + sh_rest_count + 1 + 3 + 4
    data = np.zeros((N, num_floats), dtype=np.float32)

    data[:, 0:3] = positions
    data[:, 6:9] = sh_dc
    data[:, 9 + sh_rest_count] = 5.0
    log_scales = np.log(np.maximum(scales, 1e-6))
    data[:, 9 + sh_rest_count + 1] = log_scales
    data[:, 9 + sh_rest_count + 2] = log_scales
    data[:, 9 + sh_rest_count + 3] = log_scales
    data[:, 9 + sh_rest_count + 4] = 1.0

    with open(output_path, "wb") as f:
        f.write(header.encode("ascii"))
        f.write(data.tobytes())

    file_size = os.path.getsize(output_path)
    print(f"  PLY saved: {file_size / 1024 / 1024:.1f} MB")


# ============================================================
# HDR / image loading
# ============================================================

def load_panorama(path):
    """Load a panorama image (supports PNG, JPG, HDR, EXR)."""
    ext = os.path.splitext(path)[1].lower()

    if ext == ".hdr":
        img = cv2.imread(path, cv2.IMREAD_ANYDEPTH | cv2.IMREAD_ANYCOLOR)
        if img is None:
            img = _read_hdr_flat(path)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32)
        img = np.clip(img / max(img.max(), 1.0) * 255.0, 0, 255).astype(np.uint8)
        return img
    elif ext == ".exr":
        img = cv2.imread(path, cv2.IMREAD_ANYDEPTH | cv2.IMREAD_ANYCOLOR)
        if img is not None:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32)
            img = np.clip(img / max(img.max(), 1.0) * 255.0, 0, 255).astype(np.uint8)
            return img
    img = np.array(Image.open(path).convert("RGB"))
    return img


def _read_hdr_flat(filepath):
    """Manual RGBE reader for non-standard HDR files (32-bit_rgle format)."""
    with open(filepath, "rb") as f:
        while True:
            line = f.readline().decode("ascii", errors="ignore").strip()
            if line == "":
                break
        res_line = f.readline().decode("ascii").strip()
        parts = res_line.split()
        height, width = int(parts[1]), int(parts[3])
        raw = np.frombuffer(f.read(width * height * 4), dtype=np.uint8).reshape(height, width, 4)
        r, g, b, e = raw[:, :, 0], raw[:, :, 1], raw[:, :, 2], raw[:, :, 3]
        mask = e > 0
        scale = np.where(mask, np.ldexp(1.0, e.astype(np.int32) - 128 - 8), 0).astype(np.float32)
        img = np.zeros((height, width, 3), dtype=np.float32)
        img[:, :, 0] = r * scale
        img[:, :, 1] = g * scale
        img[:, :, 2] = b * scale
        return img


# ============================================================
# Main pipeline
# ============================================================

def hdri_to_3dgs(input_path, output_path, quality="medium", device=None, progress_cb=None):
    """Full pipeline: equirectangular 360 panorama -> 3DGS PLY world."""
    def _progress(frac, desc):
        print(desc)
        if progress_cb is not None:
            progress_cb(frac, desc)

    t0 = time.time()

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    num_splats = QUALITY_TIERS.get(quality, 2_000_000)
    print(f"Quality: {quality} ({num_splats:,} target splats)")

    _progress(0.05, "[1/4] Loading panorama...")
    image_rgb = load_panorama(input_path)
    print(f"  Image size: {image_rgb.shape[1]}x{image_rgb.shape[0]}")

    _progress(0.15, "[2/4] Loading depth model...")
    model, transform = load_midas_model(device)
    _progress(0.30, "[2/4] Estimating 360 depth...")
    depth_map = estimate_depth(image_rgb, model, transform, device)
    print(f"  Depth range: [{depth_map.min():.2f}, {depth_map.max():.2f}]")

    _progress(0.60, "[3/4] Spherical projection -> Gaussian splats...")
    positions, colors, scales = equirect_to_3d_points(image_rgb, depth_map, num_splats)

    _progress(0.85, "[4/4] Exporting 3DGS PLY...")
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
    create_3dgs_ply(positions, colors, scales, output_path)

    elapsed = time.time() - t0
    _progress(1.0, f"Done in {elapsed:.1f}s")
    print(f"Output: {output_path}")
    return output_path


# ============================================================
# Gradio web UI
# ============================================================

QUALITY_LABELS = {
    "Low (~500K splats)": "low",
    "Medium (~2M splats)": "medium",
    "High (~4.7M splats)": "high",
    "Ultra (~8.4M splats)": "ultra",
}

QUALITY_INFO = {
    "Low (~500K splats)": "Fast preview, ~2s. Good for quick checks.",
    "Medium (~2M splats)": "Balanced quality/speed, ~5s. Recommended.",
    "High (~4.7M splats)": "High detail, ~10s. Good for final output.",
    "Ultra (~8.4M splats)": "Maximum detail, ~20s. Best quality.",
}

RESOLUTION_CHOICES = ["2048", "4096", "8192"]


def _preview_upload(input_file):
    """Show a preview of the uploaded panorama and its resolution."""
    if input_file is None:
        return None, ""
    try:
        img = load_panorama(input_file)
        h, w = img.shape[:2]
        ext = os.path.splitext(input_file)[1].upper().lstrip(".")
        ratio = w / h if h > 0 else 0
        is_equirect = 1.8 < ratio < 2.2
        tag = "equirectangular 360" if is_equirect else f"aspect {ratio:.1f}:1"
        info = f"{w} x {h} px  |  {ext}  |  {tag}"
        if w > 1024:
            scale = 1024 / w
            img = cv2.resize(img, (1024, int(h * scale)), interpolation=cv2.INTER_AREA)
        return img, info
    except Exception as e:
        return None, f"Could not load: {e}"


def _update_quality_info(quality_label):
    """Return info text for the selected quality tier."""
    return QUALITY_INFO.get(quality_label, "")


def _build_gui():
    """Build and return the Gradio Blocks app with two tabs."""
    import gradio as gr

    CSS = """
    .main-title { text-align: center; margin-bottom: 0; }
    .subtitle { text-align: center; color: #6b7280; margin-top: 0; font-size: 0.95em; }
    .quality-info { color: #6b7280; font-style: italic; font-size: 0.9em; min-height: 1.5em; }
    .generate-btn { min-height: 50px !important; font-size: 1.1em !important; }
    .download-area {
        border: 3px solid #10b981 !important;
        border-radius: 12px !important;
        padding: 16px !important;
        background: linear-gradient(135deg, #ecfdf5 0%, #d1fae5 100%) !important;
    }
    .download-area .label-wrap { font-size: 1.1em !important; font-weight: 700 !important; }
    .download-btn {
        min-height: 48px !important;
        font-size: 1.1em !important;
        background: #10b981 !important;
        color: white !important;
        border: none !important;
    }
    .download-btn:hover { background: #059669 !important; }
    footer { display: none !important; }
    """

    # --- Tab 1: HDRI to 3DGS ---
    def generate_3dgs(input_file, quality_label, progress=gr.Progress(track_tqdm=False)):
        if input_file is None:
            raise gr.Error("Please upload a panorama image first.")

        quality = QUALITY_LABELS[quality_label]
        num_splats = QUALITY_TIERS[quality]
        basename = os.path.splitext(os.path.basename(input_file))[0]

        tmp_dir = tempfile.mkdtemp(prefix="hdri_to_3dgs_")
        output_path = os.path.join(tmp_dir, f"{basename}_{quality}.ply")

        def progress_cb(frac, desc):
            progress(frac, desc=desc)

        t0 = time.time()
        hdri_to_3dgs(input_file, output_path, quality=quality, progress_cb=progress_cb)
        elapsed = time.time() - t0

        file_size_mb = os.path.getsize(output_path) / (1024 * 1024)
        status = (
            f"Generated {num_splats:,} splats ({quality}) in {elapsed:.1f}s\n"
            f"File: {os.path.basename(output_path)} ({file_size_mb:.1f} MB)"
        )
        return output_path, status, gr.update(value=output_path, visible=True)

    # --- Tab 2: Views to HDRI ---
    def stitch_gui(front, right, back, left, resolution, progress=gr.Progress(track_tqdm=False)):
        for name, img in [("Front", front), ("Right", right), ("Back", back), ("Left", left)]:
            if img is None:
                raise gr.Error(f"Please upload the {name} view.")

        out_w = int(resolution)
        progress(0.1, desc="Loading views...")

        front_img = np.array(Image.open(front).convert("RGB")) if isinstance(front, str) else front
        right_img = np.array(Image.open(right).convert("RGB")) if isinstance(right, str) else right
        back_img = np.array(Image.open(back).convert("RGB")) if isinstance(back, str) else back
        left_img = np.array(Image.open(left).convert("RGB")) if isinstance(left, str) else left

        progress(0.3, desc="Stitching panorama...")
        t0 = time.time()
        pano = views_to_equirect(front_img, right_img, back_img, left_img, out_w)
        elapsed = time.time() - t0

        progress(0.9, desc="Saving...")
        tmp_dir = tempfile.mkdtemp(prefix="views_to_hdri_")
        output_path = os.path.join(tmp_dir, "panorama.png")
        Image.fromarray(pano).save(output_path)

        progress(1.0, desc="Done!")
        status = f"Stitched {out_w}x{out_w // 2} panorama in {elapsed:.1f}s"

        # Downscale preview
        preview = pano
        if out_w > 2048:
            scale = 2048 / out_w
            preview = cv2.resize(pano, (2048, int(out_w // 2 * scale)), interpolation=cv2.INTER_AREA)

        return preview, output_path, status

    # --- Build the app ---
    with gr.Blocks(title="HDRI to 3DGS") as demo:
        gr.Markdown("# HDRI to 3DGS", elem_classes=["main-title"])

        with gr.Tabs():
            # ---- Tab 1: HDRI to 3DGS ----
            with gr.Tab("HDRI to 3DGS"):
                gr.Markdown(
                    "Convert a 360 equirectangular panorama into a 3D Gaussian Splat world.",
                    elem_classes=["subtitle"],
                )
                with gr.Row(equal_height=False):
                    with gr.Column(scale=1):
                        gr.Markdown("### Input")
                        file_input = gr.File(
                            label="Drop your panorama here",
                            file_types=[".png", ".jpg", ".jpeg", ".hdr", ".exr"],
                        )
                        preview_img = gr.Image(
                            label="Preview", interactive=False, height=200, visible=False
                        )
                        file_info = gr.Markdown("", elem_classes=["quality-info"])

                        gr.Markdown("### Settings")
                        quality_input = gr.Radio(
                            choices=list(QUALITY_LABELS.keys()),
                            value="Medium (~2M splats)",
                            label="Quality",
                        )
                        quality_info = gr.Markdown(
                            QUALITY_INFO["Medium (~2M splats)"], elem_classes=["quality-info"]
                        )
                        gen_btn = gr.Button(
                            "Generate 3DGS", variant="primary", size="lg",
                            elem_classes=["generate-btn"],
                        )

                    with gr.Column(scale=1):
                        gr.Markdown("### Output")
                        status_3dgs = gr.Textbox(label="Status", interactive=False, lines=3)
                        with gr.Group(elem_classes=["download-area"]):
                            output_ply = gr.File(label="Download PLY", interactive=False)
                            dl_btn_ply = gr.DownloadButton(
                                "Download PLY File", visible=False,
                                variant="primary", size="lg", elem_classes=["download-btn"],
                            )

                file_input.change(
                    fn=_preview_upload,
                    inputs=[file_input],
                    outputs=[preview_img, file_info],
                ).then(
                    fn=lambda img: gr.update(visible=img is not None),
                    inputs=[preview_img],
                    outputs=[preview_img],
                )
                quality_input.change(
                    fn=_update_quality_info,
                    inputs=[quality_input],
                    outputs=[quality_info],
                )
                gen_btn.click(
                    fn=generate_3dgs,
                    inputs=[file_input, quality_input],
                    outputs=[output_ply, status_3dgs, dl_btn_ply],
                )

            # ---- Tab 2: Views to HDRI ----
            with gr.Tab("Views to HDRI"):
                gr.Markdown(
                    "Stitch 4 horizontal views (Front / Right / Back / Left) into "
                    "a 360 equirectangular panorama.",
                    elem_classes=["subtitle"],
                )
                with gr.Row(equal_height=True):
                    with gr.Column(scale=1):
                        gr.Markdown("### Views")
                        with gr.Row():
                            view_front = gr.Image(label="Front", type="filepath", height=180)
                            view_right = gr.Image(label="Right", type="filepath", height=180)
                        with gr.Row():
                            view_back = gr.Image(label="Back", type="filepath", height=180)
                            view_left = gr.Image(label="Left", type="filepath", height=180)

                        gr.Markdown("### Settings")
                        res_input = gr.Dropdown(
                            choices=RESOLUTION_CHOICES, value="4096",
                            label="Output width (px)",
                        )
                        stitch_btn = gr.Button(
                            "Stitch Panorama", variant="primary", size="lg",
                            elem_classes=["generate-btn"],
                        )

                    with gr.Column(scale=1):
                        gr.Markdown("### Result")
                        stitch_preview = gr.Image(label="Panorama preview", interactive=False, height=300)
                        status_stitch = gr.Textbox(label="Status", interactive=False, lines=2)
                        with gr.Group(elem_classes=["download-area"]):
                            output_pano = gr.File(label="Download panorama PNG", interactive=False)

                stitch_btn.click(
                    fn=stitch_gui,
                    inputs=[view_front, view_right, view_back, view_left, res_input],
                    outputs=[stitch_preview, output_pano, status_stitch],
                )

    return demo, CSS


# ============================================================
# Entry point
# ============================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="HDRI to 3DGS — 360 Panorama to 3D Gaussian Splatting"
    )
    parser.add_argument("--cli", action="store_true", help="Run HDRI->3DGS in CLI mode")
    parser.add_argument("--stitch", action="store_true", help="Run Views->HDRI stitch in CLI mode")
    parser.add_argument("-i", "--input", help="Input panorama path (--cli mode)")
    parser.add_argument("-o", "--output", help="Output file path")
    parser.add_argument(
        "-q", "--quality",
        choices=["low", "medium", "high", "ultra"],
        default="medium",
        help="Quality tier (default: medium)",
    )
    parser.add_argument("--device", default=None, help="Device: cpu, cuda, mps")
    parser.add_argument("--front", help="Front view image (--stitch mode)")
    parser.add_argument("--right", help="Right view image (--stitch mode)")
    parser.add_argument("--back", help="Back view image (--stitch mode)")
    parser.add_argument("--left", help="Left view image (--stitch mode)")
    parser.add_argument("--width", type=int, default=4096, help="Output panorama width (--stitch mode)")
    args = parser.parse_args()

    if args.stitch:
        if not all([args.front, args.right, args.back, args.left, args.output]):
            parser.error("--stitch requires --front, --right, --back, --left, and -o")
        stitch_views(args.front, args.right, args.back, args.left, args.output, args.width)
    elif args.cli:
        if not args.input or not args.output:
            parser.error("--cli requires -i and -o")
        hdri_to_3dgs(args.input, args.output, args.quality, args.device)
    else:
        demo, css = _build_gui()
        demo.launch(server_name="0.0.0.0", server_port=7860, theme="soft", css=css)

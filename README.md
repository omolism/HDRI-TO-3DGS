# HDRI to 3DGS

Generate 3D Gaussian Splat environments from a single HDRI panorama. Drop in an equirectangular image, get a complete 3DGS scene — no photogrammetry pipeline required.

## How It Works

1. **Load** an equirectangular panorama in any common format (PNG, JPG, HDR, EXR)
2. **Depth estimation** using MiDaS to predict per-pixel scene geometry
3. **Unproject to 3D** by converting spherical coordinates + depth into world-space points
4. **Build Gaussians** with color sampled from the panorama and size scaled by distance
5. **Export PLY** in standard 3DGS format, ready for real-time viewers

## Output Density

| Preset | Gaussian Count | Use Case                |
|--------|----------------|-------------------------|
| Low    | ~500K          | Fast iteration          |
| Medium | ~2M            | General use (default)   |
| High   | ~4.7M          | Production scenes       |
| Ultra  | ~8.4M          | Maximum fidelity        |

## Installation

```bash
# Clone the repo
git clone https://github.com/omolism/HDRI-TO-3DGS.git
cd HDRI-TO-3DGS

# Create environment and install dependencies
conda create -n hdri-to-3dgs python=3.13
conda activate hdri-to-3dgs
pip install -r requirements.txt
pip install gradio
```

The MiDaS depth model (~1.3 GB) downloads automatically on first run.

## Usage

### Web UI (Recommended)

```bash
python hdri_to_3d.py
```

Opens a web interface at `http://localhost:7860` where you can:
- Drag & drop your panorama image
- Select a quality tier
- Watch progress as it processes
- Download the resulting PLY file

### CLI

```bash
python hdri_to_3d.py --cli -i input.hdr -o output.ply -q medium
```

**Options:**

| Flag | Description |
|------|-------------|
| `--cli` | Run in command-line mode instead of GUI |
| `-i`, `--input` | Path to input panorama image |
| `-o`, `--output` | Path for output PLY file |
| `-q`, `--quality` | Quality tier: `low`, `medium`, `high`, `ultra` (default: `medium`) |
| `--device` | Compute device: `cpu`, `cuda`, `mps` (auto-detected if omitted) |

### Examples

```bash
# Generate a medium-quality splat from an HDR panorama
python hdri_to_3d.py --cli -i my_panorama.hdr -o my_world.ply

# Ultra quality on GPU
python hdri_to_3d.py --cli -i scene.exr -o scene_ultra.ply -q ultra --device cuda

# Quick low-res preview
python hdri_to_3d.py --cli -i photo.jpg -o preview.ply -q low
```

## Supported Input Formats

- **PNG / JPG** — standard images
- **HDR** — Radiance RGBE (including non-standard 32-bit_rgle flat format)
- **EXR** — OpenEXR high dynamic range

Input should be a 2:1 aspect ratio equirectangular projection for best results.

## Acknowledgements

Inspired by [Apple's SHARP](https://github.com/apple/ml-sharp) for single-image 3DGS generation. Depth estimation powered by [MiDaS](https://github.com/isl-org/MiDaS).

## License

Please check out the repository [LICENSE](LICENSE) before using the provided code and
[LICENSE_MODEL](LICENSE_MODEL) for the released models.

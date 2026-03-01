# HDRI to 3DGS

Two tools in one:
1. **Views to HDRI** — Stitch 4 horizontal views (Front/Right/Back/Left) into a 360 equirectangular panorama
2. **HDRI to 3DGS** — Convert an equirectangular panorama into a 3D Gaussian Splat world

No photogrammetry pipeline required.

## How It Works

### Views to HDRI
Upload 4 images facing Front, Right, Back, and Left (each ~90° FOV). The tool maps them onto a cubemap and reprojects into a 2:1 equirectangular panorama using spherical coordinate mapping.

### HDRI to 3DGS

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

Opens a web interface at `http://localhost:7860` with two tabs:
- **Views to HDRI** — Upload 4 views, stitch into a panorama, download PNG
- **HDRI to 3DGS** — Upload a panorama, select quality, download PLY

### CLI — HDRI to 3DGS

```bash
python hdri_to_3d.py --cli -i input.hdr -o output.ply -q medium
```

| Flag | Description |
|------|-------------|
| `--cli` | Run in command-line mode instead of GUI |
| `-i`, `--input` | Path to input panorama image |
| `-o`, `--output` | Path for output PLY file |
| `-q`, `--quality` | Quality tier: `low`, `medium`, `high`, `ultra` (default: `medium`) |
| `--device` | Compute device: `cpu`, `cuda`, `mps` (auto-detected if omitted) |

### CLI — Views to HDRI

```bash
python hdri_to_3d.py --stitch --front f.png --right r.png --back b.png --left l.png -o pano.png
```

| Flag | Description |
|------|-------------|
| `--stitch` | Run view stitching mode |
| `--front`, `--right`, `--back`, `--left` | Paths to the 4 view images |
| `-o`, `--output` | Output panorama path |
| `--width` | Output width in pixels (default: 4096) |

### Examples

```bash
# Stitch 4 views into a panorama
python hdri_to_3d.py --stitch --front f.png --right r.png --back b.png --left l.png -o pano.png

# Generate 3DGS from a panorama
python hdri_to_3d.py --cli -i pano.png -o world.ply -q medium

# Full pipeline: stitch then convert
python hdri_to_3d.py --stitch --front f.png --right r.png --back b.png --left l.png -o pano.png
python hdri_to_3d.py --cli -i pano.png -o world.ply -q high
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

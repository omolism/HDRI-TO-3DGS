# HDRI to 3DGS

Convert a single 360° equirectangular panorama (HDRI) into a 3D Gaussian Splat world.

One image in, full spherical 3DGS out. No multi-view capture, no COLMAP, no NeRF training.

## How It Works

1. Load a 360° equirectangular panorama (PNG, JPG, HDR, or EXR)
2. Estimate depth using MiDaS monocular depth
3. Spherical projection maps each pixel + depth to a 3D point
4. Each point becomes a Gaussian splat with depth-scaled radius
5. Export to standard PLY compatible with any 3DGS viewer (Unity, etc.)

## Quality Tiers

| Tier   | Splats | Best For              |
|--------|--------|-----------------------|
| Low    | 500K   | Quick preview         |
| Medium | 2M     | Balanced (recommended)|
| High   | 4.7M   | Detailed output       |
| Ultra  | 8.4M   | Maximum quality       |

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

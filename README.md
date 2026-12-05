# ✨ NEXORA Smart Image Lab

An AI-powered web app that improves photo quality: it sharpens blurry images, removes noise, restores old photos and upscales low-resolution pictures, with a Remini-style before/after comparison.

**Final Year Project, BSCS, NUML University, Peshawar Campus**

---

## Features

- 📤 Upload JPG, PNG or WEBP photos
- 🎛️ 6 enhancement modes: Auto Enhance, Sharpen, Denoise, Old Photo Restore, Portrait Boost, Colorful Pop
- 🔍 Upscale 2x or 4x
- 🙂 Face detection with gentle skin smoothing and detail sharpening
- ↔️ Draggable before/after comparison slider
- ⬇️ Download the result as PNG or JPEG
- 🕘 History tab with download and delete
- 🗑️ Automatic deletion of images after 48 hours
- 🤖 Optional AI model mode (`ml_engine.py`)

## Tech Stack

| Part | Technology |
|---|---|
| Language | Python 3.12 |
| Web interface | Streamlit |
| Image processing | OpenCV, Pillow, NumPy |
| Database | SQLite |

## Project Structure

```
nexora-smart-image-lab/
├── app.py                  # Streamlit interface (upload, compare, download, history)
├── enhancement_engine.py   # Classic image enhancement (OpenCV)
├── ml_engine.py            # AI model enhancement (optional)
├── database.py             # SQLite history + 48-hour auto cleanup
├── config.py               # Settings and limits
├── requirements.txt        # Python libraries
├── README.md               # This file
├── assets/                 # Logo and static files
├── uploads/                # Original images (temporary)
├── outputs/                # Enhanced images (temporary)
└── .streamlit/
    └── config.toml         # Streamlit theme settings
```

## Installation

1. **Open the project folder** in VS Code.

2. **Create and activate a virtual environment** (Windows):

   ```
   python -m venv venv
   venv\Scripts\activate
   ```

3. **Install the libraries:**

   ```
   pip install -r requirements.txt
   ```

## Run the App

```
streamlit run app.py
```

The app opens in your browser at `http://localhost:8501`.

## How to Use

1. Upload a photo.
2. Pick an enhancement mode, strength and upscale size in the sidebar.
3. Click **Enhance Image**.
4. Drag the slider to compare the original and the enhanced photo.
5. Download the result or find it later in the **History** tab.

## How It Works

1. **Preprocessing:** the image is rotated correctly (EXIF) and resized to a safe size.
2. **Enhancement:** the selected mode combines denoising, sharpening, contrast (CLAHE), brightness, color correction and saturation.
3. **Face enhancement:** faces are detected with a Haar cascade, then smoothed and sharpened with a soft mask.
4. **Upscaling:** Lanczos resizing followed by sharpening.
5. **Storage:** results are saved with SQLite and removed automatically after 48 hours.

## Limitations

- The classic engine improves quality but cannot invent new detail the way a deep-learning model can.
- Very large images are resized to keep memory usage safe on average laptops.
- Face detection works best on front-facing faces.

## Future Improvements

- Deep-learning super-resolution (Real-ESRGAN)
- Face restoration (GFPGAN)
- User accounts and login
- Batch processing of multiple photos

## Author

**Rohaid Ali**
BSCS, NUML University, Peshawar Campus
# ✨ NEXORA Smart Image Lab

**AI-Based Smart Image Enhancement & Processing Platform**

NEXORA is a BSCS Final Year Project built with Python and Streamlit. It combines image analysis, OpenCV-based processing, and optional ONNX AI super-resolution with a professional before/after viewer and Pro Studio workspace.

**Project:** BSCS, NUML University, Peshawar Campus

## Main Features

- Upload JPG, JPEG, PNG, and WEBP images (maximum 20 MB).
- Smart Auto, Fast, HD, Ultra HD, Professional AI Restoration, Professional Enhancement, Portrait, and Old Photo modes.
- Dedicated Professional Enhancement workflow using the Best Quality Real-ESRGAN model when available.
- Conservative face-region blending in Professional Enhancement; no GFPGAN/CodeFormer face reconstruction in this mode.
- 2×, 4× (subject to the 3840px output cap), and 4K export options.
- Full-resolution before/after comparison with zoom and download.
- Pro Studio editing tools, background workflows, and deferred high-resolution downloads.
- Per-account enhancement history with manual delete and 48-hour image retention.
- SQLite-backed accounts, settings, login history, and remembered sessions.

## Technology

| Area | Technology |
|---|---|
| Application | Python 3.12, Streamlit |
| Image processing | OpenCV, Pillow, NumPy |
| AI inference | ONNX Runtime, Real-ESRGAN and optional restoration models |
| Data storage | SQLite |
| Authentication | bcrypt password hashing and hashed session tokens |
| Source control | GitHub |

OpenCV operations are conventional image-processing steps; they are not described as AI inference.

## Project Structure

```
nexora-smart-image-lab/
├── app.py
├── auth.py
├── config.py
├── database.py
├── edit_studio.py
├── enhancement_engine.py
├── image_pipeline.py
├── ml_engine.py
├── theme.py
├── requirements.txt
├── test_*.py
├── uploads/          # temporary original images
├── outputs/          # temporary enhanced images
└── models/           # local ONNX model files
```

## Run Locally (Windows / PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m unittest discover -v
python -m streamlit run app.py
```

If PowerShell blocks virtual-environment activation, run the Python executable directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -v
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## How to Use

1. Create an account or log in.
2. Upload a supported image.
3. Review the image analysis and recommended processing plan.
4. Choose an enhancement mode and output resolution.
5. Select **Enhance Image** and follow the live processing status.
6. Compare the original and enhanced image, zoom in, and download.
7. Find saved results in History or continue editing in Pro Studio.

## Image and Face Safety

- Face reconstruction is optional and OFF by default.
- Professional Enhancement disables Stage 2 face reconstruction and uses conservative face-region blending.
- AI super-resolution can still synthesize or alter fine details, including facial details. No automated pipeline can guarantee exact identity preservation.
- Use the original image as the reference and inspect faces at full resolution before keeping an export.

## Storage and Retention

- History images are stored under the app's `uploads/` and `outputs/` directories.
- History entries are associated with the signed-in account.
- Original and enhanced history images are automatically removed after 48 hours; users can also delete records manually.
- The local SQLite database is `nexora.db`.
- The History tab provides a SQLite integrity/schema check.

## Deployment Notes

Read [DEPLOYMENT.md](DEPLOYMENT.md) before deploying.

**Important:** Streamlit Community Cloud's local filesystem and SQLite database are not durable storage. App restarts or redeployments can remove local accounts, sessions, uploaded images, model files, and history. Use a managed persistent database and object storage before promising permanent user accounts or history.

## Tests

Run the complete regression suite before deployment:

```powershell
python -m unittest discover -v
```

The test suite covers image pipelines, AI safety helpers, quality evaluation, Professional Enhancement behavior, Pro Studio state, and database/history behavior.

## Project Author

**Rohaid Ali**  
BS Computer Science, NUML University, Peshawar Campus

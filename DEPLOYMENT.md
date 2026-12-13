# NEXORA Deployment Readiness Checklist

This guide prepares the current `ml-engine-optimization` branch for a later deployment. It does **not** deploy, merge, or change hosting.

## 1. Before publishing

- [ ] Run `python -m unittest discover -v` locally and confirm every test passes.
- [ ] Launch locally with `python -m streamlit run app.py`.
- [ ] Test sign-up, login, logout, remembered sessions, and account settings.
- [ ] Test each enhancement mode, including Professional Enhancement.
- [ ] Test upload limits, invalid files, PNG/JPEG downloads, zoom, and Pro Studio.
- [ ] Test history ownership, manual deletion, and 48-hour expiry.
- [ ] Confirm the target branch and commit in GitHub before publishing.
- [ ] Confirm that no local database, user data, model weights, passwords, or API keys are committed.

## 2. Streamlit Community Cloud

1. Open Streamlit Community Cloud and select **New app**.
2. Choose the NEXORA GitHub repository.
3. Select the intended deployment branch. The active development branch is `ml-engine-optimization`; do not assume it is the production branch.
4. Set the main file path to `app.py`.
5. Deploy only after reviewing the build log and confirming the app starts.
6. Open the deployed URL and repeat the smoke tests in section 1.

Keep `requirements.txt` at the repository root. Model files should not be committed unless their licensing and repository-size implications have been reviewed.

## 3. Important cloud-storage limitation

The current app stores SQLite data in `nexora.db`, image history in `uploads/` and `outputs/`, and downloaded ONNX models in `models/`.

These are local filesystem paths. On Streamlit Community Cloud, local files are not a durable storage service and may be lost when the app restarts, rebuilds, or moves to another container.

Before presenting NEXORA as a production service with permanent accounts or history:

- Move the database to a managed persistent database such as PostgreSQL.
- Move original and enhanced images to persistent object storage.
- Store only object keys and metadata in the database.
- Add retention cleanup to the persistent storage layer.
- Keep secrets in the hosting platform's secrets manager, never in Git.
- Review user-data access rules and backup/restore procedures.

Until this work is complete, describe the current 48-hour history as temporary application storage, not guaranteed permanent cloud storage.

## 4. Resource and model considerations

- Professional Enhancement selects **Best quality (very slow)** only for that mode.
- Other enhancement modes keep their own model selection and processing behavior.
- CPU inference can be slow on small cloud instances and modest laptops.
- 4K output can require substantial RAM even when tiled AI inference is used.
- Check the hosting plan's memory, CPU, request timeout, and storage limits before enabling large-image workloads.
- Do not promise a fixed processing time or guaranteed 4K success on every hosting tier.

## 5. Release verification

After a future deployment:

- [ ] Confirm the app URL opens without a build/runtime error.
- [ ] Confirm login and account creation work.
- [ ] Upload a small JPG and a PNG.
- [ ] Run Fast Enhancement and Smart Auto.
- [ ] Run Professional Enhancement only after confirming the high-quality model is available.
- [ ] Check the before/after viewer and full-resolution downloads.
- [ ] Open Pro Studio and test Apply, Reset, Undo/Redo, and export.
- [ ] Open History and check the database health panel.
- [ ] Review hosting logs for missing models, memory errors, and SQLite/storage errors.

## 6. Rollback

If a release is unstable:

1. Stop further changes to the production branch.
2. Select the last known-good deployment commit in the hosting dashboard or revert the faulty commit through Git.
3. Confirm the previous version starts successfully.
4. Re-run the smoke tests.
5. Investigate the failed release on a separate development branch.

Never delete or replace the only copy of the SQLite database or user images during rollback. Back them up first if the deployment environment provides persistent storage.

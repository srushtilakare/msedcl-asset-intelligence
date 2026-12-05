# MSEDCL Asset Intelligence — Operator User Guide

> Step-by-step operational guide for survey teams using the browser UI (`http://localhost:3000`).

1. **Create Infrastructure Hierarchy:**
   - Open **Substations** -> click **Add Substation** (enter Name & exact `Substation Code`).
   - Open that substation -> click **Add Feeder** (enter Name & exact `Feeder Code`; HT and LT workspaces are created automatically).
2. **Create Survey & Register Drone Data:**
   - Select **HT** or **LT** workspace -> click **Create Survey**.
   - Inside **Input Data**, click **Browse Local Folder**, select the folder containing DJI `.MP4`/`.MOV` and matching `.SRT` files, and click **Scan & Validate Folder**.
   - Review matched pairs, duration, recording sessions, warnings, and resolve any blocking errors before processing.
3. **Configure & Start Processing:**
   - Open **Processing** tab -> choose preset (**Quick Test** for short smoke tests, **Balanced** for routine runs, or **Accuracy Priority** for higher coverage on dense corridors).
   - Click **Complete Automation** (or **Detection Only** if testing without classifier weights).
4. **Monitor Live Execution:**
   - Watch **Job Monitor** stages, actual FPS, elapsed/remaining time, live annotated detection stream, and **Partial Annotated Video** playback/download while the run completes. Click **Cancel** cleanly anytime to abort safely while retaining valid partial outputs.
5. **Inspect Assets & Perform Manual Review:**
   - Open **Asset Inventory** to filter poles by class, coordinate status, review status, or material.
   - Open **Geolocation Review** and **Classification Review** to inspect full-pole crops, top-view crops, alternative frames, neighboring SRT coordinate clusters, and explicit review reasons.
   - Make authorized corrections (`11kv_pole`, `33kv_pole`, `lt_pole`, `dtc`, manual `ht_lt_composite`, `PSC`/`RSJ` material, coordinates, or clearer full-pole frame) or approve/reject/flag duplicate items.
6. **Generate & Download Final Deliverables:**
   - Open **Exports** -> choose policy (**Draft — Proposed + Reviewed** or **Final — Approved Assets Only**) and click **Regenerate Final Exports** after completing reviews.
   - Download individual **HT / LT / DTC / HT-LT Composite** 115-column Excel files, class-wise or combined **Image ZIPs**, **GIS (GeoJSON/KML)**, **Export Validation Report**, or **Complete Survey Deliverables ZIP**.

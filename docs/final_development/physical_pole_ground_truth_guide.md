# Physical Pole Ground-Truth Preparation & Evaluation Guide

This guide explains how any project team member can prepare a clean ground-truth dataset from drone survey clips and evaluate our system's actual detection, tracking, and physical pole deduplication accuracy offline.

---

## 1. Selecting Representative Drone Recordings

Pick short, representative segments (for example 20–60 seconds, or 1–3 consecutive video clips) covering the real challenges seen in MSEDCL surveys:
- Clear isolated poles (11kV, 33kV, LT, DTC).
- Two closely spaced / parallel double-pole structures standing next to each other.
- Distant/small poles and partially visible poles near video frame edges.
- Consecutive clips where a pole appears near the end of Clip 1 and again at the start of Clip 2.
- Empty stretches with no poles (fields/roads) so false positives can also be measured fairly.

---

## 2. Identifying Poles and Assigning Stable Identities

Every **real physical pole** gets **one permanent ID** for the entire survey annotation file—for example `GT-POLE-001`, `GT-POLE-002`, `GT-POLE-003`.

- **Rule 1 (Same pole across frames & clips):** If `GT-POLE-001` is visible on frames 12, 24, and 36 of `DJI_001.MP4` and then again on frame 3 of `DJI_002.MP4`, use `GT-POLE-001` on **every** one of those rows!
- **Rule 2 (Two nearby poles):** Even if two poles stand side-by-side or overlap visually in the image, give them **different IDs** (`GT-POLE-001` and `GT-POLE-002`) in the same frame. Never share the same ID between two physical structures.
- **Rule 3 (Same pole twice in one frame):** Never assign the same `gt_pole_id` to two boxes in the same frame.

---

## 3. Recording Observations (Full View, Top View, Empty Frames, Completeness)

For each visible observation of a pole in an annotated frame:
- `session_id`: e.g. `session_001`
- `source_video`: exact clip filename (e.g. `DJI_001.MP4`)
- `source_frame_index`: 0-based frame index inside that clip
- `bounding_box`: pixel box `[x1, y1, x2, y2]` around the visible pole
- `observation_type` (optional): `"full_view"` (oblique/side view showing pole height/crossarm) or `"top_view"` (overhead view near nadir)
- `pole_class` (optional): e.g. `"11kv_pole"`, `"33kv_pole"`, `"dtc"`, `"lt_pole"`

### Verified Empty Frames vs Unannotated Frames
- If you inspected a frame and confirmed **zero poles are present**, list it under `annotation_completeness.explicit_empty_frames` (in JSON) or add a CSV row with `verification_status=verified_empty` and an empty `gt_pole_id`.
- Frames you did **not** inspect should NOT be listed as empty; leave them unannotated so the evaluator marks predictions on those frames as `unevaluable` instead of falsely calling them false positives!

### Marking Incomplete Segments Honestly
- Set `annotation_completeness.is_full_survey_complete` to `true` **only** if you verified every frame of every clip in the survey.
- Otherwise set `is_full_survey_complete` to `false` and list the exact `[start_source_frame, end_source_frame]` ranges reviewed under `annotation_completeness.reviewed_clips`.

---

## 4. Synthetic Example Annotation File (`ground_truth_example.json`)

> **Note:** This example contains **synthetic placeholder coordinates**, not real company survey results.

```json
{
  "schema_version": "1.0",
  "survey_id": "synthetic_demo_01",
  "dataset_label": "synthetic_team_example",
  "real_accuracy_measured": true,
  "annotation_completeness": {
    "status": "exhaustively_reviewed_segments",
    "is_full_survey_complete": false,
    "reviewed_clips": [
      {
        "session_id": "session_001",
        "source_video": "clip_01.mp4",
        "start_source_frame": 0,
        "end_source_frame": 20,
        "exhaustive": true
      },
      {
        "session_id": "session_001",
        "source_video": "clip_02.mp4",
        "start_source_frame": 0,
        "end_source_frame": 10,
        "exhaustive": true
      }
    ],
    "explicit_empty_frames": [
      {
        "session_id": "session_001",
        "source_video": "clip_01.mp4",
        "source_frame_index": 15,
        "verified": true
      }
    ]
  },
  "annotations": [
    {
      "gt_pole_id": "GT-POLE-001",
      "session_id": "session_001",
      "source_video": "clip_01.mp4",
      "source_frame_index": 0,
      "bounding_box": [300.0, 100.0, 360.0, 480.0],
      "pole_class": "11kv_pole",
      "observation_type": "full_view",
      "verification_status": "verified"
    },
    {
      "gt_pole_id": "GT-POLE-002",
      "session_id": "session_001",
      "source_video": "clip_01.mp4",
      "source_frame_index": 0,
      "bounding_box": [820.0, 120.0, 880.0, 490.0],
      "pole_class": "lt_pole",
      "observation_type": "full_view",
      "verification_status": "verified",
      "notes": "Second distinct nearby pole in same frame"
    },
    {
      "gt_pole_id": "GT-POLE-001",
      "session_id": "session_001",
      "source_video": "clip_02.mp4",
      "source_frame_index": 2,
      "bounding_box": [310.0, 220.0, 390.0, 300.0],
      "pole_class": "11kv_pole",
      "observation_type": "top_view",
      "verification_status": "verified",
      "notes": "Same physical pole in consecutive Clip 2 overhead view"
    }
  ]
}
```

---

## 5. Running the Evaluation Utility

Run offline against saved `data/processed/<survey_id>` artifacts (works without starting the backend API or repeating AI model inference):

```powershell
.venv\Scripts\python.exe scripts\evaluate_physical_assets.py `
  --ground-truth path\to\ground_truth.json `
  --artifacts data\processed\<survey_id> `
  --output data\outputs\<survey_id>\evaluation
```

To compare multiple configurations (e.g. baseline vs adaptive + tiled vs Phase 4B/4C grouping):

```powershell
.venv\Scripts\python.exe scripts\evaluate_physical_assets.py `
  -g path\to\ground_truth.json `
  -a data\processed\<run_tuned> `
  --baseline data\processed\<run_baseline> `
  --compare data\processed\<run_high_coverage> `
  --labels baseline tuned high_coverage `
  -o data\outputs\benchmark_eval
```

---

## 6. How to Read the Generated Reports

- **`physical_asset_evaluation_summary.csv` & `.json`**: Overall Precision, Recall, F1, Review Rate, plus observation and tracking metrics (`identity_switches`, `track_fragmentations`).
- **`missed_physical_poles.csv`**: Real physical poles in ground truth that received **0 matching predicted observations**.
- **`duplicate_asset_records.csv`**: Extra predicted asset rows that duplicated a physical pole already counted in a primary 1-to-1 match.
- **`incorrect_asset_merges.csv`**: Single predicted assets that accidentally combined observations from **2 or more** distinct physical poles.
- **`incorrect_asset_splits.csv`**: Single physical poles fragmented across **2 or more** separate predicted asset rows.
- **`unevaluable_assets.csv`**: Predicted assets whose observations fall only on unannotated frames (kept separate so they are not miscounted as false positives).

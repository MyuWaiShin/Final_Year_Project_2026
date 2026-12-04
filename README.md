# Failure Detection and Recovery in Robotic Arm Grasp

**Final Year Project · BEng (Hons) Robotics and Mechatronics · Middlesex University London · 2025–2026**

An autonomous pick-and-place pipeline for a **UR10 arm with an RG2 gripper and an OAK-D Lite camera**. It checks every grasp, detects when it has failed, and recovers by itself without a human stepping in.

📖 **Full development blog:** [myuwaishin.github.io/final-year-blog](https://myuwaishin.github.io/final-year-blog)

[![Final demo: full autonomous pick-and-place pipeline](https://img.youtube.com/vi/xzWAr3w7GLQ/hqdefault.jpg)](https://www.youtube.com/watch?v=xzWAr3w7GLQ)

*▶ Final demo on the real UR10*

---

## Results

Tested on real hardware:

| Component | Result | Target |
|---|---|---|
| Grasp classifier | **92% accuracy, 100% recall** (n = 50) | 85% |
| ArUco navigation | **92%** aligned within the graspable zone (11 / 12) | — |
| Autonomous recovery | **93%** success rate (13 / 14) | 75% |

## How the pipeline works

```
1. explore()   Sweep the workspace from a scan pose to find the target (ArUco / YOLO)    [once]
2. navigate()  Hover above the object, align the gripper to its orientation           ┐
3. grasp()     Descend, close the gripper, check jaw width and force contact          │
4. verify()    Rise to clearance height and classify the gripper view: empty/holding  ├ retry loop
5. transit()   Carry to the drop zone, watching for the object slipping out           │
6. release()   Descend, open the gripper, return to the scan pose                     │
   recover()   On any failure: open, rise, run a search circle, re-find the object   ┘
```

**Two-layer failure detection**
1. **Hardware check:** the gripper's analogue width signal catches complete misses the moment the jaws close.
2. **Visual check:** a YOLO classifier looks into the jaws from clearance height to confirm the object is really held. This catches cases where the gripper closes on something but the object isn't actually between the jaws.

**Key finding:** classifier confidence was 55–85% when the camera was below 150 mm, but 99–100% at 400 mm clearance. So the pipeline always verifies from clearance height.

## Engineering notes

- **Custom robot communication.** The robot is controlled with raw URScript over port 30002, plus a background thread that decodes the UR binary state stream (joint data, TCP pose, gripper voltage, force bit). RTDE was dropped after it caused unpredictable 10-second reconnect hangs on this setup.
- **Eye-in-hand calibration.** The camera is mounted on the arm, and ChArUco hand-eye calibration converts camera detections into robot coordinates.
- **Dataset pipeline.** Training images were annotated automatically with GroundingDINO, then used to train and compare YOLOv8n and YOLO26n detection and classification models.
- **Safety.** Every motion stage has a debug mode that waits for operator confirmation, and there are scripts to record safe workspace limits.

## Repository structure

| Folder | Contents |
|---|---|
| [`full_pipeline/`](full_pipeline/) | **Final system.** `main.py` orchestrator plus one module per stage ([stage details](full_pipeline/README.md)) |
| [`Calibration/eye_in_hand/`](Calibration/eye_in_hand/) | Hand-eye calibration: pose collection, solving and verification |
| [`Object Detection Pipeline/`](Object%20Detection%20Pipeline/) | Data collection, frame extraction and auto-annotation (V1 → V3), plus inference tests |
| [`Train/`](Train/) · [`perception/`](perception/) | YOLO training scripts and model comparison runs |
| [`UR10/`](UR10/) | Early hardware experiments: gripper control, slip detection, safety guard |
| [`Pick_Target/`](Pick_Target/) | Early pick experiments: ArUco picking and pose estimation |
| [`CLIP_post_grab/`](CLIP_post_grab/) | Explored a CLIP linear probe for grasp verification (compared against YOLO) |
| [`docs/`](docs/) | [Environment setup guide](docs/setup/SETUP.md), project presentations and the scripts that generate them |

## Running it

Requires a UR10 with an RG2 gripper and an OAK-D Lite camera on the same network.

```bash
# Debug mode: asks for confirmation before each stage
python full_pipeline/main.py

# Autonomous mode
python full_pipeline/main.py --autonomous
```

> ⚠️ This code moves a real industrial robot. Check the robot IP, the saved poses in `full_pipeline/data/` and the safety limits before running, and always keep the emergency stop within reach.

## Tech stack

Python · URScript · OpenCV (ArUco / ChArUco) · Ultralytics YOLO (v8n, 26n) · GroundingDINO · CLIP · DepthAI (OAK-D Lite)

## Author

**Myu Wai Shin**: Robotics & Mechatronics Engineer
[LinkedIn](https://www.linkedin.com/in/myu-wai-shin-0bb3b2295/) · [Blog](https://myuwaishin.github.io/final-year-blog) · [GitHub](https://github.com/MyuWaiShin)

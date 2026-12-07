# webcam-gaze-aac

Empirical benchmark of **commodity-webcam 3D gaze estimation** (`MPIIFaceGaze`, 15-subject Leave-One-Subject-Out protocol, CPU inference via `ONNX Runtime`) designed to derive physical angular error bounds ($\theta_{p95}$) for **low-luminance E-Tran assistive communication boards** (ALS and brainstem stroke support).

> **Status:** Experimental specification finalized ([SPEC.md](SPEC.md)). Phase 1 covers data auditing, subject-disjoint LOSO baselines (`B0_HeadPose_Only`, `B1_Classic_Iris`), multimodal CNN + head-pose training (`M2_CNN_Multimodal`), and `ONNX Runtime` CPU (`FP32` / `INT8`) stratification before Phase 2 UI implementation.

## Research Question

> *On commodity 720p laptop webcams without infrared illumination (~21–24 px iris width at 600 mm, ~0.39 sub-pixel per degree of eye rotation), how much angular error (`°`) do head-pose coupling, few-shot personal calibration (5–9 points), and `INT8` CPU quantization introduce across unseen subjects (`15-fold LOSO`), and what minimum target subtense $W_{\min} = 2d\tan(\theta_{p95})$ guarantees reliable low-false-alarm assistive communication?*

## Planned Structure

```text
webcam-gaze-aac/
├── SPEC.md                 # Full experimental & optical specification
├── data/                   # Local MPIIFaceGaze cache & SHA-256 manifest (gitignored)
├── src/                    # Data audit, LOSO folds, baselines, PyTorch -> ONNX pipeline
├── results/                # Versioned JSON metrics, bootstrap 95% CIs & stratification
└── latex/                  # Short scientific report & 300 DPI figures
```

## License & Dataset Governance

- **Source code:** [MIT License](LICENSE).
- **Dataset notice:** `MPIIFaceGaze` / `MPIIGaze` (Zhang et al., Max Planck Institute for Informatics) is used strictly under its non-commercial academic research license. This repository is a research and engineering prototype and does **not** constitute a certified medical device.

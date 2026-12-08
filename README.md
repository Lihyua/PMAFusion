<h1 align="center">PMAFusion</h1>

<p align="center"><strong>Causal Bounded-State Infrared–Visible Video Fusion via Modality-Asymmetric Predictive Memory</strong></p>

<p align="center">
  <strong>Xilai Li</strong><sup>∗</sup> · <strong>Haoyu Li</strong><sup>∗</sup> · Chusheng Fang · Yang Liu · Tao Ye · <strong>Xiaosong Li</strong><sup>†</sup><br>
  <sub>∗ Equal contribution &nbsp; · &nbsp; † Corresponding author</sub>
</p>

<p align="center">
  <a href="#video-comparison">Video</a> ·
  <a href="#how-predictive-memory-works">Predictive memory</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#paper-figures">Paper figures</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#training">Training</a> ·
  <a href="weights/pmafusion.pth">Download weights</a>
</p>

## Video comparison

<a href="assets/video/photo-0304-02.mp4"><img src="assets/video/preview.gif" width="100%" alt="VTMOT sequence photo-0304-02. Infrared and visible input crops, past and current PMAFusion outputs, and the same region from four fusion methods."></a>

[▶ Play the 10-second video](assets/video/photo-0304-02.mp4) · VTMOT · `photo-0304-02`

The outlined region is shown for both inputs and all four fusion methods. PMAFusion uses HASOP-Prox for this sequence.

## How predictive memory works

![Read, fuse and write across consecutive frames. The model reads 12 infrared and 16 visible memory slots from earlier frames, fuses the current pair, then writes more of a new feature when its prediction error is large.](assets/gallery/memory-cycle.webp)

<details>
<summary><strong>Inference cost at 640 × 480</strong></summary>

**0.755 M** parameters · **455.620 G** FLOPs per frame · **37.933 FPS** with fixed parameters.

</details>

## Architecture

<a href="assets/figures/architecture.pdf"><img src="assets/gallery/architecture.webp" width="100%" alt="PMAFusion architecture showing the two memory banks, discrepancy-controlled state updates, the fusion head and optional online adaptation."></a>

<details>
<summary><strong>Architecture components</strong></summary>

| Component | Role |
| --- | --- |
| P-MAM | Maintains 12 pooled infrared thermal tokens and 16 high-gradient visible tokens. Prediction error determines how much of each stored feature to retain. |
| Source-convex fusion head | Gates historical context where the scene changes and blends the current infrared and visible inputs. |
| HASOP-Prox | Optionally adapts parameters online using a gradient subspace, triggered projection and proximal anchoring. |

</details>

<a name="paper-figures"></a>

## Overview & Visual Comparison

<table>
  <thead>
    <tr><th width="46%" align="center">Graphical abstract</th><th width="54%" align="center">Qualitative comparison</th></tr>
  </thead>
  <tbody>
    <tr>
      <td width="46%" valign="top" align="center">
        <a href="assets/figures/graphical-abstract.pdf"><img src="assets/gallery/graphical-abstract.webp" width="100%" alt="Graphical abstract showing the predictive memory, fusion head and optional adaptation."></a><br>
        <a href="assets/figures/graphical-abstract.pdf">Open original PDF</a>
      </td>
      <td width="54%" valign="top">
        <a href="assets/figures/fusion-results.pdf"><img src="assets/gallery/fusion-results.webp" width="100%" alt="HDO comparison of pedestrians in low light."></a><br>
        <sub><strong>HDO</strong> · Pedestrians in low light</sub><br>
        <a href="assets/figures/fusion-results-vtmot.pdf"><img src="assets/gallery/fusion-results-vtmot.webp" width="100%" alt="VTMOT comparison in a crowded indoor scene."></a><br>
        <sub><strong>VTMOT</strong> · Crowded indoor scene</sub><br>
        <a href="assets/figures/fusion-results-m3svd.pdf"><img src="assets/gallery/fusion-results-m3svd.webp" width="100%" alt="M3SVD comparison of a nighttime street scene."></a><br>
        <sub><strong>M3SVD</strong> · Nighttime street scene</sub>
      </td>
    </tr>
  </tbody>
</table>

## Quick start

Run from the project root with **Python 3.10+** and **PyTorch 2.x**. The trained model is included at [weights/pmafusion.pth](weights/pmafusion.pth). The command below uses a CUDA-enabled PyTorch build.

Place aligned infrared frames in `data/test/infrared/SEQUENCE/` and visible frames in `data/test/visible/SEQUENCE/`. Use the same sequence name and corresponding frame numbers in both folders.

```bash
python -m pip install -r requirements.txt
python sanity_check.py
python test.py --opt options/test_pmafusion.yml --online-mode none --output results/demo --device cuda:0
```

The demo loads `weights/pmafusion.pth` by default and writes one fused PNG per pair to `results/demo/SEQUENCE/`, using the visible frame’s filename stem. The runner sorts each stream in natural filename order, reads grayscale frames in chronological clips of up to four and carries its memory between clips. Use `--device cpu` for CPU inference.

<details>
<summary><strong>Multiple sequences, online adaptation and checking results</strong></summary>

Use `--ir-dir` and `--vis-dir` to point to another pair of roots. Place each independent video in its own subdirectory. The runner resets the frame memory at sequence boundaries. When using online adaptation, add `--reset-model-per-sequence` to restore the checkpoint and the online optimizer for each new video.

```bash
python test.py --opt options/test_pmafusion.yml \
  --ir-dir data/test/infrared --vis-dir data/test/visible \
  --online-mode hasop --reset-model-per-sequence --output results/adaptive --device cuda:0
```

Table 1 of the paper uses the detail-enhanced output with HASOP-Prox enabled. The quick-start command uses fixed network parameters. The test runner also accepts `--online-mode sgd` for the SGD comparison.

The output root contains `online_log.csv` with per-clip timings and `metadata.json` with the selected mode, frame count and measured throughput. Run `python sanity_check.py` for the CPU checks on memory, output bounds and online updates.

</details>

## Training

The aligned infrared and visible frames provide supervision. Organize your training and validation pairs as follows. Use zero-padded frame numbers and at least four paired frames per training sequence.

```text
data/
├── train/
│   ├── infrared/SEQUENCE/FRAME.png
│   └── visible/SEQUENCE/FRAME.png
└── val/
    ├── infrared/SEQUENCE/FRAME.png
    └── visible/SEQUENCE/FRAME.png
```

```bash
python train.py --opt options/train_pmafusion.yml --device cuda:0
```

The [training configuration](options/train_pmafusion.yml) uses four-frame clips, 256 × 320 center crops, batch size 1 and one million iterations. Training follows the temporal order of each video. The model writes weights, training states and logs under `experiments/PMAFusion/`.

<details>
<summary><strong>Resume, fine-tune, or evaluate your checkpoint</strong></summary>

**Resume.** Pass a saved training state and keep the model files from the same iteration in the run's `models/` directory. The released weight can initialize a new run. A full resume uses the training state saved by your own run.

```bash
python train.py --opt options/train_pmafusion.yml \
  --resume experiments/PMAFusion/training_states/state_iter_2000.pth --device cuda:0
```

**Fine-tune.** Copy the training YAML and set `path.pretrain_network` to the weights you want to start from. Set the output paths under `path` to a new experiment directory, then pass the copied YAML to `train.py --opt`.

**Evaluate.** Pass your generator weights directly to the test runner.

```bash
python test.py --opt options/test_pmafusion.yml \
  --checkpoint experiments/PMAFusion/models/net_iter_2000.pth \
  --online-mode none --output results/custom --device cuda:0
```

</details>

## License

See the [MIT License](LICENSE).

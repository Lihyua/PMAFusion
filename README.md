<p align="center"><strong>Published at AAAI 2027</strong></p>

<h1 align="center">PMAFusion</h1>

<p align="center"><strong>Causal Bounded-State Infrared–Visible Video Fusion via Modality-Asymmetric Predictive Memory</strong></p>

<p align="center">
  Xilai Li<sup>*</sup> · Haoyu Li<sup>*</sup> · Chusheng Fang · Yang Liu · Tao Ye · Xiaosong Li<sup>†</sup><br>
  <sub>* Equal contribution &nbsp; · &nbsp; † Corresponding author</sub>
</p>

<p align="center">
  <a href="#video-comparison">Video</a> &nbsp;·&nbsp;
  <a href="#predictive-memory">Predictive memory</a> &nbsp;·&nbsp;
  <a href="#qualitative-results">Results</a> &nbsp;·&nbsp;
  <a href="#quick-start">Quick start</a> &nbsp;·&nbsp;
  <a href="weights/pmafusion.pth">Weights</a> &nbsp;·&nbsp;
  <a href="#training">Training</a>
</p>

## Video comparison

**Hand motion at the checkout** · VTMOT · `photo-0304-02` · HASOP-Prox

[![Earlier and current fused frames above four synchronized crops of the hand over the shopping cart.](assets/readme/comparison.webp)](assets/video/photo-0304-02.mp4)

[▶ Play the 10-second video](assets/video/photo-0304-02.mp4)

<a name="how-predictive-memory-works"></a>

## Predictive memory

**Click a frame below** to see which memory state PMAFusion reads, how it fuses the current infrared–visible pair, and which state it writes for the next frame.

<details name="predictive-memory-frames">
<summary><strong>Frame T−2</strong></summary>

<img src="assets/readme/memory-t-minus-2.webp" width="100%" alt="Read the memory through T−3, fuse the infrared and visible crops at T−2, and update the memory for T−1.">

</details>

<details name="predictive-memory-frames">
<summary><strong>Frame T−1</strong></summary>

<img src="assets/readme/memory-t-minus-1.webp" width="100%" alt="Read the memory through T−2, fuse the infrared and visible crops at T−1, and update the memory for T.">

</details>

<details name="predictive-memory-frames" open>
<summary><strong>Frame T</strong></summary>

<img src="assets/readme/memory-t.webp" width="100%" alt="Read the memory through T−1, fuse the infrared and visible crops at T, and update the memory for T+1.">

</details>

<details name="predictive-memory-frames">
<summary><strong>Frame T+1</strong></summary>

<img src="assets/readme/memory-t-plus-1.webp" width="100%" alt="Read the memory through T, fuse the infrared and visible crops at T+1, and update the memory for T+2.">

</details>

<details name="predictive-memory-frames">
<summary><strong>Frame T+2</strong></summary>

<img src="assets/readme/memory-t-plus-2.webp" width="100%" alt="Read the memory through T+1, fuse the infrared and visible crops at T+2, and update the memory for T+3.">

</details>

[Download the interactive demo (ZIP)](assets/readme/interactive-demo.zip?raw=1) and open `PMAFusion.html` to step through the frames with the player controls.

![PMAFusion efficiency: 0.755 M parameters, 455.620 G FLOPs per frame and 37.933 FPS.](assets/readme/efficiency.webp)

<sub>Paper, Table 3 · 640 × 480 · streaming inference with fixed parameters.</sub>

<a name="architecture"></a>

<details>
<summary><strong>Architecture and graphical abstract</strong></summary>

[![Source-convex fusion head and optional HASOP-Prox online adaptation.](assets/gallery/architecture.webp)](assets/figures/architecture.pdf)

[![Graphical abstract of streaming fusion with bounded memory.](assets/gallery/graphical-abstract.webp)](assets/figures/graphical-abstract.pdf)

</details>

<a name="paper-figures"></a>

## Qualitative results

[![HDO · Pedestrians in low light.](assets/gallery/fusion-results.webp)](assets/figures/fusion-results.pdf)

<details>
<summary><strong>View VTMOT and M3SVD comparisons</strong></summary>

[![VTMOT · Crowded indoor scene.](assets/gallery/fusion-results-vtmot.webp)](assets/figures/fusion-results-vtmot.pdf)

[![M3SVD · Nighttime street scene.](assets/gallery/fusion-results-m3svd.webp)](assets/figures/fusion-results-m3svd.pdf)

</details>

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

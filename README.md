# Scene classification with frozen ImageNet features

Yufan Yao · DSCI 552 · GitHub: yufanyao-cloud

[Open the complete notebook](notebook/Final_Project.ipynb)

## Download and place the course data

From the DSCI 552 course site, open the data attachments provided with the Final Project and download `seg_train.zip` and `seg_test.zip`. Access may require a course login. The archives and trained checkpoints are stored outside this repository.

Keep the archive contents as supplied. Extract `seg_train.zip` directly into `DATA_DIR` because it already contains a top-level `seg_train` folder. Extract `seg_test.zip` into a `seg_test` folder inside `DATA_DIR` because that archive opens directly to the class folders. Leave every extracted directory and filename unchanged.

```text
DATA_DIR/
  seg_train/buildings/buildings/0.jpg
  seg_test/sea/24044.jpg
```

Set `DATA_DIR` near the top of the notebook to the parent of `seg_train` and `seg_test`. It defaults to the repository's `data` folder and can point to an absolute path on a local or mounted drive. Both splits contain the seven course classes. The notebook creates validation data from the training split.

## Reproduce the training run

1. Start with a fresh checkout and place the course data as described above. The recorded run used Ubuntu under WSL2 with Python 3.12, TensorFlow 2.22.0, and an NVIDIA RTX 5070 Ti Laptop GPU.
2. From the repository root in Ubuntu, create an environment and register its notebook kernel.

   ```bash
   nvidia-smi
   python3.12 -m venv .venv
   source .venv/bin/activate
   python -m pip install -r requirements.txt
   python -m ipykernel install --user --name scene-gpu --display-name "TensorFlow GPU (WSL2)"
   python -m jupyter lab
   ```

3. Open `notebook/Final_Project.ipynb`, select **TensorFlow GPU (WSL2)**, and run all cells in order. In VS Code, open the repository in the WSL window before selecting the kernel. The first code cell verifies TensorFlow GPU execution. Internet access is needed on the first run to download ImageNet weights.
4. Compare the new [metrics table](results/gpu_relu32/required_metrics.csv) and [training records](results/gpu_relu32/training_records.csv) with the committed results. The notebook writes metrics and figures to `results/gpu_relu32/` and generates weights under `models/gpu_relu32/`. Use a fresh checkout for a full retrain because the notebook can reuse completed local checkpoints. The seed is fixed at 552. GPU and software differences can change scores slightly.

## Experiment


- 1(a) and 1(b). The notebook reads seven class folders in each split, resizes to 224 x 224 RGB, uses one-hot targets and samples 20% per class for validation after the duplicate audit. Fractional counts round up.
- 1(c)(i). ResNet50, ResNet101, EfficientNetB0 and VGG16 use frozen penultimate ImageNet features. ResNet101 covers the ResNet100 entry in the assignment handout.
- 1(c)(ii). Cropping, zoom, rotation, horizontal flipping, contrast and translation apply only during training.
- 1(c)(iii). BatchNorm tracks moving statistics with scale and offset disabled. Dropout is 20%. The only trainable layer is a seven-unit Dense classifier with L2 regularization and ReLU, followed by softmax. Optimization uses Adam, categorical cross-entropy and batches of 32 in the revised experiment. A small initial kernel and a positive classifier bias reduce the risk of inactive ReLU outputs. The backbone uses mixed precision and the classifier computes float32 scores.
- 1(c)(iv). The limit is 100 epochs. Validation error is tracked from epoch 1. Training stops after at least 20 epochs and 10 consecutive epochs without improvement. Lower validation loss breaks ties. The best classifier and BatchNorm statistics are restored. Each model produces training and validation error curves.
- 1(c)(v). After all four runs, required_metrics.csv contains macro precision, recall, one-vs-rest AUC and F1 for all 12 model/split combinations. The last cell compares test metrics and reports ties and gaps.

## Results and reproducibility

The notebook uses seed 552. After the duplicate and overlap audit, the supplied 19,434 images yield 12,733 training, 3,187 validation and 3,400 test examples. Official test observations are retained. The data cell writes split counts and audit files.

The revised GPU run writes to `results/gpu_relu32/` and `models/gpu_relu32/`. Check `training_records.csv` for the measured device and mean epoch time. After each model completes training and evaluation, a completion record allows the next run to reuse the weights. An interrupted model starts again. Choose a fresh RUN_NAME when changing the architecture. Run all cells to generate the revised comparisons. The GPU results are available once `results/gpu_relu32/required_metrics.csv` has all 12 rows.

## Completed GPU experiment

[All 12 results](results/gpu_relu32/required_metrics.csv) · [Training records](results/gpu_relu32/training_records.csv)

| Model | Best epoch | Precision | Recall | AUC | F1 |
|---|---:|---:|---:|---:|---:|
| ResNet50 | 14 | 0.9296 | 0.9310 | 0.9950 | 0.9296 |
| ResNet101 | 10 | 0.9350 | 0.9351 | 0.9952 | 0.9349 |
| EfficientNetB0 | 13 | 0.9260 | 0.9263 | 0.9944 | 0.9253 |
| VGG16 | 17 | 0.9099 | 0.9021 | 0.9918 | 0.9035 |

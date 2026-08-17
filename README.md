# Satellite Land Cover Segmentation

A deep learning project for semantic segmentation of satellite imagery into land cover classes (e.g. vegetation, water, urban, bare soil), with support for change detection between images captured at different times.

## Features

- **Segmentation model** for classifying land cover types from satellite images
- **Change detection** to compare land cover across two time periods
- **Training & evaluation pipeline** with custom loss functions and metrics
- **Visualization tools** for inspecting predictions and results
- **Web app** (`app.py`) for interactive use

## Project Structure

```
├── app.py                 # Web app entry point
├── change_detection.py    # Land cover change detection between images
├── config.py               # Project configuration and hyperparameters
├── dataset.py              # Dataset loading and preprocessing
├── losses.py                # Custom loss functions
├── metrics.py               # Evaluation metrics
├── model.py                  # Model architecture
├── predict.py                # Run inference on new images
├── train.py                   # Training script
├── evaluate.py                # Model evaluation script
├── test_model.py               # Model unit tests
├── visualization.py            # Plotting and visualization utilities
├── utils/                       # Helper utilities
├── data/                         # Dataset (not tracked in git)
├── models/                        # Saved model checkpoints (not tracked in git)
├── outputs/                        # Generated outputs (not tracked in git)
├── results/                         # Evaluation results (not tracked in git)
├── reports/                          # Reports and summaries
└── requirements.txt                   # Python dependencies
```

## Setup

1. Clone the repository
   ```bash
   git clone https://github.com/muskanbhardwaj30/Satellite-Land-Cover-Segmentation.git
   cd Satellite-Land-Cover-Segmentation
   ```

2. Install dependencies
   ```bash
   pip install -r requirements.txt
   ```

3. Add your dataset to the `data/` folder (see `dataset.py` for expected format)

## Usage

**Train the model:**
```bash
python train.py
```

**Evaluate the model:**
```bash
python evaluate.py
```

**Run predictions on new images:**
```bash
python predict.py
```

**Run change detection between two images:**
```bash
python change_detection.py
```

**Launch the app:**
```bash
python app.py
```

## Notes

- Trained model weights are excluded from version control due to file size — see `.gitignore`. If you'd like to share a trained model, consider using [Git LFS](https://git-lfs.github.com/) or hosting it externally (e.g. Google Drive, Hugging Face Hub).
- Update `config.py` to adjust dataset paths, model hyperparameters, and training settings.

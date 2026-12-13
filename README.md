# License Plate Image Enhancement

Course project to enhance blurred LPBlur license plate images and compare them with their paired sharp references.

## Dataset

Download the approximately 110 MB dataset from [Google Drive](https://drive.google.com/file/d/1ygdpsYdFVUbDoBtcTpb-D0ag9g-ONi0S/view) and extract it into `data/raw/`. Keep the dataset out of regular Git commits; `data/` and generated `results/` should be listed in `.gitignore`.

## Project tasks

- Use at least **500 blurred/sharp pairs** and convert both images to grayscale consistently.
- Implement at least **four methods**, such as histogram equalization, CLAHE, gamma correction, unsharp masking, Wiener filtering, or Gaussian/median filtering.
- Compare enhanced and original blurred images with the sharp references using **PSNR, SSIM, and MSE**.
- Include visual comparisons of at least **10 examples**, results tables, a discussion, report, and presentation.

## Setup

Use Python 3.11. From the project folder:

```bash
python -m venv .venv
```

Activate the environment, then install the classical image-processing dependencies:

```bash
python -m pip install opencv-python numpy pandas scikit-image matplotlib
```

PyTorch and CUDA are not required unless you add a deep-learning extension.

## Project structure

```text
.
├── data/                         # Dataset files used by the project
│   ├── raw/                      # Original downloaded dataset; leave unchanged
│   └── processed/                # Validated grayscale pairs and selected subset
├── notebooks/
│   └── visualize_results.ipynb   # Inspect examples and create report figures
├── results/                      # Generated outputs; not committed
│   ├── enhanced/                 # Filtered images, organized by method
│   └── figures/                  # Side-by-side comparisons and charts
├── src/                          # Reusable project code
│   ├── prepare_dataset.py        # Match pairs, check files, convert to grayscale
│   ├── filters.py                # Define the enhancement methods and parameters
│   ├── enhance.py                # Apply each filter to the selected blurred images
│   └── evaluate.py               # Compare outputs to sharp targets; save PSNR, SSIM, MSE
├── .gitignore                    # Exclude dataset, generated outputs, and local files
└── README.md                     # Project overview, setup, and usage
```

The listed Python files are planned project files. Visualization will be done in the notebook.

Check the extracted dataset's folder and filename structure before implementing pair matching. Preserve each blurred image's link to its correct sharp reference. Keep original dataset files unchanged.

The assignment also links to the [LPDGAN project repository](https://github.com/haoyGONG/LPDGAN).

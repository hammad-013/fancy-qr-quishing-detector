# Detecting Quishing in Fancy QR Codes Using Structural Features

**Authors** · Hammad Shabbir and Mubashir Hassan · Namal University

This project estimates whether a stylized QR code contains a phishing URL. It analyzes the arrangement of dark and light modules without decoding the URL or contacting the destination server.

## How it works

1. **Reconstruct the grid.** The system locates the QR code and estimates its binary grid. If grayscale recovery fails, the enhanced pipeline tries alternative color channels, thresholds and multiple sample points per module. This helps with gradients, rounded modules and logo overlays.
2. **Repair structural patterns.** FAST restores finder, alignment, separator and timing patterns. The INFO step checks the two copies of the format information and repairs format and version fields where possible.
3. **Classify the grid.** LightGBM, XGBoost and Random Forest each score 24 structural features.

| Output | Interpretation |
|---|---|
| Score ≥ 0.5 | Predicted phishing (class 1) |
| Score < 0.5 | Predicted legitimate (class 0) |
| Unresolved | The system could not extract a usable feature vector. |

**A low score does not establish that a QR code is safe.** Each classifier returns its own prediction.

## Validation results

The grayscale baseline used 80,716 training records. RGB-aligned training used 82,736 records, split evenly between the two classes.

| Classifier | Grayscale styled | Grayscale degraded | RGB styled | RGB degraded |
|---|---:|---:|---:|---:|
| LightGBM | 75.18% | 68.83% | 75.65% | 71.87% |
| XGBoost | 74.25% | 67.99% | 74.60% | 71.15% |
| Random Forest | 74.16% | 68.08% | 74.10% | 70.66% |

## Testing results

| Classifier | Condition | Accuracy | Coverage | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|---:|
| LightGBM | Styled | **74.99%** | 99.38% | **78.46%** | 69.76% | **73.86%** |
| XGBoost | Styled | 73.83% | 99.38% | 76.52% | 69.67% | 72.94% |
| Random Forest | Styled | 73.32% | 99.38% | 74.99% | **70.94%** | 72.91% |
| LightGBM | Degraded | **71.64%** | 98.07% | **75.43%** | 67.22% | **71.09%** |
| XGBoost | Degraded | 70.70% | 98.07% | 73.73% | 67.46% | 70.46% |
| Random Forest | Degraded | 70.23% | 98.07% | 72.29% | **68.93%** | 70.57% |

## Quick start

Run commands from the repository root, where `predict.py` is located.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
(cd models && sha256sum -c weights.sha256)
python tests/test_reconstruction.py
python predict.py examples/demo.png
python predict.py examples/demo.png --generation both
```

The demo image contains inert text and has no phishing label. Use it to check that the pipeline runs. To test your own image with the RGB-aligned LightGBM model, replace the path below.

```bash
python predict.py path/to/qr.png --model LGBM
```

The default runs all three RGB-aligned classifiers.

## Results and files

- `results/grayscale_baseline/` — Results of the three models trained on 80,716 grayscale QR samples.
- `results/reconstruction/` — Comparison of the original and improved grid reconstruction methods on colored QR codes.
- `results/rgb_aligned/` — Results of the three models trained on 82,736 colored QR samples, along with comparisons against the original models.
- `models/` — All six trained models (three grayscale and three RGB-aligned).
- `data/processed/` — Extracted structural features used for training and evaluation.
- `output/` — Stores newly generated results without overwriting the existing ones.

## Output

Legitimate QR:

![Legit Output](Screenshots/legit.png)

Phishing QR:

![Phish Output](Screenshots/phish.png)

## Running Interface

```
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```
Then, open `http://localhost:8502/` in the browser.


All models use 24 structural features extracted from reconstructed QR grids. A fixed random seed of 42 is used during training to support reproducibility.
## Credits

- **Dataset** — A. Prasad and S. Chandra, [PhiUSIIL Phishing URL (Website)](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+website), UCI 967, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We filtered records, inverted the original labels and extracted QR structural features.
- **Feature implementation** — Based on [QRïS](https://arxiv.org/abs/2510.17175).
- **FAST repair** — Based on [ALFA](https://arxiv.org/abs/2601.06768).
- **QR encoder** — Includes Nayuki’s QR Code generator with its [MIT notice](encoder/qrcodegen.c).

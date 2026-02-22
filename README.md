# UnCRtainTS: Uncertainty Quantification for Cloud Removal in Optical Satellite Time Series

![banner](architecture.png)
>
> _This is the official repository for UnCRtainTS, a network for multi-temporal cloud removal in satellite data combining a novel attention-based architecture, and a formulation for multivariate uncertainty prediction. These two components combined set a new state-of-the-art performance in terms of image reconstruction on two public cloud removal datasets. Additionally, we show how the well-calibrated predicted uncertainties enable a precise control of the reconstruction quality._
----
This repository contains code accompanying the paper
> P. Ebel, V. Garnot, M. Schmitt, J. Wegner and X. X. Zhu. UnCRtainTS: Uncertainty Quantification for Cloud Removal in Optical Satellite Time Series. Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition Workshops, 2023.

For additional information:

* The publication is available in the [CVPRW Proceedings](https://openaccess.thecvf.com/content/CVPR2023W/EarthVision/papers/Ebel_UnCRtainTS_Uncertainty_Quantification_for_Cloud_Removal_in_Optical_Satellite_Time_CVPRW_2023_paper.pdf).
* The SEN12MS-CR-TS data set is accessible at the MediaTUM page [here](https://mediatum.ub.tum.de/1639953) (train split) and [here](https://mediatum.ub.tum.de/1659251) (test split).
* You can find additional information on this and related projects on the associated [cloud removal projects page](https://patrickTUM.github.io/cloud_removal/).

---

## Project Structure

```
Cloud-Removal/
├── data/
│   ├── dataLoader.py           # SEN12MSCRTS dataset class (preprocessed .npy)
│   └── preprocess_to_npy.py    # Script to convert raw .tif → .npy + cloud masks
├── model/
│   ├── parse_args.py           # CLI argument parser
│   ├── train_reconstruct.py    # Training script
│   ├── test_reconstruct.py     # Inference script
│   └── src/
│       ├── model_utils.py      # Model factory, save/load checkpoints
│       ├── losses.py           # Loss functions (MGNLL, etc.)
│       ├── utils.py            # General utilities
│       ├── backbones/          # Network architectures (UnCRtainTS, UTAE, UNet, etc.)
│       └── learning/           # Metrics and weight initialization
├── util/
│   ├── detect_cloudshadow.py   # Cloud/shadow mask detection
│   ├── dl_data.sh              # Dataset download script
│   └── utils.py                # Misc utilities
├── requirements.txt
└── .gitignore
```

---

## Installation

### 1. Dataset

Download the SEN12MS-CR-TS dataset via the shell script in [`./util/dl_data.sh`](./util/dl_data.sh) or from MediaTUM: [train split](https://mediatum.ub.tum.de/1639953), [test split](https://mediatum.ub.tum.de/1659251).

### 2. Environment

Create a virtual environment and install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The code uses **Python 3** and **PyTorch >= 2.8** with **CUDA**. Training on GPU is strongly recommended.

### 3. Preprocess Data (required)

The training pipeline works exclusively with preprocessed `.npy` files. After downloading the raw `.tif` dataset, convert it:

```bash
python data/preprocess_to_npy.py \
    --root ./images/SEN12MSCRTS \
    --output ./images/SEN12MSCRTS_npy \
    --workers 4 \
    --export_coverage ./util/precomputed
```

This will:
- Read each S2 `.tif` file and apply intensity normalization (`process_MS`)
- Compute cloud masks via `s2cloudless`
- Save preprocessed images as `.npy` (float16) and cloud masks to `--output` (default: `<root>_npy`)
- Optionally export per-split coverage statistics to `--export_coverage` for faster data loading

The output directory mirrors the same structure as the original, so it can be shared independently of the raw `.tif` files. The script is **resumable** — already processed files are skipped automatically.

---

## Usage

### Training

```bash
cd model
python train_reconstruct.py \
    --experiment_name my_experiment \
    --root1 ../images/SEN12MSCRTS_npy \
    --root2 ../images/SEN12MSCRTS_npy \
    --precomputed ../util/precomputed \
    --model uncrtaints \
    --input_t 3 \
    --region all \
    --epochs 20 \
    --lr 0.001 \
    --batch_size 4 \
    --gamma 1.0 \
    --scale_by 10.0 \
    --loss MGNLL \
    --covmode diag \
    --var_nonLinearity softplus \
    --block_type mbconv \
    --n_head 16 \
    --device cuda \
    --res_dir ./results
```

Key flags:
| Flag | Description | Default |
|------|-------------|---------|
| `--root1` | Path to preprocessed SEN12MS-CR-TS (train split) | `/home/data/SEN12MSCRTS` |
| `--root2` | Path to preprocessed SEN12MS-CR-TS (val/test splits) | `/home/data/SEN12MSCRTS` |
| `--precomputed` | Path to precomputed coverage statistics | `./util/precomputed` |
| `--model` | Architecture: `uncrtaints`, `utae`, `unet` | `uncrtaints` |
| `--input_t` | Number of input time points | `3` |
| `--loss` | Loss function: `l1`, `l2`, `GNLL`, `MGNLL` | `MGNLL` |
| `--min_cov` / `--max_cov` | Cloud coverage range for input sampling | `0.0` / `1.0` |
| `--device` | `cuda` or `cpu` | `cuda` |

For a full list, see `model/parse_args.py`.

### Testing

```bash
cd model
python test_reconstruct.py \
    --experiment_name my_experiment \
    --root2 ../images/SEN12MSCRTS_npy \
    --precomputed ../util/precomputed \
    --input_t 3 \
    --region all \
    --export_every 1 \
    --res_dir ./inference \
    --weight_folder ./results
```

The test script automatically loads the training configuration from `conf.json` in the experiment directory.

### Using the DataLoader Standalone

```python
import torch
from data.dataLoader import SEN12MSCRTS

dataset = SEN12MSCRTS(
    './images/SEN12MSCRTS_npy',
    split='train',
    region='all',
    n_input_samples=3,
    import_data_path='./util/precomputed'
)
dataloader = torch.utils.data.DataLoader(dataset, batch_size=4)

for batch in dataloader:
    print(batch['input']['S2'][0].shape)  # (B, C, H, W)
    break
```

### TensorBoard

Training and validation metrics are logged to TensorBoard:

```bash
tensorboard --logdir ./logs
```

---

## References

If you use this code, our models or data set for your research, please cite [this](https://openaccess.thecvf.com/content/CVPR2023W/EarthVision/papers/Ebel_UnCRtainTS_Uncertainty_Quantification_for_Cloud_Removal_in_Optical_Satellite_Time_CVPRW_2023_paper.pdf) publication:
```bibtex
@inproceedings{UnCRtainTS,
        title = {{UnCRtainTS: Uncertainty Quantification for Cloud Removal in Optical Satellite Time Series}},
        author = {Ebel, Patrick and Garnot, Vivien Sainte Fare and Schmitt, Michael and Wegner, Jan and Zhu, Xiao Xiang},
        booktitle = {Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition Workshops},
        year = {2023},
        organization = {IEEE},
        url = {"https://openaccess.thecvf.com/content/CVPR2023W/EarthVision/papers/Ebel_UnCRtainTS_Uncertainty_Quantification_for_Cloud_Removal_in_Optical_Satellite_Time_CVPRW_2023_paper.pdf"}
}
```
You may also be interested in our related works, which you can discover on the accompanying [cloud removal projects website](https://patrickTUM.github.io/cloud_removal/).


## Credits

This code was originally based on the [UTAE](https://github.com/VSainteuf/utae-paps) and the [SEN12MS-CR-TS](https://github.com/PatrickTUM/SEN12MS-CR-TS) repositories.

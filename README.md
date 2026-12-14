# Forest fire classifier

Spotting a forest fire early means spotting its **smoke**, often before any flame is visible. This project trains a classifier that sorts images and video frames into three classes:

| class | what it means |
|---|---|
| `fire` | visible flames |
| `no_fire` | nothing burning, including look-alikes: clouds, fog, sunsets, red objects |
| `start_fire` | a fire that is just starting, usually only a smoke plume |

The final model is a resnet18 pre-trained on ImageNet, fine-tuned on a dataset of 4248 images I assembled and cleaned for the task, with hyper-parameters chosen by Optuna. It classifies a video in real time even on a CPU. Grad-CAM shows where it looks, and a YOLO26s detector, trained separately, draws boxes around flames and smoke.

![The final model on the demo video](docs/video_demo.png)

## Results

On the 226 test images, which were never used for training or for choosing the model:

| model | accuracy | macro F1 | false alarms (of 126 `no_fire`) | missed smoke (of 82 `start_fire`) |
|---|---|---|---|---|
| **resnet18 + Optuna (final model)** | **0.850** | **0.810** | **6** | 21 |
| resnet18, starting settings | 0.854 | 0.789 | 8 | 16 |
| vit_b_16, starting settings | 0.881 | 0.809 | 5 | 12 |
| convnext_tiny, starting settings | 0.854 | 0.811 | 9 | 17 |
| efficientnet_b0, starting settings | 0.841 | 0.767 | 3 | 22 |
| resnet18 trained from random weights | 0.761 | 0.704 | 30 | 14 |

vit_b_16 is the most accurate, but resnet18 is about five times faster and works with Grad-CAM. On an RTX 2060 the final model reads, prepares and classifies **104 video frames per second on the GPU and 42 on the CPU**, so it runs in real time on both.

The YOLO26s detector reaches a **mAP50 of 0.745** (smoke 0.794, fire 0.697; mAP50-95 0.415) on 2153 D-Fire test images.

![Grad-CAM: smoke that the model misses](docs/gradcam_missed_smoke.png)

*Grad-CAM on smoke images that the final model calls `no_fire`: it looks at black borders, subtitles and the sky instead of the haze.*

## Quick start

You need Python 3.12; an NVIDIA GPU is recommended for training, everything else also runs on a CPU.

```bash
git clone https://github.com/7i77ux/forest-fire-classifier.git
cd forest-fire-classifier
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab
```

The trained models, the demo video and the notebooks with all their outputs come with the repository. **The image dataset does not**: part of it cannot be redistributed, see [Why the images are not in this repository](#why-the-images-are-not-in-this-repository). Without it you can read every notebook with its results and use the trained models; running notebooks 01 and 02 again needs the images in `data/train` and `data/test`. Notebook 03 only needs D-Fire, downloaded by hand.

| notebook | what it does | time on an RTX 2060 |
|---|---|---|
| `01_train_fire_classifier.ipynb` | explores the data, trains the baseline, compares sizes of training set, architectures, transfer learning, Optuna and dropout, saves the final model and runs it on the demo video | about 2.5 hours |
| `02_gradcam_explanations.ipynb` | Grad-CAM maps of the final model on test images, mistakes included | 1 minute |
| `03_yolo_fire_smoke_detection.ipynb` | fine-tunes YOLO26s on D-Fire to draw boxes around fire and smoke | about 40 minutes, after downloading D-Fire by hand (3 GB) |

With the full dataset in place, the first notebook rewrites `models/resnet18_fire.pth` when it reaches the end: thanks to fixed seeds and deterministic training it gives back the same model.

### Just the model

```python
import torch, torch.nn as nn
from torchvision import models
from torchvision.transforms.functional import pil_to_tensor
from PIL import Image

saved = torch.load("models/resnet18_fire.pth", map_location="cpu")   # model_name, img_size, classes, state_dict
net = models.resnet18()
net.fc = nn.Linear(net.fc.in_features, len(saved["classes"]))
net.load_state_dict(saved["state_dict"])
net.eval()

img = Image.open("my_photo.jpg").convert("RGB").resize((saved["img_size"], saved["img_size"]))
x = pil_to_tensor(img).float().div(255).unsqueeze(0)                   # pixels in [0, 1], no normalisation
print(saved["classes"][net(x).argmax(1).item()])
```

To run it on your own video or on a webcam, change `VIDEO_SOURCE` in step 12 of the first notebook.

## Repository layout

```
01_train_fire_classifier.ipynb       training walkthrough, final model, video
02_gradcam_explanations.ipynb        where the model looks
03_yolo_fire_smoke_detection.ipynb   boxes around fire and smoke
data/image_sources.csv               source, author and licence of every training image (images not included)
models/resnet18_fire.pth             final classifier (45 MB)
models/yolo26s_dfire.pt              YOLO26s fine-tuned on D-Fire (20 MB)
docs/                                figures used in this README
video/demo_wildfire.mp4              46 s public-domain clip used by the demos
DATA_SOURCES.md                      where the data comes from, and its terms
```

## The dataset

I started from four collections of about 1500 images each (A to D) and a test set of 226 images. Two problems showed up quickly:

- **Duplicates and leakage.** The collections share many photos with each other and with the test set: only 134 of the 226 test images were not copies of a training photo. A model can score well simply by remembering. I removed every copy, using three checks: the same MD5; a perceptual hash (dHash, also mirrored) at most 6 bits apart; a cosine similarity of resnet18 features of at least 0.94 (0.97 against the test set). While building the dataset, candidates were compared on those 134 "clean" test images only.
- **Too little smoke, too few traps.** Smoke is the hardest class because it looks like clouds or fog, and the collections had little of it. Collection D is 92 % `no_fire` (clouds, fog, sunsets), which makes it useful only as hard negatives.

The final dataset mixes the cleaned collections with public sources chosen for what the model was getting wrong:

| source | what it adds | images |
|---|---|---|
| collections A and C, without duplicates | the base: 474 images per class | 1422 |
| collection D | clouds, fog and sunsets as `no_fire`, a few fires | 239 |
| [D-Fire](https://github.com/gaiasd/DFireDataset) | fire, smoke and empty scenes from surveillance cameras and the web | 1627 |
| [HPWREN FIgLib](https://hpwren.ucsd.edu/FIgLib/) | crops of fires that have just started, and of the same scene before | 179 |
| [DeepQuestAI](https://github.com/DeepQuestAI/Fire-Smoke-Dataset) | more smoke | 483 |
| [BoWFire](https://bitbucket.org/gbdi/bowfire-dataset) | misleading `no_fire` images: sunsets, red objects | 137 |
| [Wikimedia Commons](https://commons.wikimedia.org) | smoke plumes that look like clouds | 161 |

Each addition was kept only if it helped over 5 seeds on the clean test images (macro F1, with a 95 % confidence interval on the difference). Along the way the macro F1 on the clean test images went from 0.539 (cleaned collections A and C, 1422 images) to 0.743, and false alarms fell from 39 to 5 out of 126 `no_fire` images. Getting the data right moved the scores far more than any choice of architecture.

### Why the images are not in this repository

The 4474 images (4248 for training, 226 for testing) are not published here, because not all of them may be redistributed:

- collections A, C and D and the test set (1887 images) were received as teaching material: their original sources and licence are not documented, so they are for private use only;
- the DeepQuestAI images (483) come with no licence;
- the remaining 2104 images, from D-Fire, HPWREN, BoWFire and Wikimedia Commons, may be reused under their own terms, but on their own they would not reproduce the results above.

Citing a source does not give the right to redistribute its images. `data/image_sources.csv` still lists the source of every training image, and [DATA_SOURCES.md](DATA_SOURCES.md) links to every public dataset, so the public part can be downloaded from the original sites. The notebook figures and `docs/gradcam_missed_smoke.png` show a few of the test images, as examples of the analysis.

## What I tried along the way

The notebook runs each experiment once, with seed 42. The averages over 5 seeds (42 to 46) below come from runs outside the notebook, with the same code.

- **Each collection alone** (resnet18, starting settings): test accuracy A 0.735, B 0.783, C 0.841, D 0.646. Mixing them is better, but B adds almost no new photos to A and C, so it was dropped.
- **VGG16 on a 100-image subset**: 0.681 with ImageNet weights, 0.558 from random weights. A first sign that transfer learning matters.
- **Amount of data** (5 seeds, final settings): 0.77 with 170 images, 0.81 with 850, 0.83 with 1700, 0.85 with all 3398. Beyond half of the images the gain is within the noise between seeds. More images mostly remove false alarms (from 21 to 3 out of 126), while missed smoke stays around 20 out of 82: the model needs *different* smoke, not more of the same.
- **Removing one source at a time** (5 seeds): never better. Without the hard negatives (D, BoWFire, FIgLib, Wikimedia) false alarms jump from 3 to 8 out of 126.
- **Heavier loss weight for smoke** (1.5 and 2, 5 seeds): a little more smoke caught (missed smoke from 21 to 15 out of 82) but more false alarms (from 3 to 6), and no significant gain in macro F1. Not kept.
- **Train/validation split** 0.7, 0.85 or 0.9 instead of 0.8: no significant difference.
- **Dropout** before the last layer: with seed 42 it looks better in the notebook (0.872 with p = 0.5) but gives more false alarms; over 5 seeds the gain disappeared (0.846 against 0.852 without). Not kept for now.
- **Architectures**: vit_b_16 is the most accurate, but it is about five times slower than resnet18 and Grad-CAM needs a convolutional network. Among the CNNs, resnet18 is as good as the best one and the fastest, so it is the final model.

**Limitation.** The main error is still smoke taken for `no_fire`: diffuse smoke that fills the whole image, or a thin plume against a hazy sky. The Grad-CAM notebook shows that in these cases the model looks at the borders, at text burned into video frames or at the sky. More images of diffuse and distant smoke, and averaging the predictions over a few consecutive frames of a video, are the next steps.

## Author

Calogero Maria. The code is released under the MIT licence; the data keeps the terms of its sources, see [DATA_SOURCES.md](DATA_SOURCES.md).

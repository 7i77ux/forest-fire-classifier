# Where the data comes from

The code in this repository is under the MIT licence. The images and the video are **not**: each keeps the terms of its source, listed below. `data/image_sources.csv` gives the source of every training image and, for the Wikimedia Commons ones, the author, the licence and the page of the original file.

**The image dataset is not included in this repository.** Collections A, C and D and the test set are for private use only and the DeepQuestAI images have no licence, so they may not be redistributed; citing them would not change that. The images from the other sources can be downloaded from the pages linked below. Only the demo video, which is in the public domain, is included.

## Training images (`data/train`, 4248 images, not included)

The file name prefix tells the source.

| Prefix | Source | Images | Terms |
|---|---|---|---|
| `DB_A_`, `DB_C_`, `DBD_` | Three image collections (A, C and D) received as teaching material | 1661 | Original sources and licence not documented: private use only |
| `DFire_` | [D-Fire](https://github.com/gaiasd/DFireDataset), Gaia Solutions on Demand | 1627 | The images keep the terms of their original providers (surveillance cameras, the web, public datasets); please cite the D-Fire paper below |
| `FIgLib_` | [HPWREN Fire Ignition images Library](https://hpwren.ucsd.edu/FIgLib/), UC San Diego | 179 | HPWREN data, credit HPWREN |
| `DQ_` | [DeepQuestAI Fire-Smoke-Dataset](https://github.com/DeepQuestAI/Fire-Smoke-Dataset) | 483 | No licence declared |
| `BWF_` | [BoWFire dataset](https://bitbucket.org/gbdi/bowfire-dataset) | 137 | Research dataset; cite Chino et al., below |
| `WMC_` | [Wikimedia Commons](https://commons.wikimedia.org) | 161 | Free licences (public domain, CC0, CC BY, CC BY-SA, GFDL): author and licence of each file in `data/image_sources.csv` |

The FIgLib images are crops of HPWREN camera frames: the area where the smoke of a new fire first appears (`start_fire`), and the same area before the fire (`no_fire`).

## Test images (`data/test`, 226 images, not included)

A test set received as teaching material together with collections A to D. Original sources and licence not documented: private use only. Copies of these images were removed from the training data (see "The dataset" in the README). The notebook figures and `docs/gradcam_missed_smoke.png` show a few of them, as examples of the analysis.

## Demo video (`video/demo_wildfire.mp4`)

[*Vandenberg SFB Fire Department Prescribed Burns*](https://commons.wikimedia.org/wiki/File:Vandenberg_SFB_Fire_Department_Prescribed_Burns_(970236).webm), U.S. Space Force (Space Launch Delta 30), by Senior Airman Kevin Hernandez. Public domain (work of the U.S. federal government). Re-encoded at 1280x720 without sound.

## D-Fire for the YOLO notebook

`03_yolo_fire_smoke_detection.ipynb` uses the full D-Fire dataset, which is not in this repository: download it from the [D-Fire page](https://github.com/gaiasd/DFireDataset).

## References

- Pedro Vinícius Almeida Borges de Venâncio, Adriano Chaves Lisboa, Adriano Vilela Barbosa. *An automatic fire detection system based on deep convolutional neural networks for low-power, resource-constrained devices.* Neural Computing and Applications, 2022.
- Daniel Y. T. Chino, Letricia P. S. Avalhais, Jose F. Rodrigues Jr., Agma J. M. Traina. *BoWFire: Detection of Fire in Still Images by Integrating Pixel Color and Texture Analysis.* SIBGRAPI 2015.
- HPWREN, High Performance Wireless Research and Education Network, University of California San Diego: Fire Ignition images Library (FIgLib).

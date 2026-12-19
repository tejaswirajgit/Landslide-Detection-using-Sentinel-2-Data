# Himalayan landslide risk map

A map that shows which slopes in **Himachal Pradesh, Uttarakhand and Arunachal Pradesh** are most likely to fail, and whether this week's rain raises that risk. It runs entirely in the browser, with no server.

![Risk around Mandi, Himachal Pradesh, with the details of one hillside](docs/screenshot.jpg)

> A research demo, not an official warning. For warnings, follow the [Geological Survey of India](https://bhusanket.gsi.gov.in), the [India Meteorological Department](https://mausam.imd.gov.in) and local authorities.

**What you can do with it**

- Pick a place by town, coordinates, a drawn area or a click, up to 400 km².
- See every 33 m cell ranked in five classes, and the riskiest hillsides numbered.
- Choose any of the next 7 days to see how the rain forecast changes the picture.
- Click a point for its rating, height, slope, and how well the model did on that map sheet.

## The three models

| Question | Model | Status |
|---|---|---|
| **Where** are slopes likely to fail? | Boosted trees averaged with extremely randomised trees, on 29 inputs: terrain shape up to 4 km around, and tree cover in 2000 | On the map |
| **When** is rain unusual enough to matter? | 3-day rain total, compared with the same place's own history | On the map |
| **What** has already failed? | Segmentation network on 14-band Sentinel-2 patches ([Landslide4Sense](https://arxiv.org/abs/2209.02556)) | Still training, no scores yet |

## Results

### Where: risk model

Tested on 10,579 landslides, always on 15' map sheets the model had not seen. The score is the area under the ROC curve: 0.5 is guessing, 1.0 is perfect.

| Area | This model | Slope alone |
|---|---|---|
| All three states | **0.763** | 0.714 |
| Himachal Pradesh | **0.774** | 0.722 |
| Uttarakhand | **0.758** | 0.715 |
| Arunachal Pradesh | **0.725** | 0.684 |

The riskiest 10% of surveyed land held 38% of the landslides.

### When: rain trigger

Tested on 171 dated landslides from 2016 to 2018. Days rated "high" or above are 5% of all days and held 31% of the landslides. A fitted model did not clearly beat the simple 3-day rule on a second rain source, so the map uses the simple rule.

## Where it is weak

- **Tawang.** The model scores 0.38 on that map sheet, worse than guessing. Most of its 28 recorded landslides are small failures from building cuts and drains. The map says so and points out no hillsides there.
- **Slowly sinking ground.** Joshimath's town centre is rated "low", because the model cannot see slow movement. The map shows a warning.
- **Land far from roads.** 98% of the recorded landslides are within 2 km of a road. Beyond that the map is hatched as "not surveyed".
- **Rain and slope together.** The colours for a chosen day combine two separate tests. The combination itself is untested.

## How the test is kept honest

- **Road bias.** Landslide surveys follow roads, so a careless model learns "near a road". Comparison points are matched to the landslides on distance to main roads and to any road.
- **Old scars.** Recent satellite images already show past landslides, so they are kept out of the risk model. Tree cover is from 2000. Of the records with a known year, 98% are from 2000 or later, but most records have no date, so a few older scars may show in it.
- **No painting from memory.** Each map sheet is drawn by a model that never saw that sheet's landslides. A first version that had seen them put 84% of known landslides in the top class, against 38% in honest testing.
- **A check for missing inputs.** The first road file left out Uttarakhand, which switched off the road matching there and inflated the scores. The build now stops if a state's landslides sit far from every road.
- **Missing data is never shown as low risk.** Each failure case has its own message, and a browser test triggers them all.

## Run it

The map needs no build step:

```bash
python -m http.server 8000 -d docs        # then open http://localhost:8000
```

Rebuild the models (Python 3.10+, several GB of downloads):

```bash
pip install -r requirements.txt
python risk/build_dataset.py --data data/risk                          # training table
python risk/train_risk.py --data data/risk --out docs                  # tests, then the map images
python risk/train_trigger.py --data data/risk --out docs/models        # rain trigger; first save landslide.dbf from Zenodo (below) as data/risk/dated_landslides.dbf
```

Run the checks:

```bash
python risk/test_risk.py                                               # terrain, sampling, rain, and that the browser agrees with Python (needs Node)
npm install --no-save puppeteer-core && node risk/test_page.mjs        # the page in a real browser (Edge or Chrome)
python test_train.py                                                   # detector metrics and preprocessing
```

The detector trains on a free Kaggle GPU. Put your own username in `kaggle/kernel-metadata.json`, then:

```bash
pip install kaggle
kaggle kernels push -p kaggle
```

## Layout

```
docs/           the website: map page, map images, model test results
risk/           risk and rain models, their tests, and the browser test
train.py        landslide detector: training, evaluation, export
kaggle/         Kaggle job definition
notebooks/      the original Keras experiments
```

The detector replaces the notebooks, which had three problems: the slope channel was filled from the elevation band at prediction time, F1 was averaged per batch on training data instead of the official test split, and 8 of the 14 bands were unused. `docs/samples.html` will show the detector once its results are in.

## Data and credits

| Data | Source and terms |
|---|---|
| Landslide records | © [Geological Survey of India](https://bhukosh.gsi.gov.in/Bhukosh/Public). The map is derived from them and is not a product of the Survey. The records themselves are not included here |
| Dated landslides | [Zenodo 20084989](https://zenodo.org/records/20084989), CC BY 4.0 |
| Heights | Copernicus DEM GLO-30, © DLR e.V. 2010–2014 and © Airbus Defence and Space GmbH 2014–2018, provided under COPERNICUS by the European Union and ESA |
| Tree cover | [Hansen/UMD/Google/USGS/NASA](https://storage.googleapis.com/earthenginepartners-hansen/GFC-2023-v1.11/download.html), CC BY 4.0 |
| Roads, towns (`docs/places.json`) | © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright), ODbL |
| Rain | [NASA POWER](https://power.larc.nasa.gov/) and [Open-Meteo](https://open-meteo.com/), CC BY 4.0, free for non-commercial use |
| Satellite background | [EOxCloudless](https://cloudless.eox.at) by EOX (modified Copernicus Sentinel data 2024), CC BY-NC-SA 4.0 |
| Detector training data | [Landslide4Sense](https://zenodo.org/records/10463239), Ghorbanzadeh et al., CC BY 4.0 |

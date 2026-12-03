# Maize Leaf Disease Classification

A custom convolutional network that classifies three fungal maize diseases from leaf photographs, built small enough to run on a phone.

## Problem

Maize is over 70% of Ghana's cereal output and most of it is grown by smallholders with no access to a plant pathologist. The common response to a suspected disease is to spray prophylactically, which raises input cost for farmers who have little margin and leaves residue on crops that then fail export safety standards. Identifying the disease from a photograph addresses both problems at once, but only if the model runs on the hardware a farmer actually has.

## Data

3,852 images from the PlantVillage dataset via Kaggle, in four classes.

| Class | Images |
|---|---|
| Common rust | 1,192 |
| Healthy | 1,162 |
| Northern leaf blight | 985 |
| Cercospora leaf spot | 513 |

Split roughly 80/10/10, giving 3,079 training, 384 validation and 385 test images after the generators discard a handful of unusable rows (see known issues).

Augmentation is applied to the training set only: rotation up to 40 degrees, width and height shift, shear, zoom and horizontal flip. Cercospora leaf spot is under half the size of the largest class, so the augmentation is doing more work for that class than the others, and its results should be read with that in mind.

## Approach

A custom CNN on a VGG style architecture. Four blocks of paired 3x3 convolutions at 32, 64, 128 and 256 filters, each block followed by batch normalisation, 2x2 max pooling and dropout. L2 regularisation at 1e-4 throughout, then two dense layers at 256 and 128 units before a four way softmax.

Adam with exponential learning rate decay from 0.001, 50 epochs, 128x128 input, batch size 16.

The design constraint was parameter count. Published models on this problem reach comparable accuracy with 24 million to 87 million parameters. This one has roughly 5 million, because the deployment target is a phone in a field rather than a server, and a model that cannot be shipped to the user solves nothing. The architecture choices follow from that: small input resolution, no pretrained backbone, regularisation carrying the load that depth would otherwise carry.

## Results

97% accuracy on the held out test set, from 98.4% training accuracy.

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Healthy | 1.00 | 1.00 | 1.00 | 123 |
| Common rust | 1.00 | 1.00 | 1.00 | 120 |
| Northern leaf blight | 0.97 | 0.90 | 0.93 | 96 |
| Cercospora leaf spot | 0.81 | 0.93 | 0.87 | 46 |

Training and validation curves converge and stay together from roughly epoch 45 onward, with no divergence that would indicate overfitting, which is the result the regularisation was there to produce.

## What the errors tell you

The headline accuracy hides the more useful finding. Healthy leaves and common rust are classified perfectly. Every misclassification in the test set sits between Cercospora leaf spot and Northern leaf blight, in both directions.

That is the sensible place for the model to fail. Both are lesion forming fungal diseases that present as elongated marks on the leaf blade, and distinguishing them is a judgement a trained agronomist makes on lesion margin and colour rather than gross shape. Common rust produces raised pustules and healthy tissue is unambiguous, so neither is in contention.

Two consequences for anyone using this. The practical cost of the remaining error is low, because the two confused classes call for similar fungicide treatment, whereas confusing either with healthy would cause an unnecessary spray and confusing either with rust would prompt the wrong product. The model's errors are therefore the cheap ones. And the obvious route to improvement is not a deeper network but more Cercospora data, since at 513 images it is the smallest class by a wide margin and carries the lowest precision at 0.81.

## Known issues

Three defects survived into the submitted version. The first two are left in place so that the code matches the reported results rather than a corrected rerun.

**The dataframe build drifts by one per class.** The loading cell appends each class directory to `filepaths` before iterating its images, but appends to `labels` only inside the inner loop. The two lists therefore differ in length by the number of classes, and after `pd.concat(axis=1)` the pairing shifts by one more at each class boundary. The notebook's own output shows the consequence: the generators report invalid image filenames, which are the four directory paths, and the reported total of 3,856 images is four higher than the 3,852 files actually present. Up to four images carry a neighbouring class label. The reported accuracy stands, but it is a bug and it is the first thing a careful reader of the loading cell will find.

**`rescale=1./225` should be `1./255`.** It appears in both the training and the evaluation generator, so the scaling is at least consistent across train, validation and test and the model trained normally. The pixel range is 0 to 1.13 rather than 0 to 1.

**`.DS_Store` will break the loading cell on macOS.** The cell lists the dataset root and then calls `os.listdir` on each entry, so a stray file rather than a directory raises `NotADirectoryError`. Delete it from the dataset folder before running, or filter the listing to directories.

## Running this

```
pip install -r requirements.txt
```

1. Download the PlantVillage maize subset from Kaggle.
2. Place it as `data/` in the repository root, with four subfolders named `Cercospora_leaf_spot`, `Common_rust`, `Healthy` and `Northern_leaf_blight`. The class names are hardcoded in the generator cell and must match.
3. Run the notebook top to bottom.

The dataset is not committed. To keep it elsewhere, set the `MAIZE_DATA_DIR` environment variable.

`ImageDataGenerator` is a Keras 3 legacy API. It still works but emits deprecation paths in the traceback of any warning, which is expected rather than a sign of a broken install.

## Repository contents

```
notebooks/maize_disease_classification.ipynb   full pipeline with outputs
figures/                                       training curves, confusion matrix, sample predictions
```

## Context

Built as coursework for the Computer Vision and Artificial Intelligence module of an MSc in Data Analytics at the Berlin School of Business and Innovation, 2026.

# Maize Leaf Disease Classification

A custom convolutional network that classifies three fungal maize diseases from leaf photographs at 97% test accuracy, built small enough to run on a phone.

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

Split roughly 80/10/10, giving 3,079 training, 384 validation and 385 test images after the generators discard a few unusable rows (see known issues).

Augmentation is applied to the training set only: rotation up to 40 degrees, width and height shift, shear, zoom and horizontal flip. Cercospora leaf spot is under half the size of the largest class, so the augmentation is doing more work for that class than the others, and its results should be read with that in mind.

## Approach

A custom CNN on a VGG style architecture. Four blocks of paired 3x3 convolutions at 32, 64, 128 and 256 filters, each block followed by batch normalisation, 2x2 max pooling and dropout. L2 regularisation at 1e-4 throughout, then two dense layers at 256 and 128 units before a four way softmax.

Adam with exponential learning rate decay from 0.001, 50 epochs, 128x128 input, batch size 16. Training took 3.1 hours.

The design constraint was parameter count. Published models on this problem reach comparable accuracy with 24 million to 87 million parameters. This one has roughly 5.4 million, from the model summary in the notebook, because the deployment target is a phone in a field rather than a server, and a model that cannot be shipped to the user solves nothing. The architecture choices follow from that: small input resolution, no pretrained backbone, regularisation carrying the load that depth would otherwise carry.

## Results

372 of 385 test images classified correctly, or 97%.

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Healthy | 1.00 | 1.00 | 1.00 | 123 |
| Common rust | 1.00 | 1.00 | 1.00 | 120 |
| Northern leaf blight | 0.97 | 0.90 | 0.93 | 96 |
| Cercospora leaf spot | 0.81 | 0.93 | 0.87 | 46 |

Training ended at 97.2% training accuracy against 96.9% validation, peaking at 97.5% and 97.1%. The two curves converge by roughly epoch 20 and never separate afterwards, which is the result the regularisation was there to produce. Per-epoch figures for all 50 epochs are in `results/training_history.csv`.

![Training and validation accuracy](figures/training_accuracy.png)

![Training and validation loss, log scale](figures/training_loss.png)

The loss plot uses a log scale because validation loss starts at 5.32 and ends at 0.20. On a linear axis the first two epochs compress everything that follows into a flat line.

## What the errors tell you

All 13 misclassifications in the test set fall between two classes, in both directions.

![Confusion matrix](figures/confusion_matrix.png)

Ten northern leaf blight images were called Cercospora leaf spot, and three Cercospora images were called northern leaf blight. Healthy leaves and common rust were classified perfectly, with no errors in either direction.

That is the sensible place for the model to fail. Both confused classes are lesion forming fungal diseases that present as elongated marks on the leaf blade, and separating them is a judgement a trained agronomist makes on lesion margin and colour rather than on gross shape. Common rust produces raised pustules and healthy tissue is unambiguous, so neither was ever in contention.

The asymmetry is the useful part. Cercospora carries the lowest precision at 0.81 because the model reaches for it too readily, calling ten blight images Cercospora while only three went the other way. With 513 images against 985, Cercospora is the class the model has seen least and guesses most. The route to improvement is therefore more Cercospora data rather than a deeper network.

## Sample predictions

![Nine test images with actual and predicted labels](figures/sample_predictions.png)

This is the first batch drawn from the test generator without selection, which is why all nine happen to be correct and why no Cercospora image appears in it. At 97% accuracy a random nine will usually contain no errors. The confusion matrix above is the honest summary; this panel only shows what the inputs look like.

## Known issues

Two defects are left in place so the code matches the reported results rather than a corrected rerun.

**The dataframe build drifts by one per class.** The loading cell appends each class directory to `filepaths` before iterating its images, but appends to `labels` only inside the inner loop. The two lists therefore differ in length by the number of classes, and after `pd.concat(axis=1)` the pairing shifts by one more at each class boundary. The notebook's own output shows the consequence: the generators report invalid image filenames, which are the four directory paths, and the printed total of 3,856 images is four higher than the 3,852 files actually present. Up to four images carry a neighbouring class label. The reported accuracy stands, but it is a bug and it is the first thing a careful reader of the loading cell will find.

**`rescale=1./225` should be `1./255`.** It appears in both the training and the evaluation generator, so the scaling is consistent across train, validation and test and the model trained normally. The pixel range is 0 to 1.13 rather than 0 to 1.

Two cosmetic errors have been corrected, because neither affects the model and both would mislead a reader. The loss plot's legend labelled the validation series as accuracy. The prediction dataframe mapped class indices through a hardcoded dictionary in alphabetical order, which did not match the generator's actual class order; it now uses the generator's own `class_indices`.

## Repository contents

```
notebooks/maize_disease_classification.ipynb   full pipeline with outputs
figures/                                       training curves, confusion matrix, sample predictions
results/training_history.csv                   per-epoch accuracy and loss for all 50 epochs
```

## Context

Built as coursework for the Computer Vision and Artificial Intelligence module of an MSc in Data Analytics at the Berlin School of Business and Innovation, 2026.


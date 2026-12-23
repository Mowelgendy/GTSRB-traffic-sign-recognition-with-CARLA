# The classifier

The classifier is the second part of the pipeline. The detector finds a sign in the camera frame, the sign is cut out, and the classifier names it. Its input is a small RGB image of one sign, and its output is one of the 43 GTSRB classes with a confidence between 0 and 1.

## 1. Task and data

We use the German Traffic Sign Recognition Benchmark (GTSRB): real photographs of 43 types of German traffic signs. The official training set has 39,209 images and the official test set has 12,630.

![GTSRB classes and images per class](../figures/m1_dataset.png)

*Figure 1. One example of each class, and the number of images per class.*

Two properties of the data influenced our choices.

**The classes are imbalanced.** The largest class (speed limit 50) has 2,250 training images and the smallest ones have 210. For this reason we report the macro F1 score together with the accuracy. Macro F1 gives every class the same weight, so a small class that fails is visible.

**The images come in tracks.** GTSRB was recorded from a moving car, so each physical sign was photographed about 30 times while the car approached it. The images of one track look almost the same. If we divided the images at random, nearly identical pictures of the same sign would be in both training and validation, and the validation accuracy would be too high. We therefore divided the data by track: all images of one physical sign are either in training or in validation, never in both.

| Split | Images | Used for |
|---|---|---|
| Training | 31,379 | Training the model |
| Validation (20% of the tracks of each class) | 7,830 | Every choice: model, optimizer, best epoch |
| Test (official) | 12,630 | Final numbers only |

Each sign is cut out with a margin of 10% around its box and resized to 64 x 64 pixels. The pipeline cuts the detected signs with the same function, so the classifier sees the same kind of image in training and in use.

## 2. Model

Our model, SmallCNN, is a convolutional network with 823,051 parameters:

| Part | Output size |
|---|---|
| Input, normalized with a fixed mean and standard deviation | 3 x 64 x 64 |
| Block 1: two 3 x 3 convolutions with batch normalization and ReLU, then max-pooling | 32 x 32 x 32 |
| Block 2: the same | 64 x 16 x 16 |
| Block 3: the same | 128 x 8 x 8 |
| Average pooling to a 4 x 4 grid | 128 x 4 x 4 |
| Hidden layer with ReLU and dropout 0.3 | 256 |
| Output layer | 43 |

The 4 x 4 grid is the important part. Our first version had one convolution per block and averaged the whole image into a single vector of 128 numbers. It reached only 77.27% on validation. The likely reason is that it lost the position of the features: a "3" and an "8" contain similar curves in different places. The new version keeps a coarse map of where each feature is and uses two convolutions per block, and it reached 99.58% with the same training settings. Both changes were made together, so we cannot say how much each one contributed.

The normalization is part of the model. Every program that uses the classifier passes a plain image, so training and use cannot differ by mistake.

**Training.** We used cross-entropy loss with label smoothing of 0.1, a batch size of 128, a learning rate that decreases along a cosine curve, and at most 20 epochs. Training stops early after 5 epochs without improvement. The seed is always 42.

**Augmentation.** Training images are changed at random: small rotations (up to 10 degrees), zoom, shifts, brightness and contrast, occasional strong darkening, blur and noise. We do not use mirrored images, because a mirrored "turn left" sign is a "turn right" sign, which is a different class.

## 3. Experiments

We changed one thing at a time and compared the runs on the validation set only.

**Augmentation strength.** A strength of 1.0 means the ranges given above, 0.5 means half of them, and 0 means no augmentation.

| Strength | Validation accuracy | Training accuracy |
|---|---|---|
| 0 (none) | 99.27% | 100.00% |
| 0.25 | 99.51% | 99.99% |
| **0.5** | **99.66%** | 99.87% |
| 1.0 | 99.58% | 98.82% |
| 1.5 | 99.63% | 97.40% |

Without augmentation the model learns the training images perfectly and has the lowest validation accuracy, which is overfitting. Any augmentation helps. The strengths 0.5, 1.0 and 1.5 are too close to rank: 0.1 points is about 8 images. We chose 0.5.

**Optimizer and learning rate.**

| Optimizer | Learning rate | Validation accuracy |
|---|---|---|
| **Adam** | **0.001** | **99.73%** |
| RMSprop | 0.001 | 99.67% |
| AdamW | 0.001 | 99.66% |
| SGD with momentum 0.9 | 0.01 | 99.55% |
| Adam | 0.01 | 99.49% |
| Adam | 0.0001 | 98.76% |

The four optimizers are within 0.18 points, about 14 images. The learning rate matters more: 0.0001 is too slow for 20 epochs, and 0.01 is slightly worse than 0.001. We chose Adam with 0.001.

**A larger model.** We compared SmallCNN with ResNet-18, a well-known network with 11.2 million parameters.

![SmallCNN against ResNet-18](../figures/m1_compare_models.png)

*Figure 2. SmallCNN (`opt_adam`) against ResNet-18, with and without ImageNet weights. The accuracy axis does not start at zero.*

SmallCNN reached 99.73%, ResNet-18 with ImageNet weights 99.48%, and ResNet-18 trained from the beginning 98.81%. The larger model was not better, although it has about 14 times more parameters. ResNet-18 was designed for images of 224 x 224 pixels and our signs have 64 x 64, which may be the reason, but we did not test this.

**Limits of these comparisons.** Each run was done once, with one seed. Differences of 0.1 or 0.2 points can be chance. The results show that SmallCNN is good enough and that nothing larger is needed, not that Adam is better than RMSprop.

*Sources: `report/results/m1_aug_ablation.csv`, `m1_compare_optimizers.csv`, `m1_compare_learning_rate.csv`, `m1_compare_models.csv`.*

## 4. Results on GTSRB

The model from section 3 was trained on GTSRB only. The final classifier, `best_carla_v2`, continued from it with extra data (sections 5 and 6). This table shows what happened to the accuracy on the official test set.

| Model | Accuracy | Errors of 12,630 | Macro F1 | Errors with confidence 0.50 or more |
|---|---|---|---|---|
| Trained on GTSRB only (section 3) | 99.67% | 42 | 0.9955 | 10 |
| After the CARLA fine-tuning (section 5) | 99.47% | 67 | 0.9907 | 5 |
| **Final classifier (section 6)** | **99.53%** | **59** | **0.9919** | **5** |

Learning the signs of the simulator cost 0.14 points on real photographs. Each of the three models was run on the test set once, and no model was chosen or changed because of these numbers.

**The confidence is useful.** The pipeline announces a sign only when the confidence is at least 0.50. On the test set the final classifier has a mean confidence of 0.88 when it is right and 0.28 when it is wrong. The threshold rejects 54 of the 59 errors, so 99.96% of the accepted answers are correct. The price is that 3.3% of all images are rejected, including some that were read correctly.

![Confusion matrix of the final classifier](../figures/ft_unknown/m1_confusion_test.png)

*Figure 3. Confusion matrix of the final classifier on the GTSRB test set. Each row is a true class.*

**Where it fails.** In 37 of the 43 classes at least 99% of the images are correct. Two classes are clearly weaker and cause 25 of the 59 errors:

| Class | Test images | Correct, GTSRB only | Correct, final |
|---|---|---|---|
| End of no passing by vehicles over 3.5 tons | 90 | 100% | 88.9% |
| End of speed limit 80 | 150 | 96.7% | 90.0% |

Both are grey signs with a diagonal line, and they became weaker during the fine-tuning. None of the added data contains these two signs, which is the likely reason, but we did not test it. CARLA has no such signs, so the simulator results are not affected. For use on real roads this would have to be repaired first.

![Most confident mistakes](../figures/ft_unknown/m1_errors_test.png)

*Figure 4. The 16 most confident mistakes of the final classifier on the test set, with true class, predicted class and confidence.*

Many of these mistakes come from the photograph itself. Some signs are almost black, the priority road signs are so overexposed that the yellow centre has disappeared, and several speed limits are too blurred to read with certainty.

## 5. From GTSRB to CARLA

A model that is almost perfect on GTSRB is not automatically good in the simulator. On 1,317 sign images from CARLA (training and validation towns), the GTSRB-only model was right in only 52% of the cases. Stop and yield signs were fine, but there were two problems:

- **An unknown design.** More than half of CARLA's speed limits are white rectangular plates in the American style. GTSRB has only round ones. The model read 0.4% of the rectangular 60 plates correctly.
- **A different drawing.** Round speed limit 60 signs were read as 50.

**The solution was fine-tuning.** We did not start again. We continued training the GTSRB model with a learning rate ten times smaller (0.0001) for 10 epochs, on a mixture of data:

| Data | Images | Purpose |
|---|---|---|
| GTSRB training set | 31,379 | Keep what the model already knows |
| CURE-TSR (real and synthetic signs) | 12,333 | Blur, rain and darkness |
| Sign images from CARLA | 1,070, each used 3 times | The signs of the simulator |
| Synthetic rectangular speed limits | 1,600 | Plates for the speed limits that CARLA hardly has |

A version of the model was saved only if its GTSRB validation accuracy was still at least 99%, so it could not forget the original task.

**Did it learn the signs, or only the images it saw?** CARLA uses the same signs again and again, so a normal validation set can look too good. We therefore repeated the fine-tuning without one town and tested on that town:

| Town left out | Images | Before | After |
|---|---|---|---|
| Town04 | 337 | 53.4% | 97.9% |
| Town05 | 381 | 43.6% | 99.7% |

The gain also holds in a town that the model did not see during training.

**Comparison on Town15.** Town15 is the CARLA test town. We used it in this phase to compare four versions of the classifier:

| Class | Images | GTSRB only | + CURE-TSR | + CARLA | + synthetic plates |
|---|---|---|---|---|---|
| Stop | 73 | 94.5% | 100% | 100% | 100% |
| Yield | 78 | 98.7% | 100% | 100% | 100% |
| Speed limit 30, rectangular | 52 | 34.6% | 61.5% | 100% | 98.1% |
| Speed limit 50, rectangular | 71 | 1.4% | 9.9% | 0% | 70.4% |
| **All** | **274** | **60.2%** | **69.3%** | **74.1%** | **92.0%** |

Speed limit 50 explains the last column. In CARLA, this sign exists only in Town15 among the towns we could use, so there are no real examples to train on. We added the synthetic plates after we saw this failure. **This means the result for speed limit 50 is not a blind test**, and Town15 as a whole is not an unseen town for our project. Town01 is the only test town on which no model was run before the final test.

The 70.4% is also better than it is in practice: most of the correct answers have a low confidence, and only 4 of the 71 images would pass the threshold of 0.50.

*Sources: `report/results/m1_test.json`, `report/results/ft_carla_cure_synth/`, `report/results/ft_unknown/`. The Town15 table does not include the final classifier, which was not run there before the final test.*

## 6. Signs the classifier does not know

CARLA has speed limits 40 and 90. GTSRB does not, so our 43 classes have no correct answer for them. The right behaviour is to stay silent. A classifier cannot do this by itself: it always chooses one of its classes, and only a low confidence stops the announcement.

**The problem.** When we measured the whole pipeline in towns that no model had seen (Town02, Town03 and Town10HD), 11 of the 76 speed limit 90 signs found by the detector were announced as speed limit 30. Of these, 8 were at night. This is a serious mistake, because the car would be told a wrong speed.

Returning to the GTSRB-only model was not a solution. It never announced a 90 as a 30, but it also read only 3 of 76 speed limit 60 signs.

**The method.** We repeated the fine-tuning of section 5 and added 238 images of speed limits 40 and 90. For a normal image, the training target is one class. For these images, the target is the same probability for all 43 classes. The model is rewarded for being unsure, and its confidence stays below the threshold. The number of classes does not change, so the rest of the pipeline did not have to be changed.

**The test was fixed first.** Before the training we wrote down five conditions for accepting the new model, and saved them in the project history. All images of speed limits 40 and 90 from Town05 were kept out of the training as an extra check.

![Training of the final classifier](../figures/m1_unknown_training.png)

*Figure 5. Training of the final classifier: loss, validation accuracy, and the share of the Town05 images of speed limits 40 and 90 that pass the threshold. That share is zero from the beginning because the training starts from the GTSRB-only model. The effect of the method is seen in the table below, in the comparison with the previous classifier.*

| Signs at least 16 pixels wide | Images | Previous classifier | Final classifier | Condition |
|---|---|---|---|---|
| Unseen towns: 90 announced as a sign | 82 | 17.1% | **0%** | under 5% |
| of these, at night | 15 | 60.0% | 0% | |
| Town05: 40 and 90 announced as a sign | 58 | 44.8% | **0%** | under 10% |
| Unseen towns: real signs read correctly | 350 | 98.9% | 98.9% | at most 1 point lower |
| CARLA validation: real signs read correctly | 247 | 98.4% | 98.8% | at most 1 point lower |
| GTSRB validation accuracy | 7,830 | 99.6% | 99.6% | at least 99% |

"Read correctly" means the right class with a confidence of at least 0.50. All five conditions were met. The new model stays silent on speed limits 40 and 90, and it reads the real signs as well as before. The 17.1% is higher than the 11 of 76 above because here we used all 82 labelled signs, not only the ones the detector had found.

## 7. An idea that did not help: image enhancement

We expected dark and foggy images to be a problem, so we wrote a step that measures the brightness and contrast of each frame and improves it when necessary. We tested it on the CARLA frames with the previous classifier.

| Real signs read correctly | Images | Without | With enhancement |
|---|---|---|---|
| CARLA validation | 247 | 98.4% | 98.0% |
| Unseen towns, all sizes | 459 | 86.3% | 86.1% |

It did not repair a single sign and it broke one in each set. One reason is that the night images of CARLA are not dark: we measured their brightness, and none was dark enough to need brightening. The enhancement is part of the code but it is switched off.

The test showed something more useful: **the size of a sign matters much more than the weather.** In the unseen towns, 98.9% of the signs at least 16 pixels wide were read, but only 45.9% of the smaller ones.

## 8. Limits

- **Speed limit 50 in CARLA** is learned only from GTSRB and synthetic plates, and the final classifier is never confident enough to announce it (section 9).
- **Small signs.** Signs under 16 pixels are read in fewer than half of the cases. In driving this means that a sign is read a little later, when the car is closer.
- **Few physical signs.** We have many images but few different signs. The 82 images of speed limit 90 in the unseen towns show only 4 physical signs, and speed limit 40 could be checked in one town only.
- **Two weak GTSRB classes,** described in section 4.
- **One seed.** Every model was trained once, so small differences between models can be chance.
- **The unseen towns are not fully unseen for the final classifier.** No model was trained on them, but the mistake with speed limit 90 was found there and the final model was accepted there.

## 9. Final results in CARLA

The final test was run once, after all models and thresholds were fixed. The plan was written and saved before the test. Here the classifier works behind the final detector, so it sees the signs as the real system does.

| Town | Class | Signs found by the detector | Read correctly |
|---|---|---|---|
| Town01 | Speed limit 30, round | 77 | 77 |
| Town01 | Speed limit 60, round | 53 | 52 |
| Town15 | Stop | 73 | 73 |
| Town15 | Yield | 78 | 78 |
| Town15 | Speed limit 30, rectangular | 50 | 49 |
| Town15 | **Speed limit 50, rectangular** | 69 | **0** |

"Read correctly" means the right class with a confidence of at least 0.50.

**Without speed limit 50, the classifier read 329 of 331 signs correctly (99.4%).** The speed limit 90 signs of Town01 were never announced as another speed (0 of 30). The previous classifier did this 3 times.

**Speed limit 50 failed completely.** The first guess of the classifier was right for 63 of the 69 plates, but the median confidence was only 0.24, so the pipeline stayed silent. No wrong speed was announced. The previous classifier announced 4 of these plates, 2 correctly and 2 as speed limit 60.

There are two likely causes. The first is the missing data: we had no real example of this plate that we were allowed to train on. The second is a side effect of section 6. The rectangular 40 and 90 plates have the same design, and we trained the model to be unsure about them, which probably lowered its confidence on the 50 as well. The first guess became better than before, but the confidence became lower. We did not test this explanation.

A lower threshold would let many of these plates through. We did not change it, because the threshold was fixed before the test, and a value chosen after seeing the test would no longer be a fair result. CARLA does not let us place such signs in other towns. With more time, we would make synthetic plates that look more like the real ones, or solve the loading problem of Town13, the only other town with this sign.

*Sources: `report/m1_unknown_decision_rule.md`, `report/results/m1_unknown_eval.csv`, `m1_unknown_training.json`, `m1_enhance_carla_crops.csv`, `m1_enhance_carla_crops_extra_val.csv`, `m3_blind_unknown_plates.csv`, `m3_blind_pipeline.csv`, `m3_final_test_results.csv`, `m3_final_test_own_lines.csv`.*

# Related work

Previous work reports 99.20% accuracy on GTSRB with a small convolutional network [1]. Our classifier reaches 99.53% with a network of similar size. Another system combines a YOLO detector with a GTSRB classifier, as we do, and reports higher results on GTSDB [2]. However, signs outside its training classes receive a random class, and tracking over several frames is left for future work [2]. We address both points. Training with a uniform target reduced the wrong announcements of speed limit 90 from 17.1% to 0%, and a tracker combines the results of several frames. Other unknown signs, such as "no stopping", remain an open problem.

## References

[1] N. Youssouf, "Traffic sign classification using CNN and detection using faster-RCNN and YOLOV4," *Heliyon*, vol. 8, no. 12, e11792, 2022. doi: [10.1016/j.heliyon.2022.e11792](https://doi.org/10.1016/j.heliyon.2022.e11792)

[2] B. Suleiman, "Traffic Sign Detection and Classification for Autonomous Driving," Bachelor thesis, Dept. of Mathematics and Computer Science, Freie Universität Berlin, Germany, 2022. [Online]. Available: [mi.fu-berlin.de](https://www.mi.fu-berlin.de/inf/groups/ag-ki/Theses/Completed-theses/Bachelor-theses/2022/Suleiman/Suleiman_-Bashar_BA.pdf)

EEL5840 Final Project
Bike Rack Detection and Occupancy Classification

Setup
Open EEL5840_Final_Project.ipynb in VS Code with the Jupyter extension or
in JupyterLab. Use the folder containing the notebook as the working
directory. Select a Python kernel with the following packages installed.
The submitted checkpoints were verified on CPU with Python 3.13.

    python -m pip install torch numpy pillow matplotlib ipython ipykernel

Easy test on a separate set of images
In section 1 (Configuration), edit the existing settings before Run All:

    RUN_MODE = "predict"
    TEST_IMAGES = Path("data_test.npy")
    TEST_ANNOTATIONS = Path("test_annotations.csv")

Use the actual paths to the course test files. The annotation CSV must use
the course training format, with one row per image in array order.
For images without labels, set TEST_ANNOTATIONS = None.
Run All uses detector.pth to predict a rack box, crops the original image
at that box, then uses occupancy.pth to classify the crop. Section 6
defines test(). The classes are 0 Empty, 1 Low, 2 Medium, and 3 High.

Results appear in notebook_output/predict/predictions.csv. Each row gives
the input row index, box in pixels (x, y, width, height), detection
confidence, and occupancy prediction. With labels, metrics.json includes
detection AP at IoU 0.5 and occupancy weighted F1.

Reproduce the validation and crop comparison
Use RUN_MODE = "validate" (the saved default). In section 1, set DATA_DIR
to the directory containing the original course data_train.npy and
train_annotations.csv. Keep PROJECT_DIR pointed at the notebook folder.
Run All uses split.csv to select 394 held-out images from 7 groups.
With RUN_CROP_COMPARISON = True, section 8 also evaluates the classifier
in experiments/alternative.pth (exact training crops) alongside occupancy.pth
(jittered training crops). Results are saved under notebook_output/validate.
Reference validation: AP@0.5 0.6229, weighted F1 0.6859, accuracy 270/394.

Training
With the same course data and split, set RUN_MODE = "train" and Run All.
Section 5 defines train() for both stages. TRAINING_BOXES selects "jitter"
or "exact" for classifier training. New weights go to notebook_output/trained.

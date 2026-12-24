# Automated Plant Disease Detection

## 1. Train (Google Colab, Runtime > Change runtime type > GPU)
Upload this folder, then:

    !pip install kagglehub
    !python train.py --model baseline
    !python train.py --model effnet
    import tensorflow as tf; print(tf.__version__)

Download `effnet.keras`, `classes.json`, both reports and both confusion matrices.

## 2. Run the app
Put `effnet.keras` and `classes.json` next to `app.py`.

    pip install -r requirements.txt
    streamlit run app.py

Use the same TensorFlow version as Colab (write `tensorflow==X.Y.Z` in requirements.txt).

## 3. Deploy (Streamlit Community Cloud)
Push the folder, including the model and classes file, to GitHub. At share.streamlit.io,
create an app, pick the repo and `app.py`. Choose a Python version your TensorFlow supports.

## 4. Report outline
1. Problem and use cases
2. Dataset: PlantVillage, 38 classes; class counts and sample images
3. Preprocessing: resize 224x224, augmentation; baseline scales to 0-1,
   EfficientNet takes 0-255 and rescales internally
4. Models: baseline CNN vs EfficientNetB0 (transfer learning, then fine-tuning)
5. Results: accuracy, precision, recall, F1 table; confusion matrix; Grad-CAM examples
6. System: prediction latency, deployment, usability feedback
7. Limitations: lab-style backgrounds mean field photos will likely score lower;
   related photos of one leaf may fall in different splits; unsupported crops get wrong labels
8. Future work

## Suggested timeline (3 weeks)
Week 1: data and baseline. Week 2: EfficientNet, evaluation, app. Week 3: deploy and report.

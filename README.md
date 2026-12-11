# Features Playground — CNN Feature Map Explorer

A small visual project exploring how a convolutional neural network processes
images. The page follows two examples, a deer and a frog, from the original
image through the model's feature maps and dense-layer activations to the final
class probabilities.

The goal is to make the intermediate outputs easier to inspect, not to present
this as a model benchmark.

## Live demo

Not published yet. After enabling GitHub Pages, add the URL here. For a project
repository, the address usually looks like:

`https://<your-github-username>.github.io/<repository-name>/`

In GitHub, open the repository's **Settings → Pages**, choose **Deploy from a
branch**, select the `main` branch and the `/ (root)` folder, then save. GitHub
will show the published URL in the Pages settings.

## What the project shows

- The original test image and its 32 × 32 model input.
- Feature maps after Conv1, ReLU1, MaxPool1, Conv2, ReLU2 and MaxPool2.
- Activations from the 128-unit dense layer, before and after ReLU.
- Softmax probabilities for the ten CIFAR-10 classes.

The current model has **545,098 parameters**: 544,864 weights and 234 biases.
Its input is a 32 × 32 RGB image, and its output covers the ten CIFAR-10
classes.

The examples currently classify as expected:

| Test image | Expected class | Predicted class | Softmax score |
|---|---|---|---:|
| Deer | deer | deer | 99.7% |
| Frog | frog | frog | 100.0% |

These are scores for two selected examples, not an estimate of overall model
accuracy. A softmax score is also not necessarily a calibrated measure of
certainty.

## Model outline

The network is defined in [`model.py`](./model.py):

1. Convolution (3 → 32 channels), ReLU, MaxPool
2. Convolution (32 → 64 channels), ReLU, MaxPool
3. Flatten, Linear (4096 → 128), ReLU
4. Linear (128 → 10)

The visualizations are generated locally and displayed as static images by
`index.html`. GitHub Pages serves the page and images; it does not run the
Python script or the model.

## Run locally

The dependency versions in `requirements.txt` match the current development
environment (Python 3.11). Install them from this directory with:

```bash
python -m pip install -r requirements.txt
```

Then run the generator:

```bash
python generate_activations.py
```

The script loads the checkpoint at
`checkpoints/cifar10_cnn_state_dict.pth`, preprocesses the images in
`assets/inputs/`, and saves the generated images under
`assets/generated/deer/` and `assets/generated/frog/`.

The checkpoint is needed to regenerate the visualizations, but not to display
the static GitHub Pages site. If you do not include it in the repository,
document how to obtain it and place it at the path above.

## Project structure

```text
features_playground/
├── assets/
│   ├── eye-hack.png
│   ├── inputs/
│   └── generated/
│       ├── deer/
│       └── frog/
├── checkpoints/
│   └── cifar10_cnn_state_dict.pth
├── generate_activations.py
├── index.html
└── model.py
```

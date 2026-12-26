# Cat and dog breed classifier

[Português](README.pt-BR.md)

A Flask web app that takes a photo of a cat or a dog and returns the most likely breed, the model's confidence and the animal's predominant color.

![Upload form with a file field, a cat or dog selector and a send button](docs/upload.png)

## How it works

1. The user uploads a JPEG and says whether the animal is a cat or a dog.
2. **Breed:** the image is resized to 244×244 and goes through a VGG model in TorchScript, one for each species. The dog model has 120 classes and the cat model has 8. Below 60% confidence, the answer is shown as a possibility ("could be a…").
3. **Color:** `rembg` removes the background, `colorthief` finds the dominant color, and the app picks the closest of 880 named colors by distance in the CIELAB space.

| File | Role |
| --- | --- |
| `main.py` | Flask routes |
| `modules/breedDetection.py` | Model loading and breed prediction |
| `modules/colorDetection.py` | Background removal, dominant color and color name |
| `templates/` | Upload and result pages |

## Running it

The trained weights are not in this repository. You need two TorchScript files whose outputs follow the class order in `modules/breedDetection.py`:

```
models/vgg_cat.pth
models/vgg_dog.pth
```

With Python 3.10:

```bash
mkdir -p static/images models   # then copy the two weight files into models/
pip install -r requirements.txt
python main.py
```

Open http://localhost:5000. The first color request downloads the `rembg` model (about 176 MB).

With Docker, after creating the same folders:

```bash
docker build -t breed-classifier .
docker run -p 5000:5000 breed-classifier
```

## Routes

| Route | Description |
| --- | --- |
| `GET /` | Upload form |
| `POST /result` | Form fields `image` (JPEG) and `animal` (`cat` or `dog`). Returns the result page |
| `GET /color?filename=<name>` | Dominant color, as JSON, of an image already in `static/images` |

## Known limitations

- The user has to choose the species. The app does not detect it.
- The removed background is saved as black in the JPEG, so the color can come out too dark when the animal fills little of the photo.
- `/color` replaces the stored image with the version without background.

## Built with

Python, PyTorch, Flask, OpenCV, rembg, scikit-image and Docker.

By [Lucas Andrade Tenório](https://tenonin.github.io/?lang=en).

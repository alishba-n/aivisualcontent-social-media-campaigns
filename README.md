# AI Visual Content Generation for Social Media Campaigns

This project explores how generative AI can create visual content and captions for social media marketing. It compares **five models** (BLIP, T5, CLIP, Stable Diffusion and StyleGAN), trained or applied on the **Unsplash** photo dataset, with different hyperparameter settings.

## Models

| Notebook | Model | Task | Status |
|---|---|---|---|
| [`01_data_preparation`](notebooks/01_data_preparation.ipynb) | – | Extracting and merging the large Unsplash TSV files (pandas chunking, Dask) | Complete |
| [`02_blip_image_captioning`](notebooks/02_blip_image_captioning.ipynb) | BLIP | Fine-tuned to generate text descriptions for images | Trained and evaluated |
| [`03_t5_text_generation`](notebooks/03_t5_text_generation.ipynb) | T5 | Fine-tuned to generate text from keywords, 5 hyperparameter configurations | Trained and evaluated |
| [`04_clip_image_text_matching`](notebooks/04_clip_image_text_matching.ipynb) | CLIP-style model | Image–text matching with a ResNet-50 image encoder and a BERT text encoder, contrastive loss | Implemented; training not completed |
| [`05_stable_diffusion_image_generation`](notebooks/05_stable_diffusion_image_generation.ipynb) | Stable Diffusion | Generating campaign images from text prompts with pretrained Dreamlike Diffusion 1.0 | Example images generated |
| [`06_stylegan_image_generation`](notebooks/06_stylegan_image_generation.ipynb) | StyleGAN | StyleGAN-style generator (mapping network, AdaIN synthesis blocks) and discriminator, built from scratch | Implemented; training not completed |

## Results

### BLIP (best model)

Two configurations were compared:
- Model 1: 10 epochs, learning rate 1e-5, early stopping
- Model 2: 20 epochs, learning rate 3e-5, L2 regularisation, gradient clipping, momentum 0.8

Results for **Model 2** on the test set:

| Metric | Score |
|---|---|
| Accuracy (exact match) | 63.1 % |
| BLEU | 0.15 |
| ROUGE-1 | 0.48 |
| ROUGE-L | 0.48 |

### T5

T5 was tested with five configurations: baseline, gradient clipping, regularisation with AdamW, and momentum 0.8 and 0.5. All of them scored low (exact-match accuracy of 3 % or less, ROUGE-1 of 0.03 or less). The keyword-to-text task gave T5 too little input to work with, and BLIP, which also uses the image, performed much better.

### CLIP and StyleGAN

Both models are fully implemented, but training was stopped early because of Google Colab's GPU time limits. They are included to show the architectures.

## Key takeaways

- Models that use the **image together with the text** (BLIP) performed far better than text-only generation (T5).
- Training large generative models from scratch (StyleGAN, CLIP) needs much more compute than free Colab provides. **Pretrained models** (BLIP, Stable Diffusion) are the practical choice for marketing content.
- Hyperparameter tuning (learning rate, regularisation, gradient clipping) improved BLIP's results.

## Dataset

[Unsplash Lite dataset](https://github.com/unsplash/datasets): photo URLs, descriptions and keywords, in `.tsv000` files. The dataset is not included in this repository. Download it and place the files in a `data/` folder.

## Tech stack

Python · PyTorch · Hugging Face Transformers · Diffusers · BLIP · T5 · CLIP · Stable Diffusion · StyleGAN · pandas · Dask · Google Colab

## Running the notebooks

```bash
pip install -r requirements.txt
jupyter notebook
```

The notebooks were run on Google Colab with a GPU, and most of them read data from Google Drive (`/content/drive/MyDrive/...`). To run them elsewhere, change the data path at the top of each notebook.

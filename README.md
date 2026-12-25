<div align="center">

<p>
<picture>
  <source media="(prefers-color-scheme:dark)" srcset="assets/readme/wordmark-dark.svg">
  <img src="assets/readme/wordmark-light.svg" width="430" alt="Movie genres">
</picture>
</p>

**Which genres does a film belong to, judged from its plot summary and its poster?<br>Seven models compared on 25,815 films from MM-IMDb.**

[Results](#results) · [The models](#the-models) · [Run it](#run-it) · [Report](Bachelor_s___Master_s_Thesis_Template_for_University_of_Agder__Norway%20%284%29.pdf)

</div>

A film can have several genres at once, and there are 23 to choose from. Yasin Hessnawi and Anwar Debes built and compared seven models for the course IKT466 at the University of Agder in autumn 2025, supervised by Sander Riisøen Jyhne. The question was how much a poster adds when the plot is already known, and which way of combining the two works best.

## Results

<p>
<picture>
  <source media="(max-width:640px) and (prefers-color-scheme:dark)" srcset="assets/readme/models-phone-dark.svg">
  <source media="(max-width:640px) and (prefers-color-scheme:light)" srcset="assets/readme/models-phone-light.svg">
  <source media="(prefers-color-scheme:dark)" srcset="assets/readme/models-dark.svg">
  <img src="assets/readme/models-light.svg" width="100%" alt="Macro F1 in per cent. Plot and poster: attention fusion 59.79, late fusion 59.43, early fusion 58.47. Plot only: DistilBERT 57.01, LSTM 43.05. Poster only: ResNet-18 29.73, small CNN 24.17.">
</picture>
</p>

- **The poster helps a little.** The best combined model is 2.8 points above the best model that only reads the plot.
- **The way of combining matters less.** Attention, the most complex method, beats a learned weighted average by 0.4 points.
- **Pretraining matters most.** DistilBERT is 14 points above an LSTM trained from the start, and ResNet-18 is 5.6 above a small CNN.
- **All genres right at once is rare.** The best combined model gets the full set right for 18 per cent of films.

Some genres are much easier than others. The best model scores 79 on adventure and drama, 72 on western, 41 on film noir and 33 on short films. All numbers are in [results_summary.md](results_summary.md) and in chapter 5 of the report.

A published graph model, MM-GATBT, reaches 64.5 on the same data, 4.7 points above the best model here.

## The models

| Name in the code | Reads | How |
| --- | --- | --- |
| `lstm_text` | Plot | LSTM in both directions with attention |
| `bert_text` | Plot | DistilBERT, fine-tuned |
| `cnn_vision` | Poster | Four convolution layers, trained from the start |
| `resnet_vision` | Poster | ResNet-18, pretrained on ImageNet |
| `early_fusion` | Both | Joins the two representations, then classifies |
| `late_fusion` | Both | Weighs the two predictions, with learned weights |
| `attention_fusion` | Both | Lets text and image attend to each other |

## Run it

Python 3.8 or newer, and a GPU for training. The download is about 3.7 GB and takes 15.6 GB unpacked.

```bash
pip install -r requirements.txt
pip install -e .
./scripts/download_data.sh
python scripts/preprocess_data.py
python scripts/train.py --model attention_fusion
python scripts/evaluate.py --checkpoint checkpoints/attention_fusion/best.pth --split test --threshold 0.5
```

On Windows, use `scripts\download_data.bat` or `scripts\download_data.ps1`. The settings are in [config.yaml](config.yaml), and [scripts/README.md](scripts/README.md) explains each script.

## Limits

- One training run per model, on one split of the data.
- The three combined models use a fixed decision threshold of 0.5. The two text models use one tuned on the validation set, 0.28 for DistilBERT and 0.34 for the LSTM.
- Rare genres have few examples. Short films have 50 in the test set and drama has 2,130.

## Credits

The data is [MM-IMDb](https://arxiv.org/abs/1702.01992) by Arevalo and others. The authors, [Yasin Hessnawi](https://github.com/yasinhessnawi1) and [Anwar Debes](https://github.com/AnwarDebes), share the code under the MIT License.

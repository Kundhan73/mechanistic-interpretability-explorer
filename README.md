# Mechanistic Interpretability Explorer

Visualize which **MLP neurons** inside a small transformer (GPT-2) activate for specific
linguistic and factual concepts — capitals, famous people, and more.

This project opens up the "black box" of a language model and shows *how* it computes,
not just *what* it outputs. It uses techniques from mechanistic interpretability research
(the field studied at Anthropic, DeepMind, and OpenAI).

## Run it in Google Colab (no setup, nothing installed on your computer)

Click a badge to open that notebook directly in Colab. The notebooks automatically
download GPT-2 and this project's code — you just run the cells top to bottom.

| Notebook | What it covers | Open |
|---|---|---|
| 01 — Setup & Basics | Load GPT-2, explore its architecture | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Kundhan73/mechanistic-interpretability-explorer/blob/main/notebooks/01_setup_and_basics.ipynb) |
| 02 — Activation Capture | PyTorch hooks to read MLP neuron activations | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Kundhan73/mechanistic-interpretability-explorer/blob/main/notebooks/02_activation_capture.ipynb) |
| 03 — Factual Recall | Find neurons that encode specific facts | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Kundhan73/mechanistic-interpretability-explorer/blob/main/notebooks/03_factual_recall.ipynb) |
| 04 — Concept Probing | Linear probes + PCA to prove concept encoding | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Kundhan73/mechanistic-interpretability-explorer/blob/main/notebooks/04_concept_probing.ipynb) |

**Start with Notebook 01** and work through them in order.

## What you'll learn / demonstrate

| Technique | Skill it shows |
|---|---|
| PyTorch forward hooks | Reading a model's internals without modifying it |
| Neuron selectivity scoring | Identifying concept-specific neurons across layers |
| Linear probing | Standard interpretability evaluation method |
| PCA visualization | Showing concepts are separable in activation space |

## Running locally instead

```bash
# Create an isolated conda environment
conda create -n mechinterp python=3.11 -y
conda activate mechinterp

# Install dependencies
pip install -r requirements.txt

# Register the kernel and launch
python -m ipykernel install --user --name mechinterp --display-name "Python (mechinterp)"
jupyter notebook
```

Then open the notebooks in the `notebooks/` folder and select the **Python (mechinterp)** kernel.

## Project structure

```
.
├── requirements.txt
├── src/
│   └── hooks.py          # core activation-capture utilities (PyTorch hooks)
└── notebooks/
    ├── 01_setup_and_basics.ipynb
    ├── 02_activation_capture.ipynb
    ├── 03_factual_recall.ipynb
    └── 04_concept_probing.ipynb
```

## Background reading

- [A Mathematical Framework for Transformer Circuits](https://transformer-circuits.pub/2021/framework/index.html) (Anthropic)
- [Toy Models of Superposition](https://transformer-circuits.pub/2022/toy_model/index.html) (Anthropic)

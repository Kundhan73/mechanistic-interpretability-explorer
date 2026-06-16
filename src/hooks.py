"""
MLP activation capture utilities using PyTorch forward hooks.

A "hook" is a function that PyTorch calls automatically every time a layer
runs its forward pass. We use this to intercept the MLP output at each layer
without modifying the model's code at all.
"""

import torch
import numpy as np
from transformers import GPT2Model, GPT2Tokenizer


def load_model(model_name: str = "gpt2"):
    """Load GPT-2 (small by default) and its tokenizer."""
    tokenizer = GPT2Tokenizer.from_pretrained(model_name)
    model = GPT2Model.from_pretrained(model_name)
    model.eval()  # disable dropout — we want deterministic activations
    return model, tokenizer


def get_activations(model, tokenizer, text: str) -> dict:
    """
    Run a forward pass and return MLP activations for every layer.

    Returns a dict mapping layer_index (int) -> numpy array of shape
    [num_tokens, hidden_size], where hidden_size is 3072 for GPT-2 small.
    Each row is one token's activation vector across all MLP neurons.
    """
    activations = {}

    # hooks is a list we'll use to clean up after the forward pass
    handles = []

    def make_hook(layer_idx):
        # We define a closure so each hook knows which layer it belongs to
        def hook_fn(module, input, output):
            # output shape: [batch=1, seq_len, 3072]
            # We detach from the computation graph and move to CPU numpy
            activations[layer_idx] = output.detach().squeeze(0).cpu().numpy()
        return hook_fn

    # Register a hook on the MLP *activation function* of each transformer block.
    # GPT2Model exposes the blocks directly at model.h, while GPT2LMHeadModel
    # wraps them under model.transformer.h — handle both cases.
    #
    # IMPORTANT: we hook block.mlp.act (the GELU), NOT block.mlp. The GELU output
    # is the 3072-dimensional intermediate layer — these are the "MLP neurons" we
    # want to study. Hooking block.mlp directly would instead capture the MLP's
    # final 768-dimensional output (after it projects the 3072 neurons back down).
    blocks = model.transformer.h if hasattr(model, "transformer") else model.h
    for i, block in enumerate(blocks):
        handle = block.mlp.act.register_forward_hook(make_hook(i))
        handles.append(handle)

    # Tokenize and run the forward pass
    inputs = tokenizer(text, return_tensors="pt")
    with torch.no_grad():
        model(**inputs)

    # Remove all hooks — good practice so they don't accumulate
    for handle in handles:
        handle.remove()

    return activations


def top_neurons(activations: dict, layer: int, n: int = 20, token_idx: int = -1):
    """
    Return the indices of the top-N most activated neurons in a given layer,
    for a specific token position (default: last token, i.e. the prediction position).

    Parameters
    ----------
    activations : dict from get_activations()
    layer       : which transformer layer (0-11 for GPT-2 small)
    n           : how many top neurons to return
    token_idx   : which token position to inspect (-1 = last token)

    Returns
    -------
    (indices, values) — arrays of neuron indices and their activation values
    """
    layer_acts = activations[layer]  # shape: [seq_len, hidden_size]
    token_acts = layer_acts[token_idx]  # shape: [hidden_size]

    top_idx = np.argsort(token_acts)[::-1][:n]
    return top_idx, token_acts[top_idx]


def mean_activation_matrix(activations: dict, token_idx: int = -1) -> np.ndarray:
    """
    Build a [num_layers x hidden_size] matrix of activations at a given token position.
    Useful for plotting a full heatmap across all layers at once.
    """
    num_layers = len(activations)
    hidden_size = activations[0].shape[-1]
    matrix = np.zeros((num_layers, hidden_size))
    for layer_idx in range(num_layers):
        matrix[layer_idx] = activations[layer_idx][token_idx]
    return matrix


def compare_prompts(model, tokenizer, prompts: list[str], token_idx: int = -1) -> np.ndarray:
    """
    Run multiple prompts and stack their [num_layers x hidden_size] activation
    matrices. Returns shape [num_prompts, num_layers, hidden_size].
    """
    all_acts = []
    for text in prompts:
        acts = get_activations(model, tokenizer, text)
        all_acts.append(mean_activation_matrix(acts, token_idx=token_idx))
    return np.stack(all_acts)

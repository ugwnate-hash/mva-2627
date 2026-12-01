"""Part 3: training.

The three functions at the top are unit-tested. The training script below them is yours to write and organize as
you like (here, in a notebook, or in other files); the grader only sees the checkpoints it produces, saved with
alien.checkpoint.save_checkpoint.
"""

import argparse
import json
import os
import time

import torch

from .checkpoint import save_checkpoint
from .data import build_vocabulary, encode, find_codon_length, load_split
from .model import ModelConfig, TransformerLM, count_parameters


def get_batch(data: torch.Tensor, batch_size: int, generator: torch.Generator | None = None):
    """A batch of batch_size sequences drawn at random (with replacement) from the rows of data, of shape (N, T).
    Returns (x, y), each of shape (batch_size, T - 1): x is the sequence without its last codon, y without its
    first codon, so that y[:, t] is the codon that follows x[:, t]. Use `generator` for the random draw."""
    high = data.shape[0]
    idx = torch.randint(0, high, (batch_size, ), generator=generator)
    data_batched = data[idx, :] 
    x = data_batched[:, :-1]
    y = data_batched[: , 1:]
    return (x, y)

def get_batch_unreplaced(data: torch.Tensor, batch_size: int, generator: torch.Generator | None = None):
    high = data.shape[0]
    idx = torch.randperm(data.shape[0] ,generator=generator)[:batch_size]
    data_batched = data[idx, :] 
    x = data_batched[:, :-1]
    y = data_batched[: , 1:]
    return (x, y)

# data = torch.rand((10, 3))
# g = torch.Generator().manual_seed(42)
# print(get_batch(data, 5, g))

def cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Mean cross-entropy loss, for logits of shape (N, V) and targets of shape (N,) (token ids).
    Do not use F.cross_entropy or F.log_softmax. It must be stable for large logits."""
    targets_tensor = torch.zeros(logits.shape)
    targets_tensor[torch.arange(0, targets.shape[0], dtype=targets.dtype), targets] = 1
    cross_entr = - torch.mean(log_softmax(logits) * targets_tensor, dim=0)
    return torch.sum(cross_entr)

def log_softmax(logits):
    shifted_logits = logits - torch.unsqueeze(torch.max(logits, dim=1).values, dim=1)
    exp_tensor = torch.exp(shifted_logits)
    sum_exp = torch.unsqueeze(torch.sum(exp_tensor, dim=1), dim=0).T
    sm = shifted_logits - torch.log(sum_exp)
    return sm

# logits = torch.rand((10, 4)) * 1000
# print(torch.sum(soft_max(logits), dim=1))
# targets = torch.randint(0, 4, (10,))
# print(cross_entropy(logits, targets))

def amino_acid_accuracy(logits: torch.Tensor, targets: torch.Tensor, amino_acid_of: torch.Tensor) -> float:
    """Accuracy at the level of amino acids, for logits of shape (N, V) and targets of shape (N,).

    amino_acid_of[i] is the amino acid (an integer from 0 to A - 1) of codon i. The probability of an amino acid is
    the sum of the probabilities (softmax of the logits) of its codons. A prediction is correct when the most
    probable amino acid is the amino acid of the target codon."""
    proba_tensor = torch.exp(log_softmax(logits))
    proba_aa_tensor = torch.zeros((logits.shape[0], amino_acid_of.shape[0]))
    proba_aa_tensor.index_add_(1, amino_acid_of, proba_tensor)
    preds = torch.argmax(proba_aa_tensor, dim=1)
    correct_tensor = torch.where(preds == amino_acid_of[targets], 1, 0)
    return torch.mean(correct_tensor, dtype=proba_tensor.dtype).item() 


# Write your training script here (see Part 3 of the handout).

# Decay of the lr
import math

def lr_at(step, lr_max, lr_min, warmup, total):
    if step < warmup:
        return lr_max * (step + 1) / warmup
    p = (step - warmup) / max(1, total - warmup)
    return lr_min + 0.5 * (lr_max - lr_min) * (1 + math.cos(math.pi * p))


if __name__ == "__main__":
    train_dataset = load_split("train") # 100000 * 160
    valid_dataset = load_split("valid") 
    codon_length = find_codon_length(train_dataset)
    vocab = build_vocabulary(train_dataset, codon_length)
    N_codons = len(vocab)

    train_encoded = encode(train_dataset, vocab, codon_length)
    valid_encoded = encode(valid_dataset, vocab, codon_length)
    device = 'cpu'
    n_steps = 10000
    B = 1000
    g = torch.Generator().manual_seed(42)

    folder = "ckpt_saves"
    history = []

    cfg = ModelConfig(vocab_size=len(vocab))
    model = TransformerLM(cfg).to(device=device)

    print(f"The number of parameters is smaller than 10^6: {count_parameters(model) < 1e6}")

    x_batch_eval, y_batch_eval = get_batch_unreplaced(valid_encoded, 2000, g)
    x_batch_fixed, y_batch_fixed = get_batch_unreplaced(train_encoded, 2000, g)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4)

    # Parameters for lr decay
    warmup = 50
    lr_max = 1e-3
    lr_min = 1e-5

    tinit = time.time()
    min_loss_eval = torch.inf # To follow the progress of the loss
    
    for i in range(1, n_steps+1):
        x_batch, y_batch = get_batch(train_encoded, B, g)
        logits = model(x_batch)
        # Start from the third prediction
        logits = logits[:, 1:, :]
        target = y_batch[:, 1:]
        target = torch.flatten(target, start_dim=0, end_dim=1)
        logits = torch.flatten(logits, start_dim=0, end_dim=1)
        loss = cross_entropy(logits, target)
        
        lr = lr_at(i, lr_max, lr_min, warmup, n_steps)
        for group in optimizer.param_groups:
            group["lr"] = lr

        optimizer.zero_grad() # Reset the gradients to zero
        loss.backward() # Compute the gradient
        optimizer.step() # Update the parameters of the model
        
        # Evaluation block
        if i%10 == 0:
            model.eval()
            with torch.no_grad():
                logits = model(x_batch_eval)
                # Start from the third prediction
                logits = logits[:, 1:, :]
                target = y_batch_eval[:, 1:]
                target = torch.flatten(target, start_dim=0, end_dim=1)
                logits = torch.flatten(logits, start_dim=0, end_dim=1)
                loss_eval = cross_entropy(logits, target).item()
                accuracy_eval = amino_acid_accuracy(logits, target, torch.arange(0,N_codons))

                # Fixed batch from training data
                logits = model(x_batch_fixed)
                # Start from the third prediction
                logits = logits[:, 1:, :]
                target = y_batch_fixed[:, 1:]
                target = torch.flatten(target, start_dim=0, end_dim=1)
                logits = torch.flatten(logits, start_dim=0, end_dim=1)
                loss_train = cross_entropy(logits, target).item()
                accuracy_train = amino_acid_accuracy(logits, target, torch.arange(0,N_codons))

            print(f"Step number: {i}")

            print(f"Loss on the train dataset: {loss_train:.3f}")
            print(f"The accuracy of the model on the train dataset: {accuracy_train:.3f}")    

            print(f"Loss on the evaluation dataset: {loss_eval:.3f}")
            print(f"The accuracy of the model on the evaluation dataset: {accuracy_eval:.3f}")
            
            history.append({                       
            "step": i,
            "loss_train": loss_train,
            "accuracy_train": accuracy_train,
            "loss_eval": loss_eval,
            "accuracy_eval": accuracy_eval,
            "lr": lr,
            })

            # Only keep the best ckpt
            if loss_eval < min_loss_eval:
                min_loss_eval = loss_eval
                save_checkpoint(model, folder, i, vocab)

            # Save the results in a json next to the ckpt file 
            path = os.path.join(folder, "history.json")
            with open(path, "w") as f:          
                json.dump(history, f, indent=1)
                
            model.train()
            

    tend = time.time()
    print("Optimizing NN took", '{:.2f}'.format(tend-tinit),"s.")

    
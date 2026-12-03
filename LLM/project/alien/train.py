"""Part 3: training.

The three functions at the top are unit-tested. The training script below them is yours to write and organize as
you like (here, in a notebook, or in other files); the grader only sees the checkpoints it produces, saved with
alien.checkpoint.save_checkpoint.
"""

import argparse
import json
import os
import time
import math
import torch
import matplotlib.pyplot as plt

from .checkpoint import save_checkpoint, load_checkpoint
from .data import build_vocabulary, encode, find_codon_length, load_split
from .model import ModelConfig, TransformerLM, count_parameters
from .analysis import find_synonyms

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

def build_amino_acid_of(tensor: torch.Tensor):
    v = tensor.shape[0]
    tensor_np = tensor.detach().cpu().numpy() 
    similarity_list = find_synonyms(tensor_np)
    amino_acid_of = torch.ones((v), dtype=torch.long) * (-1)
    for k, (i,j) in enumerate(similarity_list):
        amino_acid_of[i] = k
        amino_acid_of[j] = k
    k = len(similarity_list) 
    for i in range(0, v):
        if amino_acid_of[i] == -1:
            amino_acid_of[i] = k
            k += 1
    return amino_acid_of

# Decay of the lr

def lr_at(step, lr_max, lr_min, warmup, total):
    if step < warmup:
        return lr_max * (step + 1) / warmup
    p = (step - warmup) / max(1, total - warmup)
    return lr_min + 0.5 * (lr_max - lr_min) * (1 + math.cos(math.pi * p))


if __name__ == "__main__":

    # After a first training, one should calibrate the accuracy
    folder_previous_model = "first_train"
    previous_model, previous_cfg = load_checkpoint(folder_previous_model)
    amino_acid_of = build_amino_acid_of(previous_model.embed.weight)

    train_dataset = load_split("train") # 100000 lines
    valid_dataset = load_split("valid") # 2000 lines of 160 letters
    len_valid_dataset = len(valid_dataset)
    codon_length = find_codon_length(train_dataset)
    vocab = build_vocabulary(train_dataset, codon_length)
    N_codons = len(vocab)

    train_encoded = encode(train_dataset, vocab, codon_length)
    valid_encoded = encode(valid_dataset, vocab, codon_length)
    device = 'cpu'
    n_steps = 500
    B = 1000
    g = torch.Generator().manual_seed(42)

    x_batch_eval, y_batch_eval = get_batch_unreplaced(valid_encoded, len_valid_dataset, g)
    x_batch_fixed, y_batch_fixed = get_batch_unreplaced(train_encoded, 2000, g)

    # Parameters for lr decay
    warmup = 50
    lr_max = 1e-3
    lr_min = 1e-5

    def train_model(model, cfg, n_steps, folder, B):
        optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4)
        tinit = time.time()
        accuracy_eval_max = 0 # To follow the progress of the loss
        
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
                print(f"Step number: {i}/{n_steps}")
                model.eval()
                with torch.no_grad():
                    logits = model(x_batch_eval)
                    # Start from the third prediction
                    logits = logits[:, 1:, :]
                    target = y_batch_eval[:, 1:]
                    target = torch.flatten(target, start_dim=0, end_dim=1)
                    logits = torch.flatten(logits, start_dim=0, end_dim=1)
                    loss_eval = cross_entropy(logits, target).item()
                    accuracy_eval = amino_acid_accuracy(logits, target, amino_acid_of)
    
                    # Fixed batch from training data
                    logits = model(x_batch_fixed)
                    # Start from the third prediction
                    logits = logits[:, 1:, :]
                    target = y_batch_fixed[:, 1:]
                    target = torch.flatten(target, start_dim=0, end_dim=1)
                    logits = torch.flatten(logits, start_dim=0, end_dim=1)
                    loss_train = cross_entropy(logits, target).item()
                    accuracy_train = amino_acid_accuracy(logits, target, amino_acid_of)
    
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
                if accuracy_eval > accuracy_eval_max: 
                    accuracy_eval_max = accuracy_eval
                    save_checkpoint(model, folder, i, vocab)
    
                # Save the results in a json next to the ckpt file 
                path = os.path.join(folder, "history.json")
                with open(path, "w") as f:          
                    json.dump(history, f, indent=1)
                    
                model.train()

        # Synonyms count retrieval
        N_synonyms = torch.unique(amino_acid_of).numel()
        print(f"The number of distinct amino-acids is: {N_synonyms} (with hypothesis that they are paired 2 by 2)")
        
    
        tend = time.time()
        print("Optimizing NN took", '{:.2f}'.format(tend-tinit),"s.")

    def train_model_part5(model, cfg, n_steps, B, folder_memorized, folder_final):
        optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.1)
        tinit = time.time()
        accuracy_threshold = 0.99
        accuracy_max = 0.2
        os.makedirs(folder_memorized, exist_ok=True) # Just to create the folders
        os.makedirs(folder_final, exist_ok=True)
        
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
            if i%500 == 0:
                print(f"Step number: {i}/{n_steps}")
                model.eval()
                with torch.no_grad():
                    logits = model(x_batch_eval)
                    # Start from the third prediction
                    logits = logits[:, 1:, :]
                    target = y_batch_eval[:, 1:]
                    target = torch.flatten(target, start_dim=0, end_dim=1)
                    logits = torch.flatten(logits, start_dim=0, end_dim=1)
                    loss_eval = cross_entropy(logits, target).item()
                    accuracy_eval = amino_acid_accuracy(logits, target, amino_acid_of)
    
                    # Fixed batch from training data
                    logits = model(x_batch_fixed)
                    # Start from the third prediction
                    logits = logits[:, 1:, :]
                    target = y_batch_fixed[:, 1:]
                    target = torch.flatten(target, start_dim=0, end_dim=1)
                    logits = torch.flatten(logits, start_dim=0, end_dim=1)
                    loss_train = cross_entropy(logits, target).item()
                    accuracy_train = amino_acid_accuracy(logits, target, amino_acid_of)
    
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
                if accuracy_train > accuracy_threshold and accuracy_eval < accuracy_max:
                    save_checkpoint(model, folder_memorized, i, vocab)

                if accuracy_eval > accuracy_threshold:
                    save_checkpoint(model, folder_final, i, vocab)
    
                # Save the results in a json next to the ckpt file 
                path = os.path.join(folder_final, "history.json")
                with open(path, "w") as f:          
                    json.dump(history, f, indent=1)
                    
                model.train()

        # Synonyms count retrieval
        N_synonyms = torch.unique(amino_acid_of).numel()
        print(f"The number of distinct amino-acids is: {N_synonyms} (with hypothesis that they are paired 2 by 2)")
        
    
        tend = time.time()
        print("Optimizing NN took", '{:.2f}'.format(tend-tinit),"s.")

    

    # Accuracy retrieval for different attn_window
    def compute_loss_accuracy_eval(model, attn_window):
        logits = model(x_batch_eval, attn_window=attn_window)
        logits = logits[:, 1:, :]
        target = y_batch_eval[:, 1:]
        target = torch.flatten(target, start_dim=0, end_dim=1)
        logits = torch.flatten(logits, start_dim=0, end_dim=1)
        loss_eval = cross_entropy(logits, target).item()
        accuracy_eval = amino_acid_accuracy(logits, target, amino_acid_of)
        return loss_eval, accuracy_eval

    # Print the Attention matrices weights 
    def print_attn_weights(model, out_folder):
        with torch.no_grad():
            forward_pass = model(x_batch_eval)
        for i in range(len(model.blocks)):
            A = model.blocks[i].attn.weights # type: ignore
            n_heads = A.shape[1] # type: ignore
            A = torch.mean(A, dim=0) # type: ignore

            for j in range(n_heads):
                W = A[j, :, :]
                W = W.cpu().numpy()
                fig, ax = plt.subplots(figsize=(5, 4))
                im = ax.imshow(W, cmap="viridis")
                ax.set_xlabel("key position")
                ax.set_ylabel("query position")
                ax.set_title(f"mean over the batch of layer {i}, head {j}")
                fig.colorbar(im, ax=ax)
                fig.savefig(os.path.join(out_folder, f"layer{i}_head{j}.png"), dpi=150, bbox_inches="tight")
                plt.close(fig)

    # Training for part 4, it assumes that a first model has been trained beforehand so that the accuracy can be calibrated
    # attn_window_list = range(4)
    # folder = "checkpoints/generic"
    # history = []
    # n_steps = 500
    # cfg = ModelConfig(vocab_size=len(vocab), attn_window=0)
    # model = TransformerLM(cfg).to(device=device)
# 
    # print(f"The number of parameters is smaller than 10^6: {count_parameters(model) < 1e6}")
    # train_model(model, cfg, n_steps, B, folder)
    # best_model, best_model_cfg = load_checkpoint(folder) # Retrieve the best model
    # for w in attn_window_list:
    #     with torch.no_grad():
    #         loss_eval, accuracy_eval = compute_loss_accuracy_eval(best_model, w)
    #         print(f"Loss on the evaluation dataset for attention window {w}: {loss_eval:.3f}")
    #         print(f"The accuracy of the model on the evaluation dataset for attention window {w}: {accuracy_eval:.3f}")
    # print_attn_weights(best_model, folder)

    # Training for part 5 follows an imposed config
    w = 2
    n_steps = 20000
    B = 2000
    folder_memorized = "checkpoints/focused_memorized"
    folder_final = "checkpoints/focused_final"
    history = []

    cfg = ModelConfig(vocab_size=len(vocab), attn_window=w, d_model=16)
    model = TransformerLM(cfg).to(device=device)
    
    train_model_part5(model, cfg, n_steps, B, folder_memorized, folder_final)
    memo_model, memo_model_cfg = load_checkpoint(folder_memorized) # Retrieve the best model
    with torch.no_grad():
        loss_eval, accuracy_eval = compute_loss_accuracy_eval(memo_model, w)
        print(f"Loss on the evaluation dataset for attention window {w}: {loss_eval:.3f}")
        print(f"The accuracy of the model on the evaluation dataset for attention window {w}: {accuracy_eval:.3f}")
    print_attn_weights(memo_model, folder_memorized)

    grok_model, grok_model_cfg = load_checkpoint(folder_final) # Retrieve the best model
    with torch.no_grad():
        loss_eval, accuracy_eval = compute_loss_accuracy_eval(grok_model, w)            
        print(f"Loss on the evaluation dataset for attention window {w}: {loss_eval:.3f}")
        print(f"The accuracy of the model on the evaluation dataset for attention window {w}: {accuracy_eval:.3f}")
    print_attn_weights(grok_model, folder_final)

from copy import deepcopy
from dataclasses import dataclass
from typing import Literal
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
import matplotlib.pyplot as plt
from optimizer import MyAdamW, get_lr
from tokenizer import BPETokenizer


class CharTokenizer:
    def __init__(self, text: str):
        self.tokens = sorted(set(text))
        self.token2idx = {token: i for i, token in enumerate(self.tokens)}
        self.idx2token = {v: k for k, v in self.token2idx.items()}
        self.vocab_size = len(self.tokens)

    def encode(self, text: str) -> list[int]:
        result = []
        for token in text:
            result.append(self.token2idx[token])
        return result

    def decode(self, idxs: list[int]) -> str:
        return ''.join(self.idx2token[idx] for idx in idxs)


text = """
Birds are a group of warm-blooded vertebrate animals constituting the class Aves, characterised by feathers, toothless beaked jaws, the laying of hard-shelled eggs, a high metabolic rate, a four-chambered heart, and a strong yet lightweight skeleton. Birds live worldwide and range in size from the 5.5 cm (2.2 in) bee hummingbird to the 2.8 m (9 ft 2 in) common ostrich. There are over 11,000 living species and they are split into 44 orders. More than half are passerine or "perching" birds. Birds have wings whose development varies according to species; the only known groups without wings are the extinct moa and elephant birds. Wings, which are modified forelimbs, gave birds the ability to fly, although further evolution has led to the loss of flight in some birds, including ratites, penguins, and diverse endemic island species. The digestive and respiratory systems of birds are also uniquely adapted for flight. Some bird species of aquatic environments, particularly seabirds and some waterbirds, have further evolved for swimming. The study of birds is called ornithology.

Birds evolved from earlier theropods, and thus constitute the only known living dinosaurs. Likewise, birds are considered reptiles in the modern cladistic sense of the term, and their closest living relatives are the crocodilians. Birds are descendants of the primitive avialans (whose members include Archaeopteryx) which first appeared during the Late Jurassic. According to some estimates, modern birds (Neornithes) evolved in the Late Cretaceous or between the Early and Late Cretaceous (100 Ma) and diversified dramatically around the time of the Cretaceous–Paleogene extinction event 66 million years ago, which killed off the pterosaurs and all non-ornithuran dinosaurs.
"""

tokenizer = BPETokenizer(text, num_merges=100)
tokenized_text = torch.tensor(tokenizer.encode(text), dtype=torch.long)
val_size = 0.1
train_size = int((1 - val_size) * len(tokenized_text))
train_text, val_text = tokenized_text[:train_size], tokenized_text[train_size:]


def estimate_loss(
    model: nn.Module,
    batch_size: int,
    context_length: int,
    eval_iters: int = 100,
    device="cpu",
) -> dict[str, float]:
    was_training = model.training
    model.eval()
    with torch.no_grad():
        train_loss = 0
        for _ in range(eval_iters):
            xb, yb = get_batch("train", batch_size, context_length, device)
            _, loss = model(xb, yb)
            train_loss += loss.item()
        train_loss /= eval_iters
        val_loss = 0
        for _ in range(eval_iters):
            xb, yb = get_batch("val", batch_size, context_length, device)
            _, loss = model(xb, yb)
            val_loss += loss.item()
        val_loss /= eval_iters
    if was_training:
        model.train()
    else:
        model.eval()
    return {"train": train_loss, "val": val_loss}


def get_batch(
    split: Literal["train", "val"],
    batch_size: int,
    context_length: int,
    device
) -> tuple[torch.Tensor, torch.Tensor]:
    text = None
    if split == "train":
        text = train_text
    elif split == "val":
        text = val_text
    else:
        raise ValueError("Unknown split")
    text_size = len(text)
    if text_size <= context_length:
        raise ValueError("Dataset split is too short for this context length")

    max_start_idx = text_size - context_length - 1
    start_idxs = torch.randint(0, max_start_idx + 1, (batch_size,))
    offsets = torch.arange(context_length)
    idxs_x = start_idxs[:, None] + offsets
    idxs_y = idxs_x + 1
    return text[idxs_x].to(device), text[idxs_y].to(device)


def get_parameter_groups(model: nn.Module, weight_decay: float):
    decay_params = []
    no_decay_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        if name.endswith(".bias") or "layer_norm" in name:
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    return [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]


def train_model(
    model: nn.Module,
    n_iters=10000,
    block_size=32,
    batch_size=8,
    progress_every=1000,
    device="cpu",
    grad_clip: float | None = None,
    weight_decay: float = 0.0,
    max_lr=1e-3,
    min_lr=1e-4,
    warmup_steps=100,
    decay_steps=1000
):
    best_val_loss = float("inf")
    best_state_dict = None
    best_step = 0
    param_groups = get_parameter_groups(model, weight_decay)
    optimizer = MyAdamW(param_groups, lr=min_lr, weight_decay=weight_decay)
    train_loss_history = []
    val_loss_history = []
    lr_history = []
    for i in tqdm(range(n_iters)):
        lr = get_lr(i, max_lr, min_lr, warmup_steps, decay_steps)
        lr_history.append(lr)
        optimizer.set_lr(lr)
        xb, yb = get_batch("train", batch_size, block_size, device)
        optimizer.zero_grad()
        _, loss = model(xb, yb)
        loss.backward()
        if grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        if i % progress_every == 0:
            print(f"Step {i}. Loss {loss.item():.4f}. LR {lr:.6f}")
            est_loss = estimate_loss(model, batch_size, block_size, 200, device)
            train_loss_history.append(est_loss["train"])
            val_loss_history.append(est_loss["val"])
            if est_loss["val"] < best_val_loss:
                best_val_loss = est_loss["val"]
                best_state_dict = deepcopy(model.state_dict())
                best_step = i
            print(f"Estimated loss: train loss {est_loss['train']}; val_loss {est_loss['val']}")
    print(f"Best val loss: {best_val_loss}. Best step: {best_step}")
    return {
        "best_state_dict": best_state_dict,
        "state_dict": deepcopy(model.state_dict()),
        "train_loss_history": train_loss_history,
        "val_loss_history": val_loss_history,
        "best_step": best_step,
        "best_val_loss": best_val_loss,
        "lr_history": lr_history,
    }


def plot_loss(train_loss_history: list[float], val_loss_hisory: list[float], progress_every: int):
    x = list(range(0, len(train_loss_history) * progress_every, progress_every))
    plt.plot(x, train_loss_history, label="train")
    plt.plot(x, val_loss_hisory, label="val")
    plt.xlabel("step")
    plt.ylabel("loss")
    plt.legend()
    plt.grid()
    plt.show()


def plot_lr(lr_history: list[float]):
    plt.plot(list(range(len(lr_history))), lr_history, label="train")
    plt.xlabel("step")
    plt.ylabel("lr")
    plt.legend()
    plt.grid()
    plt.show()


class Head(nn.Module):
    def __init__(self, embedding_size: int, head_size: int, block_size: int, dropout: float):
        super().__init__()
        self.embedding_size = embedding_size
        self.head_size = head_size
        self.block_size = block_size
        self.key = nn.Linear(embedding_size, head_size, bias=False)
        self.query = nn.Linear(embedding_size, head_size, bias=False)
        self.value = nn.Linear(embedding_size, head_size, bias=False)
        causal_mask = torch.tril(torch.ones(block_size, block_size))
        self.register_buffer('causal_mask', causal_mask)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, input_embeddings: torch.Tensor) -> torch.Tensor:
        """
        Принимает input_embeddings с shape (batch_size, seq_length, embedding_size)
        Возвращает output_embeddings с shape (batch_size, seq_length, head_size)
        """
        _, seq_length, embedding_size = input_embeddings.shape
        if seq_length > self.block_size:
            raise ValueError("Sequence length exceeds model max context length!")
        if embedding_size != self.embedding_size:
            raise ValueError("Input embedding dim and model embedding dim are not equal!")
        queries = self.query(input_embeddings)  # (batch_size, seq_length, head_size)
        keys = self.key(input_embeddings)  # (batch_size, seq_length, head_size)
        values = self.value(input_embeddings)  # (batch_size, seq_length, head_size)
        scores = queries @ keys.transpose(-2, -1) / self.head_size ** 0.5 # (batch_size, seq_length, seq_length), строка -- скоры для одного токена
        scores = scores.masked_fill(self.causal_mask[:seq_length, :seq_length][None, :, :] == 0, float("-inf"))
        weights = F.softmax(scores, dim=-1)  # (batch_size, seq_length, seq_length), одна строка -- веса для одного токена
        weights = self.dropout(weights)
        return weights @ values


class MultiHeadAttention(nn.Module):
    def __init__(self, embedding_dim: int, num_heads: int, block_size: int, dropout: float):
        super().__init__()
        if embedding_dim % num_heads:
            raise ValueError("Embedding dim must be divisible by num_heads!")
        self.head_size = embedding_dim // num_heads
        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.heads = nn.ModuleList([
            Head(embedding_dim, self.head_size, block_size, dropout)
            for _ in range(num_heads)
        ])
        self.proj = nn.Linear(embedding_dim, embedding_dim)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, input_embeddings: torch.Tensor) -> torch.Tensor:
        """
        Принимает input_embeddings с shape (batch_size, seq_length, embedding_dim)
        Применяет multihead attention и линейную проекцию
        Возвращает output_embeddings с shape (batch_size, seq_length, embedding_dim)
        """
        head_results = [head(input_embeddings) for head in self.heads]  # list of (batch_size, seq_length, head_size) of size num_heads
        head_results = self.proj(torch.cat(head_results, dim=-1))
        return self.dropout(head_results)  # (batch_size, seq_length, embedding_dim)


class FeedForward(nn.Module):
    def __init__(self, embedding_dim: int, factor: int, dropout: float):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.factor = factor
        self.proj = nn.Sequential(
            nn.Linear(embedding_dim, factor * embedding_dim),
            nn.ReLU(),
            nn.Linear(factor * embedding_dim, embedding_dim),
            nn.Dropout(p=dropout)
        )

    def forward(self, input_embeddings: torch.Tensor) -> torch.Tensor:
        """
        Принимает shape (*, embedding_dim)
        Применяет MLP слой
        Возвращает shape (*, embedding_dim)
        """
        return self.proj(input_embeddings)


@dataclass
class ModelConfig:
    vocab_size: int
    embedding_dim: int
    num_heads: int
    block_size: int
    n_blocks: int
    dropout: float
    ffn_factor: int


class Block(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        if config.embedding_dim % config.num_heads:
            raise ValueError("Embedding dim must be divisible by num_heads!")
        self.embedding_dim = config.embedding_dim
        self.num_heads = config.num_heads
        self.block_size = config.block_size
        self.head_size = config.embedding_dim // config.num_heads
        self.mha = MultiHeadAttention(config.embedding_dim, config.num_heads, config.block_size, config.dropout)
        self.ffn = FeedForward(config.embedding_dim, config.ffn_factor, config.dropout)
        self.layer_norm_1 = nn.LayerNorm(config.embedding_dim)
        self.layer_norm_2 = nn.LayerNorm(config.embedding_dim)

    def forward(self, input_embeddings: torch.Tensor) -> torch.Tensor:
        """
        Принимает shape (batch_size, seq_length, embedding_dim)
        Применяет MHA, FFN, LayerNorm
        Возвращает shape (batch_size, seq_length, embedding_dim)
        """
        x = input_embeddings
        x = x + self.mha(self.layer_norm_1(x))
        x = x + self.ffn(self.layer_norm_2(x))
        return x


class GPTLanguageModel(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.token_embedding_table = nn.Embedding(config.vocab_size, config.embedding_dim)
        self.position_embedding_table = nn.Embedding(config.block_size, config.embedding_dim)
        self.vocab_size = config.vocab_size
        self.embedding_dim = config.embedding_dim
        self.block_size = config.block_size
        self.n_blocks = config.n_blocks
        self.num_heads = config.num_heads
        self.lm_head = nn.Linear(config.embedding_dim, config.vocab_size)
        self.blocks = nn.ModuleList([
            Block(config) for _ in range(config.n_blocks)
        ])
        self.layer_norm_final = nn.LayerNorm(config.embedding_dim)
        self.embedding_dropout = nn.Dropout(p=config.dropout)

    def forward(self, input_ids: torch.Tensor, targets: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        Принимает тензор с индексами с shape (batch_size, sequence_length) и, опционально, тензор с таргетами.
        Возвращает тензор логитов с shape (batch_size, sequence_length, vocab_size)
        """
        _, sequence_length = input_ids.shape
        if sequence_length > self.block_size:
            raise ValueError("Sequence length exceeds model max context length!")
        idxs = torch.arange(sequence_length, device=input_ids.device)  # [0, 1, ..., sequence_length - 1]
        position_embeddings = self.position_embedding_table(idxs)  # (sequence_length, embedding_dim)
        embs = self.token_embedding_table(input_ids)  # (batch_size, sequence_length, embedding_dim)
        embs = embs + position_embeddings  # (batch_size, sequence_length, embedding_dim)
        embs = self.embedding_dropout(embs)
        for block in self.blocks:
            embs = block(embs)  # (batch_size, sequence_length, embedding_dim)
        logits = self.lm_head(self.layer_norm_final(embs))  # (batch_size, sequence_length, vocab_size)
        if targets is None:
            loss = None
        else:
            loss = F.cross_entropy(logits.reshape(-1, self.vocab_size), targets.flatten())
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
    ) -> torch.Tensor:
        """
        Авторегрессионно генерирует max_new_tokens токенов
        Принимает тензор input_ids с shape (batch_size, sequence_length)
        Возвращает тензор токенов с shape (batch_size, sequence_length + max_new_tokens)
        """
        if temperature <= 0:
            raise ValueError("temperature must be positive!")
        if top_k is not None and top_k <= 0:
            raise ValueError("top_k must be positive!")
        if top_p is not None and not (0 < top_p <= 1):
            raise ValueError("top_p must be in (0, 1]")
        result = input_ids.clone()  # (batch_size, curr_seq_length)
        for _ in range(max_new_tokens):
            logits, _ = self.forward(result[:, -self.block_size:])  # (batch_size, curr_seq_length, vocab_size)
            logits = logits[:, -1, :] / temperature  # (batch_size, vocab_size)

            if top_k is not None:
                current_top_k = min(current_top_k, logits.size(-1))
                values, indices = logits.topk(current_top_k, dim=-1)
                filtered_logits = torch.full_like(logits, float("-inf"))
                filtered_logits.scatter_(dim=-1, index=indices, src=values)
                logits = filtered_logits
            
            last_tokens_proba = F.softmax(logits, dim=-1)  # (batch_size, vocab_size)

            if top_p is not None:
                sorted_values, sorted_indices = torch.sort(last_tokens_proba, descending=True, dim=-1)
                cumsum = torch.cumsum(sorted_values, dim=-1)
                sorted_mask = cumsum > top_p
                sorted_mask[..., 1:] = sorted_mask[..., :-1].clone()
                sorted_mask[..., 0] = False
                sorted_values = torch.masked_fill(sorted_values, sorted_mask, 0)
                proba = torch.zeros_like(sorted_values)
                proba.scatter_(dim=-1, index=sorted_indices, src=sorted_values)
                last_tokens_proba = proba / proba.sum(dim=-1, keepdim=True)

            next_tokens = torch.multinomial(last_tokens_proba, num_samples=1)  # (batch_size, 1)
            result = torch.cat([result, next_tokens], dim=1)  # (batch_size, curr_seq_length + 1)
        return result


def encode(texts: list[str], device) -> torch.Tensor:
    return torch.tensor([tokenizer.encode(text) for text in texts], dtype=torch.long, device=device)


def decode(idxs_batch: torch.Tensor) -> list[str]:
    return [tokenizer.decode(idxs.detach().cpu().tolist()) for idxs in idxs_batch]

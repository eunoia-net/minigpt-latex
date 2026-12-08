"""Character-level decoder-only GPT. Attention is explicit so its matrices can be inspected."""
from pathlib import Path
import math
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
BOS, EOS, PAD = 0, 1, 2
CONTEXT, WIDTH, HEADS, LAYERS = 64, 128, 4, 4


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn_norm = nn.LayerNorm(WIDTH)
        self.ff_norm = nn.LayerNorm(WIDTH)
        self.qkv = nn.Linear(WIDTH, WIDTH * 3, bias=False)
        self.out = nn.Linear(WIDTH, WIDTH)
        self.ff = nn.Sequential(nn.Linear(WIDTH, 4*WIDTH), nn.GELU(), nn.Linear(4*WIDTH, WIDTH))
        self.register_buffer('allowed', torch.ones(CONTEXT, CONTEXT, dtype=torch.bool).tril(), persistent=False)

    def forward(self, x, trace_head=None):
        b, t, _ = x.shape
        projected = self.qkv(self.attn_norm(x)).reshape(b, t, 3, HEADS, WIDTH // HEADS)
        q, k, v = projected.permute(2, 0, 3, 1, 4).unbind(0)
        scores = q @ k.transpose(-1, -2) / math.sqrt(WIDTH // HEADS)
        weights = scores.masked_fill(~self.allowed[:t, :t], float('-inf')).softmax(-1)
        combined = weights @ v
        trace = None
        if trace_head is not None:
            trace = {name: array[0, trace_head].detach().cpu()
                     for name, array in [('Q', q), ('K', k), ('V', v), ('scores', scores),
                                         ('weights', weights), ('output', combined)]}
        x = x + self.out(combined.transpose(1, 2).reshape(b, t, WIDTH))
        return x + self.ff(self.ff_norm(x)), trace


class GPT(nn.Module):
    def __init__(self, vocab):
        super().__init__()
        self.vocab = list(vocab)
        self.lookup = {ch:i for i,ch in enumerate(vocab) if i > PAD}
        self.tokens = nn.Embedding(len(vocab), WIDTH)
        self.positions = nn.Embedding(CONTEXT, WIDTH)
        self.blocks = nn.ModuleList(Block() for _ in range(LAYERS))
        self.norm = nn.LayerNorm(WIDTH)
        self.readout = nn.Linear(WIDTH, len(vocab), bias=False)
        for p in self.parameters():
            if p.ndim > 1:
                nn.init.normal_(p, std=0.02)

    def encode(self, text):
        try:
            return [self.lookup[ch] for ch in text]
        except KeyError as exc:
            raise ValueError(f'Character outside training alphabet: {exc.args[0]!r}') from None

    def forward(self, ids, trace_layer=None, head=0):
        x = self.tokens(ids) + self.positions(torch.arange(ids.shape[1], device=ids.device))
        trace = None
        for i, block in enumerate(self.blocks):
            x, detail = block(x, head if i == trace_layer else None)
            if detail is not None:
                trace = detail
        return self.readout(self.norm(x)), trace

    @torch.inference_mode()
    def complete(self, prefix, temperature=0.65, seed=42, max_new=60):
        ids = [BOS] + self.encode(prefix)
        if len(ids) > CONTEXT:
            raise ValueError('Use at most 63 prefix characters.')
        gen = torch.Generator().manual_seed(seed)
        result = []
        for _ in range(min(max_new, CONTEXT-len(ids)+1)):
            logits, _ = self(torch.tensor([ids]))
            step = logits[0,-1].clone()
            step[[BOS, PAD]] = float('-inf')
            if temperature == 0:
                choice = step.argmax().item()
            else:
                choice = torch.multinomial((step / temperature).softmax(-1), 1, generator=gen).item()
            if choice == EOS:
                return prefix + ''.join(result), True
            result.append(self.vocab[choice])
            ids.append(choice)
        return prefix + ''.join(result), False


def load():
    d = torch.load(ROOT/'checkpoint.pt', map_location='cpu', weights_only=True)
    model = GPT(d['vocab'])
    model.load_state_dict(d['weights'])
    return model.eval()


def tensorize(model, formulas):
    data = torch.full((len(formulas), CONTEXT+1), PAD, dtype=torch.long)
    for i, formula in enumerate(formulas):
        ids = [BOS, *model.encode(formula), EOS]
        data[i,:len(ids)] = torch.tensor(ids)
    return data


@torch.inference_mode()
def score(model, data):
    loss = correct = count = 0
    for batch in data.split(48):
        logits, _ = model(batch[:,:-1])
        y = batch[:,1:]
        loss += F.cross_entropy(logits.flatten(0,1), y.flatten(), ignore_index=PAD, reduction='sum').item()
        correct += ((logits.argmax(-1)==y) & (y!=PAD)).sum().item()
        count += (y!=PAD).sum().item()
    return loss/count, correct/count

"""Calcula o BPB (bits por byte) de um checkpoint num arquivo de texto.

Uso:
    python evaluate.py --checkpoint resultados/vanilla/checkpoint.pt --texto corpus/val.txt

O arquivo de texto segue o formato do corpus: documentos separados por uma linha
"<|endoftext|>". A conta é a mesma da função bits_por_byte / avaliar do notebook:
cada documento é tokenizado e recebe <|endoftext|> no fim, os ids são cortados em
janelas de 256 tokens sem sobreposição (os tokens finais que não completam uma janela
ficam de fora), e

    BPB = soma das losses (nats) / (ln 2 × número de bytes dos tokens avaliados)

O tipo de normalização (LayerNorm ou RMSNorm) é detectado pelos pesos do checkpoint.
"""
import argparse
import math

import numpy as np
import torch
import torch.nn as nn
from tokenizers import Tokenizer
from llms_from_scratch.ch03 import MultiHeadAttention
from llms_from_scratch.ch04 import LayerNorm, FeedForward
from llms_from_scratch.qwen3 import RMSNorm

SEP = "\n<|endoftext|>\n"
GPT_CONFIG = {"vocab_size": 16000, "context_length": 256, "emb_dim": 256, "n_heads": 4,
              "n_layers": 4, "drop_rate": 0.1, "qkv_bias": False}


# --- Modelo: o mesmo da seção 10 do notebook (GPTModel do ch04 com a normalização escolhível)
def criar_norm(cfg):
    if cfg["norm"] == "layernorm":
        return LayerNorm(cfg["emb_dim"])
    return RMSNorm(cfg["emb_dim"], eps=1e-5)


class TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.att = MultiHeadAttention(d_in=cfg["emb_dim"], d_out=cfg["emb_dim"],
                                      context_length=cfg["context_length"], num_heads=cfg["n_heads"],
                                      dropout=cfg["drop_rate"], qkv_bias=cfg["qkv_bias"])
        self.ff = FeedForward(cfg)
        self.norm1 = criar_norm(cfg)
        self.norm2 = criar_norm(cfg)
        self.drop_resid = nn.Dropout(cfg["drop_rate"])

    def forward(self, x):
        x = x + self.drop_resid(self.att(self.norm1(x)))
        x = x + self.drop_resid(self.ff(self.norm2(x)))
        return x


class GPTModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
        self.drop_emb = nn.Dropout(cfg["drop_rate"])
        self.trf_blocks = nn.Sequential(*[TransformerBlock(cfg) for _ in range(cfg["n_layers"])])
        self.final_norm = criar_norm(cfg)
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)

    def forward(self, in_idx):
        seq_len = in_idx.shape[1]
        x = self.tok_emb(in_idx) + self.pos_emb(torch.arange(seq_len, device=in_idx.device))
        x = self.trf_blocks(self.drop_emb(x))
        return self.out_head(self.final_norm(x))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True, help="checkpoint.pt salvo pela seção 10 do notebook")
    ap.add_argument("--texto", required=True, help="arquivo .txt no formato do corpus")
    ap.add_argument("--tokenizer", default="resultados/meu_tokenizer_16k/tokenizer.json")
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = Tokenizer.from_file(args.tokenizer)
    eot = tok.token_to_id("<|endoftext|>")

    ck = torch.load(args.checkpoint, map_location=device, weights_only=False)
    estado_modelo = ck["model"] if "model" in ck else ck
    norm = "layernorm" if "final_norm.shift" in estado_modelo else "rmsnorm"
    model = GPTModel(dict(GPT_CONFIG, norm=norm)).to(device)
    model.load_state_dict(estado_modelo)
    model.eval()

    with open(args.texto, encoding="utf-8") as f:
        docs = [d for d in f.read().split(SEP) if d.strip()]
    ids = np.concatenate([np.asarray(e.ids + [eot], dtype=np.int64) for e in tok.encode_batch(docs)])

    bytes_por_token = torch.tensor([len(tok.decode([i], skip_special_tokens=False).encode("utf-8"))
                                    for i in range(tok.get_vocab_size())])
    bytes_por_token[eot] = 1   # o separador conta como uma quebra de linha

    T = GPT_CONFIG["context_length"]
    n_janelas = len(range(0, len(ids) - T, T))
    ids_t = torch.from_numpy(ids)
    soma_loss, soma_bytes = 0.0, 0
    with torch.no_grad():
        for b in range(0, n_janelas, args.batch):
            inicio = torch.arange(b, min(b + args.batch, n_janelas)) * T
            x = torch.stack([ids_t[i:i + T] for i in inicio.tolist()])
            y = torch.stack([ids_t[i + 1:i + T + 1] for i in inicio.tolist()])
            logits = model(x.to(device))
            soma_loss += torch.nn.functional.cross_entropy(
                logits.float().flatten(0, 1), y.to(device).flatten(), reduction="sum").item()
            soma_bytes += bytes_por_token[y].sum().item()

    bpb = soma_loss / (math.log(2) * soma_bytes)
    n_tokens = n_janelas * T
    print(f"checkpoint: {args.checkpoint} ({norm})")
    print(f"texto: {args.texto} | {len(docs):,} documentos | {n_tokens:,} tokens avaliados | {soma_bytes:,} bytes")
    print(f"loss: {soma_loss / n_tokens:.4f} | perplexidade: {math.exp(soma_loss / n_tokens):.2f}")
    print(f"BPB: {bpb:.4f}")


if __name__ == "__main__":
    main()

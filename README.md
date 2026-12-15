# Atividade 1: GPT-2 do zero em português

Um GPT-2 pequeno (4 camadas, 4 cabeças, embeddings de 256, contexto de 256, ~11,4 M parâmetros) treinado do zero no corpus de introduções de trabalhos da UFCG, com um tokenizador BPE byte-level de 16 mil tokens treinado no próprio corpus. A modificação estudada é a troca de **LayerNorm por RMSNorm**, comparada com o modelo vanilla com a mesma semente e o mesmo orçamento de tokens.

O código reaproveita o pacote do livro *Build a Large Language Model (From Scratch)* ([rasbt/LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch)): `MultiHeadAttention` (cap. 3), `LayerNorm`, `FeedForward` e `GPTModel` (cap. 4), `generate` (cap. 5), o laço de treino do Apêndice D e o `RMSNorm` do Qwen3.

## Arquivos

| Arquivo | O que é |
|---|---|
| `atividade1.ipynb` | Notebook único: tokenizador (seção "Meu Tokenizador" e 3), pré-tokenização e dataloaders (4 a 6), treino (10), decodificação (11) e comparação (12) |
| `evaluate.py` | Calcula loss, perplexidade e BPB de um checkpoint em qualquer arquivo de texto |
| `GUIA_LOCAL.md` | Instalação no WSL (Ubuntu) com GPU NVIDIA |
| `requirements.txt` | Dependências (o PyTorch com CUDA é instalado antes, ver o guia) |
| `resultados/meu_tokenizer_16k/tokenizer.json` | Tokenizador treinado |
| `resultados/<experimento>/log.csv` | Log do treino: passo, tokens vistos, losses, perplexidade, BPB, taxa de aprendizado, tokens/s, memória, tempo |
| `resultados/<experimento>/amostras.txt` | Textos gerados com cada estratégia de decodificação |
| `resultados/comparacao_vanilla_rmsnorm.png` | Curvas de loss dos dois modelos e diferença de loss (RMSNorm − vanilla) |
| `resultados/SHA256SUMS` | Hashes SHA-256 dos dois checkpoints |

## Instalação

Ver [GUIA_LOCAL.md](GUIA_LOCAL.md). Resumo:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
pip install --no-deps llms-from-scratch
```

Coloque `corpus_ufcg_introducoes_alunos.zip` na raiz do repositório (o notebook descompacta em `corpus/`).

## Reproduzir os experimentos (um comando cada)

```bash
# Modelo vanilla (LayerNorm)
EXPERIMENTO=vanilla jupyter nbconvert --to notebook --execute atividade1.ipynb --output-dir resultados --output execucao_vanilla --ExecutePreprocessor.timeout=-1

# Modificação: RMSNorm
EXPERIMENTO=rmsnorm jupyter nbconvert --to notebook --execute atividade1.ipynb --output-dir resultados --output execucao_rmsnorm --ExecutePreprocessor.timeout=-1
```

Os dois usam semente 123 e o mesmo orçamento (1 época, mesmos lotes). Se o treino for interrompido, o mesmo comando continua do último checkpoint.

## Avaliar um checkpoint

```bash
python evaluate.py --checkpoint resultados/vanilla/checkpoint.pt --texto corpus/val.txt
python evaluate.py --checkpoint resultados/rmsnorm/checkpoint.pt --texto corpus/val.txt
```

O texto deve ter documentos separados por uma linha `<|endoftext|>` (formato do corpus); um arquivo sem separador é tratado como um documento só. A saída é loss, perplexidade e BPB (bits por byte).

## Configuração do treino

| Item | Valor |
|---|---|
| Modelo | `GPTModel` do livro: 4 camadas, 4 cabeças, emb 256, contexto 256, vocabulário 16.000, dropout 0,1 |
| Otimizador | AdamW, weight decay 0,1 só nas matrizes de peso |
| Taxa de aprendizado | aquecimento linear de 3e-5 a 1e-3 em 5% dos passos, depois cosseno até 1e-6 |
| Gradiente | clipping em norma 1,0 após o aquecimento |
| Precisão | mista (fp16 com `torch.autocast` e `GradScaler`) |
| Lote | 32 sequências de 256 tokens |
| Checkpoint | a cada 500 passos, com estado do otimizador, do scaler e dos geradores aleatórios |

## Resultados

GPU: NVIDIA GeForce RTX 3050 6GB Laptop (WSL2), PyTorch 2.6.0 + CUDA 12.4. Semente 123, 1 época: 3.351 passos de 32 × 256 tokens (27.451.392 tokens). Números da última linha de cada `log.csv`; tokens/s é a média dos 10 registros do log.

| | Vanilla (LayerNorm) | RMSNorm |
|---|---|---|
| Parâmetros (totais = ativos por token) | 11.414.016 | 11.411.712 |
| Loss de validação | 4,3855 | 4,3957 |
| Perplexidade | 80,28 | 81,10 |
| BPB (validação) | 1,2647 | 1,2676 |
| Tokens/s | 41.339 | 43.295 |
| Memória de pico (GB) | 3,29 | 3,22 |
| Tempo (min) | 13,4 | 12,8 |
| BPB (teste) | *após o prazo* | *após o prazo* |

Logs completos: [`resultados/vanilla/log.csv`](resultados/vanilla/log.csv) e [`resultados/rmsnorm/log.csv`](resultados/rmsnorm/log.csv).

## Checkpoints (SHA-256)

Os checkpoints não estão no git, pois possuem cerca de 138 MB cada, o que fica acima do limite de 100 MB do GitHub. Eles estão nesta [pasta do Google Drive](https://drive.google.com/drive/folders/1PBrcVjF-BlJ4HenNINZTO5CUglvDtlBu?usp=sharing), com nomes diferentes para não se confundirem. Depois de baixar, coloque cada um no lugar esperado pelo notebook e pelo `evaluate.py`:

| Arquivo no Drive | Salvar como |
|---|---|
| `vanilla_checkpoint.pt` | `resultados/vanilla/checkpoint.pt` |
| `rmsnorm_checkpoint.pt` | `resultados/rmsnorm/checkpoint.pt` |

| Checkpoint | SHA-256 |
|---|---|
| `resultados/vanilla/checkpoint.pt` | `f4006207b0d62f6196345f96c5e844bceca920b4bc628ac30381717bad69a8ea` |
| `resultados/rmsnorm/checkpoint.pt` | `e177cade2caf703b3014acc5a30d8aad208525a501f98803147b7263cde616e9` |

Para conferir depois de baixar os checkpoints para as pastas acima:

```bash
sha256sum -c resultados/SHA256SUMS
```

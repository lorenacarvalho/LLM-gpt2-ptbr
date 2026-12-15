# Guia: rodar a Atividade 1 no WSL (Ubuntu) com GPU NVIDIA

Tudo abaixo é digitado **no terminal do Ubuntu (WSL)**, não no PowerShell, exceto o passo 0. Os treinos do relatório foram feitos numa RTX 3050 Laptop de 6 GB.

## 0. Conferir o WSL e a GPU (uma vez)

Se o Ubuntu ainda não estiver instalado, no **PowerShell como administrador**: `wsl --install -d Ubuntu` e reinicie.

No Ubuntu:

```bash
nvidia-smi
```

Deve aparecer o nome da placa NVIDIA. Não instale driver NVIDIA dentro do Ubuntu: o WSL usa o driver do Windows.

## 1. Ambiente Python (uma vez)

```bash
sudo apt update && sudo apt install -y python3-venv python3-pip unzip
cd ~/llm/LLM-gpt2-ptbr
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
pip install --no-deps llms-from-scratch
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

A última linha precisa imprimir `True` e o nome da placa. Sempre que abrir um terminal novo: `cd ~/llm/LLM-gpt2-ptbr && source .venv/bin/activate`.

## 2. Corpus (uma vez)

Copie o zip do Windows para a pasta do repositório (ajuste o caminho de Downloads):

```bash
cp /mnt/c/Users/<seu_usuario>/Downloads/corpus_ufcg_introducoes_alunos.zip ~/llm/LLM-gpt2-ptbr/
```

A seção 2 do notebook descompacta sozinha. O zip, a pasta `corpus/`, os checkpoints (`*.pt`) e os ids pré-tokenizados (`*.npy`) estão no `.gitignore`, então não vão para o GitHub.

Mantenha o projeto em `~/...` (disco do Linux), não em `/mnt/c/...`: ler arquivos do Windows pelo WSL é bem mais lento.

## 3. Rodar

### Opção A: Jupyter (interativo)

```bash
jupyter lab --no-browser
```

Abra o link `http://localhost:8888/...` que aparece, no navegador do Windows. Ordem:

1. Seções 1 a 9: rodar tudo uma vez (treina o tokenizador e pré-tokeniza; demora alguns minutos só na primeira vez).
2. Seção 10: na primeira célula, deixe `EXPERIMENTO = ... "vanilla"` e rode a seção inteira.
3. Seção 10: troque para `"rmsnorm"` e rode a seção inteira de novo.
4. Seção 11: gera as amostras dos dois modelos.
5. Seção 12: gráfico e tabela da comparação.

### Opção B: um comando por experimento (o que vai no README)

```bash
EXPERIMENTO=vanilla jupyter nbconvert --to notebook --execute atividade1.ipynb --output-dir resultados --output execucao_vanilla --ExecutePreprocessor.timeout=-1
EXPERIMENTO=rmsnorm jupyter nbconvert --to notebook --execute atividade1.ipynb --output-dir resultados --output execucao_rmsnorm --ExecutePreprocessor.timeout=-1
```

Cada comando roda o notebook inteiro para aquele experimento. A seção 12 só mostra a comparação quando os dois `log.csv` já existem.

## 4. Se der problema

- **`CUDA out of memory`**: feche outros programas que usam a GPU (jogos, navegador com aceleração). O pico medido foi 3,3 GB, cabe em 6 GB. Se ainda faltar, reduza `BATCH_SIZE` na seção 10 **para os dois experimentos**.
- **Treino interrompido**: rode a seção 10 de novo; ele continua do último checkpoint (salvo a cada 500 passos).
- **WSL com pouca RAM**: o WSL usa no máximo metade da RAM do Windows. Se faltar, crie `C:\Users\<seu_usuario>\.wslconfig` com `[wsl2]` e `memory=14GB`, e rode `wsl --shutdown` no PowerShell.

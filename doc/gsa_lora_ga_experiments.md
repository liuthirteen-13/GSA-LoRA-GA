# GSA-LoRA-GA experiment notes

This repo now includes a gradient-spectrum adaptive rank allocation path for
LoRA-GA. The implementation keeps the original LoRA-GA initialization and only
changes how the per-layer LoRA rank is selected.

## Code entry points

- Rank allocation utility:
  - `peft/src/peft/utils/lora_ga_utils/gsa_rank_allocator.py`
- T5/GLUE-style run:
  - `examples/float_t5_sst2.py`
- Llama2/MetaMathQA full precision run:
  - `examples/float_llama2-7b_metamath.py`
- Llama2/MetaMathQA 4-bit run:
  - `examples/quant4_llama-2-7b_metamath.py`

## What the new switches do

Common arguments:

- `gsa_method=none`: original fixed-rank LoRA-GA.
- `gsa_method=budget`: same total trainable-parameter budget as fixed-rank
  LoRA-GA, but ranks are greedily assigned by gradient singular-value gain.
- `gsa_method=threshold`: choose the smallest per-layer rank that reaches
  `gsa_threshold` gradient-energy coverage.
- `gsa_min_rank`: lower bound for each layer.
- `gsa_max_rank`: upper bound for each layer.
- `gsa_alpha_strategy=constant`: keep alpha fixed across layers. This is the
  recommended default when using `use_rslora=True`.
- `gsa_svd_device=cuda` or `cpu`: where to compute the allocation spectra.

The allocation result is saved as:

```text
snapshot/<run_name>/gsa_rank_allocation.json
```

Keep this file for the paper. It records the allocated rank of every layer,
the per-layer singular values, parameter budget, and energy coverage.

## Cluster setup

After pushing this repo to GitHub:

```bash
git clone <your-repo-url>
cd LoRA-GA-main
pip install -r requirements.txt
pip install -e peft
```

If your cluster uses modules, load CUDA/Python/PyTorch first. Use the PyTorch
build required by your CUDA version before installing the project deps.

## T5 quick validation

For paper-style GLUE accuracy tables, prefer the `reproduce` entry because it
already computes the text-to-text classification accuracy used by the original
paper:

```bash
cd reproduce
python run_exp.py +init=gradient +peft=all +dataset_name=sst2 \
  ++peft.lora_r=8 ++peft.lora_alpha=16 ++peft.use_rslora=True \
  ++init.scale=stable ++init.stable_gamma=16 \
  ++gsa.method=none ++seed=0
```

GSA-Budget with the same fixed-rank budget:

```bash
cd reproduce
python run_exp.py +init=gradient +peft=all +dataset_name=sst2 \
  ++peft.lora_r=8 ++peft.lora_alpha=16 ++peft.use_rslora=True \
  ++init.scale=stable ++init.stable_gamma=16 \
  ++gsa.method=budget ++gsa.min_rank=1 ++gsa.max_rank=16 \
  ++gsa.svd_device=cuda ++seed=0
```

The commands below use the newer PEFT example scripts. They are convenient for
debugging the new API path and collecting training curves.

Original fixed-rank LoRA-GA:

```bash
python examples/float_t5_sst2.py \
  --dataset_name sst2 \
  --lora_rank 8 \
  --lora_alpha 16 \
  --sample_size 8 \
  --seed 0 \
  --gsa_method none
```

GSA budget allocation:

```bash
python examples/float_t5_sst2.py \
  --dataset_name sst2 \
  --lora_rank 8 \
  --lora_alpha 16 \
  --sample_size 8 \
  --seed 0 \
  --gsa_method budget \
  --gsa_min_rank 1 \
  --gsa_max_rank 16 \
  --gsa_svd_device cuda
```

GSA threshold allocation:

```bash
python examples/float_t5_sst2.py \
  --dataset_name sst2 \
  --lora_rank 8 \
  --lora_alpha 16 \
  --sample_size 8 \
  --seed 0 \
  --gsa_method threshold \
  --gsa_min_rank 1 \
  --gsa_max_rank 16 \
  --gsa_threshold 0.9 \
  --gsa_svd_device cuda
```

Run the same command for `dataset_name` in:

```text
sst2, cola, mrpc, qnli, mnli
```

Use at least seeds `0, 1, 2` for paper tables.

## Llama2 MetaMathQA validation

Fixed-rank LoRA-GA:

```bash
python examples/quant4_llama-2-7b_metamath.py \
  --lora_rank 8 \
  --lora_alpha 16 \
  --sample_size 32 \
  --seed 0 \
  --gsa_method none
```

GSA budget:

```bash
python examples/quant4_llama-2-7b_metamath.py \
  --lora_rank 8 \
  --lora_alpha 16 \
  --sample_size 32 \
  --seed 0 \
  --gsa_method budget \
  --gsa_min_rank 1 \
  --gsa_max_rank 16 \
  --gsa_svd_device cuda
```

After training, evaluate with:

```bash
python examples/eval_gsm8k.py --model_name <saved-or-merged-model-path>
```

The exact model path depends on how you export or merge checkpoints on the
cluster.

## Suggested paper tables

Main GLUE table:

| Method | Budget ratio | SST-2 | CoLA | MRPC | QNLI | MNLI | Avg |
|---|---:|---:|---:|---:|---:|---:|---:|
| LoRA r=8 | 1.00 | mean +/- std | ... | ... | ... | ... | ... |
| LoRA-GA r=8 | 1.00 | mean +/- std | ... | ... | ... | ... | ... |
| GSA-LoRA-GA Budget | <=1.00 | mean +/- std | ... | ... | ... | ... | ... |
| GSA-LoRA-GA Threshold | variable | mean +/- std | ... | ... | ... | ... | ... |

Convergence table:

| Method | Dataset | Final eval loss | Best accuracy | Steps to target loss | Init time | Peak memory |
|---|---|---:|---:|---:|---:|---:|

Rank allocation analysis:

| Dataset | Method | Avg rank | Min rank | Max rank | Budget ratio | Mean gradient energy coverage |
|---|---|---:|---:|---:|---:|---:|

Use `gsa_rank_allocation.json` to fill the allocation-analysis table.

## Figures to plot

- Training loss vs. step: LoRA, fixed-rank LoRA-GA, GSA-Budget.
- Eval accuracy vs. step for GLUE tasks.
- Histogram or layer-depth plot of allocated ranks.
- Singular-value energy coverage before and after GSA allocation.

The key claim should be conservative:

> GSA-LoRA-GA uses the gradient spectra already computed by LoRA-GA to allocate
> rank under a fixed parameter budget, improving parameter utilization compared
> with uniform fixed-rank allocation.

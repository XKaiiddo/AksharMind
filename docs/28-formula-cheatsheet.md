# 28 · Formula cheatsheet (everything in one page)

## Architecture

```
attention        softmax(QKᵀ/√d_k + mask)·V
RMSNorm          x / sqrt(mean(x²)+ε) · γ
SwiGLU           (SiLU(xW) ⊙ xV)·W₂
RoPE             rotate pairs of dims by angle m·θ_i, θ_i = base^(−2i/d)
MoE              y = Σ top-k gate_i · Expert_i(x)  + load-balance loss
image tokens     (image_size/patch_size)²
MLA cache ratio  2·heads·head_dim / latent_dim
ALiBi bias       −m·|i−j|,  slopes m geometric
```

## Training

```
loss             cross-entropy on labelled positions only (−100 = ignore)
action binning   w=(q99−q01)/255; bin=clamp(round((a−q01)/w),0,255)
compute          C ≈ 6·N·D FLOPs
Chinchilla       L = 1.69 + 406.4/N^0.34 + 410.7/D^0.28
AdamW            decoupled weight decay; β=(0.9,0.95), wd=0.1 typical
Muon             W −= lr·sqrt(max(1,rows/cols))·NewtonSchulz(momentum)
grad clip        scale = max_norm/||g|| if ||g|| > max_norm
z-loss           1e-4 · logsumexp(logits)²
softcap          cap·tanh(logits/cap)
LoRA             ΔW=(α/r)·B·A; params/layer = r·(in+out)
```

## Memory

```
weights          params × bits/8          (bf16 2B, int8 1B, int4 0.5B)
AdamW mixed      ≈18 bytes/param total state
ZeRO-3/FSDP      16P/N bytes per GPU
KV cache         2·layers·kv_heads·head_dim·seq·batch·bytes
quantize         scale=(max−min)/(2^bits−1); q=round((w−min)/scale)
```

## Inference

```
temperature      p ∝ exp(logit/T)
top-p / min-p    nucleus / relative-threshold truncation
speculative      E[tokens]=(1−a^(γ+1))/(1−a); accept w.p. min(1,p/q)
perplexity       exp(mean NLL)
entropy          −Σ p·log2(p) bits
```

## Preference / RL

```
DPO   −log σ(β·margin)        IPO  (margin − 1/(2β))²
KTO   1−σ(±β·(log_ratio−z0))  PPO  −min(rA, clip(r,1±ε)A)
GRPO  A_i=(r_i−mean)/(std+ε)
```

## Evaluation

```
success rate     p ± sqrt(p(1−p)/n)   — always report n
pass@k           1 − C(n−c,k)/C(n,k)
ECE              Σ (|B_b|/n)·|acc(B_b) − conf(B_b)|
MFU              achieved FLOPs/s ÷ peak FLOPs/s
pipeline bubble  (p−1)/(m+p−1)
all-reduce       2(N−1)/N × grad_bytes per GPU
mixture          p_i = w_i/Σw; repeats_i = S·B·p_i/size_i
```

Every formula above has tested code in `src/model_from_scratch/`.
Start from doc 19 (OpenVLA notes) and doc 01 (roadmap).

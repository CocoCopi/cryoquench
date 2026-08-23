<div align="center">
  <img src="https://raw.githubusercontent.com/CocoCopi/CC_Web/main/Logos/CRYOQUENCH.png" alt="CRYOQUENCH.png" />
</div>

<div align="center">
  <em>Machine-learning framework for Corros.</em>
</div>

# CryoQuench 🔥❄️

**A from-scratch machine-learning framework written in Corros** — tensors, autograd,
layers, optimizers, and a training loop — with a fast native C tensor core behind a
dynamic FFI. Built entirely from scratch, no TensorFlow/PyTorch code, no Python.

## One-line install

```bash
curl -fsSL https://raw.githubusercontent.com/CocoCopi/cryoquench/main/install.sh | sh
```

Needs `corros` (installed automatically if missing) and a C compiler (`cc`).
The installer builds the tensor core and drops `quench.cro` where `corros` can
`adopt` it.

... (full README preserved) ...

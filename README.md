# gpu-gate

Wait for a free GPU, claim it, set `CUDA_VISIBLE_DEVICES`, and run your command.

On a shared multi-GPU box without a cluster scheduler, starting a job means
watching `nvidia-smi`, picking a card by hand, and exporting the env var.
`gpu-gate` does that for you.

```console
$ gpu-gate run --min-free-mb 8000 -- python train.py
```

## License

MIT.

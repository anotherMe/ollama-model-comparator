
# ollama-model-comparator

Run the same prompt through different models and compare results


## How the “exclude model loading time” part works

Ollama loads a model on first use, which can take several seconds (big models even 20–40+ seconds).

To exclude this, we:

1. Run a warmup call:

```
warm_model(model)
```

2. Discard the warmup time.

3. Measure only the real generation time.

This gives accurate generation performance across models of different sizes.
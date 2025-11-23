import time
import subprocess
import json

def run_ollama(model: str, prompt: str):
    """Run a prompt through an Ollama model and measure metrics."""
    start = time.time()

    # Run ollama via CLI to get raw timings and token counts
    result = subprocess.run(
        ["ollama", "run", model, prompt],
        capture_output=True,
        text=True
    )

    end = time.time()
    duration = end - start

    output_text = result.stdout.strip()

    # Optional: get model metadata (context window, etc.)
    meta = subprocess.run(
        ["ollama", "show", model, "--format", "json"],
        capture_output=True,
        text=True
    )

    try:
        meta_json = json.loads(meta.stdout)
    except Exception:
        meta_json = {}

    # Rough token estimate (depends on tokenizer; good enough for comparison)
    tokens = len(output_text.split())

    return {
        "model": model,
        "output": output_text,
        "duration_s": duration,
        "tokens": tokens,
        "tokens_per_second": tokens / duration if duration > 0 else 0,
        "meta": meta_json,
    }


def compare_models(models, prompt):
    results = []
    for m in models:
        print(f"\n=== Running {m} ===")
        res = run_ollama(m, prompt)
        results.append(res)

        print(f"Tokens: {res['tokens']}")
        print(f"Duration: {res['duration_s']:.2f} s")
        print(f"TPS: {res['tokens_per_second']:.2f}")

    return results

if __name__ == "__main__":
    MODELS = [ "qwen2.5", "deepseek-r1:latest", "llama3.1", "mistral", "phi4"]
    PROMPT = "Explain the difference between supervised and unsupervised learning in one paragraph."

    results = compare_models(MODELS, PROMPT)

    print("\n\n===== SUMMARY =====")
    for r in results:
        print(f"\nModel: {r['model']}")
        print(f"TPS: {r['tokens_per_second']:.2f}")
        print(f"Output:\n{r['output']}\n")

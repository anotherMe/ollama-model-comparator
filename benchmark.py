
import time
import subprocess
import csv
from pathlib import Path


def ollama_run(model: str, prompt: str):
    """
    Run a prompt through Ollama and measure the *generation time* only.
    The model is assumed to be already warm.
    """
    start = time.time()

    p = subprocess.Popen(
        ["ollama", "run", model],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True
    )

    stdout, stderr = p.communicate(prompt)
    end = time.time()

    duration = end - start
    output_text = stdout.strip()

    tokens = len(output_text.split())
    tps = tokens / duration if duration > 0 else 0

    return {
        "model": model,
        "output": output_text,
        "duration": duration,
        "tokens": tokens,
        "tps": tps,
        "stderr": stderr,
    }


def warm_model(model: str):
    """
    Warm the model by doing a 1-token generation.
    This forces Ollama to load the model into memory.
    The warm-up time is IGNORED.
    """
    subprocess.run(
        ["ollama", "run", model, "Warmup."],
        capture_output=True,
        text=True
    )


def run_benchmark(models, prompt, runs=3):
    results = []

    for model in models:
        print(f"\n=== Warming {model} ===")
        warm_model(model)

        model_runs = []
        print(f"=== Running {model} ===")

        for i in range(runs):
            res = ollama_run(model, prompt)
            model_runs.append(res)

            print(
                f"Run {i+1}: {res['tokens']} tokens | "
                f"{res['duration']:.3f}s | {res['tps']:.2f} t/s"
            )

        # Average metrics
        avg_duration = sum(r["duration"] for r in model_runs) / runs
        avg_tokens = sum(r["tokens"] for r in model_runs) / runs
        avg_tps = sum(r["tps"] for r in model_runs) / runs

        results.append({
            "model": model,
            "avg_duration": avg_duration,
            "avg_tokens": avg_tokens,
            "avg_tps": avg_tps,
            "outputs": [r["output"] for r in model_runs],
        })

        print(
            f"AVG: {avg_tokens:.1f} tokens | "
            f"{avg_duration:.3f}s | {avg_tps:.2f} t/s"
        )

    return results

def export_csv(results, filename="benchmark_results_{}.csv".format(time.strftime("%Y%m%d_%H%M%S"))):
    print(f"Results exported to {filename}")
    with open(filename, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Model", "Avg Duration", "Avg Tokens", "Avg TPS"])

        for r in results:
            writer.writerow([
                r["model"],
                f"{r['avg_duration']:.4f}",
                f"{r['avg_tokens']:.1f}",
                f"{r['avg_tps']:.2f}",
            ])

def export_markdown(results, prompt, models, filename="benchmark_report_{}.md".format(time.strftime("%Y%m%d_%H%M%S"))):
    with open(filename, "w", encoding="utf-8") as f:
        f.write("# Local LLM Benchmark Report\n\n")

        f.write("## Prompt Used\n")
        f.write("```\n")
        f.write(prompt.strip() + "\n")
        f.write("```\n\n")

        f.write("## Tested Models\n")
        for m in models:
            f.write(f"- {m}\n")
        f.write("\n")

        f.write("## Summary Table\n")
        f.write("| Model | Avg Duration (s) | Avg Tokens | Avg TPS |\n")
        f.write("|-------|------------------|------------|---------|\n")

        for r in results:
            f.write(
                f"| {r['model']} | "
                f"{r['avg_duration']:.3f} | "
                f"{r['avg_tokens']:.1f} | "
                f"{r['avg_tps']:.2f} |\n"
            )

        f.write("\n---\n")

        for r in results:
            f.write(f"## Model: {r['model']}\n")

            f.write(f"- **Average duration:** {r['avg_duration']:.3f} seconds\n")
            f.write(f"- **Average tokens:** {r['avg_tokens']:.1f}\n")
            f.write(f"- **Average TPS:** {r['avg_tps']:.2f}\n\n")

            for i, output in enumerate(r["outputs"]):
                f.write(f"### Run {i+1} Output\n")
                f.write("```\n")
                f.write(output.strip() + "\n")
                f.write("```\n\n")

        f.write("\n---\n")
        f.write("Report generated automatically by the benchmark script.\n")


def side_by_side_output(results, output_file="comparison.txt"):
    with open(output_file, "w", encoding="utf-8") as f:
        for r in results:
            f.write("=" * 80 + "\n")
            f.write(f"MODEL: {r['model']}\n")
            f.write("=" * 80 + "\n")

            for i, out in enumerate(r["outputs"]):
                f.write(f"\n--- Run {i+1} ---\n")
                f.write(out + "\n")


def load_long_context(path: str):
    return Path(path).read_text(encoding="utf-8")


def conversation_prompt(turns):
    # turns = [(user1, assistant1), (user2, assistant2), ...]
    text = ""
    for u, a in turns:
        text += f"User: {u}\nAssistant: {a}\n"
    return text

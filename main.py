
from benchmark import export_csv, export_markdown, run_benchmark, side_by_side_output


if __name__ == "__main__":

    models = [
        "llama3.1:8b",
        "mistral:7b",
        "qwen2.5:7b",
        "deepseek-r1:8b"
    ]

    prompt = "Explain the difference between supervised and unsupervised learning in one concise paragraph."

    results = run_benchmark(models, prompt, runs=3)

    export_csv(results)
    export_markdown(results, prompt, models)
    side_by_side_output(results)

    print("\nBenchmark completed. Results saved to:")
    print(" - benchmark_results.csv")
    print(" - benchmark_report.md")
    print(" - comparison.txt")

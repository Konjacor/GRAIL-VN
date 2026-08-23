"""
Runner script to execute all goal and judge evaluations concurrently.

Usage:
    python src/vngen/evalops/run_all_evals.py
    
    # Or from any directory:
    python -m vngen.evalops.run_all_evals
"""
import subprocess
import sys
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

# Always resolve paths relative to this file so the script can be called
# from any working directory.
PROJECT_ROOT = Path(__file__).resolve().parents[3]
RESULTS_DIR = Path(__file__).resolve().parent / "experiment_results"


def run_command(cmd: list[str], task_name: str) -> bool:
    print(f"🚀 [STARTED] {task_name}")
    
    start_time = time.time()
    # Let stdout/stderr flow naturally to the console. They will interleave,
    # but the logs will have timestamps and component names.
    result = subprocess.run(cmd, cwd=str(PROJECT_ROOT))
    elapsed = time.time() - start_time

    if result.returncode == 0:
        print(f"✅ [SUCCESS] {task_name} (in {elapsed:.1f}s)")
        return True
    else:
        print(f"❌ [FAILED] {task_name} (Exit Code {result.returncode})")
        return False


if __name__ == "__main__":
    judge_dir = RESULTS_DIR / "judge"
    judge_dir.mkdir(parents=True, exist_ok=True)

    commands = {
        # "Goal Evaluation (All Groups)": [
        #     "python", "-m", "vngen.evalops.run_goal_eval",
        #     "--evaluator", "qwen",
        # ],
        # "Judge: MCTS vs Baseline": [
        #     "python", "-m", "vngen.evalops.run_judge_eval",
        #     "--group_a", "mcts_full",
        #     "--group_b", "graph_only_iterative",
        #     "--output", str(judge_dir / "judge_mcts_vs_baseline.json"),
        #     "--evaluator", "qwen",
        # ],
        # "Judge: MCTS vs Iterative": [
        #     "python", "-m", "vngen.evalops.run_judge_eval",
        #     "--group_a", "mcts_full",
        #     "--group_b", "iterative_full",
        #     "--output", str(judge_dir / "judge_mcts_vs_iterative.json"),
        #     "--evaluator", "qwen",
        # ],
        # "Judge: Iterative vs Baseline": [
        #     "python", "-m", "vngen.evalops.run_judge_eval",
        #     "--group_a", "iterative_full",
        #     "--group_b", "graph_only_iterative",
        #     "--output", str(judge_dir / "judge_iterative_vs_baseline.json"),
        #     "--evaluator", "qwen",
        # ],
        "Judge: MCTS vs memory": [
            "python", "-m", "vngen.evalops.run_judge_eval",
            "--group_a", "mcts_full",
            "--group_b", "text_memory_iterative",
            "--output", str(judge_dir / "judge_mcts_vs_memory_digest.json"),
            "--evaluator", "qwen",
        ],
        # "Judge: MCTS vs bulk": [
        #     "python", "-m", "vngen.evalops.run_judge_eval",
        #     "--group_a", "mcts_full",
        #     "--group_b", "no_graph_bulk",
        #     "--output", str(judge_dir / "judge_mcts_vs_bulk.json"),
        #     "--evaluator", "qwen",
        # ],
        # "Execution-aware VN Artifact Judge": [
        #     "python", "-m", "vngen.evalops.run_execution_judge_eval",
        #     "--groups", "mcts_full", "text_memory_iterative", # "graph_only_iterative",
        #     "--output", str(RESULTS_DIR / "execution_judge" / "execution_judge_results.json"),
        #     "--evaluator", "qwen",
        # ],
    }

    print("🌟 STARTING VNGen FULL EVALUATION SUITE (CONCURRENT MODE) 🌟")
    print(f"Submitting {len(commands)} jobs to run in parallel...\n")
    
    global_start = time.time()
    all_success = True
    
    # Use 4 workers to run all 4 jobs exactly at the same time
    with ThreadPoolExecutor(max_workers=len(commands)) as executor:
        future_to_name = {
            executor.submit(run_command, cmd, name): name 
            for name, cmd in commands.items()
        }
        
        for future in as_completed(future_to_name):
            name = future_to_name[future]
            try:
                success = future.result()
                if not success:
                    all_success = False
            except Exception as exc:
                print(f"💥 [CRASH] {name} generated an exception: {exc}")
                all_success = False

    global_elapsed = time.time() - global_start
    
    print("\n" + "="*80)
    if all_success:
        print(f"🎉 ALL EVALUATIONS COMPLETED SUCCESSFULLY in {global_elapsed:.1f}s! 🎉")
        sys.exit(0)
    else:
        print(f"⚠️ SOME EVALUATIONS FAILED. Finished in {global_elapsed:.1f}s. Check logs above. ⚠️")
        sys.exit(1)

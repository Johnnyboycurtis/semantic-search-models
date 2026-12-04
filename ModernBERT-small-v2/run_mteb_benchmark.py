import sys
import time
import numpy as np
import mteb

MODEL_NAME = sys.argv[1] if len(sys.argv) > 1 else "johnnyboycurtis/ModernBERT-small-v2"
TASK_NAMES = ["ArguAna", "SciFact", "NFCorpus", "FiQA2018"]

model = mteb.get_model(MODEL_NAME)
tasks = mteb.get_tasks(tasks=TASK_NAMES)

start_total = time.perf_counter()
results = mteb.evaluate(model, tasks=tasks, encode_kwargs={"batch_size": 128})
total_elapsed = time.perf_counter() - start_total

print(f"\nModel: {MODEL_NAME}")
print("-" * 68)
print(f"{'Dataset':<12} | {'nDCG@10':>8} | {'Recall@10':>9} | {'MRR@10':>8} | {'MAP@10':>8}")
print("-" * 68)

ndcgs, recalls, mrrs, maps = [], [], [], []

for task_res in results.task_results:
    scores = task_res.scores["test"][0]
    ndcg = scores["ndcg_at_10"]
    rec = scores["recall_at_10"]
    mrr = scores["mrr_at_10"]
    map_10 = scores["map_at_10"]

    ndcgs.append(ndcg)
    recalls.append(rec)
    mrrs.append(mrr)
    maps.append(map_10)

    print(
        f"{task_res.task_name:<12} | "
        f"{ndcg:>8.4f} | "
        f"{rec:>9.4f} | "
        f"{mrr:>8.4f} | "
        f"{map_10:>8.4f}"
    )

print("-" * 68)
print(
    f"{'Macro Avg':<12} | "
    f"{np.mean(ndcgs):>8.4f} | "
    f"{np.mean(recalls):>9.4f} | "
    f"{np.mean(mrrs):>8.4f} | "
    f"{np.mean(maps):>8.4f}"
)
print(f"\nTotal evaluation time: {total_elapsed:.1f}s")

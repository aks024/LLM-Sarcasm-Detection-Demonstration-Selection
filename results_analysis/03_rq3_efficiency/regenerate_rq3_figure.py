import matplotlib.pyplot as plt

# ============================================================
# RQ3 — FINAL VERIFIED F1 RESULTS
# ============================================================

shots = [1, 3, 5, 10, 20]

random_f1 = [
    79.0537,
    78.6102,
    78.3298,
    78.9446,
    78.0164
]

relevant_f1 = [
    80.4947,
    84.0909,
    84.4613,
    83.4848,
    83.0801
]

relevant_diverse_f1 = [
    80.1347,
    84.6320,
    83.8675,
    83.4737,
    82.4324
]

plt.figure(figsize=(9, 6))

plt.plot(
    shots,
    random_f1,
    marker="o",
    linewidth=2,
    label="Random"
)

plt.plot(
    shots,
    relevant_f1,
    marker="o",
    linewidth=2,
    label="Relevant"
)

plt.plot(
    shots,
    relevant_diverse_f1,
    marker="o",
    linewidth=2,
    label="Relevant + Diverse"
)

plt.xlabel("Number of demonstrations")
plt.ylabel("Positive-class F1 (%)")
plt.title("F1 Performance Across Demonstration Selection Strategies")

plt.xticks(shots)
plt.ylim(75, 87)
plt.grid(True, alpha=0.3)
plt.legend()

plt.tight_layout()

plt.savefig(
    "../../figures/f1_vs_shots_all_strategies.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Saved: figures/f1_vs_shots_all_strategies.png")
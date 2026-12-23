import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def scatter(true, got, path):
    fig, ax = plt.subplots(figsize=(5.4, 5.4))
    ax.plot([0, 100], [0, 100], color="#999", lw=1)
    ax.scatter(true * 100, got * 100, s=13, alpha=0.6, color="#e07a1f", edgecolor="none")
    ax.set(xlabel="true level (%)", ylabel="measured level (%)", xlim=(0, 100), ylim=(0, 100), aspect="equal")
    ax.set_title("Rendered tanks: measured against true", loc="left")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)

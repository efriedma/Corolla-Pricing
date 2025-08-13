import matplotlib.pyplot as plt

from sklearn import tree

def plot_tree_diagram(model, feature_names, class_names=None, filename=None):
    fig, ax = plt.subplots(figsize=(12,8))
    tree.plot_tree(model, feature_names=feature_names,
                   class_names=class_names, filled=True, ax=ax)
    if filename: fig.savefig(filename)

def plot_bar(importances, names, title, filename=None, top_n=20):
    """
    Plots top_n most important features as a horizontal bar chart.
    """
    idx = importances.argsort()[::-1]  # Sort by importance
    names_sorted = [names[i] for i in idx]
    importances_sorted = importances[idx]

    # Limit to top_n features
    names_sorted = names_sorted[:top_n]
    importances_sorted = importances_sorted[:top_n]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(range(len(names_sorted)), importances_sorted, align='center')
    ax.set_yticks(range(len(names_sorted)))
    ax.set_yticklabels(names_sorted)
    ax.invert_yaxis()  # Highest importance at the top
    ax.set_title(title)
    ax.set_xlabel("Importance Score")

    plt.tight_layout()

    if filename:
        fig.savefig(filename, bbox_inches='tight')

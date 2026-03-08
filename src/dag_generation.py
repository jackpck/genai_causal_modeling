import numpy as np
import networkx as nx
import matplotlib.pyplot as plt

def generate_DAG(M: int,
                 density: float,
                 seed: int = 123) -> np.ndarray:
    Adj = np.zeros(shape=(M,M))
    rng = np.random.default_rng(seed)
    for i in range(M):
        for j in range(i+1,M):
            Adj[i][j] = rng.choice([0,1], p=[1-density, density])
    return Adj

def plot_DAG(adj: np.ndarray) -> None:
    G = nx.from_numpy_array(adj, create_using=nx.DiGraph)
    pos = nx.spring_layout(G)
    nx.draw(G, pos, with_labels=True,
            arrows=True)
    plt.show()


if __name__ == "__main__":
    import time

    M = 11
    density = 0.3
    seed = int(str(time.time())[-3:])
    Adj = generate_DAG(M=M, density=density, seed=seed)
    print(Adj)
    plot_DAG(adj=Adj)
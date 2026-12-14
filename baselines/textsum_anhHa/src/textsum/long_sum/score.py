import math

def sigmoid(x: float) -> float:
    return 1. / (1. + math.exp(-x))

def distance(i: int, j: int):
    return abs(i - j)

def gaussian_decay(x: float, sigma: float) -> float:
    result = math.exp(-(x - sigma) ** 2 / (2 * sigma ** 2))
    result = min(max(result, 0.0), 1.0)
    return result

def proximity(i: int, j: int, sigma: float) -> float:
    dist = distance(i, j)
    return gaussian_decay(dist, sigma)

def normalize_similarity(sim: float) -> float:
    result = sim + 1.0 / 2.0
    result = min(max(result, 0.0), 1.0)
    return result


def suppression(s: float, k: float, t:float) -> float:
    return sigmoid(k * (s - t))

def link_score(i, j, sim_matrix, lam=0.7, sigma=3.0, k=25.0, t =0.15) -> float:
    sim = sim_matrix[i, j]
    sim_norm = normalize_similarity(sim)
    return lam * sim_norm + (1 - lam) * proximity(i, j, sigma) * suppression(sim_norm, k, t)

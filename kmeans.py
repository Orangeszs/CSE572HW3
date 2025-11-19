import numpy as np
import pandas as pd
import time

labels = pd.read_csv('label.csv', header=None)[0]
data = pd.read_csv("data.csv")
center_count = labels.nunique()

def random_initial_centers(data, k):
    idx = np.random.choice(len(data), k, replace=False)
    return np.array(data[idx], copy=True)

def euclidean_distance(a, b):
    a = np.array(a)
    b = np.array(b)
    return np.sqrt(np.sum((a-b)**2))

def cosine_distance(a, b):
    a = np.array(a, dtype=float)
    b = np.array(b, dtype=float)
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 1.0
    return 1.0 - np.dot(a, b) / (na * nb)

def jaccard_distance(a, b):
    a_bin = np.array(a) != 0
    b_bin = np.array(b) != 0
    inter = np.logical_and(a_bin, b_bin).sum()
    uni = np.logical_or(a_bin, b_bin).sum()
    if uni == 0:
        return 0.0
    return 1.0 - inter / float(uni)

def closest_centroid(point, centroids, metric="euclidean"):
    distances = []
    for centroid in centroids:
        if metric == "euclidean":
            distances.append(euclidean_distance(point, centroid))
        elif metric == "cosine":
            distances.append(cosine_distance(point, centroid))
        elif metric == "jaccard":
            distances.append(jaccard_distance(point, centroid))
        else:
            raise ValueError("wrong metric")
    distances = np.array(distances)
    return np.argmin(distances)

def objective_function(twod_membership, centroids, metric):
    objective_function_result = 0.0
    for centroid_index, membership in enumerate(twod_membership):
        for point in membership:
            if metric == "euclidean":
                d = euclidean_distance(point, centroids[centroid_index])
            elif metric == "cosine":
                d = cosine_distance(point, centroids[centroid_index])
            else:
                d = jaccard_distance(point, centroids[centroid_index])
            objective_function_result += d * d
    return objective_function_result

def majority_vote_accuracy(labels, membership, k):
    cluster_labels = [-1] * k
    correct = 0
    for c in range(k):
        idxs = []
        for i, m in enumerate(membership):
            if m == c:
                idxs.append(i)
        if len(idxs) == 0:
            cluster_labels[c] = -1
            continue
        true_labels = labels.iloc[idxs]
        vals, counts = np.unique(true_labels, return_counts=True)
        cluster_labels[c] = vals[np.argmax(counts)]
    for i in range(len(membership)):
        c = membership[i]
        if c >= 0 and cluster_labels[c] != -1 and labels.iloc[i] == cluster_labels[c]:
            correct += 1
    return float(correct) / float(len(membership))

def run_kmeans(data, metric, max_iter, stop_type, k):
    membership = [-1] * len(data)
    centroids = random_initial_centers(data.values, k)
    centroid_has_changed = True
    iteration = 0
    prev_sse = None
    twod_membership = [[] for _ in range(k)]
    start_time = time.time()

    while centroid_has_changed:
        iteration += 1
        if iteration > max_iter and stop_type in ["combined", "max_iter", "sse_increase", "centroid"]:
            break

        centroid_has_changed = False

        for index, point in enumerate(data.values):
            membership[index] = closest_centroid(point, centroids, metric)

        twod_membership = [[] for _ in range(k)]
        for index, item in enumerate(data.values):
            twod_membership[membership[index]].append(item)

        for index, oldCentroid in enumerate(centroids):
            members = twod_membership[index]
            if len(members) == 0:
                newCentroid = oldCentroid
            else:
                newCentroid = np.mean(np.array(members), axis=0)
            if not np.array_equal(oldCentroid, newCentroid):
                centroid_has_changed = True
                centroids[index] = newCentroid

        sse = objective_function(twod_membership, centroids, metric)

        if stop_type == "combined":
            if (not centroid_has_changed) or (prev_sse is not None and sse > prev_sse) or iteration >= max_iter:
                break
        elif stop_type == "sse_increase":
            if (prev_sse is not None and sse > prev_sse) or iteration >= max_iter:
                break
        elif stop_type == "centroid":
            if (not centroid_has_changed) or iteration >= max_iter:
                break
        elif stop_type == "max_iter":
            if iteration >= max_iter:
                break

        prev_sse = sse

    end_time = time.time()
    elapsed = end_time - start_time
    final_sse = objective_function(twod_membership, centroids, metric)
    return centroids, membership, final_sse, iteration, elapsed

metrics = ["euclidean", "cosine", "jaccard"]

# Q1, Q2, Q3 with combined stop criteria
print("Q1/Q2/Q3 with combined stopping rule:")
for metric in metrics:
    centroids, membership, sse, iterations, elapsed = run_kmeans(data, metric, 500, "combined", center_count)
    acc = majority_vote_accuracy(labels, membership, center_count)
    print(metric, "SSE:", sse, "Accuracy:", acc, "Iterations:", iterations, "Time:", elapsed)

# Q4: different terminating conditions
print("\nQ4 SSE for different terminating conditions (max_iter = 100):")
for metric in metrics:
    centroids_c, membership_c, sse_c, it_c, el_c = run_kmeans(data, metric, 100, "centroid", center_count)
    centroids_s, membership_s, sse_s, it_s, el_s = run_kmeans(data, metric, 100, "sse_increase", center_count)
    centroids_m, membership_m, sse_m, it_m, el_m = run_kmeans(data, metric, 100, "max_iter", center_count)
    print(metric,
          "no centroid change SSE:", sse_c,
          "sse increase SSE:", sse_s,
          "max iter SSE:", sse_m)

from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector, Operator
import numpy as np
from collections import defaultdict
import math
import time
import json
import matplotlib.pyplot as plt

basis1 = ["1000", "0100", "0010", "0001"]
basis2 = basis1
#basis2 = ["0000", "0011", "0101", "0110"]
#basis1 = basis2

PC_patterns_16 = []
# builds 16 bit patterns from the bases patterns
for p in basis1:
    for q in basis2:
        base = ""
        for bit in p:
            if bit == '0':
                base = base + q
            else:
                not_q = ''.join('1' if b == '0' else '0' for b in q)
                base = base + not_q
                
        PC_patterns_16.append(base)

pc = PC_patterns_16

PC_patterns_16 = []
# builds 16 bit patterns from the bases patterns
for p in pc:
    for q in ["00", "01"]:
        base = ""
        for bit in p:
            if bit == '0':
                base = base + q
            else:
                not_q = ''.join('1' if b == '0' else '0' for b in q)
                base = base + not_q
                
        PC_patterns_16.append(base)


        


print(PC_patterns_16)

def pattern_to_vector(p):
    return [int(b) for b in p]

#print(PC_patterns_16)

perfectly_classifiable = [pattern_to_vector(p) for p in PC_patterns_16]

print(perfectly_classifiable)

# Constructs the C2 Gate: (H x H) CZ (Z x Z) (H x H) 
def build_C2():
    qc = QuantumCircuit(2, name='C2')
    qc.x([0,1])
    qc.cz(0, 1)
    qc.x([0,1])
    qc.h([0, 1])
    qc.cz(0, 1)
    qc.z([0, 1])
    qc.h([0, 1])
    U = Operator(qc).data
    print(U)
    return qc

def build_B1():
    qc = QuantumCircuit(1, name='B1')
    qc.h(0)
    return qc

# builds the corresponding gate for the basis
def build_C2_prime(basis, n):

    bits = []
    for base in basis:
        int_bits = [-1 if b == '1' else 1 for b in base]
        bits.append(int_bits)

        
    c2_prime = 1/n**(1/2) * np.array(bits) # ???

    #print(c2_prime)

    qc = QuantumCircuit(int(math.log2(n)), name='C2_prime') # adds a circuit with the number of qubits corresponding to the rank

    qc.unitary(c2_prime, list(range(0, int(math.log2(n))))) # applies gate
    
    return qc

    


# Creates the Tensor Product between C2 and C2
def build_classifier_matrix():

    classifier = Operator(build_C2_prime(PC_patterns_16, len(PC_patterns_16[0]))).data
    
    return classifier


# Computes probabilities for all 2^(2^n) bit pattern vectors
def compute_all_probs(classifier, all_patterns):
    
    num_functions, n = all_patterns.shape
    
    probs = np.zeros((num_functions, n), dtype=float)
    
    for pattern in range(num_functions):
        
        # This shifts the pattern to the ith bit
        pattern_vector = all_patterns[pattern]
        
        # Builds the state vector
        psi_2 = np.zeros(n, dtype=complex)
        for i in range(n):
            phase = 1.0 if pattern_vector[i] == 0 else -1.0
            psi_2[i] = phase * (1.0 / n**(1/2))
        
        # Applies the classifier matrix to the state vector
        psi_3 = np.zeros(n, dtype=complex)
        for i in range(n):
            total = 0
            for j in range(n):
                total += classifier[i, j] * psi_2[j]
            psi_3[i] = total
        
        # Compute measurement probability for each pattern at each perfectly classifiable pattern
        for i in range(n):
            probs[pattern, i] = abs(psi_3[i]) ** 2

        if (pattern + 1) % 1000 == 0:
            print(f"{pattern + 1} / {num_functions} probabilities")
    
    return probs

# Computes Minimum Hamming Distance from each of the bit patterns to one of the pattern bases
# Returns their distances
def hamming_distances_to_pc(all_bits):
    
    num_functions = len(all_bits) # 2^n
    num_patterns = len(perfectly_classifiable) # n
    pattern_length = len(perfectly_classifiable[0])
    
    distances = np.zeros((num_functions, num_patterns), dtype=int)

    # Calculates the number of differences between each bit pattern and a perfectly classifiable one
    for pattern in range(num_functions):
        for i in range(num_patterns):
            dist = 0
            for j in range(pattern_length):
                if all_bits[pattern][j] != perfectly_classifiable[i][j]:
                    dist += 1
            distances[pattern][i] = dist
    
    return distances

# This flips the passed in number of bits to generate count samples
# Since it does not check the minimum Hamming distance from the basis
# the actual number of samples may be smaller 
def sampling(flip_dist, count, pc_array, num_bits, num_pc):
    pc_indices = np.random.randint(0, num_pc, size=count)
    bases = pc_array[pc_indices]

    samples = bases.copy()
    for i in range(count):
        flip_positions = np.random.choice(num_bits, size=flip_dist, replace=False)
        samples[i, flip_positions] = 1.0 - samples[i, flip_positions]

    return samples


# Generates one candidate bit vector constructed at `target_dist` from a random PC pattern
def generate_sample(target_dist, pc_array, num_bits, num_pc):
    pc_idx = np.random.randint(0, num_pc)
    base = pc_array[pc_idx].copy()
    flip_positions = np.random.choice(num_bits, size=target_dist, replace=False)
    for pos in flip_positions:
        base[pos] = 1.0 - base[pos]
    return base


# This runs until it reaches count number of samples at the target hamming distance
def sample_at_hamming_distance(target_dist, count):
    num_bits = len(perfectly_classifiable[0])
    num_pc = len(perfectly_classifiable)
    pc_array = np.array(perfectly_classifiable, dtype=np.float32)

    samples = []
    true_dists = [] # 
    kept = set() # observed samples
    observed_count = 0
    total_generated = 0

    # Loops until count samples are created
    while observed_count < count:
        sample = generate_sample(target_dist, pc_array, num_bits, num_pc)

        # This skips duplicates
        key = tuple(sample.astype(np.int8))
        if key in kept:
            total_generated += 1
            continue

        # This checks the minimum Hamming distance for the sample
        dists = np.sum(np.abs(sample - pc_array), axis=1).astype(int)
        true_d = int(dists.min())

        if true_d == target_dist:
            kept.add(key)
            samples.append(sample)
            true_dists.append(true_d)
            observed_count += 1

        total_generated += 1
        if total_generated % 1000 == 0:
            print(f"Total Samples: {total_generated}. Kept: {observed_count}")

    return np.array(samples, dtype=np.float32), true_dists



# Saves a json of samples for a basis at a particular distance
def save_json(target_dist, nearest_probs, samples, num_bits, filename):
    # Count samples per true distance
    min_dists = np.array([s["min_d"] for s in samples])
    dist_counts = {}
    for d in range(num_bits + 1):
        c = int((min_dists == d).sum())
        if c > 0:
            dist_counts[d] = c

    # this collects the json data
    json_data = {
        "target_hamming_distance": target_dist,
        "num_samples": len(samples),
        "mean_probability": float(nearest_probs.mean()),
        "min_probability": float(nearest_probs.min()),
        "max_probability": float(nearest_probs.max()),
        "true_distance_counts": dist_counts,
        "samples": samples
    }

    with open(f"{filename}_dh{target_dist}_probs.json", "w") as f:
        json.dump(json_data, f, indent=2)

# Saves the histogram that corresponds with the data in the json file
def save_histogram(d, nearest_probs, num_bits, filename):
    # This uses the filename to create the basis portion of the title for the histogram
    # by adding _ and \\odot 
    parts = []
    i = 0
    while i < len(filename):
        j = i
        while j < len(filename) and filename[j].isalpha():
            j += 1
        while j < len(filename) and filename[j].isdigit():
            j += 1
        parts.append(filename[i:j])
        i = j
    formatted = [f'{p[:-1]}_{p[-1]}' if p[-1].isdigit() else p for p in parts]
    title_str = ' \\odot '.join(formatted)


    data = nearest_probs
    n_d = len(data)

    # Minimum possible probability at Hamming distance
    p_min = ((num_bits - 2*d) / num_bits) ** 2

    # Round each observed probability to the nearest multiple of p_min
    data_rounded = np.round(data / p_min) * p_min

    # Observed maximum
    obs_max = float(data_rounded.max())

    # This checks for any probability multiples in range of the theoretical min and obs max that did not have observed counts
    num_steps = int(round(obs_max / p_min))
    all_probs = np.array([p_min * k for k in range(num_steps, 0, -1)])

    # Count samples at each bin (zero-count bins are included)
    bin_counts = np.array([
        int(np.sum(np.isclose(data_rounded, p, atol=p_min * 1e-6)))
        for p in all_probs
    ])

    x = np.arange(len(all_probs))

    fig, ax = plt.subplots(figsize=(max(10, len(all_probs) * 0.7), 6))

    bars = ax.bar(x, bin_counts, color='#4472C4')

    # This displays the counts above each graph
    for bar, count in zip(bars, bin_counts):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height(),
            str(count),
            ha='center', va='bottom', fontsize=8
        )

    # labels and formatting for the histograms
    ax.set_xticks(x)
    ax.set_xticklabels([f'{p:.4f}' for p in all_probs],rotation=45, ha='right', fontsize=8)
    ax.set_xlabel('Probability of Successful Search')
    ax.set_ylabel('Counts')
    ax.set_title(f'${title_str}, d_H={d}$, n={n_d}')
    ax.grid(True, alpha=0.3)
    y_top = ax.get_ylim()[1]
    ax.set_ylim(0, y_top * 1.1)

    # saving histogram
    plt.tight_layout()
    fname = f"{filename}_dH{d}.png"
    plt.savefig(fname, dpi=300)
    plt.close()






# obtains a number of bit vector samples equal to the count
def count_experiment(target_dist, count, filename):

    classifier = build_classifier_matrix()

    num_bits = len(perfectly_classifiable[0])
    all_patterns, pre_dists = sample_at_hamming_distance(target_dist, count)
    total = len(all_patterns)

    print(f"Computing probabilities")
    probs = compute_all_probs(classifier, all_patterns)

    # Collects the min distance, nearest neighbors, and samples
    pc_array = np.array(perfectly_classifiable, dtype=np.float32)
    nearest_probs = []
    min_dists = []
    samples = []

    for i in range(total):
        min_d = pre_dists[i]
        # calculates the nearest neighbor indices
        dists = np.sum(np.abs(all_patterns[i] - pc_array), axis=1).astype(int)
        nearest_indices = np.where(dists == min_d)[0]
        nearest_prob = float(probs[i, nearest_indices].sum())

        nearest_probs.append(nearest_prob)
        min_dists.append(min_d)
        samples.append({
            "min_d": min_d,
            "nearest_pc_indices": nearest_indices.tolist(),
            "prob": nearest_prob
        })

    nearest_probs = np.array(nearest_probs)
    
    print(f"Average probability: {nearest_probs.mean():.4f}")
    print(f"Min probability: {nearest_probs.min():.4f}")
    print(f"Max probability: {nearest_probs.max():.4f}")

    save_json(target_dist, nearest_probs, samples, num_bits, filename)
    save_histogram(target_dist, nearest_probs, num_bits, filename)



def multi_distance_experiment(count, filename):
    num_bits = len(perfectly_classifiable[0])
    num_pc = len(perfectly_classifiable)
    pc_array = np.array(perfectly_classifiable, dtype=np.float32)

    classifier = build_classifier_matrix()

    for hamming_dist in range(1, num_bits + 1):
        print(f"{hamming_dist}/{num_bits}")

        all_patterns = sampling(hamming_dist, count, pc_array, num_bits, num_pc)

        probs = compute_all_probs(classifier, all_patterns)

        print("Multiple distances")
        ham_d = hamming_distances_to_pc(all_patterns)
        min_dist = ham_d.min(axis=1)

        prob_sum = defaultdict(float)
        counts   = defaultdict(int)
        nearest_probs_list = []
        samples_out = []

        for i in range(count):
            distance = int(min_dist[i])
            if distance != hamming_dist:
                continue
            nearest_indices = np.where(ham_d[i] == distance)[0]
            nearest_prob = probs[i, nearest_indices].sum()
            prob_sum[distance] += float(nearest_prob)
            counts[distance]   += 1
            nearest_probs_list.append(float(nearest_prob))
            samples_out.append({
                "min_d": distance,
                "nearest_pc_indices": nearest_indices.tolist(),
                "prob": float(nearest_prob)
            })

        if not nearest_probs_list:
            print(f"No samples at d_H={hamming_dist}")
            continue

        nearest_probs = np.array(nearest_probs_list)
        print(f"Average probability: {nearest_probs.mean():.4f}")
        print(f"Min probability: {nearest_probs.min():.4f}")
        print(f"Max probability: {nearest_probs.max():.4f}")

        save_json(hamming_dist, nearest_probs, samples_out, num_bits, filename)
        save_histogram(hamming_dist, nearest_probs, num_bits, filename)



# This exhaustively enumerates over the bases where it is possible to exhaustively enumerate (ranks 1-4)
def exhaustive_enumeration(filename):

    if math.log2(len(PC_patterns_16[0])) > 4:
        print("Cannot exhaustively enumerate")
        return
    
    classifier = build_classifier_matrix() # C2 x C2

    
    all_patterns = []

    num_bits = len(perfectly_classifiable[0])
    
    for pattern in range(2**num_bits):
        pattern_vector = []
        # Extracts bit from pattern
        for i in range(num_bits):
            bit = (pattern >> i) & 1
            pattern_vector.append(bit)
        all_patterns.append(pattern_vector) # Adds pattern to all_patterns
    bits = np.array(all_patterns, dtype=np.float32)

    probs = compute_all_probs(classifier, bits) # probability calculations

    print("Exhaustive Enumeration")
    ham_d = hamming_distances_to_pc(bits)
    min_dist = ham_d.min(axis=1) # minimum hamming distances for each pattern

    
    prob_sum  = defaultdict(float)
    counts = defaultdict(int)

    # collects the values for the save_histogram and save_json methods
    nearest_probs = []
    samples = []

    # Calculates the probability sums and the counts
    for i in range(2**num_bits):
        distance = int(min_dist[i])
        nearest_indices = np.where(ham_d[i] == distance)[0]
        nearest_prob = probs[i, nearest_indices].sum()
        prob_sum[distance] += float(nearest_prob)
        counts[distance] += 1
        nearest_probs.append(float(nearest_prob))
        samples.append({
            "min_d": distance,
            "nearest_pc_indices": nearest_indices.tolist(),
            "prob": float(nearest_prob)
        })

    nearest_probs = np.array(nearest_probs)

    # gets the rest of the parameters for the save_histogram and save_json methods
    for distance in range(num_bits + 1):
        if counts[distance] == 0:
            continue
        mask = np.array([s["min_d"] == distance for s in samples])
        dist_probs = nearest_probs[mask]
        dist_samples = [s for s in samples if s["min_d"] == distance]
        save_json(distance, dist_probs, dist_samples, num_bits, filename)
        save_histogram(distance, dist_probs, num_bits, filename)

    # Prints table with counts and average probabilities for each hamming distance
    print("\nResults for F_Q2★F_Q2 (Table 8):")
    print(f"{'Hamming Dist':>13} | {'Probability':>10} | {'Count':>8}")
    print("-" * 40)
    for distance in range(num_bits + 1):
        if counts[distance] > 0:
            threshold = prob_sum[distance] / counts[distance]
            print(f"{distance:>13} | {threshold:>10.4f} | {counts[distance]:>8}")
        else:
            print(f"{distance:>13} | {'—':>10} | {'—':>8}")



if __name__ == "__main__":

    target_dist = 9
    count = 100000
    filename = "Q2Q2B1"

    count_experiment(target_dist, count, filename)
    multi_distance_experiment(count, filename)
    exhaustive_enumeration(filename) # will run only for ranks 1-4


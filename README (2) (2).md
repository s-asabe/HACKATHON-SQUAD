# Hackathon Squad — High-Performance Parallelized Maximum Weight Independent Set (MWIS) Solver

![Language](https://img.shields.io/badge/Language-C++17-blue.svg)
![Parallelization](https://img.shields.io/badge/Parallelization-OpenMP-orange.svg)
![Complexity](https://img.shields.io/badge/Complexity-NP--Hard-red.svg)
![Optimization](https://img.shields.io/badge/Algorithm-Graph%20Kernelization%20%2B%20Iterated%20Local%20Search-brightgreen.svg)

An industrial-grade, highly optimized metaheuristic solver built in modern C++ to solve the **Maximum Weight Independent Set (MWIS)** problem under strict execution time constraints. It was specifically engineered to build the ultimate, conflict-free "Hackathon Squad" from a massive student pool of up to 200,000 coders.

---

## 🎯 Problem Domain & Objectives

The problem presents a large-scale combinatorial optimization challenge over general graphs:
1.  **Vertex Weights (Skill Ratings):** Each vertex represents a coder with an associated scalar value $S_i$ representing their problem-solving capability. We must maximize the aggregate sum of these weights.
2.  **Edge Conflicts (Rivalries):** Undirected edges denote mutual rivalries or departmental drama. No two chosen vertices can share an edge (the chosen subset must be strictly independent).
3.  **Scale & Hardness:** General MWIS is an **NP-Hard** problem, and with $N \le 200,000$, an exact solver (such as branch-and-bound or integer linear programming) is computationally intractable within a standard execution window.
4.  **Time Constraint:** The system is engineered to exhaustively explore the solution space and converge on an optimal or near-optimal configuration before a hard **5-minute cutoff** (internally bound to $275.0$ seconds for a safety margin).

---

## 🏗️ Architectural Pipeline

The solver decomposes the optimization landscape into a four-stage pipeline:

```
[ Raw Graph Data Input ]
           │
           ▼
┌───────────────────────────────────────┐
│ Phase 0: Cascading Graph Kernelization│ ──► Drops isolated/dominant sub-structures
└───────────────────────────────────────┘
           │ (Residual Graph Generated)
           ▼
┌───────────────────────────────────────┐
│ Phase 1: Heavyweight Greedy Seeding   │ ──► Establishes high-quality initial baseline
└───────────────────────────────────────┘
           │
           ▼
┌───────────────────────────────────────┐
│ Phase 2: 1-to-Many Swap Local Search  │ ──► Optimizes local neighborhoods
└───────────────────────────────────────┘
           │
           ▼
┌───────────────────────────────────────┐
│ Phase 3: Stochastic Parallel Restarts │ ──► Massive OpenMP search space exploration
└───────────────────────────────────────┘
           │
           ▼
[ Recomposed Global Global Champion Output ]
```

### 1. Phase 0: Graph Kernelization (Preprocessing)
Before allocations begin, the program executes an iterative graph reduction routine to eliminate deterministic sub-structures. 
* **Mathematical Guard:** If a node's weight $S[u]$ is strictly greater than the combined weights of its entire adjacency list ($\sum_{v \in adj[u]} S[v]$), it is mathematically guaranteed to reside in the global maximum independent set.
* **Action:** The algorithm accepts $u$ into the selection pool, flags its immediate neighbors as permanently invalid, and propagates a weight deficit across the residual neighbors. This triggers a cascading reduction loop until no more vertices fulfill the criteria.
* **Result:** Drastically scales down the active problem graph from $N$ to a highly compact residual graph $N_{new}$, eliminating dead search pathways entirely.

### 2. Phase 1: Deterministic Greedy Seeding
Operates on the residual graph by sorting the remaining available vertices by weight in strictly descending order. It sequentially commits elements to the initial independent set provided they do not introduce conflict flags with already selected nodes. This constructs an immediate, valid anchor score.

### 3. Phase 2: 1-to-Many Swap Local Search
Standard local search solvers execute 1-to-1 vertex replacements, which frequently stall in shallow local minima. This solver applies a **1-to-Many** displacement mapping:
* It looks at a selected vertex $u$ and tracks all unselected neighbors $v$ whose entry is blocked *exclusively* by $u$ (conflict counter $cc[v] = 1$).
* It organizes these candidates by weight and extracts a conflict-free subset among them.
* If the aggregate weight of this new group exceeds the standalone weight of $u$, a swap executes.
* **The Timestamp Reset Trick:** To eliminate expensive $O(N)$ boolean array clears between evaluations, the function utilizes a thread-local integer tracker (`ts_arr`) combined with a global session ID (`global_ts`). Marking/checking is reduced to an $O(1)$ scalar equality evaluation (`ts_arr[w] == cur_ts`), preserving a tiny memory footprint and high cache locality.

### 4. Phase 3: Stochastic Parallel Restarts (OpenMP Engine)
To escape deep local traps, the engine parallelizes search exploration across all available CPU cores using an Iterated Local Search (ILS) architecture:
* **Randomized Perturbation (Noise):** Each core independently introduces non-destructive stochastic noise to vertex weights using a uniform real distribution scaling factor ranging between $[0.5, 1.5]$.
* **Divergent Lineages:** Vertices are resorted according to these pseudo-weights, forcing the core's local Phase 1 & Phase 2 functions to traverse entirely distinct trajectories through the graph topology.
* **Asynchronous Exploration:** Thousands of these independent restart passes execute concurrently until the global timeline expires.

---

## 🔒 Thread Safety & Concurrency Engineering

The multi-threaded core is built via OpenMP to guarantee safety against standard race conditions or data corruption:
* **Thread-Local Isolation:** Tracking vectors such as `ts_arr`, selection flags `t_sel`, constraint counters `t_cc`, and processing queues `t_order` are bound as thread-local copies. This ensures separate CPU cores operate on isolated cache lanes without cross-talk or invalidation loops.
* **Asymmetric Seeding:** The pseudo-random number generators (`std::mt19937`) are seeded by combining hardware system clock epochs with bit-shifted OpenMP logical thread IDs:
    ```cpp
    chrono::steady_clock::now().time_since_epoch().count() ^ (static_cast<uint64_t>(omp_get_thread_num()) << 32)
    ```
    This completely prevents threads from mirroring each other's search paths.
* **Global Champion Critical Gates:** When an individual core surfaces a local search score that exceeds the current global baseline, it enters a `#pragma omp critical` section. This locks memory access momentarily, securely updates `best_score` and `best_team`, and releases the lock, avoiding write hazards.

---

## 📊 Technical Constraints & Specifications

Per the structural design requirements, the code handles the following operational boundaries:

| Metric / Parameter | Operational Boundary | Data Type |
| :--- | :--- | :--- |
| **Max Coder Count ($N$)** | $1 \le N \le 200,000$ | `int` |
| **Max Conflict Pairs ($M$)** | $0 \le M \le \frac{N(N-1)}{2}$ | `int` |
| **Individual Skill Rating ($S_i$)** | $1 \le S_i \le 1,000,000,000$ | `long long` |
| **Max Aggregated Total Score** | Up to $2 \times 10^{14}$ | `long long` |
| **Global Hard Execution Window** | $275.0$ Seconds (Cutoff Guard) | `double` (Chrono) |
| **Space Complexity Bounds** | $O(N + M)$ Adjacency Allocation | Dynamic Memory |

---

## 📥 Input & Output Formatting

The application interacts strictly with standard streaming systems (`std::cin` and `std::cout`) with internal input/output decoupling (`ios::sync_with_stdio(false)`) to accelerate processing times.

### Input Format
* **Line 1:** Two space-separated integers, $N$ and $M$.
* **Line 2:** $N$ space-separated integers representing the base skills $S_1, S_2, \dots, S_n$.
* **Next $M$ Lines:** Two space-separated integers, $u$ and $v$, establishing a mutual 1-indexed rivalry edge.

```text
5 4
50 50 150 20 20
1 3
2 3
4 5
1 5
```

### Output Format
* **Line 1:** A single integer indicating the absolute maximum conflict-free combined skill rating.
* **Line 2:** A space-separated sequence of the chosen coder IDs (1-indexed), formatted in ascending numerical order.

```text
190
3 4
```

---

## 🚀 Building & Verification Manual

### Compilation
Compile utilizing a modern GNU C++ Compiler (GCC) or Clang that supports standard C++17 implementations alongside native OpenMP infrastructure. Apply high-level loop unrolling and optimization flags (`-O2` or `-O3`) to allow maximum machine acceleration:

```bash
g++ -O2 -std=c++17 -fopenmp hackathon_squad.cpp -o hackathon_solver
```

### Local Execution (Manual Pipeline Delivery)
To feed a target payload file (`input.txt`) through the solver terminal pipeline, issue:

```bash
./hackathon_solver < input.txt
```

### Multi-Core Environment Scale Modification (Optional)
By default, the program queries the hosting operating system environment and automatically claims all available processing threads. To restrict or manually control execution depth to a precise allocation profile (e.g., 4 threads on a local device), set the system configuration flag prior to running:

```bash
# On Linux / macOS
export OMP_NUM_THREADS=4
./hackathon_solver < input.txt

# On Windows PowerShell
$env:OMP_NUM_THREADS=4
.\hackathon_solver.exe < input.txt
```
# From the paper to the implementation

The equation numbers below refer to [Personalized Diffusions for Top-N Recommendation, RecSys 2019](https://www.nikolako.net/papers/NBKG_RecSys2019.pdf#page=2). The paper denotes the vector of walk weights by $\phi_u$. The code and output files call it `theta`. The maximum walk length $K$ is a count of transitions, so there are $K+1$ weights and $K$ continuation probabilities.

| Operation | Mathematical object | Implementation |
| --- | --- | --- |
| Turn outgoing item weights into probabilities | Transition matrix $P$ | [`perdif_model_create`](../src/sparse/model.c) |
| Run a walk and gather the validation scores | $S_u E_u$ in Theorem 2.1 | [`perdif_walks`](../src/diffusion/walk.c) |
| Fit each user's weights | Equations 15 and 16 | [`pd_optimize`](../src/optimization/fit.c) |
| Build the diffusion profiles | Equations 17–19 | [`profiles`](../src/optimization/fit.c) |
| Recover the continuation probabilities | Equation 14 | [`pd_continuation`](../src/diffusion/walk.c) |
| Score all items | Equation 6, expanded using Theorem 2.1 | [`perdif_score`](../src/diffusion/walk.c) |

## 1. Prepare an item model

Let $W$ be a nonnegative square matrix. Row $i$ describes edges **from** item $i$. The CLI reads a precomputed item model. Training that model is a separate step. With $d$ the largest row sum, the library constructs

$$
P = W/d + \operatorname{diag}(\mathbf{1} - W\mathbf{1}/d).
$$

Each row sums to one. A row whose total weight is half of $d$ keeps an extra 0.5 of its probability on the current item. If $d=0$, use $P=I$. Internally, the diagonal correction is a separate vector and the remaining edges stay in outgoing compressed sparse row (CSR) order.

## 2. Gather walk probabilities

Let $p_0$ be uniform on the distinct items in a user's history. Propagate a column vector by $p_{k+1}=P^\top p_k$. This is the transpose convention for the row vectors used in the paper. For the ordered candidates $c_0,\ldots,c_{r-1}$, put

$$
A_{ik} = p_k[c_i], \qquad i=0,\ldots,r-1, \quad k=0,\ldots,K.
$$

The first candidate is the held-out positive. The remaining candidates are sampled negatives. All must be unseen in the history used for fitting. The C API stores `walks[k * r + i]`, so the layout of the returned buffer is $A^\top$. The first row of that buffer is zero for held-out candidates. Keeping it makes the meaning of step zero explicit.

## 3. Fit one user

The default target is $y=(1,0,\ldots,0)^\top$. The paper uses strictly positive weights in Theorem 2.1 and Equation 15. The Free solver projects onto the closed simplex, allowing zero weights during projection, then applies the small floor described below. The objective on the closed simplex is

$$
\min_{\theta \ge 0,\; \mathbf{1}^\top \theta=1} \lVert A\theta-y\rVert_2^2.
$$

The single-best strategy evaluates this objective only at the vertices of the simplex. Ties go to the shortest length, including zero when no candidate is reachable.

For PerDif Par, collect normalized column profiles in $B$ (the transpose of the paper's dictionary). Fit simplex weights $x$ using $AB$ in place of $A$, then set $\theta=Bx$. The original implementation's finite grids use $j=0,\ldots,14$.

| Family | Unnormalized entry at step $k$ | Parameter |
| --- | --- | --- |
| Personalized PageRank | $(1-a_j)a_j^k$ | $a_j = 0.01 + j/17$ |
| Heat kernel | $t_j^k/k!$ | $t_j = 1 + 10j/17$ |

Each profile sums to one after truncation and normalization. The factor $e^{-t_j}$ cancels in the heat-kernel normalization. The `dictionary` strategy uses all 30 columns. The `ppr` and `hk` strategies use the corresponding 15.

**Solver details.** For a design matrix $X$, projected gradient descent starts uniformly and uses step size $0.95/\lVert X^\top X\rVert_F$. It stops at a maximum coordinate change of $10^{-6}$ or after 10,000 iterations. Zero curvature keeps the uniform solution. The numerical solver assigns $10^{-10}$ to inactive coefficients after projection and renormalizes, retaining the original implementation's convention.

**Alternative loss.** The historical `-bpr_fit` flag selects a pairwise squared-error objective. It retains the positive row, replaces each negative row by positive minus negative, and sets every target to one. This option uses squared residuals throughout. The [optimizer tests](../tests/unit/fit.c) include analytic optima for both losses.

## 4. Interpret and apply the weights

Let $T_j = \sum_{k=j}^K \theta_k$. The continuation probability at chronological step $K-j+1$ is $T_j/T_{j-1}$ for $j=1,\ldots,K$. The code accumulates from the tail to avoid cancellation. A zero denominator means this choice cannot affect the final distribution, so the library records zero.

For example, $\theta=(0.2,0.3,0.5)$ gives $\mu=(0.625,0.8)$. The final step restarts with probability 0.2. Continuing only on the final step has probability $0.8(1-0.625)=0.3$. Continuing on both steps has probability $0.8\cdot0.625=0.5$.

To test, add the validation interaction back into the history, initialize $p_0$ again and return

$$
s = \sum_{k=0}^K \theta_k p_k .
$$

The scoring call returns one value per item. It streams the weighted sum using two working vectors. With $m$ items and $e$ stored edges, a full walk takes $O(K(m+e))$ time and $O(m)$ scratch space. Fitting additionally retains $r(K+1)$ candidate probabilities and the optimizer's design and Gram matrices.

## 5. Evaluate recommendations

The CLI evaluates one target against 999 sampled negatives on Yahoo. A target's rank is one plus the number of negatives scoring at least as high. At rank $q\le 10$ the contributions are $1$, $1/q$ and $1/\log_2(1+q)$ for HR, ARHR and NDCG. Misses contribute zero. The CLI averages over users.

The [model selection command](../cli/run.c) evaluates each fixed positive walk length on validation data before per-user fitting. It records a separate optimum for each metric. The [full regression test](../tests/integration/test_yahoo.py) checks these choices and the held-out metrics for Free and Par.

## 6. Share work across users

The [batch implementation](../src/diffusion/batch.c) propagates up to eight columns of probabilities by default through the same item graph. A source with zero mass in every column needs no edge visits. For a query with candidate selector $S_u$, scoring accumulates $\sum_k \theta_k S_u p_k$. All nodes remain available for intermediate steps. An item outside the candidate list can still lie on a path to the target.

The default **push** traversal visits outgoing edges of active sources. **Pull** gathers the incoming edges of each destination into one local sum per lane and writes the destination once. The [incoming index](../src/sparse/model.c) preserves the original source and edge order within each destination, including parallel edges. Both directions apply the diagonal correction last.

The [propagation kernels](../src/diffusion/propagate.c) select a [node ID width](library.md#choose-a-traversal) once per step. Zero-based IDs depend on the largest possible node number, $n-1$, while row offsets must address all $E$ edges. Only IDs shrink. In each eight-query block the lanes for one node are adjacent, so SIMD instructions can multiply independent queries by the same edge weight. Clang receives hints to load two consecutive incoming edges per iteration and keep the diagonal update within each row. The additions for a given destination and query stay in order. [Phase VIII measurements](../benchmark/README.md#sparse-propagation-kernels) isolate these updates from model construction, fitting and output.

For **auto**, a row is active if at least one query currently places mass there. With $E$ stored edges, the model preselects $\min(E,64)$ evenly spaced positions in outgoing edge order and remembers their sources. Before each batched step, the implementation tests these sources and pulls when at least three quarters of the samples are active. Sampling edges gives high-degree sources proportionally more influence. This threshold is a heuristic. An inaccurate estimate can cost time, while both directions still evaluate the complete transition. An edgeless graph always uses push.

The [prepared fitter](../src/optimization/fit.c) builds the profile matrix $B$ once per workspace configuration. Let $X$ be the candidate matrix after applying the loss-specific row transformation, $s=K+1$ and $d$ the number of profiles. When $s < \min(r,d)$, it forms $G=X^\top X$ and $b=-2X^\top y$ first. The dictionary quadratic has matrix $B^\top G B$ and linear term $B^\top b$. This avoids constructing an $r \times d$ candidate matrix. For longer walks or fewer candidates it uses the explicit product $XB$.

Both routes solve the same objective in profile coordinates. Floating-point products can round differently. The [benchmark suite](../benchmark/README.md) compares the scalar and batch outputs at full precision. The [technical report](../output/pdf/perdif-optimizations.pdf) derives the cost of each route and reports measurements for the bundled data.

## 7. Verify projections and check optimality

Each gradient step produces a vector $v$. Translate by the maximum to obtain $z=v-\max_j(v_j)\mathbf{1}$. The projection has coordinates $p_j=\max(z_j-\tau,0)$. A nonempty proposed active set $A$ gives the only possible threshold on that set,

$$
\tau_A=\frac{\sum_{j\in A}z_j-1}{|A|}.
$$

The [projector](../src/optimization/projection.c) verifies $A=\{j:z_j>\tau_A\}$ across **all** coordinates. This both checks excluded profiles and ensures the selected coordinates sum to one before flooring. A stale proposal, a missing mask or a value within 64 machine epsilons of the threshold triggers a fresh search. The mask records strict support before the original floor and renormalization. The floor makes a weight's stored magnitude unreliable as an indicator of membership.

For 15 or 30 coordinates, the optional NEON and SSE2 kernels vectorize the maximum, normalization and maximum-change calculation. Sums keep the original order. A 15-coordinate vector leaves one scalar tail. Other sizes use the original search.

For the final feasible simplex variable $x$ and gradient $g=2Qx+c$, convexity gives a Frank–Wolfe gap

$$
0\le f(x)-f(x^\star)\le g^\top(x-x^\star)\le x^\top g-\min_j g_j.
$$

In Free, $x=\theta$, $Q=X^\top X$ and $c=-2X^\top y$. In a dictionary, $x$ holds profile coefficients, $Q=B^\top X^\top XB$ and $c=-2B^\top X^\top y$. The last inequality holds because a linear objective attains its minimum at a vertex of the simplex. The [diagnostics](../DATA.md#fit-diagnostics) sum $x_j(g_j-\min_i g_i)$, report feasibility separately and recompute squared residuals from the returned step weights. The gap estimates potential improvement in training loss, subject to floating-point error. Rank stability requires its own check. Single-best instead certifies the minimum over the enumerated lengths.

## 8. Compare solvers on the same feasible set

The [solver experiment](../benchmark/README.md#experimental-solvers) keeps the same normalized profiles and least-squares objective. It compares the projected-gradient baseline with three alternatives.

- **Gap stopping** checks the current iterate every 16 projections, before taking another step. If the gap is small enough, the fit returns early. The coordinate tolerance and iteration limit can still stop a fit with a larger gap.
- **Active set** starts with the best individual profile. It adds the profile with minimum gradient, minimizes over the affine span of the selected profiles and moves to the first boundary if that solution would give a negative coefficient. It drops the blocking coordinates and solves again.
- **Convex hull** works directly with the walk weights $\theta$ in the convex hull of the columns of $B$. It transfers mass between two profiles using an exact line search for the quadratic. The solver forms $G=X^\top X$ and evaluates $B^\top(2G\theta+b)$ without forming $Q$.

The two vertex methods allow exact zero coefficients. Their feasibility and gap checks use the original simplex. Numerically unresolved problems restart from the uniform projected-gradient initialization. A small gap bounds possible **training** improvement. Comparing full-precision test scores and ranks remains essential because the testing history differs and scores can be nearly tied. See pages 10–12 of the [technical report](../output/pdf/perdif-optimizations.pdf) for the derivations and Yahoo results.

## 9. Fit the hull in production

For `dictionary`, `ppr` and `hk`, [the opt-in solver](library.md#choose-a-solver) starts at the best profile under the selected loss. Let $g$ be the gradient with respect to the profile weights. Choose an occupied profile $i$ with the largest gradient and a profile $j$ with the smallest gradient. Break ties by the first index. For $v=B_j-B_i$, a transfer of $\alpha$ from $i$ to $j$ changes the loss by

$$
-\alpha(g_i-g_j)+\alpha^2v^\top Gv,\qquad 0\le\alpha\le x_i.
$$

With positive curvature the exact step is $\min(x_i,(g_i-g_j)/(2v^\top Gv))$. A flat descent direction transfers all donor mass. This pairwise Frank–Wolfe step can put a coefficient exactly at zero. An all-zero design keeps the uniform profile mixture.

The library [chooses the layout](../src/optimization/fit.c) using the same rule as projected gradient. When $s<\min(r,d)$ the [transfer kernel](../src/optimization/hull.c) uses the walk Gram $G$ and the profiles $B$. Otherwise it uses the explicit design $Z=XB$, $Q=Z^\top Z$, and identity vertices in profile coordinates. The curvature is then $(e_j-e_i)^\top Q(e_j-e_i)=v^\top Gv$. This keeps the dense solve at most 30-dimensional even for long walks.

The internal target is an absolute gap of $5\times10^{-13}$. The library recomputes $\theta=Bx$, checks nonnegativity and unit mass to $10^{-12}$, and tests the gap again at $10^{-12}$. The reduced check uses $B^\top(2G\theta+b)$. The explicit check uses $2Z^\top(X\theta-y)$ from the returned walk weights. A failed check, nonfinite arithmetic, stalled transfer or unresolved gap after 4,096 transfers discards that attempt and restarts projected gradient from uniform weights. The [diagnostics](../DATA.md#fit-diagnostics) identify the returned solver and the work done before a retry.

## 10. Reuse training walks

Suppose the training history is a set $H$ of $h$ items, the validation target is $v$ outside $H$, and test scoring uses exactly $H \cup \{v\}$. Write $p_k$ for the training walk, $d_k=(P^\top)^k e_v$ for the walk from the added item and $T$ for the ordered test candidate selector. The updated seed is $(h p_0+e_v)/(h+1)$. Linearity at every step, including zero, gives

$$
s_{\rm test}=\frac{h}{h+1}\sum_{k=0}^K \theta_k T p_k
             +\frac{1}{h+1}\sum_{k=0}^K \theta_k T d_k .
$$

The [paired call](library.md#fit-and-score-paired-queries) checks membership against the seeded training state and rejects duplicates in the test history. Equal cardinality and membership in the union then prove the set equality regardless of input order. The optimizer receives exactly the original validation design. A separate buffer gathers $T p_k$ while that walk is live. Only after fitting does the scorer apply the learned weights to the two terms.

With `-reuse_walks` the CLI packs full scheduling groups of eight by validation target, keeps the unfilled groups in user order and restores the original row indices on output. If every query in a propagation block qualifies and shares $v$, one scalar walk supplies $d_k$ to all of them. Their histories, candidates and weights remain separate. Mixed groups use the batched kernel, with ordinary test seeds for incompatible histories. No response is retained across batches or models.

Floating-point addition can move a score across the target. If any different item lies within $2\times10^{-12}$ of the target, the scorer reruns the original test batch and replaces the affected rows. This absolute threshold is a heuristic for deciding when to recompute. Ranking still counts every negative with a score greater than or equal to the target. Use fresh walks when identical arithmetic is required. The [benchmark](../benchmark/README.md#training-walk-reuse) checks ranks before and after text output.

## 11. Share item walks across batches

For a fixed model, only the validation item $v$ determines the correction trajectory. Each user still supplies their own test selector $T_u$ and weights $\theta_{uk}$. For a set of $b$ distinct seeds, the [tile](../src/diffusion/tile.c) stores

$$
D_v[k,j] = \big[(P^\top)^k e_v\big]_j,\qquad k=1,\ldots,K.
$$

The tiled call reconstructs step zero by testing candidate IDs for equality with $v$. It gathers each later step from the corresponding row of $D_v$ and uses the same weighted sum and tie rule as the paired call. Preparing all destinations costs $b K n$ doubles on an $n$-node model. It allows every user to supply a different candidate list without a new graph traversal.

The [scheduler](../cli/tiles.c) groups eligible users by validation target. For $d>0$ distinct targets, item limit $B$ and per-model worker budget $w$, it creates

$$
L = \max\left(\left\lceil d/B\right\rceil,\ \min(d,w)\right)
$$

tiles. It sorts targets by decreasing user count, breaking ties by ID, and assigns them cyclically to tiles. Thus no tile has more than $B$ targets, and popular targets start in different tiles. Incompatible histories occupy separate groups with no stored responses.

For $U$ users the scheduler sets a threshold of $\lceil\lceil U/8\rceil/w\rceil$ batches. If a tile exceeds it, the CLI divides its batches among up to $w$ jobs. The first worker prepares the tile under a per-model lock. All jobs then read the same responses independently. The last job frees them. Ordinary tiles need no lock. Jobs for the same tile are consecutive in the queue, so the number of live response buffers is bounded by the number of workers. The outputs always use the original user indices.

Fewer correction walks do not guarantee a shorter run. Small tiles can leave lanes empty at batch boundaries, and long walks increase storage and memory traffic. The [Phase VII benchmark](../benchmark/README.md#cross-batch-walk-reuse) compares fresh walks, within-batch reuse and tiled reuse with the same fit.

## 12. Select a width and kernel

The [workspace](library.md#configure-batched-propagation) fixes a maximum number of simultaneous queries. For width $b$ and $n$ nodes, the current and next states need $16nb$ bytes together in double precision. Adaptive mode chooses a capacity of 16 if $n\le512$ and $256n$ bytes fit the reported L1 data cache. It uses eight otherwise. The implementation uses `hw.l1dcachesize` on macOS, `_SC_LEVEL1_DCACHE_SIZE` where available on Linux and a 32 KiB fallback. This is a footprint estimate. The graph and other worker data also compete for cache.

For each adaptive block, choose the smallest of 1, 4, 8 and 16 that fits its queries. Fixed-width blocks retain padding except for a singleton. A shared one-item correction also needs just one lane. The stride stays fixed from seed to final step. The scheduler may split work at tile boundaries. Capacity controls propagation inside each call.

At width eight the [explicit kernels](../src/diffusion/simd.c) apply an edge weight to four pairs of doubles on AArch64 NEON, two groups of four on AVX2, or one group of eight on AVX-512F. They preserve the contribution order within each query. NEON uses fused multiply-add. The push kernel skips a row in the final diagonal pass when all its source lanes are zero. Its output may already contain incoming mass and must be left intact.

Automatic push on NEON samples 64 source rows for graphs of at least 4,096 nodes. It varies the offset across equal-sized bins and selects the explicit kernel if at most 16 sampled rows are active. This estimate concerns the cost of the diagonal update. The [direction decision](#6-share-work-across-users) samples edges, so one hub can carry more weight there. Both tests affect execution cost only. Automatic pull and other CPUs currently use portable C. The [Phase IX measurements](../benchmark/README.md#hardware-aware-diffusion) also compare three experimental graph layouts.

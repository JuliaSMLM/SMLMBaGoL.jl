# Split/Merge Move Reference

**Code:** `propose_split_merge!`, `_neighbor_pair` and `_n_split_merge` in `src/collapsed_moves.jl`.

---

## Overview

Split/merge moves with $|\Delta K| = 1$ on two neighboring localizations, with Jain-Neal restricted Gibbs
scans (Jain & Neal 2004) and a Metropolis-Hastings acceptance. Split/merge takes 25% of the move selections. Each
selection makes $\max(1, \mathrm{round}(N / 10\mu))$ attempts: one per ten emitters expected in the piece.

---

## Phase 1: The pair decides the direction

1. Draw localization $i$ uniformly.
2. Draw $j \ne i$ with weight $e^{-d_{ij}^2/2}$, where
   $d_{ij}^2 = (x_i-x_j)^2/(\sigma_{x,i}^2+\sigma_{x,j}^2) + (y_i-y_j)^2/(\sigma_{y,i}^2+\sigma_{y,j}^2)$, by
   rejection. After $N$ rejected draws ($i$ is isolated) the attempt ends without a proposal.
3. $z_i = z_j$: propose to split that cluster. $z_i \ne z_j$: propose to merge the two clusters.

The probability $q(i,j)$ depends on the localizations only, not on the grouping. A split and the merge that undoes
it are proposed from the same pair, so $q(i,j)$ is the same in both directions and cancels. There is no
direction probability and no choice among clusters, hence no term for either.

**Why neighbors.** The earlier move drew a pair of clusters uniformly from the $K(K-1)/2$ pairs. One wrongly split
emitter was then offered its merge about once in $K^2/2$ merge attempts. With many localizations per emitter,
single-localization moves cannot dissolve half an emitter, so wrong splits outlived a default run and $K$ came out
high. Starting from a random localization, a wrongly split emitter is offered its merge in about one attempt in
$2K$; with $K/10$ attempts per selection that is once in 20 selections at any $K$.

**Number of attempts.** It depends on $N$ and $\mu$, which the move holds fixed. It must not depend on the current
$K$ or grouping: the kernel would then no longer leave the target invariant.

---

## Phase 2: Proposal

The member list is $[i, j]$ followed by the other members of the one or two clusters in index order, the same list in
both directions.

1. **Launch.** $i$ seeds sub-cluster A, $j$ seeds B. Each other member joins one of the two with probability
   proportional to its spatial predictive.
2. **Intermediate scans.** `n_restricted_scans - 1` restricted Gibbs scans over the members other than the seeds. For
   each member, propose from the spatial predictive alone,

$$q_B = \frac{p_{\text{pred}}(d_l \mid \text{B})}{p_{\text{pred}}(d_l \mid \text{A}) + p_{\text{pred}}(d_l \mid \text{B})}$$

   then accept with $\min\big(1, (n_{\text{new}}+\gamma)/(n_{\text{old}}+\gamma)\big)$, which targets the
   $(n_k+\gamma)\,p_{\text{pred}}$ conditional (`_restricted_step(::DMAllocation, …)`; `DecoupledAllocation` and
   `CategoricalAllocation` use the predictive alone).
3. **Final scan.**
   - Split: one more scan gives the proposed two clusters; its transition density is $q_{\text{scan}}$.
   - Merge: $q_{\text{scan}}$ is the density with which that scan would reach the present two clusters from the
     launch (`_restricted_gibbs_transition_density`).

With `n_restricted_scans = 0` the launch itself is the proposal and $q_{\text{scan}}$ is its sequential density.

---

## Phase 3: Acceptance

With $K$ clusters on the merged side and $K+1$ on the split side,

$$\log R = \Delta_{\text{spatial}} + \Delta_{\text{partition}} + \Delta_{\text{count}} + \Delta_{K\text{-prior}} + \Delta_{K!} - \log q_{\text{scan}}$$

A split is accepted with probability $\min(1, R)$ and a merge with $\min(1, 1/R)$.

| Term | Definition |
|------|-----------|
| $\Delta_{\text{spatial}}$ | $\log\text{ML}(A) + \log\text{ML}(B) - \log\text{ML}(A \cup B)$ |
| $\Delta_{\text{partition}}$ | change of $\log P_{\text{DM}}(z \mid K)$; only the three clusters and the $K$ terms enter (`_partition_prior_split`) |
| $\Delta_{\text{count}}$ | $\log P(N \mid K+1) - \log P(N \mid K)$ at the current $\mu$ |
| $\Delta_{K\text{-prior}}$ | $\log P_{\text{Pois}}(K+1 \mid \rho A) - \log P_{\text{Pois}}(K \mid \rho A)$; only under a Poisson $K$ prior (`:flat`, `:ipp`), $0$ for `:locmix` |
| $\Delta_{K!}$ | $\log(K+1)$, only under a Poisson $K$ prior: cancels the prior's $-\log K!$, so the kernel targets $T_{\text{fac}} = K!\,T_1$ |

The state changes only on acceptance.

All terms but $\log q_{\text{scan}}$ are `_log_target_split`, shared with birth/death. When $\gamma$ follows the shape
$\alpha$ (`gamma=nothing`, the default), $\Delta_{\text{partition}} + \Delta_{\text{count}}$ is computed in closed form
(`_log_counts_split`): the $\Gamma(K\alpha)$ and $\Gamma(N + K\alpha)$ of the two cancel and leave one factor per cluster,

$$\Delta_{\text{partition}} + \Delta_{\text{count}} = \alpha\log\frac{\alpha}{\alpha+\mu} +
\log\frac{\Gamma(n_A+\alpha)\,\Gamma(n_B+\alpha)}{\Gamma(n_A+n_B+\alpha)\,\Gamma(\alpha)} .$$

With a fixed $\gamma$, or without the DM prior, they do not cancel and both terms are computed as in the table.

---

## Key invariants

- **The pair is drawn from the data alone.** Weighting it by anything that depends on the current clusters would put
  $q(i,j)$ back into the ratio.
- **Seeds stay fixed.** Drawing the pair first makes every merge reversible: $i$ and $j$ are in different clusters by
  construction. The earlier move drew the two seeds of a merge afterward and had to reject pairs that fell in one
  cluster (`math_reference.md`, Section 9.4).
- **Intermediate scans are free.** Only the density of the final scan enters the ratio.
- **Hybrid state for the merge.** Members already scanned are in their target cluster, later ones where the launch left
  them.
- **Alone, the move does not reach every grouping.** It cannot separate two localizations that are never drawn as a
  pair. The Gibbs sweep and birth/death do; the full kernel is irreducible.

---

## Constants

| Value | What | Justification |
|-------|------|---------------|
| 10 | expected emitters per attempt | about 25 offers per wrong split in a default burn-in; in simulated pieces of 40 to 100 emitters, 5 and 20 gave the same counts |
| $\gamma = \alpha$ | DM concentration | from the NegBin count model |
| 5 | `n_restricted_scans` | 4 intermediate + 1 final Jain-Neal |

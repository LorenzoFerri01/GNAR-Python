# The normalisation $D^{-\kappa}A$: leading eigenvector, node variances and the hub boundary

*Theory note, 18 December 2026. Working document: it collects results derived during the project so they can be checked,
not results that have been reviewed.*

## Summary

1. **The leading mode of $\kappa$-NAR gives each node a variance proportional to $p_i$**, the squared entry of the leading
   right eigenvector of $D^{-\kappa}A$. The constant of proportionality is $\sigma^2 c_\kappa/(1-\lambda_1^2)$ (section 2).
2. **$c_\kappa$ measures the mismatch between the nodes that receive the leading mode and the nodes that feed it.** It
   equals $1 + \mathrm{CV}^2_p(d^\kappa)$, is 1 at $\kappa = 0$, and can grow with $N$ (sections 3 and 5).
3. **Node variances stay bounded as $N$ grows**, when $\alpha + b$ stays away from 1 and a mild condition on the hub's
   neighbours holds, even where $c_\kappa$ diverges (section 4).
4. **Where the leading eigenvector sits on the largest hub is predicted from the degrees alone**, by treating the hub's
   star and the collective mode as coupled. This extends the calculation of Martin, Zhang & Newman (2014), who
   neglect the coupling and obtain a sharp threshold as $N \to \infty$. A closed-form cubic does it for one hub below the structural cutoff
   $\sqrt{\langle d\rangle N}$ (section 6.3). A numerical version built on the link probabilities of a simple graph
   does it for hubs of any size: in the transition region its mean error on the hub's excess weight is 0.03, and it
   places the boundary within 0.03 in $\kappa$ (section 6.6).
5. **The nodes that feed the leading mode (senders) are not the nodes that carry it (receivers).** In mean field
   the senders are $\propto d^2$ at every $\kappa$; on a hub-localised graph the hub's share of the mode's noise rises
   with $\kappa$ to a peak above 0.9 just before the crossover, while its share of the variance decays (section 5.1).
6. **The large-$N$ boundary $\gamma = (5-\kappa)/2$ is approached only logarithmically**, so the finite-size boundary is
   the relevant one for any real network (section 6.4).

Each result carries one of these labels:

| Label | Meaning |
|---|---|
| **Exact** | Follows from linear algebra with no approximation. |
| **Proved here** | Proved in this note. Not yet checked by a second person or against the literature. |
| **Heuristic** | Derived with approximations (mean field, tree-like neighbourhoods). Checked numerically where stated. |
| **Conjecture** | Argued but not tested. |

## 1. Setting and notation

**Model.** $\kappa$-NAR on an undirected, unweighted, connected graph with adjacency matrix $A$ and $N$ nodes:

$$
X_t - \mu = \Phi\,(X_{t-1} - \mu) + \varepsilon_t, \qquad \Phi = \alpha I + \frac{b}{\rho_\kappa} D^{-\kappa}A, \qquad
\varepsilon_t \sim N(0, \sigma^2 I),
$$

with $\kappa \in [0, 1]$, $D$ the diagonal matrix of degrees and $\rho_\kappa$ the spectral radius of $D^{-\kappa}A$.
Throughout, $\alpha, b \ge 0$, so the largest eigenvalue of $\Phi$ is $\lambda_1 = \alpha + b$, and stationarity is
$\lambda_1 < 1$.

**Notation.**

| Symbol | Meaning |
|---|---|
| $d_i$ | degree of node $i$ ($d_i \ge 1$) |
| $\langle d^m\rangle$ | $\frac1N \sum_i d_i^m$ |
| $d_{\min}$, $d_{\max}$ | smallest and largest degree |
| $H$ | degree of the largest hub ($H = d_{\max}$; used where the hub plays a special role) |
| $q$ | branching ratio, $\langle d^2\rangle/\langle d\rangle - 1$ |
| $\gamma$ | exponent of a power-law degree distribution, $P(d) \propto d^{-\gamma}$ |
| $S_\kappa$ | $D^{-\kappa/2} A D^{-\kappa/2}$, symmetric, with eigenpairs $(s_a, u_a)$, $s_1 = \rho_\kappa$ |
| $v$, $w$ | leading right and left eigenvectors of $D^{-\kappa}A$ |
| $p_i$, $\ell_i$ | receiver and sender shares, $v_i^2/\lVert v\rVert^2$ and $w_i^2/\lVert w\rVert^2$ |

**The three eigenvectors.** $D^{-\kappa}A = D^{-\kappa/2} S_\kappa D^{\kappa/2}$, so it has the eigenvalues of $S_\kappa$ and

$$
v = D^{-\kappa/2} u_1, \qquad w = D^{\kappa/2} u_1 = D^{\kappa} v, \qquad w^\top v = \lVert u_1\rVert^2 = 1 .
$$

All three are positive (Perron–Frobenius). The eigenvalues of $\Phi$ are $\lambda_a = \alpha + b\, s_a/\rho_\kappa$.

## 2. Node variances and the leading eigenvector

**Result 2.1 (Exact).** The stationary covariance $\Gamma = \sigma^2 \sum_{s \ge 0} \Phi^s \Phi^{s\top}$ has diagonal

$$
\Gamma_{ii} = \sigma^2 d_i^{-\kappa} \sum_{a, b} U_{ia} U_{ib}\, \frac{(U^\top D^{\kappa} U)_{ab}}{1 - \lambda_a \lambda_b}.
$$

This is what `KappaGNAR.marginal_variances` computes.

**Result 2.2 (Exact).** The term $a = b = 1$ of that sum is

$$
\Gamma^{(1)}_{ii} = \frac{\sigma^2 c_\kappa}{1 - \lambda_1^2}\; p_i, \qquad
c_\kappa = \frac{\lVert v\rVert^2 \lVert w\rVert^2}{(w^\top v)^2}.
$$

*Derivation.* The term is $\sigma^2 d_i^{-\kappa} u_{1i}^2\, (\sum_m d_m^\kappa u_{1m}^2)/(1-\lambda_1^2)$. With the
normalisation of section 1, $d_i^{-\kappa} u_{1i}^2 = v_i^2 = p_i \lVert v\rVert^2$ and
$\sum_m d_m^\kappa u_{1m}^2 = \lVert w\rVert^2$.

**Reading.**
- The leading mode has a fixed variance budget, $\sigma^2 c_\kappa/(1-\lambda_1^2)$, and $p$ decides how it is split
  across nodes. The Lorenz curve of $p$ (notebook `kappa_lorenz`) is the Lorenz curve of the leading mode's variance.
- $\Gamma_{ii}$ is **not** proportional to $p_i$ in general. The remaining modes add a contribution of order
  $\sigma^2$ per node that follows another profile. For example, the one-step network term is
  $\sigma^2 b^2 d_i^{1-2\kappa}/\rho_\kappa^2$ (Exact), whose degree exponent is $1 - 2\kappa$, not $2(1-\kappa)$.
- The leading mode dominates node $i$'s variance when $\lambda_1 \to 1$ on a fixed graph (all nodes), or when $p$ is
  localised so that $c_\kappa p_i$ stays of order 1 (those nodes only).

**Extreme cases (Exact).** At $\kappa = 1$, $D^{-1}A$ is row-stochastic, so $v \propto \mathbf 1$ and $p_i = 1/N$. At
$\kappa = 0$, $v = w$ is the principal eigenvector of $A$.

## 3. The amplification factor $c_\kappa$

**Result 3.1 (Exact).** Three equivalent forms:

$$
c_\kappa = \frac{1}{\cos^2\theta(v, w)} = \frac{\sum_i v_i^2\; \sum_i d_i^{2\kappa} v_i^2}{\left(\sum_i d_i^{\kappa} v_i^2\right)^2}
= \frac{\mathbb E_p[d^{2\kappa}]}{\mathbb E_p[d^{\kappa}]^2} = 1 + \mathrm{CV}_p^2\!\left(d^\kappa\right),
$$

where $\theta$ is the angle between $v$ and $w$, and $\mathbb E_p$ averages over nodes with weights $p_i$.

*Derivation.* The first form is $w^\top v = \lVert v\rVert \lVert w\rVert \cos\theta$. The second substitutes
$w_i = d_i^\kappa v_i$. The third divides numerator and denominator by $(\sum_i v_i^2)^2$.

**Consequences (Exact).**
- $c_\kappa \ge 1$, with equality if and only if $\kappa = 0$ or the graph is regular.
- $c_\kappa$ is finite on any finite graph, because $w^\top v = \sum_i d_i^\kappa v_i^2 > 0$.
- By Kantorovich's inequality, with $r = (d_{\max}/d_{\min})^\kappa$,
  $$
  c_\kappa \le \frac{(1+r)^2}{4r}.
  $$
  So $c_\kappa$ grows at most like $d_{\max}^\kappa/4$, and is bounded when the degrees are.
- $c_\kappa$ is the squared condition number of the leading eigenvalue: it measures the non-normality of
  $D^{-\kappa}A$ in that mode.

**Result 3.2 (Exact): star with $H$ leaves.** The hub has degree $H$, each leaf degree 1. Then

$$
\rho_\kappa^2 = H^{1-\kappa}, \qquad p_{\text{hub}} = \frac{1}{1 + H^\kappa}, \qquad
c_\kappa = \frac{(1 + H^\kappa)^2}{4 H^\kappa} = \cosh^2\!\left(\frac{\kappa \ln H}{2}\right).
$$

*Derivation.* $D^{-\kappa}Av = \rho v$ reads $H^{1-\kappa} v_\ell = \rho v_h$ and $v_h = \rho v_\ell$. Set $v_\ell = 1$, so
$v_h^2 = H^{1-\kappa}$. Then $\sum v^2 = H^{1-\kappa}(1 + H^\kappa)$, $\sum d^\kappa v^2 = 2H$ and
$\sum d^{2\kappa} v^2 = H(1 + H^\kappa)$.

The hub's variance factor is $c_\kappa\, p_{\text{hub}} = (1 + H^\kappa)/(4H^\kappa) \in [\tfrac14, \tfrac12]$: it stays
of order 1 for every $\kappa$ and $H$. Each leaf's is $(1 + H^\kappa)/(4H)$, which vanishes as $H$ grows when
$\kappa < 1$. This attains the Kantorovich bound. Checked numerically ($H = 50$) to machine precision.

**Result 3.3 (Heuristic): mean field.** Replace $A_{ij}$ by $d_i d_j/(N\langle d\rangle)$ (uncorrelated graph). Then

$$
v_i \propto d_i^{1-\kappa}, \qquad \rho_\kappa = \frac{\langle d^{2-\kappa}\rangle}{\langle d\rangle}, \qquad
c_\kappa = \frac{\langle d^2\rangle\, \langle d^{2-2\kappa}\rangle}{\langle d^{2-\kappa}\rangle^2}, \qquad
c_\kappa\, p_i = \frac{\langle d^2\rangle}{N \langle d^{2-\kappa}\rangle^2}\; d_i^{2(1-\kappa)}.
$$

*Derivation.* $\rho v_i = d_i^{-\kappa} \sum_j d_i d_j v_j/(N\langle d\rangle)$ gives $v_i \propto d_i^{1-\kappa}$; the sums in
Result 3.1 are then $N\langle d^{2-2\kappa}\rangle$, $N\langle d^{2-\kappa}\rangle$ and $N\langle d^2\rangle$.

The only approximation is the replacement of $A$. At $\kappa = 1$ the formula $c_1 = \langle d^2\rangle/\langle d\rangle^2$
is exact on any graph.

**Growth with $N$ in mean field.** For $2 < \gamma < 3$ and a degree cutoff $d_c$,
$\langle d^m\rangle \sim d_c^{\,m+1-\gamma}$ when $m > \gamma - 1$, so

$$
c_\kappa \sim \begin{cases} O(1), & \kappa < \frac{3-\gamma}{2},\\ d_c^{\,2\kappa - (3-\gamma)}, & \frac{3-\gamma}{2} < \kappa < 3 - \gamma,\\
d_c^{\,3-\gamma}, & \kappa > 3 - \gamma, \end{cases}
$$

up to logarithms at the boundaries. With the structural cutoff $d_c \sim N^{1/2}$, $c_\kappa p_i \to 0$ at every node,
including the largest hub: the leading mode becomes invisible node by node even where $c_\kappa$ diverges.

## 4. Node variances stay bounded

Stationarity gives $\Gamma_{ii} < \infty$ for each $N$. It does not by itself prevent $\Gamma_{ii} \to \infty$ as
$N \to \infty$, because $\Phi$ is non-normal for $\kappa > 0$. The results below give uniform bounds.

**Result 4.1 (Proved here): simple bound.** For every node,

$$
\Gamma_{ii} \le \frac{\sigma^2}{1 - \lambda_1^2} \left(\frac{d_{\max}}{d_i}\right)^{\kappa}.
$$

*Proof.* $\Phi = D^{-\kappa/2} M D^{\kappa/2}$ with $M = \alpha I + (b/\rho_\kappa) S_\kappa$ symmetric and
$\lVert M\rVert_2 = \lambda_1$. Hence
$\Gamma_{ii} = \sigma^2 d_i^{-\kappa} \sum_s e_i^\top M^s D^\kappa M^s e_i \le \sigma^2 d_i^{-\kappa} d_{\max}^\kappa \sum_s \lambda_1^{2s}$. $\square$

It is uniform for the largest hub at every $\kappa$, and for all nodes at $\kappa = 0$.

**Result 4.2 (Short extension of Zhu et al. 2017, Theorem 2): $\kappa = 1$.** $\Gamma_{ii} \le \sigma^2/(1 - \lambda_1^2)$ for every node.

*Proof.* $\rho_1 = 1$ and $\Phi \mathbf 1 = \lambda_1 \mathbf 1$, so each row of $\Phi^s$ is nonnegative and sums to
$\lambda_1^s$; its 2-norm is at most its sum. Then $\Gamma_{ii} = \sigma^2 \sum_s \lVert e_i^\top \Phi^s\rVert_2^2 \le \sigma^2 \sum_s \lambda_1^{2s}$. $\square$

**Result 4.3 (Proved here): main bound.** For $0 \le \kappa < 1$ and every node,

$$
\Gamma_{ii} \le \frac{\sigma^2}{1 - \lambda_1^2}\, \max(1, R_\kappa), \qquad R_\kappa = \frac{d_{\max}}{\rho_\kappa^{\,2/(1-\kappa)}}.
$$

*Two lower bounds on $\rho_\kappa$.*

- (a) $\rho_\kappa \ge 1$: since $d_i \ge 1$, $D^{-\kappa}A \ge D^{-1}A$ entrywise, the spectral radius of nonnegative
  matrices is monotone, and that of $D^{-1}A$ is 1.
- (b) With $h$ a node of degree $d_{\max}$,
  $$
  \rho_\kappa^2 \ge (S_\kappa^2)_{hh} = \sum_{j \sim h} (d_{\max} d_j)^{-\kappa} = d_{\max}^{1-\kappa}\, m_\kappa, \qquad
  m_\kappa = \frac{1}{d_{\max}} \sum_{j \sim h} d_j^{-\kappa}.
  $$
  Since $d_j \le d_{\max}$, also $\rho_\kappa^2 \ge d_{\max}^{1-2\kappa}$.

*Proof.* Let $T = D^{-\kappa}A/\rho_\kappa$, so $\Phi = \alpha I + bT$. Because $T^s \ge 0$, $\lVert e_i^\top T^s\rVert_2$ is the
maximum of $(T^s x)_i$ over $x \ge 0$ with $\lVert x\rVert_2 = 1$. Fix such an $x$; let $f_s = T^s x$ and
$B_s = \max_i f_s(i)$.

1. *Energy.* $D^\kappa T = A/\rho_\kappa$ is symmetric, so $T$ is self-adjoint in the inner product
   $x^\top D^\kappa y$, with norm equal to its spectral radius, 1. Hence
   $\sum_j d_j^\kappa f_s(j)^2 \le \sum_j d_j^\kappa x_j^2 \le d_{\max}^\kappa$.
2. *Large values need large degrees.* For $s \ge 1$,
   $f_s(j) = \frac{d_j^{-\kappa}}{\rho_\kappa} \sum_{l \sim j} f_{s-1}(l) \le d_j^{1-\kappa} B_{s-1}/\rho_\kappa$, so
   $d_j^\kappa \ge \left(\rho_\kappa f_s(j)/B_{s-1}\right)^{\kappa/(1-\kappa)}$.
3. *Combine.* Let $r = (2-\kappa)/(1-\kappa)$. Restricting step 1 to the neighbours of $i$ and inserting step 2:
   $$
   d_{\max}^\kappa \ge \left(\frac{\rho_\kappa}{B_{s-1}}\right)^{\frac{\kappa}{1-\kappa}} \sum_{j \sim i} f_s(j)^r .
   $$
   By Jensen's inequality and $\sum_{j \sim i} f_s(j) = \rho_\kappa d_i^\kappa f_{s+1}(i)$,
   $\sum_{j \sim i} f_s(j)^r \ge d_i^{1-r} \left(\rho_\kappa d_i^\kappa f_{s+1}(i)\right)^r$. The total power of $d_i$ is
   $-(1-\kappa)$ and that of $\rho_\kappa$ is $2/(1-\kappa)$, so, using $d_i \le d_{\max}$,
   $$
   f_{s+1}(i)^r \le R_\kappa\, B_{s-1}^{\kappa/(1-\kappa)} \quad\Longrightarrow\quad B_{s+1}^{2-\kappa} \le R_\kappa^{1-\kappa} B_{s-1}^{\kappa}, \qquad s \ge 1.
   $$
4. *Starting values.* $B_0 \le 1$. By Cauchy–Schwarz $f_1(i) \le d_i^{1/2-\kappa}/\rho_\kappa$, which is at most 1 by (a) if
   $\kappa \ge \frac12$ and by (b) if $\kappa < \frac12$. So $B_1 \le 1$.
5. *Induction.* Let $M = \max(1, \sqrt{R_\kappa})$. If $B_{s-1} \le M$ then
   $B_{s+1}^{2-\kappa} \le M^{2(1-\kappa)} M^\kappa = M^{2-\kappa}$. So $B_s \le M$ for all $s$, i.e.
   $\lVert e_i^\top T^s\rVert_2 \le M$.
6. *Back to $\Phi$.* $\lVert e_i^\top \Phi^s\rVert_2 \le \sum_l \binom sl \alpha^{s-l} b^l \lVert e_i^\top T^l\rVert_2 \le \lambda_1^s M$.
   Squaring and summing over $s$ gives the result. $\square$

**Corollary 4.4 (Proved here): when the bound is uniform in $N$.** By (b), $R_\kappa \le m_\kappa^{-1/(1-\kappa)}$, which
does not involve $d_{\max}$. So for fixed $\kappa < 1$ the node variances are bounded uniformly in $N$ if

1. $\lambda_1 \le 1 - \delta$ with $\delta > 0$ independent of $N$, and
2. $m_\kappa$ stays away from 0: a non-vanishing fraction of the largest hub's neighbours have bounded degree.

In an uncorrelated graph $m_\kappa \to \langle d^{1-\kappa}\rangle/\langle d\rangle > 0$ for $\gamma > 2$, so condition 2
holds. Without the structural cutoff and with $\gamma < 3$ the graph is not uncorrelated and condition 2 must be checked.

**Corollary 4.5 (Proved here).** $c_\kappa\, p_i \le \max(1, R_\kappa)$ for every node.

*Proof.* Step 6 with $\alpha = b = \frac12$ bounds the rows of $\left(\frac{I + T}{2}\right)^s$ by $M$. As $s \to \infty$ this
matrix converges to $v w^\top/(w^\top v)$ (its eigenvalues are in $[0, 1]$ and 1 is simple), whose $i$-th row has
squared norm $c_\kappa p_i$. $\square$

So $c_\kappa = \sum_i c_\kappa p_i$ can diverge only by spreading over a diverging number of nodes.

**Numerical check.** Result 4.3 was compared with exact variances on 17 graphs (stars, trees, complete bipartite, a
clique with a hub, power-law graphs up to $N = 2000$), five values of $\kappa < 1$ and three pairs $(\alpha, b)$: no
violation, and $R_\kappa < 8$ throughout. The bound is far from tight. The script was not kept in the repository.

## 5. Senders and receivers

**Result 5.1 (Exact).** At long horizons $\Phi^s \approx \lambda_1^s\, v w^\top$ (with $w^\top v = 1$): a unit shock at node
$j$ enters the leading mode with strength $w_j$, and node $i$ responds with strength $v_i$. The part of node $i$'s
leading-mode variance that comes from node $j$'s noise is

$$
\Gamma^{(1)}_{i \leftarrow j} = \frac{\sigma^2 c_\kappa}{1 - \lambda_1^2}\; p_i\, \ell_j, \qquad
\ell_j = \frac{d_j^{2\kappa}\, p_j}{\mathbb E_p[d^{2\kappa}]}.
$$

For $\kappa > 0$ the senders are tilted towards high degree relative to the receivers.

| Case | Receivers $p_i$ | Senders $\ell_j$ | Status |
|---|---|---|---|
| $\kappa = 0$ | $v_i^2$ | same as $p$ | Exact |
| Star with $H$ leaves | hub share $1/(1 + H^\kappa)$ | hub share $H^\kappa/(1 + H^\kappa)$ | Exact |
| Mean field | $\propto d_i^{2(1-\kappa)}$ | $\propto d_j^2$, for every $\kappa$ | Heuristic |
| $\kappa = 1$ | uniform | $\propto d_j^2$ | Exact |

- In the star the two roles mirror each other: as $\kappa$ grows the hub becomes mainly a sender and the leaves mainly
  receivers.
- In mean field $\kappa$ changes only who receives.
- $c_\kappa = 1/\cos^2\theta(v, w)$ is the mismatch between the two profiles.

**Result 5.2 (Exact): an observable factor.** Since $w^\top \Phi = \lambda_1 w^\top$, the series
$f_t = w^\top (X_t - \mu)$ is exactly an AR(1):

$$
f_t = \lambda_1 f_{t-1} + w^\top \varepsilon_t .
$$

At $\kappa = 1$ it is the degree-weighted average of the series.

**Remark.** With node-specific noise variances $\sigma_j^2$, the sender shares become proportional to
$\sigma_j^2 w_j^2$ and the receiver profile is unchanged.

### 5.1 The senders on power-law and real graphs

The study of the receivers (notebook `kappa_lorenz`, section 6 below) repeated on the senders: notebook
`kappa_senders`, same 836 graphs, same measures, with the mean-field senders $d_j^2/\sum_i d_i^2$ as reference.
Simulation results unless labelled.

**Result 5.3 (Heuristic): in mean field one node can feed the mode at every $\kappa$.** The mean-field share of the
largest hub as a sender is $H^2/\sum_i d_i^2 = H^2/(N\langle d^2\rangle)$, whatever $\kappa$ is, and it is exact at
$\kappa = 1$. For a power law with $\gamma < 3$, $\langle d^2\rangle \sim H^{3-\gamma}$:

| Cutoff | $H$ | Hub's share $H^2/(N\langle d^2\rangle)$ |
|---|---|---|
| none | $N^{1/(\gamma-1)}$ | of order 1: $H^{\gamma-1}/N$ does not depend on $N$ |
| $\sqrt N$ | $N^{1/2}$ | $N^{-(3-\gamma)/2} \to 0$ |

For $\gamma > 3$ the share vanishes in both cases. In the scan, without the cutoff and for $\gamma \le 2.8$, the share at
$\kappa = 1$ is 0.12–0.49 at every size from $10^3$ to $10^6$, with no trend in $N$; with the cutoff it is below 0.035 and falls with $N$. So in plain NAR on a
scale-free graph with $\gamma < 3$ and no cutoff, a fixed fraction of the slow mode's noise enters at one node, while
every node carries the same share of its variance.

**What the scan shows.**
- **The senders are more concentrated than the receivers** in every graph and at every $\kappa$ in $(0, 1)$: mean $L$
  1.84 against 0.88. At $\kappa = 1$ their $L$ is that of $d^2$ (0.5–2.5 with the cutoff, up to 5.0 without), not 0.
- **The hub region is the receivers', about 0.05 further in $\kappa$.** The $\kappa$ at which the largest hub's star
  loses its excess weight ($\Delta w$ through 0.1) is larger by 0.06 on average; 99% of the rows that are "hub" for the
  receivers are "hub" for the senders.
- **Inside the hub region the weight moves onto the hub itself.** As a receiver the largest hub starts at its
  $\kappa = 0$ share and decays. As a sender it rises to a peak just before the crossover and then drops to its
  mean-field value: at $\gamma = 3.6$ without the cutoff the peak is 0.30, 0.51, 0.76, 0.92 for $N = 10^3, \dots, 10^6$
  (at $\kappa = 0.2$ to $0.6$), against a receiver share of 0.07 at $\kappa = 0.5$, $N = 10^6$. This is the star's
  mirror (table above) on a graph.
- **An excess over mean field has no room where Result 5.3 applies.** Without the cutoff the mean-field senders put
  more than half of the weight on the largest hub's star in 42–49% of the rows (all of them for $\gamma \le 2.4$). There
  the classes built on $\Delta w$ are uninformative and the senders are at or below mean field ($\Delta L \le 0$).

**The prediction of section 6.6 for the senders.** The solution $\bar u$ is the same; a node's weight is
$d^{\kappa} \bar u^2$ instead of $d^{-\kappa} \bar u^2$ and the reference is $d^2$ (`hub_star_from_degrees`, columns
`*_send`). Against the scan: mean error of $\Delta w$ in the transition 0.037 (receivers 0.031), no bias, correlation
0.95; boundary within 0.05 in $\kappa$ at the level 0.1 and 0.02 at 0.5; the hub's own share within 0.010
(correlation 0.994). Nothing was refitted for the senders.

**Real graphs** (against 20 degree-preserving rewirings, at $\hat\kappa$).

| Graph | $L$ senders (receivers) | $\Delta L$ senders (receivers) | Half of the senders' weight is on |
|---|---|---|---|
| WikiMaths | 0.81 (0.44–0.50) | 0.05–0.06 (0.13–0.14) | 8% of the pages |
| Airports | 0.64–0.73 (0.02–0.22) | 0.00 (0.00) | 9–10% of the airports |
| Bluesky | 1.54 (0.84–0.85) | 0.09 (0.25) | 1.3% of the users |
| Gowalla | 3.25–3.33 (1.16–1.32) | −0.40 to −0.42 (+0.66 to +0.69) | 7 to 9 users |

- The senders are close to $d^2$, and the structure beyond the degrees shows less in them than in the receivers,
  except on the dense core of WikiMaths and Bluesky, which keeps the same excess (0.08–0.09 and 0.13).
- Gowalla reverses: more hub-localised than its rewirings as receivers, less concentrated as senders. Its largest hub
  holds 51% of $\sum_i d_i^2$ and supplies 0.34–0.36 of the noise, against 0.55 in the rewired graphs. Not explained.

**Limit.** All of this is for one innovation variance. By the remark above, node-specific variances reweight the
senders by $\sigma_j^2$, and in the datasets of this project the low-degree nodes are the noisier ones, which works
against the tilt $d^{2\kappa}$. Not studied.

## 6. Where the leading eigenvector sits: the hub boundary

On power-law graphs the leading eigenvector is, depending on $(\kappa, \gamma, N)$, close to mean field, concentrated
on the largest hub's star, or shared by several hubs (notebook `kappa_lorenz`). This section predicts the boundary of
the single-hub regime from the degrees alone. Everything here is **Heuristic**: uncorrelated graph, tree-like
neighbourhood of the hub, one dominant hub.

The calculation starts from Martin, Zhang & Newman (2014), who solve the case of one hub added to a homogeneous
random graph in the limit $N \to \infty$ and find a sharp threshold (section 6.1). What is added here: the
normalisation $D^{-\kappa}$ and heterogeneous degrees (6.1–6.2); the hub–bulk coupling they neglect, which makes the
transition gradual at finite $N$ (6.3); and link probabilities valid for hubs of any size (6.6).

**How localisation is measured, and why not the inverse participation ratio.** The usual measure in this literature
is the IPR, $\sum_i p_i^2$. It is not used here because its value depends on $N$ even when nothing qualitative
changes, so a single graph cannot be classified from it: one needs a sequence of sizes and a scaling fit. The
mean-field vector shows the problem. With $p_i \propto d_i^{2(1-\kappa)}$,

$$
\mathrm{IPR}^{\text{MF}} = \frac{\langle d^{4-4\kappa}\rangle}{N \langle d^{2-2\kappa}\rangle^2},
$$

which for a power law with cutoff $d_{\max}$ and $\gamma < 5 - 4\kappa$ decays more slowly than $1/N$ (at
$\kappa = 0$, $\gamma = 3.5$, $d_{\max} = \sqrt N$: as $N^{-1/4}$). A spread-out state and a localised one then
differ by a slowly varying factor, not by "$O(1)$ against $O(1/N)$". Instead the weights are compared with the
mean-field weights *of the same degree sequence*: through Lorenz curves, and through $\Delta w$, the weight of the
largest hub's star in excess of its mean-field weight. Both are shares between 0 and 1 with the size dependence of
the reference removed, so they can be read on one graph and compared across sizes. The cost is that $\Delta w$ is a
definition of this project, and any threshold on it (0.1 in the figures) is a convention.

### 6.1 Starting point: one hub added to a random graph (Martin, Zhang & Newman 2014)

The calculation of this section is theirs, extended. They take an Erdős–Rényi graph of mean degree $c$, add one hub
of degree $d$, and ask when the leading eigenvector of the adjacency matrix sits on the hub. In their notation, $X$ is
the adjacency matrix without the hub, $a$ the hub's row, $z$ an eigenvalue and $v = (v_1 \mid v_n)$ its eigenvector
with $v_n$ the hub's entry. The eigenvector equation splits into $X v_1 + v_n a = z v_1$ and $a^\top v_1 = z v_n$, so

$$
v_1 = v_n\, (z - X)^{-1} a, \qquad a^\top (z - X)^{-1} a = z \qquad \text{(their Eqs. 3, 4; exact).}
$$

Expanding the inverse over the eigenpairs $(\chi_i, x_i)$ of $X$ separates its leading eigenvalue $\chi_1 = c + 1$ from
the rest:

$$
\frac{(a^\top x_1)^2}{z - (c+1)} + \sum_{i \ge 2} \frac{(a^\top x_i)^2}{z - \chi_i} = z \qquad \text{(their Eq. 5).}
$$

They then make two steps.

- **They drop the first term.** Its numerator is $O(1/n)$, so it matters only for $z$ within $O(1/n)$ of $c + 1$.
- **They average the second** over the random links of the hub: $(d/n) \operatorname{Tr}(z - X)^{-1} = z$, and the trace is
  known for a random graph (the semicircle law).

The results, for $n \to \infty$:

| Quantity | Their result |
|---|---|
| Hub eigenvalue | $d/\sqrt{d - c}$ |
| Collective eigenvalue | $c + 1$, unchanged by the hub |
| The hub leads when | $d > c(c+1)$, a sharp threshold |
| Weight of the hub, from $1/v_n^2 = 1 + a^\top (z - X)^{-2} a$ | $(d - 2c)/(2d - 2c)$ above the threshold, $O(1/n)$ below |
| Mean entry of a neighbour of the hub | $v_n/\sqrt{d - c}$ |

Goltsev et al. (2012) have the same eigenvalue for a hub on a tree, and compare it with the collective one.

**What this section changes.** Three things, in order:

1. The matrix is $S_\kappa = D^{-\kappa/2} A D^{-\kappa/2}$ and the rest of the graph has heterogeneous degrees, so
   both terms of their Eq. 5 need new expressions (below, and section 6.2).
2. The first term is kept (section 6.3). At finite $N$ it is not negligible near the crossing, which is where a
   finite graph usually is: it turns their sharp threshold into a gradual transition whose width depends on $N$.
3. The link probabilities are those of a simple graph, so the hub may exceed the structural cutoff, and the same
   elimination is applied at every node instead of at one hub (section 6.6).

**The two terms on their own**, for $S_\kappa$ and a degree distribution with moments $\langle d^m\rangle$. The hub's
row is $s_j = (H d_j)^{-\kappa/2}$ on its neighbours.

- **Second term, to lowest order: the bare star.** $(z - X)^{-1} \approx 1/z$ gives
  $\lambda_{\text{star}}^2 = s^\top s = H^{-\kappa} \sum_{j \sim \text{hub}} d_j^{-\kappa} \approx H^{1-\kappa} \mu_\kappa$, with
  $\mu_\kappa = \langle d^{1-\kappa}\rangle/\langle d\rangle$.
- **First term's pole: the bulk.** $\lambda_{\text{bulk}} = \langle d^{2-\kappa}\rangle/\langle d\rangle$ (Result 3.3); at
  $\kappa = 0$ on an Erdős–Rényi graph this is their $c + 1$.

Comparing these two is the rule of Chung, Lu & Vu and of Castellano & Pastor-Satorras, and at $\kappa = 0$ the
threshold of Martin et al. to leading order. Their crossing was the first prediction here. It has the right shape
but, at small $N$, falls well inside the simulated hub region.

### 6.2 The hub's own term: second neighbours

Martin et al. evaluate $\sum_{i \ge 2}$ in their Eq. 5 with the semicircle law, which holds for a dense homogeneous
graph. For sparse heterogeneous degrees the same term is obtained by treating the hub's surroundings as a tree.
Write the eigenvalue equations of $S_\kappa$ for the hub, a neighbour $j$ and a second neighbour $l$ reached through
$j$, dropping everything further away:

$$
\lambda x_{\text{hub}} = \sum_{j \sim \text{hub}} (H d_j)^{-\kappa/2} x_j, \qquad
\lambda x_j = (H d_j)^{-\kappa/2} x_{\text{hub}} + \sum_l (d_j d_l)^{-\kappa/2} x_l, \qquad
\lambda x_l = (d_j d_l)^{-\kappa/2} x_j .
$$

Eliminating $x_l$ and then $x_j$:

$$
\lambda^2 = H^{-\kappa} \sum_{j \sim \text{hub}} \frac{d_j^{-\kappa}}{1 - \sigma_j/\lambda^2}, \qquad \sigma_j = d_j^{-\kappa} \sum_l d_l^{-\kappa}.
$$

With $\sigma_j \approx d_j^{-\kappa}(d_j - 1)\mu_\kappa$ and to first order in $\sigma_j/\lambda^2$:

$$
\Lambda_s^2 = H^{1-\kappa} \mu_\kappa + \nu_\kappa, \qquad
\nu_\kappa = \frac{\langle d^{2-2\kappa}\rangle - \langle d^{1-2\kappa}\rangle}{\langle d\rangle}.
$$

**Agreement with the known result.** At $\kappa = 0$ on a regular tree with branching ratio $q$, the unexpanded
equation gives $\lambda^2 = H^2/(H - q)$. This is the eigenvalue of Martin et al. and of Goltsev et al.,
$d/\sqrt{d - c}$, with $c$ in the place of $q$. The first-order form used below is $H + q$ ($\nu_0 = q$). The
equation requires $\lambda^2 > \sigma_j$ for every neighbour, which fails when a neighbour is itself a hub of similar
degree.

### 6.3 Keeping the term they drop: the two-mode equation

The same elimination for $S_\kappa$, with $s$ the hub's row and $S_{\text{rest}}$ the matrix without the hub, is exact:

$$
\lambda = s^\top (\lambda - S_{\text{rest}})^{-1} s = \sum_a \frac{(s^\top \phi_a)^2}{\lambda - \lambda_a} .
$$

1. *The hub's own term.* In powers of $1/\lambda$, the terms $s^\top S_{\text{rest}}^n s$ count paths that leave the hub
   and return. The short tree paths give $\Lambda_s^2/\lambda$ (section 6.2).
2. *The term dropped by Martin et al.* The long paths through the whole graph are carried by the top mode of
   $S_{\text{rest}}$: the bulk vector $\phi'$ with eigenvalue $\lambda_b'$. Its pole contributes $g^2/(\lambda - \lambda_b')$
   with $g = s^\top \phi'$; the part $g^2/\lambda$ is already in step 1, so the addition is
   $g^2 \left[\frac{1}{\lambda - \lambda_b'} - \frac{1}{\lambda}\right]$.
3. *Its size.* With the mean-field vector $\phi'_j = d_j^{1-\kappa/2}/\sqrt{N \langle d^{2-\kappa}\rangle}$:
   $$
   g^2 = \lambda_{\text{bulk}}\, \beta, \qquad \beta = \frac{H^{2-\kappa}}{N \langle d\rangle}, \qquad \lambda_b' = \lambda_{\text{bulk}} - \beta .
   $$
   $\beta$ is the hub's own share of $\lambda_{\text{bulk}} = \sum_i d_i^{2-\kappa}/(N\langle d\rangle)$. It is $O(1/N)$ at fixed
   $H$, as Martin et al. say. But $H$ grows with $N$: with $H = \sqrt N$ and $\kappa = 0$, $\beta = 1/\langle d\rangle$
   does not vanish, and without a cutoff it grows. This is why the term cannot be dropped on power-law graphs.
4. *Result.*
   $$
   \left(\lambda^2 - \Lambda_s^2\right)\left(\lambda - \lambda_b'\right) = \lambda_{\text{bulk}}\, \lambda_b'\, \beta .
   $$
   The prediction is the top root. With $\beta \to 0$ the roots are $\Lambda_s$ and $\lambda_{\text{bulk}}$: the two
   eigenvalues of Martin et al., crossing sharply.

**Checks.** Without the star the top root is $\lambda_{\text{bulk}}$ to first order. At $\Lambda_s = \lambda_b'$ the top root
exceeds both by about $g/\sqrt 2$: the two levels repel instead of crossing. The first long-path term, $g^2 \lambda_b'$,
is the expected weight of the links among the hub's neighbours.

**Weight on the hub's star.** Martin et al. obtain the hub's weight from the norm,
$1/v_n^2 = 1 + a^\top (z - X)^{-2} a$. Here the same sum is split by term: a part on the star, and a part along the
bulk vector with amplitude $g\, x_{\text{hub}}/(\lambda - \lambda_b')$, which they do not have. In the weights
$v_i^2 = d_i^{-\kappa} x_i^2$, per unit $x_{\text{hub}}^2$:

$$
P_{\text{star}} = H^{-\kappa} + \frac{H^{1-\kappa}}{\lambda^2} \frac{\langle d^{1-2\kappa}\rangle}{\langle d\rangle}, \qquad
P_{\text{bulk}} = \frac{\lambda_{\text{bulk}}\, \beta}{(\lambda - \lambda_b')^2}\, \frac{\langle d^{2-2\kappa}\rangle}{\langle d^{2-\kappa}\rangle}.
$$

The star's share is $P_{\text{star}}/(P_{\text{star}} + P_{\text{bulk}})$, and the predicted excess over mean field is

$$
\Delta w = \text{share} \times \left(1 - w^{\text{MF}}\right), \qquad
w^{\text{MF}} = \frac{H^{2-2\kappa} + H\, \langle d^{3-2\kappa}\rangle/\langle d\rangle}{N \langle d^{2-2\kappa}\rangle}.
$$

The share varies smoothly with $(\kappa, \gamma, N)$; in the limit of Martin et al. it jumps. The predicted hub
boundary is $\Delta w = 0.1$, the threshold of the hub class. Implemented in `gnar.localisation.hub_bulk_two_mode`
(degree law) and `two_mode_from_degrees` (degree sequence).

### 6.4 Validation and the role of $N$

Erased configuration model, $d_{\min} = 3$, with the structural cutoff $d_{\max} = \sqrt N$ and without it.

| Quantity | Result |
|---|---|
| Top eigenvalue, mean relative error over 180 graphs ($N = 10^3$–$10^5$) | $\max(\text{star}, \text{bulk})$ 5.4%; corrected star 3.8%; two-mode 2.0% |
| Star's share of the eigenvector, predicted against measured | correlation 0.94, mean absolute error 0.08 |
| Cells where prediction and simulation agree on $\Delta w \ge 0.1$ ($N = 10^3$–$10^6$, 110 cells per panel) | 93–97% (eigenvalue crossing: 70–96%) |

- **The transition is wide at small $N$.** At $\gamma = 4$ with the cutoff, the eigenvalues cross at $\kappa = 0.03$ for
  $N = 10^3$, while the star keeps $\Delta w \ge 0.1$ up to $\kappa = 0.49$. At $N = 10^6$ the two are 0.65 and 0.70.
  A small graph has a weak hub and a strong coupling ($\beta$ is large when $N$ is small).
- **The large-$N$ limit.** $\lambda_{\text{star}} \sim H^{(1-\kappa)/2}$, and $\lambda_{\text{bulk}}$ is bounded for
  $\gamma > 3 - \kappa$ and grows like $H^{3-\kappa-\gamma}$ otherwise. The hub wins eventually above
  $$
  \gamma = \frac{5 - \kappa}{2}
  $$
  for every $\kappa < 1$ (at $\kappa = 0$, the threshold $5/2$ of Chung, Lu and Vu).
- **It is approached logarithmically.** On that line the growth exponents are equal, so only constants and logarithms
  separate the two sides; near $\kappa = 1$ the star's exponent $(1-\kappa)/2$ vanishes. At $\gamma = 3.6$ the crossing
  moves from $\kappa \approx 0.4$ at $N = 10^4$ to 0.67 at $10^6$, 0.82 at $10^{10}$ and 0.97 at $10^{80}$.

### 6.5 Where the prediction fails

- **Several hubs.** With the cutoff, 15 of the 16 cells claimed only by the prediction are multi-hub cells: several
  hubs of almost the same degree share the weight.
- **No cutoff, right edge.** The simulated hub region extends 0.05–0.1 further in $\kappa$ (3–8 cells per panel).
- **No cutoff, small $\gamma$.** Hubs exceed $\sqrt{\langle d\rangle N}$, the graph is not uncorrelated, and mean field
  is not valid.
- **Tree assumption.** The hub's neighbours share about $H^2 q^2/(2N\langle d\rangle)$ links (measured: within 10%).
  Their effect is small against the second-neighbour term when $H^{3/2} q \ll N \langle d\rangle$: true with the cutoff
  and for $\gamma \gtrsim 3.5$ without it, false for $\gamma \le 3$ without it and on clustered real networks.

### 6.6 Hubs of any size: mean matrix plus fluctuations

Sections 6.1–6.3 rest on the rank-one mean field, where nodes $i$ and $j$ are linked with probability
$d_i d_j / (N\langle d\rangle)$. That exceeds 1 as soon as $d_i d_j > N \langle d\rangle$, so the two-mode equation is
limited to hubs below the structural cutoff $\sqrt{\langle d\rangle N}$. Most real networks, and power-law graphs with
$\gamma < 3$ and no imposed cutoff, have hubs above it. This section replaces the mean field by the link probabilities
of a simple graph and keeps the fluctuations around them to second order. The result is a numerical prediction from
the degree sequence, not a closed form. Everything here is **Heuristic**. Implemented as `link_probabilities` and
`hub_star_from_degrees` in `gnar.localisation`.

**Step 1: link probabilities that stay below 1.** For the maximum-entropy simple graph with given expected degrees
(Park & Newman 2003),

$$
p_{ij} = \frac{x_i x_j}{1 + x_i x_j}, \qquad \sum_{j \ne i} p_{ij} = d_i \ \text{ for every } i .
$$

The second condition fixes the $x_i$. Nodes of equal degree have equal $x$, so there is one unknown per distinct
degree. For $x_i x_j \ll 1$, $p_{ij} \approx d_i d_j/(N\langle d\rangle)$. Write $\sigma^2_{ij} = p_{ij}(1 - p_{ij})$ for
the variance of a link and $V_j = \sum_k \sigma^2_{jk}$. A link that is nearly certain ($p_{ij} \to 1$) has no variance:
this is what makes a hub joined to almost everything part of the collective mode instead of a separate state.

**Step 2: the equation of Martin et al., at every node.** Section 6.3 singles out one hub. Their elimination
(section 6.1) holds for any node $i$: with $s_i$ the row of $i$ and $S^{(i)}$ the matrix without $i$,

$$
\lambda\, u_i = s_i^\top u_{\text{rest}}, \qquad u_{\text{rest}} = u_i\, (\lambda - S^{(i)})^{-1} s_i + (\text{what the rest of the graph supplies without } i).
$$

Split the row into its mean and its fluctuation, $s_{ij} = \bar S_{ij} + \delta_{ij}$, with
$\bar S_{ij} = p_{ij} h_i h_j$, $\delta_{ij} = (a_{ij} - p_{ij}) h_i h_j$ and $h_i = d_i^{-\kappa/2}$. The two parts play the
roles of the two terms of their Eq. 5.

- **The mean part is the term they drop.** It links $i$ to the collective mode. It is kept whole, as
  $\sum_j \bar S_{ij} \bar u_j$, where $\bar u_j$ is the mean amplitude of the nodes of $j$'s degree. No single pole is
  singled out, so $\bar S$ need not be rank one. For small degrees this term alone is the mean-field bulk.
- **The fluctuating part is the term they keep.** Averaged over the links of $i$ it is their
  $(d/n)\operatorname{Tr}(z - X)^{-1}$, with a variance and a propagator for each neighbour:
  $\bar u_i \sum_j \sigma^2_{ij}\, h_i^2 h_j^2\, G_j$, where $G_j = [(\lambda - S^{(i)})^{-1}]_{jj}$. This is the walk
  $i \to j \to i$. Alone, with $G_j = 1/\lambda$, it gives $\lambda^2 = v_i$, the bare star for a hub.
- **The propagator.** Martin et al. take $G$ from the semicircle law (one value for all nodes); Nadakuditi & Newman
  (2013) make it depend on the node and solve for it self-consistently. Here it is their equation iterated once:
  $$
  G_j = \frac{\lambda}{\lambda^2 - v_j}, \qquad v_j = \sum_k \sigma^2_{jk}\, h_j^2 h_k^2 ,
  $$
  the response of $j$ with its own return walks $j \to k \to j$, which are the second neighbours of $i$ (section 6.2).
  The link back to $i$ is left out of $v_j$, as $S^{(i)}$ requires.
- **Fixed degrees: a term with no counterpart in their model.** Their hub's links are independent. In a graph with
  given degrees, two links of the same node $j$ are negatively correlated, because their number is fixed. For
  independent indicators conditioned on their sum, $\operatorname{Cov}(a_{ij}, a_{jk}) \approx -\sigma^2_{ij}\sigma^2_{jk}/V_j$.
  This adds the walks $i \to j \to k$, $k \ne i$.

Together:

$$
\lambda\, \bar u_i = \sum_j \bar S_{ij}\, \bar u_j
\;+\; \bar u_i \sum_j \sigma^2_{ij}\, h_i^2 h_j^2\, G_j
\;-\; \sum_j \sum_k \frac{\sigma^2_{ij}\, \sigma^2_{jk}}{V_j}\, h_i\, h_j^2\, h_k\, G_j\, \bar u_k .
$$

Dropping the first and third terms, for one hub of degree $d$ in a homogeneous graph of mean degree $c$ at
$\kappa = 0$, leaves $\lambda^2 = d + c$: the eigenvalue of Martin et al., $d^2/(d - c) = d + c + c^2/(d-c)$, to first
order in $c/d$, the difference being the propagator iterated once instead of solved (check 4 below compares the full
equation with their results). The equation is nonlinear in $\lambda$ through $G$. It is solved by iteration: at fixed $\lambda$
the right-hand side is a matrix over the distinct degrees, and its largest eigenvalue is the next $\lambda$.

**Four checks of the equation.**

1. *$\kappa = 1$ (Exact).* Take $\bar u_k = \sqrt{d_k}$, so $h_k \bar u_k = 1$. The third term becomes
   $h_i \sum_j \sigma^2_{ij} h_j^2 G_j$, which is the second term: they cancel for any $G$. The first term gives
   $\sum_j p_{ij}/d_i = 1$. So $\lambda = 1$, as it must for a row-stochastic matrix. Without the third term the
   prediction is 9–20% too high near $\kappa = 1$.
2. *A star on a tree, $\kappa = 0$.* For the hub, the second term with the full $G_j$ gives
   $\lambda^2 \approx H + (\text{mean degree of the hub's neighbours}) - 1$, the second-neighbour correction of
   section 6.2.
3. *No hubs, $\kappa = 0$, against a theorem.* For fixed degrees with bounded heterogeneity, Dionigi, Garlaschelli,
   Hazra & den Hollander (2023) prove $\mathbb E[\lambda_1] = m_2/m_1 + m_1 m_3/m_2^2 - 1$ ($m_k = \sum_i d_i^k$), one
   less than for independent links. The equation reproduces it:

   | Degrees (uniform on the range, $N$) | $m_2/m_1$ | Independent links | Fixed degrees (theorem) | This equation |
   |---|---|---|---|---|
   | 10–30, $N = 20{,}000$ | 21.789 | 22.858 | 21.858 | 21.864 |
   | 20–60, $N = 20{,}000$ | 43.493 | 44.561 | 43.561 | 43.563 |
   | 40–160, $N = 50{,}000$ | 112.165 | 113.250 | 112.250 | 112.249 |

   The second term supplies the $+ m_1 m_3/m_2^2$ and the third the $-1$. This check was made after the equation was
   fixed, so it is a test, not a calibration. For a regular graph the equation gives $d^{1-\kappa}$ exactly.

4. *One hub planted in a random graph, $\kappa = 0$, against a known limit.* For an Erdős–Rényi graph of mean degree
   $c$ plus one hub of degree $d$, Martin, Zhang & Newman (2014) find, as $N \to \infty$, the eigenvalue
   $d/\sqrt{d - c}$ and the hub's own weight $(d - 2c)/(2d - 2c)$ when $d > c(c+1)$, and no weight on the hub
   otherwise: a sharp transition. With Poisson degrees of mean $c = 10$ (threshold $d = 110$):

   | $d$ | Limit: eigenvalue, hub weight | $N = 10^4$ | $N = 10^5$ | $N = 10^6$ |
   |---|---|---|---|---|
   | 60 | 11.0 (bulk), 0 | 11.17, 0.011 | 11.09, 0.001 | 11.10, 0.000 |
   | 110 | 11.0, threshold | 11.76, 0.220 | 11.27, 0.190 | 11.14, 0.101 |
   | 150 | 12.68, 0.464 | 13.11, 0.396 | 12.75, 0.450 | 12.70, 0.460 |
   | 300 | 17.62, 0.483 | 18.01, 0.465 | 17.71, 0.481 | 17.65, 0.481 |
   | 1000 | 31.78, 0.495 | 32.37, 0.480 | 31.97, 0.497 | 31.87, 0.496 |

   The equation converges to their limit away from the threshold and gives the rounding of the transition at finite
   $N$, which their calculation does not have because the first term of their Eq. 5 is dropped. This is the cleanest
   statement of what this section adds to the known results. Not compared with simulated graphs here.

That the equation reduces to the two-mode cubic of section 6.3 for one hub below the cutoff has **not** been shown; the
two agree numerically there.

**Step 3: the weight of the hub's star.** Martin et al. get the neighbours of the hub from
$v_1 = v_n (z - X)^{-1} a$: their mean entry is $v_n$ times the propagator (their Eq. 12). The same relation here,
for a node $j$ linked to the hub $h$, with the collective part added and the fixed-degree covariance for $j$'s other
links:

$$
\mathbb E[u_j \mid j \sim h] = \bar u_j + (1 - p_{jh})\, h_j\, G_j \left( c_h - \frac{\sum_k \sigma^2_{jk}\, c_k}{V_j} \right),
\qquad c_k = h_k \bar u_k .
$$

$\bar u_j$ is the average amplitude of the nodes of $j$'s degree; the bracket is the hub's amplitude in excess of what
$j$'s other neighbours supply. Without the collective part and the bracket's second term this is their Eq. 12. The spread of $u$ among the nodes
of one degree, $\operatorname{Var}(u_j) = h_j^2 G_j^2 \big(\sum_k \sigma^2_{jk}\, \mathbb E[c_k^2] - (\sum_k \sigma^2_{jk} c_k)^2 / V_j\big)$,
is added to the squared mean, for the neighbours and in the total. Then

$$
w_{\text{star}} = \frac{h_h^2\, \mathbb E[u_h^2] + \sum_{j \ne h} p_{jh}\, h_j^2\, \mathbb E[u_j^2 \mid j \sim h]}{\sum_i h_i^2\, \mathbb E[u_i^2]},
\qquad
w^{\text{MF}} = \frac{H^{2-2\kappa} + \sum_{j \ne h} p_{jh}\, d_j^{2-2\kappa}}{\sum_i d_i^{2-2\kappa}},
$$

and $\Delta w = w_{\text{star}} - w^{\text{MF}}$, the prediction of the measured excess weight of the largest hub's star.

**Validation.** Three tests; "two-mode" is the cubic of section 6.3.

*(a) The synthetic scan of the notebook `kappa_lorenz`*: 836 graphs, $N = 10^3$–$10^6$, $\gamma = 2$–$4$, with and
without cutoff, each predicted from its own degree sequence; 8,360 rows (graph and $\kappa < 1$). The agreement on a
threshold depends on the threshold and on the grid, so the first three rows are the ones to quote.

| Measure | Two-mode | This section |
|---|---|---|
| Rows in the transition ($0.05 < \Delta w < 0.8$ in the simulation; 3,293): mean absolute error | 0.150 | 0.031 |
| Same rows: mean error | +0.063 | −0.001 |
| Same rows: correlation | 0.66 | 0.96 |
| $\kappa^*$ where $\Delta w$ falls through 0.1: mean absolute error | 0.093 | 0.029 |
| $\kappa^*$ where $\Delta w$ falls through 0.5: mean absolute error | 0.096 | 0.020 |
| All rows: mean absolute error | 0.075 | 0.021 |
| All rows: same side of $\Delta w = 0.1$ (0.05, 0.2, 0.5) | 89.4% (88.4, 90.1, 92.7) | 96.6% (95.9, 97.2, 98.8) |

The simulated grid has steps of 0.1 in $\kappa$, so the 0.02–0.03 error in $\kappa^*$ is at its resolution.

*(b) One planted hub*, to reach far above the cutoff, which the scan barely does (its median hub is 0.4 to 2.2 times
$\sqrt{\langle d\rangle N}$): configuration model, $N = 10^5$, $\gamma \in \{2.6, 3.5\}$, $\sqrt N$ cutoff, plus one hub
at $m \sqrt{\langle d\rangle N}$ with $m$ from 0.25 to 32; 528 cells.

| Measure | Two-mode | This section |
|---|---|---|
| Top eigenvalue, worst relative error | 66% | 1.4% |
| $\Delta w$, mean absolute error | 0.194 | 0.022 |
| Same side of $\Delta w = 0.1$ | 70.6% | 98.3% |

It reproduces two effects the cubic cannot: a very large hub stops being localised at small $\kappa$ (at $\gamma = 2.6$,
$\kappa = 0$, $\Delta w$ falls from 0.64 to 0.01 as $m$ goes from 2 to 32), and $\Delta w$ then peaks at intermediate
$\kappa$.

*(c) Gowalla* (friendship graph, $N = 196{,}591$, $H = 14{,}730$, 10.7 times the cutoff, second hub at $0.69 H$).

| | Real graph | Degree-preserving rewirings | Two-mode | This section |
|---|---|---|---|---|
| Top eigenvalue, $\kappa = 0$ | 171 | 149 | 290 | 151 |
| $\Delta w$, $\kappa = 0.5$ (the peak) | 0.29 | 0.16 | 0.00 | 0.15 |

The prediction matches the rewired graphs (eigenvalue within 1.1% at every $\kappa$, $\Delta w$ within 0.04 for
$\kappa \ge 0.3$). The real graph is about twice as hub-localised: structure beyond the degrees.

**Limits.**
- **Several hubs of similar size.** The calculation follows the largest hub's star and cannot say which hub the
  eigenvector picks. Of 287 scan rows on the wrong side of 0.1, 101 have another hub's star above 0.1; a planted hub
  at a quarter to half of the cutoff with $\gamma = 3.5$ is off by up to 0.19.
- **Degrees only.** No correlations beyond those the degrees force, no clustering. On real graphs the target is the
  rewired control, not the graph (Gowalla above).
- **Second order.** Fluctuations are kept to second order, and the covariance formula is the one for independent
  indicators conditioned on their sum; neither is derived rigorously here.
- **A numerical safeguard.** $\lambda^2 - v_j$ is kept above $0.02\lambda^2$, to avoid a blow-up when another hub is
  nearly resonant with the leading one. It is active in 0.36% of the scan rows and none of the planted ones.
- **No closed form.** The scaling with $N$ and the asymptotic line still come from sections 6.1–6.4.
- Tests (a)–(c) were run from scripts outside the repository, except (a), which is in the notebook. The WikiMaths,
  airports and Bluesky graphs are too dense to test this (the hub's star holds 22–54% of the nodes).

## 7. Spectral community detection

**Conjecture.** $D^{-\kappa}A$ interpolates between adjacency clustering ($\kappa = 0$) and normalised-cut clustering
($\kappa = 1$). In a degree-corrected block model the informative right eigenvectors are
$d_i^{1-\kappa} \times$ (a constant on each community), so every $\kappa$ carries the same information once the degree
factor is removed. What changes is which localised eigenvectors compete. For two equal communities with mixing
contrast $\eta = (c_{\text{in}} - c_{\text{out}})/(c_{\text{in}} + c_{\text{out}})$, recovery from the leading eigenvectors needs

$$
\eta\, \frac{\langle d^{2-\kappa}\rangle}{\langle d\rangle} > \sqrt{H^{1-\kappa}\, \frac{\langle d^{1-\kappa}\rangle}{\langle d\rangle}},
$$

a stricter condition than the hub boundary of section 6. At $\kappa = 1$ hubs no longer compete, but weakly attached
peripheral sets do. Not tested. The natural test is a planted partition on the power-law graphs of section 6, also
with $d_{\min} = 1$.

## 8. Open questions

1. **Novelty.** First-pass check done on 18 December 2026; see section 10. Six passes done; the sixth (section 10) corrects the earlier verdict: the two-mode cubic is a truncation of a
   known secular equation, and the family $D^{-\kappa}A$ appears in Motter et al. (2005).
2. **Independent check of the proof of Result 4.3.**
3. **Linking sections 2 and 6.** Predict the hub's variance from $(\kappa, \gamma, N, \alpha + b)$ using the two-mode
   share and Result 2.2, and compare with exact variances.
4. **Several hubs.** The elimination of section 6.3 with the $m$ largest hubs gives an $(m+1)$-mode equation.
5. **Real networks.** Only Gowalla has been tested (section 6.6), and only its rewired copies are matched. A set of
   networks chosen by a rule fixed in advance, each with its rewired control, is the missing empirical test.
8. **Section 6.6 on firmer ground.** Derive the equation properly (the covariance term and the within-degree spread
   are constructions); replace the floor on $\lambda^2 - v_j$ by the self-consistent propagator of Nadakuditi & Newman;
   show the reduction to the cubic of section 6.3; compare check 4 with simulated graphs.
6. **Tightness of Result 4.3.** The bound is loose in every example; a sharper constant is likely.
7. **The bottom of the spectrum** (relevant when $\alpha < 0$ or $b < 0$) is not covered.

## 10. Novelty check (first pass, 18 December 2026)

Based on searches and partial readings of the papers below (HTML versions; the parts read are stated). It is not a
full review.

| Part of this note | Verdict | Closest prior work found |
|---|---|---|
| Slow approach to the asymptotic regime at $\kappa = 0$ | **Known** | Castellano & Pastor-Satorras (2017), Appendix A: the exact Chung–Lu–Vu result applies only above a size $N_{\min}$, at least $10^{11}$ and above $10^{30}$ near $\gamma = 5/2$. They also note "strong finite size effects" for $5/2 < \gamma < 3$. |
| Rule $\max\{\text{star}, \text{bulk}\}$ for the top eigenvalue | **Known** at $\kappa = 0$ | Same paper. The authors state it is a lower bound and that the true value can exceed it "by a factor of the order of few units"; the 2018 follow-up says the rule "is not predictive" when the two candidates are close. |
| Second-neighbour correction (section 6.2) | **Known**, in a more general form | Valigi, Baron, Neri, Biroli & Cammarota (2025), their Eq. 12: for a weighted matrix $M_{ij} = J_{ij}A_{ij}$, $\lambda_i^2 = \sum_j J_{ij}J_{ji} + \frac{\sum_j J_{ij}J_{ji} \sum_{k \in \partial j \setminus i} J_{jk}J_{kj}}{\sum_j J_{ij}J_{ji}} + \dots$ With $J_{ij}J_{ji} = (d_i d_j)^{-\kappa}$ this is $\Lambda_s^2$ of section 6.2. |
| Two-mode equation and the star's share of the eigenvector (section 6.3) | **Not found** | Neither Castellano & Pastor-Satorras paper has a coupled hub–bulk formula or a predicted hub weight as a function of $N$. Valigi et al. treat one hub in its neighbourhood, with no coupling to a collective mode in the part read. |
| Hub boundary in $(\kappa, \gamma, N)$ for $D^{-\kappa}A$ (sections 6.4–6.5) | **Not found** | Degree-weighted families exist: weights $(d_i d_j)^{-\mu}$ for critical phenomena (Karsai, Juhász & Iglói 2006), $(d_i d_j)^{\beta}$ Laplacians with noise (Korniss 2007), $D^{-\beta}L$ for synchronisation (Motter, Zhou & Kurths 2005). None studies localisation of the leading eigenvector of the weighted adjacency matrix. |
| Node-variance profile under degree-weighted linear dynamics (section 2) | **Related work exists** | Korniss (2007): Edwards–Wilkinson process on a weighted Laplacian, with per-node variance $\approx 1/C_i \propto d_i^{-(\beta+1)}$ in mean field. A diffusive (Laplacian) model, so no leading-mode localisation; but it is a precedent for "variance against degree as a function of the weight exponent". |
| $c_\kappa$, Result 4.3, senders and receivers (sections 3–5) | **Not found** | No source with the amplification factor, the bound for $0 < \kappa < 1$, or the sender/receiver split. |
| Variance bound at $\kappa = 1$ (Result 4.2) | **Not stated in the part read; an immediate extension** | Zhu, Pan, Li, Liu & Wang (2017), Theorem 2, give a unique stationary solution with finite *first* moment as $N \to \infty$. Node variances enter only through the assumed limit of their average. See "Third pass" below. |

**Consequences for the framing.**
- The slow drift with $N$ cannot be claimed as new at $\kappa = 0$. What can be claimed is a quantitative finite-size
  theory (two-mode equation, predicted hub weight, boundary location) and its extension to $\kappa > 0$.
- Section 6.2 should cite Valigi et al. (2025) and be presented as an application of their formula.
- The reparametrisation of Karsai et al., an effective exponent $\gamma' = (\gamma - \mu)/(1 - \mu)$ for weights
  $(d_i d_j)^{-\mu}$, should be compared with the boundary $\gamma = (5-\kappa)/2$. With $\mu = \kappa/2$, setting
  $\gamma' = 5/2$ gives $\gamma = 5/2 - 3\kappa/4$, which is a different line; this was a quick calculation, not a
  checked comparison.

**Second pass (18 December 2026): the two gaps closed.**

*Mathematics literature on sparse random graphs.*
- Alt, Ducatez & Knowles (2021, two papers) prove, for Erdős–Rényi graphs with mean degree $d$, that a vertex of
  degree $D \ge 2d$ carries an eigenvalue $\sqrt d\, \Lambda(D/d)$ with $\Lambda(\alpha) = \alpha/\sqrt{\alpha - 1}$, i.e.
  $D/\sqrt{D - d}$. This is the regular-tree value quoted in section 6.2 ($H^2/(H-q)$ with $q = d$). The neighbours
  enter through the mean degree only. They also give the eigenvector: concentrated on a ball around the vertex, with
  weights decaying geometrically with distance.
- These papers set the Perron eigenvalue aside as an outlier ("we always exclude the largest eigenvalue"). No formula
  for the case where a hub eigenvalue and the Perron eigenvalue are comparable was found in the parts read.
- Their models are Erdős–Rényi and sparse Wigner matrices. Power-law, Chung–Lu or configuration models, and
  degree-normalised matrices, were not found.
- Benaych-Georges, Bordenave & Knowles (2019): eigenvalues near the bare $\sqrt{D}$, and the dichotomy between hubs
  and the mean degree at $d \sim \sqrt{\log n/\log\log n}$ for Erdős–Rényi graphs.
- Dionigi, Garlaschelli, Subhra Hazra, den Hollander & Mandjes (2022), on Chung–Lu graphs: a central limit theorem
  for the principal eigenvalue and eigenvector in the regime where the bulk dominates. From the search summary, they
  note that $\lambda_1$ does not scale like $\max\{m_2/m_1, \sqrt{m_\infty}\}$ in some examples, and leave localisation
  against delocalisation to future work. Not read in full.

*Rest of Valigi et al. (2025)* (read from section 4.1 to the start of supplement S6.2).
- No coupling between a hub state and a collective mode: no secular equation, hybridisation or Perron eigenvalue.
- Their hub weight and IPR are functions of the eigenvalue and the local weights; $N$ does not enter any formula read.
- For the two-generation star they write that they "were not able explicitly to evaluate the leading eigenvalue".
- They do not cite Castellano & Pastor-Satorras, and Chung, Lu & Vu appears only in the reference list.
- Their stated limits: locally tree-like graphs, large hub degree, and a possible failure when the second moment of
  the degrees diverges (their power-law example uses $\gamma = 3.5$).
- Supplement S6.4 and S11: read later, see fourth pass.

**Verdict after both passes.** The single-hub eigenvalue with its neighbourhood correction is established (rigorously
for Erdős–Rényi graphs, heuristically for weighted trees). The coupling of that hub state to the bulk mode, the hub
weight as a function of $N$, and the boundary for $D^{-\kappa}A$ on power-law graphs were not found in any source.

### Third pass: Zhu et al. (2017), full paper

Read from the PDF (main text and Appendix A.1; the supplementary appendix is a separate file and was not read). Their model
is the $\kappa = 1$ case: $G = \beta_1 W + \beta_2 I$ with $W = D^{-1}A$, so $\beta_1 = b$, $\beta_2 = \alpha$.

- **What Theorem 2 gives.** Under $|\beta_1| + |\beta_2| < 1$ the stationary solution exists and is unique as
  $N \to \infty$, with finite first moment, defined as $\max_i \mathbb E|Y_{it}| < \infty$. The second moment is not
  part of the statement. Result 4.2 is the second-moment version and uses the same fact (rows of $W$ sum to one), so
  it should be presented as a short remark, not as a new result.
- **Node variances are assumed, not derived.** Condition (C3) assumes that $\kappa_1 = \lim N^{-1}\operatorname{tr}\Gamma(0)$,
  the average node variance, exists. No statement about the variance of a single node, or about which nodes carry
  it, appears in the part read.
- **(C2.1) is a condition on $c_1$ (Exact).** Their $\pi$ is the stationary distribution of $W$, which is the left
  eigenvector $w$ at $\kappa = 1$, $\pi_i = d_i/\sum_j d_j$. With $v = \mathbf 1$,
  $$
  c_1 = N \sum_i \pi_i^2 = \frac{\langle d^2\rangle}{\langle d\rangle^2}, \qquad \operatorname{Var}(\pi^\top X_t) = \frac{\sigma^2 \sum_i \pi_i^2}{1 - \lambda_1^2} = \Gamma^{(1)}_{ii}.
  $$
  So their requirement $\sum_i \pi_i^2 \to 0$ says $c_1 = o(N)$: the leading mode's contribution to each node's
  variance vanishes. It holds for power-law degrees with $\gamma > 2$ and fails when one hub holds a fixed fraction
  of the edges.
- **(C2.2) excludes growing hubs (Proved here).** They require $\lambda_{\max}(W + W^\top) = O(\log N)$. Testing with
  the indicator of the largest hub gives $\lambda_{\max}(W + W^\top) \ge \sqrt H\, m_1$, with $m_1$ as in Result 4.3.
  With $m_1$ bounded below this needs $H = O(\log^2 N)$, which power-law graphs violate ($H \sim \sqrt N$ or
  $N^{1/(\gamma-1)}$). Their estimation theory therefore does not cover the graphs of section 6.
- **Their only per-node variance statement is a first-order approximation.** Section 2.2 gives the exact
  $\operatorname{vec}\Gamma(0) = \sigma^2 (I - G\otimes G)^{-1}\operatorname{vec}(I)$ and then, "with a general
  network structure, it is difficult to interpret", expands to first order in $\beta_1$:
  $\Gamma(0) \approx \frac{\sigma^2}{1-\beta_2^2} I + \frac{\sigma^2\beta_1\beta_2}{(1-\beta_2^2)^2}(W + W^\top)$.
  At this order every node has the same variance $\sigma^2/(1-\beta_2^2)$. No spectral decomposition of $\Gamma(0)$,
  no leading eigenvector, no bound.
- **Proof of Theorem 2 (Appendix A.1).** It uses $|G|^j \mathbf 1 = (|\beta_1| + |\beta_2|)^j \mathbf 1$, the row-sum
  argument, for the first moment only. Result 4.2 applies the same identity to second moments.
- **Their power-law example is not ours.** In-degrees follow a power law (exponent 1.2, 2 or 3, $N \le 1000$), but
  each node picks its followers at random, so the row normalisers (out-degrees) are homogeneous and the graph is
  directed. Hubs, localisation and the dependence on $N$ are not discussed.

### Fourth pass: Valigi et al., published version read in full

J. Phys. A 58, 455002 (2025), main text and appendices A–C, read from the PDF. The supplement is a separate file.

- **Their matrices have no collective mode.** Weights are $J_{ij} = \pm a$ (or continuous) with random signs, so
  the mean of the matrix is zero and there is no Perron eigenvalue of order $\langle d^2\rangle/\langle d\rangle$.
  All large eigenvalues are hub states. The hub–bulk competition of section 6 cannot arise in their model, which is
  why no coupling term appears.
- **$N$ enters only through extreme-value counting.** The leading eigenvalue is the largest of independent hub
  eigenvalues, $\int_{\lambda_{\max}}^\infty \rho(\omega)\,d\omega \sim 1/N$ (their Eq. 13), under a "single-defect"
  assumption that hubs do not interact. The IPR is given at fixed eigenvalue $\omega$ as a series in $1/\omega^2$
  (Eqs. 14, 25–27); $N$ does not appear in it.
- **Second-neighbour correction confirmed as theirs** (Eq. 11 and Appendix A.2, by perturbation of the star). For
  $J \equiv 1$ it is the leading-order form of the $\nu_\kappa$ term at $\kappa = 0$.
- **They state where their scheme stops** (section 5.4.2): when the second moment of the degrees diverges, the
  correction is no longer small, and neighbours of hubs are themselves hubs. Power-law example: $\gamma = 3.5$,
  $N = 4000$.
- **Not cited:** Castellano & Pastor-Satorras. Cited: Goltsev et al. (2012), Chung–Lu–Vu, Benaych-Georges et al.
- **Supplement S11 and S6.4 (read from the supplement PDF).** S11 is purely numerical: the averaged IPR at
  $N = 1000, 2000, 4000$ "exhibits little dependence on the system size", offered as evidence of localisation.
  No formula in $N$. This is the opposite regime to section 6, where the hub's weight changes with $N$ because the
  bulk mode competes. S6.4 treats only the breakdown at $\epsilon = 1/2$ (balanced signs). S5 gives the
  second-neighbour term as the deterministic value $(p_2 - p)/p$ times the mean weight product, the same
  $q$-type average used in section 6.2.

### Fifth pass: Merger et al. (2021), "spurious self-feedback"

Phys. Rev. Research 3, 033272; arXiv:2105.04437. Sections I–VII of the arXiv version read (Eqs. 1–44); the end of
the discussion and the appendices were not.

- **Setting.** Ising model on Barabási–Albert graphs ($p(d) \propto d^{-3}$, $N \le 10^5$), plain adjacency matrix.
- **The same two modes, as two competing theories.** Local mean field gives a critical temperature equal to the
  top eigenvalue of $A$, of order $N^{1/4}$, with an eigenvector "strongly localized at the node of highest degree".
  The global mean field and the TAP correction give $\langle d^2\rangle/\langle d\rangle \approx (m_0/2)\log N$, with
  a spread-out eigenvector. They argue the hub solution is an artefact (the hub "effectively feels its own field")
  and that the matrix $A - \beta D$ removes it.
- **What is not there.** No coupling between the two modes, no formula for the hub's weight against $N$, no
  finite-size boundary, no matrix $D^{-\kappa}A$, no linear process. Castellano & Pastor-Satorras (2017) is not
  cited.
- **Relevance.** A precedent for "the hub mode and the collective mode compete on scale-free graphs", in a
  nonlinear model. For a linear process such as $\kappa$-NAR the top eigenvector of the matrix is the true slow
  mode, so the hub state is not an artefact. Their $A - \beta D$ is another way, besides $D^{-\kappa}$, of
  suppressing hub localisation; worth one sentence in section 7.

### Sixth pass: the construction of section 6.6, and a correction to the earlier verdict

Three independent searches (random-matrix and physics work on outliers; mathematics of inhomogeneous random graphs;
network science on centrality, epidemics and weighted dynamics). All papers were read through a tool that summarises
the page, so **equation numbers and quoted formulas are second-hand and must be checked against the papers before
being cited**. Coverage of 2022–2026 rests on a few web searches.

**Closest precedents.**

| Paper | What it has | What it does not have |
|---|---|---|
| Martin, Zhang & Newman (2014) | Erdős–Rényi graph plus one hub of degree $d$. Schur-complement secular equation; hub eigenvalue $d/\sqrt{d-c}$; threshold $d > c(c+1)$; hub weight $(d-2c)/(2d-2c)$ | Their Eq. 5 contains the term coupling the hub to the collective mode, and they drop it as $O(1/n)$: sharp transition, no $N$. Homogeneous bulk; adjacency only; normalised matrices left to future work |
| Nadakuditi & Newman (2013) | The method: $A = \langle A\rangle + B$ with a vertex-dependent self-energy, $1/(z - k_i h(z))$; leading eigenvalue from a rank-one secular equation; hub eigenvalue and hub weight | Hub and leading eigenvalue treated separately, $n \to \infty$, large degrees, rank-one mean $k_i k_j/2m$ (a multigraph) |
| Goltsev et al. (2012); Kabashima & Takahashi (2012) | Hub eigenvalue $q/\sqrt{q - B}$ and the eigenvector's decay away from the hub; compared with the collective eigenvalue | No coupled equation; amplitude independent of $N$ |
| Dionigi, Garlaschelli, Hazra, den Hollander (2022, 2023) | Rigorous second-order expansion around the mean: $\mathbb E\lambda_1 = m_2/m_1 + m_1 m_3/m_2^2$, and $-1$ for fixed degrees | Bounded heterogeneity, largest degree $\ll \sqrt n$: no hubs. Eigenvalue only for fixed degrees |
| Buc-d'Alché & Knowles (2026) | Rigorous localisation of eigenvectors on high-degree vertices for $p_{xy} = w_x w_y/(\sum w + w_x w_y)$, power laws included | Weights below $N^{1/2 - \varepsilon}$, where the model equals Chung–Lu; collective eigenvalue negligible by assumption; first order |
| Motter, Zhou & Kurths (2005) | The matrix family itself: coupling $L_{ij}/k_i^\beta$ and the largest eigenvalue of $D^{-\beta}A$ | Synchronisation eigenratios; nothing on the leading eigenvector |
| Tiomoko Ali & Couillet (2018) | $D^{-\alpha}[A - dd^\top/2m]D^{-\alpha}$ with tunable $\alpha$ | Dense, bounded weights, degree mode projected out |
| Pastor-Satorras & Castellano (2016, 2018) | The max rule; they state that when the two eigenvalues are close "one cannot strictly deduce where the PEV is localized" | No treatment of that regime |
| Chung, Lu & Vu (2003) | Two regimes separated by logarithmic factors; they note the max rule fails in between | Require $\max w_i^2 < \sum w$: hubs above the structural cutoff excluded |

**Corrections to the verdict of the earlier passes.**
- **The hub eigenvalue with its neighbourhood, and the hub's weight in the limit, are older than stated above**:
  Goltsev et al. (2012), Kabashima & Takahashi (2012), Nadakuditi & Newman (2013), Martin et al. (2014), before
  Valigi et al. and Alt–Ducatez–Knowles.
- **The two-mode cubic (section 6.3) is not a new structure.** It is the two-pole truncation of the secular equation
  of Martin et al. (their Eq. 5) with the coupling term kept instead of dropped. It should be presented that way.
- **The family $D^{-\kappa}A$ is not new** (Motter et al. 2005, with $\beta$ for $\kappa$). What was not found is any
  result on where its leading eigenvector sits.
- **The $-1$ of fixed degrees is a theorem** (Dionigi et al. 2023) in the regime without hubs. Section 6.6, check 3,
  shows the equation reproduces it.

**Not found in any source.**
1. Hub state and collective mode solved together at finite $N$, giving a weight on the hub's star that varies
   smoothly through the crossover. The term is present and discarded in Martin et al. and in Zhang, Nadakuditi &
   Newman (2014); the regime is flagged as unresolved by Pastor-Satorras & Castellano and by Chung, Lu & Vu.
2. The same for $0 < \kappa \le 1$.
3. A top-eigenpair calculation with link probabilities that saturate, for hubs above $\sqrt{\langle d\rangle N}$.
   Every analytic paper read assumes $d_i d_j/2m \le 1$, a multigraph, or $d_{\max} \ll \sqrt N$.
4. The fixed-degree correction carried into the eigenvector and the hub regime.

**Cautions.**
- The propagator $\lambda/(\lambda^2 - v_j)$ of section 6.6 is the first iterate of the self-consistent equation of
  Nadakuditi & Newman. Their version should be cited as the parent, and the self-consistent form tried in place of
  the floor on $\lambda^2 - v_j$.
- "Not found" is not "does not exist". The four items are incremental on a well-developed literature: the
  contribution is the junction and the finite-$N$ prediction, not a new method.
- Not opened: Bordenave–Lelarge, Bordenave–Sen–Virág, Bhamidi–Evans–Sen, Qin–Rohe, Hata & Nakao (2017), Neri & Metz
  (2020), the second-eigenpair paper of Susca, Vivo & Kühn.

**Remaining gaps.**
- Supplementary appendix of Zhu et al. (2017) (proofs of Theorem 1 and of the Taylor expansion); nothing on node variances is expected there.
- All papers were read from HTML extractions, most of them in part.

## 9. References

- T. Martin, X. Zhang, M. E. J. Newman, *Localization and centrality in networks*, Phys. Rev. E 90, 052808 (2014), arXiv:1401.5093.
- R. R. Nadakuditi, M. E. J. Newman, *Spectra of random graphs with arbitrary expected degrees*, Phys. Rev. E 87, 012803 (2013), arXiv:1208.1275.
- X. Zhang, R. R. Nadakuditi, M. E. J. Newman, *Spectra of random graphs with community structure and arbitrary degrees*, Phys. Rev. E 89, 042816 (2014), arXiv:1310.0046.
- A. V. Goltsev, S. N. Dorogovtsev, J. G. Oliveira, J. F. F. Mendes, *Localization and spreading of diseases in complex networks*, Phys. Rev. Lett. 109, 128702 (2012), arXiv:1202.4411.
- Y. Kabashima, H. Takahashi, *First eigenvalue/eigenvector in sparse random symmetric matrices: influences of degree fluctuation*, J. Phys. A 45, 325001 (2012), arXiv:1204.5534.
- P. Dionigi, D. Garlaschelli, R. S. Hazra, F. den Hollander, *Largest eigenvalue of the configuration model and breaking of ensemble equivalence*, arXiv:2312.07812 (2023).
- J. Park, M. E. J. Newman, *Origin of degree correlations in the Internet and other networks*, Phys. Rev. E 68, 026112 (2003).
- A. E. Motter, C. Zhou, J. Kurths, *Network synchronization, diffusion, and the paradox of heterogeneity*, Phys. Rev. E 71, 016116 (2005), arXiv:cond-mat/0502309.
- H. Tiomoko Ali, R. Couillet, *Improved spectral community detection in large heterogeneous networks*, JMLR 18 (2018), arXiv:1611.01096.
- R. Pastor-Satorras, C. Castellano, *Distinct types of eigenvector localization in networks*, Sci. Rep. 6, 18847 (2016); *Eigenvector localization in real networks and its implications for epidemic spreading*, J. Stat. Phys. 173 (2018), arXiv:1801.05649.
- Buc-d'Alché, A. Knowles, *Semilocalization for inhomogeneous random graphs*, arXiv:2604.11682 (2026). Title and authors as reported by the search; check before citing.

- C. Merger, T. Reinartz, S. Wessel, C. Honerkamp, A. Schuppert, M. Helias, *Global hierarchy vs local structure: spurious self-feedback in scale-free networks*, Phys. Rev. Research 3, 033272 (2021), arXiv:2105.04437.

Checked from abstracts during a first-pass search (18 December 2026), not read in full:

- F. Chung, L. Lu, V. Vu, *Spectra of random graphs with given expected degrees*, PNAS (2003).
- R. Pastor-Satorras, C. Castellano, *Distinct types of eigenvector localization in networks*, Sci. Rep. (2016).
- H. Tiomoko Ali, R. Couillet, *Improved spectral community detection in large heterogeneous networks*, JMLR (2018).
- J. Park, N. Hao, *Spectral embeddings of degree-$\alpha$ Laplacians in random dot product graphs*, arXiv:2608.10845 (2026).
- Y. Zhang, K. Rohe, *Understanding regularized spectral clustering via graph conductance*, NeurIPS (2018).
- L. Dall'Amico, R. Couillet, N. Tremblay, *A unified framework for spectral clustering in sparse graphs*, JMLR (2021).
- T. Kawamoto, Y. Kabashima, *Limitations in the spectral method for graph partitioning*, Phys. Rev. E (2015).

Cited in the project notebooks, not looked up again in that search:

- C. Castellano, R. Pastor-Satorras, *Relating topological determinants of complex networks to their spectral
  properties: structural and dynamical effects*, Phys. Rev. X (2017).

Added in the novelty check (section 10):

- P. Valigi, J. W. Baron, I. Neri, G. Biroli, C. Cammarota, *Eigenvalue spectral tails and localization properties of
  asymmetric networks*, arXiv:2507.20225 (2025).
- R. Pastor-Satorras, C. Castellano, *Eigenvector localization in real networks and its implications for epidemic
  spreading*, J. Stat. Phys. (2018), arXiv:1801.05649.
- M. Karsai, R. Juhász, F. Iglói, *Nonequilibrium phase transitions and finite-size scaling in weighted scale-free
  networks*, Phys. Rev. E 73, 036116 (2006).
- G. Korniss, *Synchronization in weighted uncorrelated complex networks in a noisy environment*, Phys. Rev. E 75,
  051121 (2007).
- A. E. Motter, C. Zhou, J. Kurths, *Network synchronization, diffusion, and the paradox of heterogeneity*, Phys. Rev. E
  71, 016116 (2005).
- G. Ódor, *Spectral analysis and slow spreading dynamics on complex networks*, Phys. Rev. E 88, 032109 (2013).
- X. Zhu, R. Pan, G. Li, Y. Liu, H. Wang, *Network vector autoregression*, Ann. Statist. 45 (2017). Read in full (main text and Appendix A).
- F. Benaych-Georges, C. Bordenave, A. Knowles, *Largest eigenvalues of sparse inhomogeneous Erdős–Rényi graphs*, Ann.
  Probab. 47 (2019). Abstract only.
- J. Alt, R. Ducatez, A. Knowles, *Extremal eigenvalues of critical Erdős–Rényi graphs*, Ann. Probab. (2021),
  arXiv:1905.03243; *Delocalization transition for critical Erdős–Rényi graphs*, Comm. Math. Phys. (2021),
  arXiv:2005.14180.
- P. Dionigi, D. Garlaschelli, R. Subhra Hazra, F. den Hollander, M. Mandjes, *Central limit theorem for the principal
  eigenvalue and eigenvector of Chung–Lu random graphs*, arXiv:2207.03531 (2022). Search summary only.

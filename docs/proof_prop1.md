# The gap in Muninn's proof: Proposition 1 (exact error of a cached chain)

Companion to the poster *Revisiting Certified Step Caching for Flow-Matching Planners* (section 3).

## Setting

A sampler with $N$ steps updates the plan with an affine rule (Euler for flow matching, the DDPM posterior mean
for diffusion):

$$x_{k+1} = a_k\,x_k + b_k\,u_k + \sigma_k\,\xi_k, \qquad u_k = f_\theta(x_k, t_k), \qquad k = 0,\dots,N-1.$$

- **Full chain** $x_k$: the network is called at every step.
- **Cached chain** $\tilde x_k$: same start $\tilde x_0 = x_0$ and same noise $\xi_k$; at a *reused* step the network
  is not called and the last computed output is used instead:

$$\tilde x_{k+1} = a_k\,\tilde x_k + b_k\,\tilde u_k + \sigma_k\,\xi_k, \qquad
\tilde u_k = \begin{cases} f_\theta(\tilde x_k, t_k) & \text{computed step} \\ \tilde u_{k-1} & \text{reused step.}\end{cases}$$

- **Reuse error** (what Muninn bounds with its calibrated $U_k$): $e_k = f_\theta(\tilde x_k, t_k) - \tilde u_k$,
  zero on computed steps.
- **Gap** between the chains: $\Delta_k = x_k - \tilde x_k$, with $\Delta_0 = 0$. The final distance is
  $d(x_N, \tilde x_N) = \lVert \Delta_N \rVert_F / \sqrt H$.

Flow matching with Euler: $a_k = 1$, $b_k = h$, $\sigma_k = 0$. DDPM ($\varepsilon$-model):
$a_k = 1/\sqrt{\alpha_k}$, $b_k = -\beta_k / (\sqrt{\alpha_k}\sqrt{1-\bar\alpha_k})$.

## Proposition 1

If $f_\theta$ is $C^1$ in $x$, then

$$\Delta_N = \sum_{k\ \text{reused}} b_k\, M_{k+1\to N}\, e_k, \qquad
M_{k+1\to N} = \prod_{j=k+1}^{N-1} \big(a_j I + b_j \bar J_j\big) \quad \text{(later factors on the left)},$$

where $\bar J_j = \int_0^1 \partial_x f_\theta\big(\tilde x_j + s\,\Delta_j,\, t_j\big)\,ds$ is the network Jacobian
averaged on the segment between the two chains at step $j$.

## Proof

**One step.** Subtract the two updates. The noise terms cancel (same $\xi_k$, and $\sigma_k$ does not depend on the
state):

$$\Delta_{k+1} = a_k\,\Delta_k + b_k\,\big(f_\theta(x_k, t_k) - \tilde u_k\big).$$

**Split the output difference.** Add and subtract $f_\theta(\tilde x_k, t_k)$:

$$ f_\theta(x_k, t_k) - \tilde u_k = \underbrace{f_\theta(x_k, t_k) - f_\theta(\tilde x_k, t_k)}_{\text{the network reacts to the gap}} + \underbrace{f_\theta(\tilde x_k, t_k) - \tilde u_k}_{e_k}. $$

**Mean-value theorem** (exact, not a linearisation): along the segment $s \mapsto \tilde x_k + s\,\Delta_k$,

$$f_\theta(x_k, t_k) - f_\theta(\tilde x_k, t_k) = \int_0^1 \partial_x f_\theta(\tilde x_k + s\,\Delta_k, t_k)\,\Delta_k\,ds
= \bar J_k\,\Delta_k .$$

Hence the exact one-step recursion

$$\Delta_{k+1} = \big(a_k I + b_k \bar J_k\big)\,\Delta_k + b_k\,e_k .$$

**Unroll.** With $\Delta_0 = 0$, induction on $k$ gives

$$\Delta_N = \sum_{k=0}^{N-1} \Big(\prod_{j=k+1}^{N-1} \big(a_j I + b_j \bar J_j\big)\Big)\, b_k\, e_k ,$$

and $e_k = 0$ on computed steps, so only reused steps remain. $\blacksquare$

## Where Muninn's bound comes from, and what it drops

Muninn's step-wise bound (poster eq. 1) is

$$\lVert \Delta_{k+1} \rVert \le |a_k|\,\lVert \Delta_k \rVert + |b_k|\,\lVert e_k \rVert ,$$

which unrolls to $d \le \sum_{k\ \text{reused}} L_k \lVert e_k \rVert$ with $L_k = |b_k| \prod_{j>k} |a_j|$ (poster eq. 2).
It follows from the exact recursion **only if $\bar J_k = 0$**, i.e. it treats $f_\theta(x_k) - \tilde u_k$ as if it
were $e_k$, as if the network ignored its input. The correct triangle inequality is

$$\lVert \Delta_{k+1} \rVert \le \big\lVert a_k I + b_k \bar J_k \big\rVert\,\lVert \Delta_k \rVert + |b_k|\,\lVert e_k \rVert ,$$

and $\lVert a_k I + b_k \bar J_k \rVert$ can be larger or smaller than $|a_k|$:

- **Flow matching, Euler** ($a_j = 1$): $M_{k+1\to N} = \prod_j (I + h\,\bar J_j)$ is the Jacobian of the Euler
  flow map from step $k+1$ to the end (evaluated between the chains), i.e. $G$, the sensitivity of the final plan to a
  perturbation at step $k$. On a *ridge* (where plans split towards different modes or around an obstacle) it
  amplifies errors, $\lVert M \rVert > 1$, and the bound fails; in a *valley* it contracts them. With $a_j = 1$
  there is no margin to absorb the amplification (poster Table 1: 64 % of FM U-maze plans break eq. 2).
- **DDPM**: $|a_j| = 1/\sqrt{\alpha_j} > 1$ charges growth at every step, while the denoiser actually pulls the gap
  back ($b_j \bar J_j$ contracts). Eq. 2 then mostly holds but is loose (poster Table 1: about 10 to 56 times the
  actual distance, median).

Either way, the size of $M$ is a property of the trained network and the data, not of the sampler's coefficients,
which is why the poster certifies the final plan directly instead (Fix 1).

# The drill with looped transformers

*Pythia-70M next-token prediction with a learned gate and a two-pass limit*

## Starting with one prediction

`The editor near the reporters` ___

The singular subject, *editor*, is separated from the missing verb by the plural noun *reporters*. Additional processing might help preserve the subject’s influence despite the nearer plural noun. A token is a unit of text associated with a vocabulary entry; the Pythia tokeniser encodes this prefix as five tokens, with the input ending after *reporters*, without punctuation or a trailing space. The candidates `" is"` and `" are"` each add one token, with quotation marks indicating string boundaries rather than input characters.

Reusing layers increases computational depth without adding another set of layer weights, although a model pretrained at one depth may not benefit from the change. The two experiments address separate questions:

1. With roughly half the positions repeating, does learned selection outperform random selection?
2. With training guided only by prediction loss, does the resulting gate select an additional pass during inference?

Dividing the candidates’ conditional probabilities measures their relative preference:

$$
\begin{aligned}
\ell_v &= \log P(v\mid c),\\
R(c) &= \frac{P(v_{\rm is}\mid c)}{P(v_{\rm are}\mid c)}
      = \exp(\ell_{v_{\rm is}}-\ell_{v_{\rm are}}).
\end{aligned}
$$

Here $c$ is the prefix, $v$ a candidate and $\ell_v$ its natural log probability; $R>1$ favours `" is"`. Repetition lowered the untouched checkpoint’s ratio from 6.08 to 4.52, although both probabilities increased: 6.02% to 6.88% for `" is"` and 0.99% to 1.52% for `" are"`. The plural gained proportionally more, but this comparison alone cannot establish quality across many predictions.

## Reusing the middle pair

Pythia-70M has six layers [1], each updating a *hidden state*, i.e. a token’s vector representation at that layer. Ordinary processing follows 1, 2, 3, 4, 5, 6; repeating the middle pair gives 1, 2, 3, 4, 3, 4, 5, 6:

$$
\begin{aligned}
B_M &= L_{4,M}\circ L_{3,M},\\
H^{(1)} &= B_C\big(L_{2,C}(L_{1,C}(X))\big),\\
H^{(2)} &= B_M\big(H^{(1)}\big).
\end{aligned}
$$

Here $X$ contains token embeddings, $L_{j,M}$ is layer $j$ with attention mask $M$, and composition is read right to left. The ordinary mask $C$ implements causal attention, permitting access only to the current and earlier positions. Superscripts count visits: the same weights receive the first visit’s output as their second input, potentially changing the result; fixed repetition uses $M=C$.

*Encode, Think, Decode* [2] revisits middle layers and accumulates halting scores across iterations. Here, one repeat probability controls a single additional visit, with attention restricted to active positions following the relevant design choice in *Mixture-of-Recursions* [3]. Layers 5 and 6 process the recombined sequence before the single vocabulary projection; the extra visit does not produce an intermediate answer.

WikiText-2 [4], using [`wikitext-2-raw-v1`](https://huggingface.co/datasets/Salesforce/wikitext/commit/b08601e04326c79dfdd32d625aee71d232d685c3), was divided into independent blocks of 256 inputs and 255 next-token targets. The final input counts towards routing but has no target inside its block. Evaluation uses language loss and perplexity (PPL) [5]:

$$
\begin{aligned}
\mathcal L_{\mathrm{LM}}(S)
 &= -\frac{1}{N_S}\sum_{n\in S}\sum_{i=1}^{T-1}
       \log q_{n,i}(x_{n,i+1}),\\
\mathrm{PPL}(S)&=\exp\big(\mathcal L_{\mathrm{LM}}(S)\big),
\qquad N_S=|S|(T-1).
\end{aligned}
$$

Here $S$ indexes blocks, $T=256$, $x_{n,i}$ is an input, $q_{n,i}$ its next-token distribution and $N_S$ the total scored targets. Natural logarithms give loss in nats per target, with each of the 287,385 test targets weighted equally. PPL is the reciprocal geometric mean probability assigned to observed targets; lower is better, and evaluation excludes the later training penalty.

## Training for repetition

The [project](https://github.com/bwieciech/looped-pythia) and [pinned notebook](https://github.com/bwieciech/looped-pythia/blob/f8f19b0f9ad6e2a12f8c2945210ad87ac58668b0/notebooks/looped_transformers.ipynb) compare three training arms, i.e. separately trained variants: ordinary, fixed-loop and gated. All fine-tuned the backbone from identical [weights and tokenizer](https://huggingface.co/EleutherAI/pythia-70m/commit/a39f36b100fe8a5377810d56c3f4789b9c53ac42), sharing the training seed and shuffled order of 4,000 blocks. Four microbatches of two sequences gave eight sequences per update, totalling 1,024,000 inputs and 1,020,000 targets over 500 updates.

Before fine-tuning, repetition raised validation PPL from 80.65 to 351.70. Turning to test results, adding a pass to ordinarily fine-tuned weights raised PPL from 44.37 (A) to 155.41 (B). Keeping two-pass inference but training for that path lowered it to 47.79 (D).

Removing repetition from the fixed-loop checkpoint raised PPL to 58.88 (C). D versus C therefore shows that these weights adapted to depend on the repeated path, while A’s better result shows that adaptation did not establish an advantage over ordinary fine-tuning. Selective repetition might instead retain first-pass states where the extra computation is unhelpful.

## Selecting positions

The gate receives $h_i^{(1)}$, the vector at position $i$ in $H^{(1)}$ after the first visit to layer 4. Its current-token and prefix information determines a repeat probability:

$$
p_i=\sigma\!\left(w^\top\operatorname{LN}_0(h_i^{(1)})+b\right),
\qquad \sigma(z)=\frac{1}{1+\exp(-z)}.
$$

$\operatorname{LN}_0$ normalises across 512 features without trainable scale or offset; $w$ has one weight per feature and $b$ is a bias. Sharing these across positions adds 513 parameters. The output $p_i$ is a training repeat probability, not an estimate of whether repetition improves prediction.

Let $a_i=1$ mean repeat and $a_i=0$ mean skip; training draws these actions independently conditional on the first-pass scores. Both repeated layers use the following additive attention mask within each sequence, with query $i$ and key $j$:

$$
M_{ij}(a)=
\begin{cases}
0 & a_i=a_j=1,\ j\le i,\\
0 & a_i=0,\ j=i,\\
-\infty & \text{otherwise}.
\end{cases}
$$

A selected position can attend to itself and earlier selected positions. Inactive queries retain a self-only row to keep dense training finite, even when nothing repeats, but their candidate outputs are bypassed. Negative infinity denotes a forbidden key, implemented with a very large negative finite value. Packed inference instead processes selected states in their original order and positions, restoring ordinary causal attention for layers 5 and 6.

For the final budgeted checkpoint, position 4, `" the"`, scores 0.4768 against a cutoff of 0.4604 and can attend to positions 2, 3 and 4. Position 1 is absent because it skipped; position 5 is unavailable because it is later. Layers 5 and 6 can still use the updated representation of `" editor"` when predicting the token after `" reporters"`. Averaging the losses from two complete passes would omit this interaction.

Training uses a straight-through selector $g_i$ [6] (section 4) to combine the first state with $h_i^{(2)}$, its candidate after another visit to layers 3 and 4. The result $u_i$ enters layer 5:

$$
\begin{aligned}
a_i&\sim\operatorname{Bernoulli}(p_i),\\
g_i&=a_i+\big(p_i-\operatorname{sg}(p_i)\big),\\
u_i&=(1-g_i)h_i^{(1)}+g_i h_i^{(2)}.
\end{aligned}
$$

The stop-gradient operator $\operatorname{sg}$ returns its argument but has zero derivative. During the forward pass the correction vanishes, giving $g_i=a_i$: zero retains the first state and one selects the candidate. Backpropagation assigns $\partial g_i/\partial p_i=1$, while the sigmoid contributes $p_i(1-p_i)$ between probability and logit.

This surrogate is generally biased even without attention. Here, the sampled action and binary attention mask are additionally held fixed during backpropagation, omitting the effect of changing available keys. Both state paths and the gate remain in the task computation, with gate and backbone trained jointly.

The budgeted objective adds pressure towards a mean repeat probability of 50%:

$$
\begin{aligned}
\bar p_m&=\frac{1}{I_m}\sum_{(n,i)\in m}p_{n,i},\\
\mathcal J_m&=\mathcal L_{\mathrm{LM}}(m)+\lambda(\bar p_m-\rho)^2,\\
\mathcal J_{\mathrm{update}}&=\frac1K\sum_{m=1}^{K}\mathcal J_m.
\end{aligned}
$$

Here $m$ denotes a microbatch, $I_m$ its input count, $\rho=0.5$ the target and $\lambda=1$ the penalty weight. For each parameter update, the penalty was calculated separately for each of the $K=4$ microbatches and the resulting objectives were averaged. Constant scores of 0.5 would incur no penalty without useful selection, so the evaluation rule requires separate consideration.

## Learned and random selection

Within an experiment, E, F, G and H all use one gated checkpoint. Learned inference (E) applies a scalar threshold $\tau$ for that experiment, with equality selecting repetition:

$$
\begin{aligned}
\tau_{\rm budget}&=\operatorname{median}_{(n,i)\in\mathcal C}p_{n,i},\\
\tau_{\rm free}&=\tau_0,\\
a_{n,i}^{\rm eval}&=\mathbb{1}\{p_{n,i}\geq\tau\}.
\end{aligned}
$$

The budgeted threshold used $\mathcal C$, the 8,192 inputs in 32 reserved validation blocks, and was frozen before testing; the alternative $\tau_0=0.5$ is used later. E repeated 53.43% of inputs on the other 954 validation blocks, setting the random control’s (H) sampling probability. H draws independently per position and evaluates the whole sequence again for each mask.

Observed test rates were 52.52% for E and 53.50% for mean H, with E lower by 0.97 percentage points using unrounded values. This met the preselected two-point tolerance but left imperfect matching. E’s test PPL was 47.89 versus H’s $49.56\pm0.07$, a 3.36% reduction, beating every draw; the mismatch limits attribution solely to which positions were selected.

The spread is the sample standard deviation across masks with seeds 101, 102 and 103, conditional on one trained checkpoint. Each mask’s PPL was calculated before averaging. To establish whether repetition itself helped, the checkpoint was next evaluated with the extra pass disabled: all-skip F achieved 45.85, while all-repeat G gave 51.52.

Let $L_E$ and $L_F$ denote mean test language losses in nats per target and $\bar L_H$ the arithmetic mean of H’s three losses. On this budgeted checkpoint, the fraction of random routing’s excess loss above skipping removed by learned routing was

$$
\frac{\bar L_H-L_E}{\bar L_H-L_F}
\approx
\frac{3.903200-3.868990}{3.903200-3.825285}
\approx 0.4391.
$$

The denominator measures the extra loss from random repetition relative to F, and the numerator measures the part recovered by E. Thus, selection removed about 44% of that excess, leaving 0.04371 nats per target above F. This fraction concerns excess loss, whereas the PPL reduction relative to H was 3.36%.

## Where selection helped

Figure 1 reports an exploratory FP32 (32-bit floating point) check on 192 blocks sampled without replacement from the 954 non-calibration validation blocks, giving 48,960 targets. Comparing mean next-token losses within each block, E beat mean H on 165 blocks and F beat E on 178; the counts can overlap. The left panel groups predictions by E’s decision.

![For skipped positions E minus mean H is -0.10865 nats per target; for repeated positions it is +0.03014. Across increasing score fifths, G minus F decreases from +0.23558 to +0.05051, staying above zero.](routing-diagnostic.svg)

*Figure 1. One budgeted checkpoint evaluated on 192 validation blocks and 48,960 targets. Left: E minus mean H, grouped by E’s action. Right: G minus F across score fifths. Units are nats per target; a negative difference favours the first policy.*

E gained over H where E skipped (-0.10865) and lost where it repeated (+0.03014 nats per target). G-minus-F differences declined from +0.23558 to +0.05051 across increasing score fifths, suggesting that high scores identified positions where all-repeat inference was less detrimental on average, although every group favoured skipping. Even at a skipped position, the prediction may depend on which earlier positions were repeated. Comparing entire routes therefore cannot establish the effect of changing a single decision.

## Removing the budget

The follow-up removed the training penalty, leaving $\mathcal J_m=\mathcal L_{\mathrm{LM}}(m)$, and replaced median calibration with a fixed 0.5 cutoff. The 32 reserved blocks were unused, while sampling, the estimator, initial weights, seed, batches, updates and scoring blocks remained unchanged; computation had no explicit charge. Figure 2 separates stochastic training actions from thresholded validation decisions.

![Both gates begin at 77.81% validation repeats with cutoff 0.5. The unconstrained curve reaches zero by the first check at update 100; the budgeted curve ends at 38.11%. Training draws still include occasional unconstrained repeats.](repeat-rate-comparison.svg)

*Figure 2. Left: sampled repeat fractions averaged within successive ten-update windows. Right: validation decisions at the shared 0.5 cutoff, not the budgeted gate’s calibrated threshold. Lines connect observations without measuring intervening updates.*

At the common cutoff, both gates began at 77.81%, but unconstrained repeats were zero by the first check at update 100; their exact disappearance was unobserved. At update 500, budgeted and unconstrained rates were 38.11% and 0%, compared with the budgeted calibrated rate of 53.43%. Holding the cutoff fixed exposes changes in score distributions, although E-versus-E changes both training and evaluation.

Unconstrained training still sampled 3.70% repeats over its final 100 updates: probability 0.04 permits occasional draws but always skips at 0.5.

Unconstrained test scores varied, with mean 0.03678 and maximum 0.33493, yet all were below 0.5. Exactly zero of 288,512 inputs repeated. The table reports test PPL, where lower is better; compare E with F and H before returning to A.

| Cell | Training | Inference | Budgeted PPL | Unconstrained PPL | Budgeted repeats | Unconstrained repeats |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| A | Ordinary | One pass | 44.37 | 44.37 | 0% | 0% |
| B | Ordinary | Two passes | 155.41 | 155.41 | 100% | 100% |
| C | Fixed loop | One pass | 58.88 | 58.88 | 0% | 0% |
| D | Fixed loop | Two passes | 47.79 | 47.79 | 100% | 100% |
| E | Gate | Learned | 47.89 | 44.63 | 52.52% | 0% |
| F | Gate | Force one pass | 45.85 | 44.63 | 0% | 0% |
| G | Gate | Force two passes | 51.52 | 66.46 | 100% | 100% |
| H | Gate | Random mean | 49.56 | 44.63 | 53.50% | 0% |

*Table note: A/B, C/D and E/F/G/H share checkpoints within each experiment. Fixed controls reproduced exactly; gated weights differ. H averages three draws. Rate differences use unrounded values.*

Since every test score was below threshold, E produced F’s all-skip predictions. Independently, zero validation repeats set H’s probability to zero, so all three masks also skipped. Their common PPL was 44.63, but H consequently provides no evidence about selection quality.

Forced repetition gave 66.46. Unconstrained E improved over budgeted E by 6.82% but remained 0.58% worse than ordinary fine-tuning at 44.37. F’s change from 45.85 to 44.63 also shows that training altered the backbone under identical single-pass inference.

## Computation and prediction

For repeat fraction $f$, the selected layer visits per input average $6+2f$, giving $6+2(0.525229)\approx7.05$ for budgeted E. Its throughput was nevertheless lower than A’s by 27.1% and 22.1% across two executions, averaging 24.6%, or about 25% fewer input tokens per second. The same-seed rerun checked reproducibility without adding a training seed.

Packed inference gathers and scatters selected states separately for each sequence, whose overhead may explain the slowdown; no component profiling tested this explanation. Training instead computes dense candidates even for skipped positions. In the original execution, gated training took 98.08 seconds versus 84.13 for ordinary fine-tuning.

**Timing note:** the throughput benchmark used two device-resident 256-token sequences on one T4, ten warm-ups and 30 synchronised measurements, including routing but excluding loss calculation and loading. It measured full-sequence forwards, not cached generation; training times excluded setup, validation, calibration and checkpoint writes.

For `The editor near the reporters`, the budgeted gate repeated positions 2–5 and skipped `The`, giving a probability ratio of 1.76. Unconstrained inference skipped all five and gave 7.05, slightly above A’s 6.94. These were probability comparisons without generated text, and A’s better corpus PPL shows why one prefix cannot rank the systems.

Ordinary fine-tuning is supported for this pretrained model, one training seed and 500 updates, with the test split revisited for the follow-up. Since pretraining already supported prediction through six layers, suppressing a disruptive second visit may have been easier than exploiting it; this is a hypothesis, and other recursive training schemes have been studied from scratch [3]. If the backbone and this unconstrained binary gate were trained jointly from random initialisation with the same two-pass limit, would skipping persist, and if repetition emerged, would it improve predictions over a comparable single-pass model also trained from scratch?

## References

[1] Stella Biderman et al. (2023). [Pythia: A Suite for Analyzing Large Language Models Across Training and Scaling.](https://arxiv.org/abs/2304.01373)

[2] Yeskendir Koishekenov, Aldo Lipani and Nicola Cancedda (2025). [Encode, Think, Decode: Scaling test-time reasoning with recursive latent thoughts.](https://arxiv.org/html/2510.07358v1)

[3] Sangmin Bae et al. (2025). [Mixture-of-Recursions: Learning Dynamic Recursive Depths for Adaptive Token-Level Computation.](https://arxiv.org/html/2507.10524v3)

[4] Stephen Merity, Caiming Xiong, James Bradbury and Richard Socher (2016). [Pointer Sentinel Mixture Models.](https://arxiv.org/abs/1609.07843)

[5] Hugging Face. [Perplexity of fixed-length models.](https://huggingface.co/docs/transformers/en/perplexity)

[6] Yoshua Bengio, Nicholas Léonard and Aaron Courville (2013). [Estimating or Propagating Gradients Through Stochastic Neurons for Conditional Computation.](https://arxiv.org/abs/1308.3432)

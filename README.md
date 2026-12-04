# SplitMuon optimizer

SplitMuon is a memory-efficient, experimental orthogonalized matrix optimizer
for deep neural networks that extends Muon and NorMuon with two-sided factored
split-whitening. Before and after orthogonalizing each hidden weight update via
5-step Polar Express iterations, SplitMuon preconditions both the row and column
axes using lightweight 1-D factored second moments with per-axis RMS flooring,
then applies larger-axis neuron normalization, smooth cautious gradient alignment,
and µP aspect-ratio RMS scaling—while routing embeddings, lm_head, and 1-D parameters
to AdamW. It keeps persistent optimizer state within < 0.15% of Muon (roughly half of AdamW)
and matches Muon's peak scratch memory and matrix-multiply FLOPs, while delivering stronger
convergence on small Transformer language modelling benchmarks.

>[!NOTE]
>For best results, please use **SplitMuon-P**. This is an even more stable variant that requires less hyperparameter tuning.

![SplitMuon card](algorithm_card.png)

SplitMuon was discovered through evolutionary algorithm search with GLM 5.3 Flash
as the proposer mechanism, and refined with Gemini 4 Neon.

A further refined version, SplitMuon-L, adds a proportional drift homeostat. Experimentally, it
shows stronger performance than SplitMuon.

![SplitMuon-L card](algorithm_card_2.png)


## Citation
If you use SplitMuon in your work, please cite:

```bibtex
@software{lam2026splitmuon,
  author = {Lam, Hilbert},
  title  = {SplitMuon},
  year   = {2026},
  url    = {https://github.com/Chokyotager/SplitMuon}
}
```

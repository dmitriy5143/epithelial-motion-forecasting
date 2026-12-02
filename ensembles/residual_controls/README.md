# Empirical displacement controls

Each archive holds one float32 array named `residuals` with two columns, x and y. Each row is an observed hourly displacement minus the corresponding forecast for a training-film origin evaluated by a fit excluding that film. The three ordered pools are specific to their training initializations. Values use native MDCK edge movie pixels. [File checksums](SHA256SUMS)

For a test origin the sampler draws 64 rows with replacement and adds each residual to its issued starting forecast. The isotropic control reuses those 64 draws, rotates each residual to an independent uniform direction and preserves its length. Both controls use the same test movie, endpoint and starting prediction as the learned generators. The deterministic seed combines the origin ID, training seed and draw offset. Pool row order is preserved because the sampler uses integer indices.

[Generator scoring code](../../publication/support_data/generator_comparison.py) regenerates all 54 control banks (two controls for each of 27 movie, fit and draw combinations). For every bank it recomputes the squared distance to the hindsight-nearest member and the fair energy score from the full set of 64 members. The bank-level results and equal-recording summaries are included in [S1 Data](../../publication/S1_Data.zip).

# The Physics of Potential: Graph Learning for NFL Career Longevity

**Project:** NFL Big Data Bowl 2027  
**Description:** A physics-informed graph learning framework using NFL Combine biomechanics to investigate player career longevity.

**Manuscript status:** Complete first research draft; numerical results are transcribed from the Phase 5 output supplied for this write-up. Confirm figure files and implementation-specific definitions before submission.

## Abstract

Predicting professional longevity from pre-draft athletic measurements is difficult because career outcomes reflect more than isolated physical test scores. This study investigates whether biomechanical descriptors derived from NFL Combine tracking data, together with temporal graph representations of movement, provide useful information about players’ subsequent career longevity. The target is `career_games_active`, modeled as a player-level regression outcome.

The pipeline transforms 463,189 tracking frames from 510 players into attempt-level and player-by-drill physics-informed descriptors. Candidate variables summarize movement intensity, acceleration, displacement, distance, temporal variability, and movement efficiency. A stability-oriented feature-selection procedure combines mutual-information screening, bootstrap selection frequency, and normalized mutual-information redundancy checks. Tracking sequences are also represented as temporal graphs whose nodes encode frame-level movement states and whose edges connect consecutive frames within an attempt.

Three model families are compared: a physics-feature multilayer perceptron (Physics MLP), a GraphSAGE model operating on temporal tracking graphs, and a hybrid architecture that fuses physics and graph embeddings. Evaluation uses five-fold random, player-grouped, and primary-team-grouped protocols. The final ablation study shows that no architecture dominates across all protocols. Physics MLP obtains the lowest mean fold MAE under random and team-grouped validation, while the hybrid obtains the lowest mean fold MAE under player-grouped validation. However, paired bootstrap confidence intervals for hybrid-versus-baseline MAE differences cross zero in every comparison, so the experiments do not establish a statistically reliable hybrid advantage. The findings support the usefulness of biomechanical representation as an exploratory signal while emphasizing the limits of prediction from a small player cohort and the need for broader validation.

## 1. Introduction

Athletic evaluation often compresses complex movement into a small set of standardized measurements. Combine results provide valuable information about speed, strength, and agility, but isolated scores may not fully describe how an athlete accelerates, decelerates, changes direction, or sustains movement across a drill. Tracking data offers a more detailed view: instead of recording only a final time or distance, it captures a sequence of movement states.

The central premise of this study is that career longevity may be associated with aspects of movement behavior that are not completely represented by conventional summary scores. Examples include speed variability, acceleration patterns, total path distance, net displacement, and the consistency of movement through a drill. These quantities are not direct measures of injury risk, durability, or future success. They are biomechanical descriptors that can be investigated for statistical association with a career outcome.

This work therefore asks: **Can physics-informed features and temporal graph representations of NFL Combine tracking data provide useful information about player career longevity, and does combining the two representations improve generalization?**

The study makes four contributions. First, it develops an attempt-level and player-by-drill feature pipeline from frame-level tracking measurements. Second, it applies stability- and redundancy-aware feature selection to reduce a high-dimensional candidate space. Third, it represents each tracking attempt as a temporal graph and compares graph-only, physics-only, and hybrid learning. Fourth, it evaluates the models under multiple validation protocols and reports out-of-fold uncertainty and paired comparisons rather than relying only on a single aggregate score.

## 2. Problem Formulation

Let player i have a set of tracking attempts A_i. Each attempt is a time-ordered sequence of observations containing position and movement measurements. The feature-engineering stage maps these sequences to a player-level vector x_i of physics-informed descriptors. The graph stage maps the same player’s tracking sequences to a graph collection G_i.

The prediction target is the dataset-provided `career_games_active` value, denoted y_i. The task is player-level regression:

    y_i = f(x_i, G_i) + ε_i

Three model families instantiate f: a physics-only model f_P(x_i), a graph-only model f_G(G_i), and a hybrid model f_H(x_i, G_i). The purpose of the comparison is not to claim that career longevity is determined by combine biomechanics. Rather, it is to assess whether the available pre-draft movement data contains measurable signal associated with the observed career outcome.

The unit of analysis is the player, not the tracking frame. Frames from one player are repeated measurements used to construct that player’s representation; they are not independent labeled observations.

## 3. Dataset and Preprocessing

The project uses the NFL Big Data Bowl 2027 dataset. The relevant sources include `combine_tracking.csv`, `combine_results.csv`, `players.csv`, `player_career_successes.csv`, `player_play.csv`, and supporting game and tracking tables. The Combine tracking table contains 463,189 rows and 14 columns, representing 510 unique players. The career outcome table provides 510 player-level target observations. Of these, 422 have a positive `career_games_active` value and 88 have a value of zero.

The feature and target tables were aligned by player identifier (`nfl_id`) using one-to-one validation. The resulting modeling cohort contains 510 matched players. This alignment is important because tracking data are recorded at the frame or attempt level, whereas the career target is defined at the player level.

The project also examined player-team associations in `player_play.csv`. Some players are associated with more than one team; 79 players had multiple team associations in the project audit. For team-grouped validation, a primary or most-frequent team assignment was used. This provides a team-aware split but does not guarantee that every historical team affiliation of a player is held out together. Thirteen players had unknown team assignments in the audit.

[INSERT dataset_overview.png HERE]

The dataset overview figure should show the frame count and player-level cohort sizes. It must make clear that the 463,189 tracking frames are not 463,189 independent career observations.

## 4. Physics-Informed Feature Engineering

The feature-engineering pipeline converts frame-level movement sequences into attempt-level descriptors and then aggregates those descriptors across a player’s drills. The design emphasizes interpretable summaries of movement rather than treating each frame as an independent sample.

The attempt-level feature family includes measures of movement intensity and dynamics, such as speed and acceleration summaries; distance and displacement; changes in speed; acceleration range and variability; attempt duration; path efficiency; speed utilization; and relative speed loss. These descriptors capture different aspects of a movement sequence. For example, total distance summarizes the length of the observed path, whereas net displacement captures the straight-line change between the initial and final positions. Their relationship can therefore provide information about path efficiency.

Attempt-level measurements are subsequently aggregated by player and drill. Aggregations include summary statistics and extrema, producing a wide player-level feature matrix. Drill identifiers were normalized and mapped to avoid collisions between distinct drill labels. The pipeline retained intermediate Parquet artifacts for attempt-level features, player-by-drill features, the final combine physics matrix, and drill identifier mapping.

The engineering stage produced a 510-row player-level matrix with 3,792 columns including metadata and candidate feature columns. A separate candidate screening and selection stage reduced the feature space for model training. Feature names preserve drill context, allowing the resulting variables to be traced back to the movement task from which they were derived.

[INSERT physics_feature_engineering.png HERE]

The figure should depict the transformation from raw tracking signals to kinematic, movement, and temporal descriptors, followed by player-by-drill aggregation. It is a conceptual workflow diagram, not a plot of observed player trajectories.

An important semantic limitation concerns extrema named with a `best` suffix. In the initial aggregation pipeline, maximum aggregation was applied broadly. For variables where lower values are preferable, a maximum is not necessarily the best attempt. Such names should be interpreted as aggregation labels rather than universally meaningful performance optima unless the directionality is verified.

## 5. Feature Selection and Stability

The initial feature space is substantially wider than the number of player-level observations. Feature selection was therefore used to reduce dimensionality and favor variables with repeatable target association while limiting redundancy.

The selection strategy uses mutual-information screening to identify candidate features with nonlinear association to the target. Bootstrap resampling is used to assess how consistently candidate features are selected. Normalized mutual information (NMI) is used to quantify redundancy between candidate features, with a high-redundancy threshold used to avoid retaining near-duplicate information. The earlier Phase 3B selection audit evaluated 250 candidate features, identified 35 stable candidates, and retained 31 selected features under its configured stability and redundancy criteria.

For the final Phase 5 evaluation, feature selection was performed within each outer training fold rather than once on the complete labeled dataset. This fold-local procedure is essential: the outer test fold must not influence which features are selected for the model evaluated on that fold. The selected feature set can therefore vary across folds.

[INSERT feature_selection_stability.png HERE]

The feature-selection stability plot should be generated from the Phase 3 bootstrap-selection output. If it displays the earlier global Phase 3B selection, label it as a descriptive selection audit and do not present it as the fold-local Phase 5 selection result. The fold-specific selections are recorded separately in `phase5_fold_feature_selections.csv`.

Feature selection remains limited by the small number of player-level observations. Mutual information estimates can vary with sample size and discretization, and selection frequency is evidence of stability under the chosen resampling procedure—not proof that a feature is causal or universally important.

## 6. Temporal Graph Construction

Each tracking attempt is represented as a temporal graph. Nodes correspond to observed tracking frames, and edges connect consecutive frames within the same attempt. The construction uses bidirectional edges so that message passing can incorporate information from adjacent observations in either direction. No edges are created between unrelated attempts.

Each node contains 12 tracking-derived channels: x position, y position, speed, acceleration, displacement, relative time, dx/dt, dy/dt, ds/dt, da/dt, heading cosine, and heading sine. These channels represent the observed movement state and selected temporal changes. The graph representation used in the project contains 463,189 nodes and 913,776 directed edges.

GraphSAGE performs neighborhood message passing over the temporal structure. Node embeddings are then summarized using mean and max pooling to obtain a fixed-size graph representation. The graph-only model uses this representation for regression. The hybrid model combines the graph embedding with an embedding of the selected player-level physics features.

[INSERT temporal_graph_architecture.png HERE]

The graph diagram is schematic. It should show a sequence of frame nodes connected only to their temporal neighbors within an attempt, and should explicitly indicate that separate attempts are not connected.

The graph is a representation of observed tracking order, not a learned causal network. Its edges encode temporal adjacency and should not be interpreted as evidence of physical influence between frames.

## 7. Model Architectures

Three model families are compared under the final ablation design.

**Physics MLP.** The physics-only model receives the selected player-level biomechanical feature vector. A multilayer perceptron learns nonlinear combinations of these descriptors and maps the resulting representation to a scalar career-games prediction.

**GraphSAGE.** The graph-only model receives the temporal tracking graph. Neighborhood aggregation produces node embeddings, and mean/max graph pooling produces a player-level representation. A regression head maps this representation to the target.

**Hybrid Physics GNN.** The hybrid model has two branches. The physics branch embeds the selected player-level descriptors. The graph branch applies GraphSAGE to the temporal graph and pools the node embeddings. The two representations are concatenated and passed through a fusion/regression head.

[INSERT hybrid_physics_gnn_architecture.png HERE]

The architecture figure should distinguish the two input modalities and show that fusion occurs after the physics and graph branches have generated their embeddings. The diagram is an explanatory schematic of the implemented design, not a model-performance visualization.

The model comparison is intentionally structured as an ablation: Physics MLP tests the value of engineered player-level descriptors, GraphSAGE tests the graph representation, and Hybrid Physics GNN tests whether combining both modalities improves the result.

## 8. Experimental Design and Validation

The final Phase 5 benchmark compares all three model families under three five-fold validation protocols: Random KFold, Player GroupKFold, and Team GroupKFold. Model performance is summarized using mean absolute error (MAE), root mean squared error (RMSE), and coefficient of determination (R²). Lower MAE and RMSE are better; higher R² is better.

Preprocessing and feature selection are fitted within the outer training data. The outer test fold is reserved for evaluation. Training uses an internal validation split for early stopping. The project uses fold-specific model checkpoints and records fold-level results, selected features, out-of-fold predictions, and MLflow run metadata.

Because the target table contains one row per player, Player GroupKFold does not create a different repeated-player separation problem from ordinary row-level KFold in this dataset: each player is already represented once. It is retained as a clearly named player-level protocol, but should not be described as a test of generalization to unseen repeated observations of the same player.

Team GroupKFold uses a primary-team assignment. It is therefore team-aware, but it is not a strict historical-franchise isolation test for players who appeared for multiple teams. This limitation is important when interpreting its results.

[INSERT uncertainty_Random_KFold.png HERE]

[INSERT uncertainty_Player_GroupKFold.png HERE]

[INSERT uncertainty_Team_GroupKFold.png HERE]

The uncertainty figures should be discussed as out-of-fold bootstrap intervals over player-level predictions. They complement, rather than replace, fold-level variation. The random, player, and team protocols should not be treated as interchangeable estimates of one identical deployment scenario.

## 9. Results: Final Ablation Benchmark

Table 1 reports the final Phase 5 mean fold metrics. The results do not identify one universally superior architecture.

| Validation protocol | Model | MAE (mean ± SD) | RMSE (mean ± SD) | R² (mean ± SD) |
|---|---|---:|---:|---:|
| Player GroupKFold | Hybrid Physics GNN | 12.2425 ± 0.6579 | 15.4342 ± 0.5848 | 0.0930 ± 0.0892 |
| Player GroupKFold | GraphSAGE | 12.3717 ± 0.6059 | 15.1221 ± 0.3294 | 0.1309 ± 0.0429 |
| Player GroupKFold | Physics MLP | 12.5715 ± 0.4072 | 15.4082 ± 0.6195 | 0.0962 ± 0.0831 |
| Random KFold | Physics MLP | 11.9338 ± 0.4857 | 14.9535 ± 0.7958 | 0.1481 ± 0.0774 |
| Random KFold | GraphSAGE | 12.0460 ± 0.6290 | 14.7533 ± 0.5024 | 0.1708 ± 0.0568 |
| Random KFold | Hybrid Physics GNN | 12.2552 ± 0.7567 | 15.6116 ± 0.9898 | 0.0654 ± 0.1599 |
| Team GroupKFold | Physics MLP | 12.2483 ± 1.3112 | 15.3398 ± 1.1720 | 0.0967 ± 0.1270 |
| Team GroupKFold | GraphSAGE | 12.3568 ± 0.7115 | 14.9636 ± 0.8698 | 0.1449 ± 0.0347 |
| Team GroupKFold | Hybrid Physics GNN | 12.7732 ± 0.4488 | 15.6964 ± 0.8544 | 0.0586 ± 0.0434 |

Under Random KFold, Physics MLP has the lowest mean fold MAE (11.9338), while GraphSAGE has the lowest mean fold RMSE (14.7533) and highest mean fold R² (0.1708). Under Player GroupKFold, Hybrid Physics GNN has the lowest mean fold MAE (12.2425), but GraphSAGE has lower mean fold RMSE and higher mean fold R². Under Team GroupKFold, Physics MLP has the lowest mean fold MAE (12.2483), while GraphSAGE has the best mean fold RMSE and R².

[INSERT ablation_Random_KFold.png HERE]

[INSERT ablation_Player_GroupKFold.png HERE]

[INSERT ablation_Team_GroupKFold.png HERE]

The figures should present the same metric definitions and model ordering across protocols. The results indicate trade-offs between error metrics and validation design rather than a consistent advantage for the most complex architecture.

## 10. Out-of-Fold Uncertainty and Paired Comparisons

The out-of-fold (OOF) bootstrap analysis evaluates uncertainty by resampling player-level prediction records. The reported OOF metrics and 95% bootstrap intervals are:

| Protocol | Model | OOF MAE | 95% MAE CI | OOF RMSE | 95% RMSE CI | OOF R² | 95% R² CI |
|---|---|---:|---:|---:|---:|---:|---:|
| Random | Physics MLP | 11.9338 | [11.1492, 12.6932] | 14.9704 | [14.0740, 15.8283] | 0.1533 | [0.0679, 0.2274] |
| Random | GraphSAGE | 12.0460 | [11.3157, 12.8727] | 14.7601 | [13.9780, 15.5584] | 0.1769 | [0.1115, 0.2370] |
| Random | Hybrid Physics GNN | 12.2552 | [11.4399, 13.1464] | 15.6367 | [14.6319, 16.6279] | 0.0762 | [-0.0303, 0.1700] |
| Player | Physics MLP | 12.5715 | [11.7767, 13.3799] | 15.4181 | [14.5640, 16.2709] | 0.1019 | [0.0244, 0.1753] |
| Player | GraphSAGE | 12.3717 | [11.6512, 13.0787] | 15.1250 | [14.3447, 15.8718] | 0.1357 | [0.0660, 0.1979] |
| Player | Hybrid Physics GNN | 12.2425 | [11.4392, 13.0635] | 15.4430 | [14.4782, 16.3800] | 0.0990 | [-0.0121, 0.1946] |
| Team | Physics MLP | 12.2877 | [11.5001, 13.0797] | 15.4122 | [14.5285, 16.2991] | 0.1026 | [0.0063, 0.1865] |
| Team | GraphSAGE | 12.3576 | [11.6539, 13.0770] | 14.9881 | [14.2247, 15.7344] | 0.1513 | [0.0854, 0.2101] |
| Team | Hybrid Physics GNN | 12.7817 | [11.9787, 13.5865] | 15.7299 | [14.7692, 16.6723] | 0.0652 | [-0.0462, 0.1600] |

Paired bootstrap comparisons directly examine the player-level MAE difference between the hybrid and each baseline. The difference is defined as hybrid MAE minus baseline MAE, so a negative value favors the hybrid.

| Protocol | Comparison | Mean MAE difference | 95% CI | Bootstrap probability hybrid better |
|---|---|---:|---:|---:|
| Random | Hybrid − Physics MLP | 0.3213 | [-0.1177, 0.7605] | 0.0765 |
| Random | Hybrid − GraphSAGE | 0.2091 | [-0.4459, 0.8684] | 0.2725 |
| Player | Hybrid − Physics MLP | -0.3290 | [-0.8467, 0.1936] | 0.8860 |
| Player | Hybrid − GraphSAGE | -0.1293 | [-0.7654, 0.5186] | 0.6475 |
| Team | Hybrid − Physics MLP | 0.4940 | [-0.0676, 1.0046] | 0.0380 |
| Team | Hybrid − GraphSAGE | 0.4241 | [-0.2052, 1.0473] | 0.0910 |

Every paired confidence interval includes zero. Thus, although the hybrid has a lower observed MAE than both baselines in the player-grouped protocol, the paired bootstrap does not establish a reliable advantage. The evidence is also unfavorable to the hybrid under random and team-grouped validation. The appropriate conclusion is that the hybrid’s benefit is protocol-dependent and uncertain, not that fusion is demonstrably superior.

## 11. Interpretability Analysis

Interpretability was examined through physics-feature permutation, tracking-channel permutation, and temporal-edge ablation. These analyses are intended to characterize model sensitivity, not to establish causal mechanisms.

The highest reported physics-feature permutation scores included speed variability in the offensive-line five-yard wave drill (importance 1.9306), total distance in a defensive-back back-pedal and 90-degree break drill (0.5096), net displacement in a defensive-back transition drill (0.3520), initial forty-yard dash speed (0.2644), and frame count in a defensive-line front-start drill (0.2545). Mean forty-yard dash speed and acceleration variability also appeared among the higher-ranked variables.

The ranking suggests that movement variability, drill-specific distance and displacement, and sprint speed contain useful model information. However, the number of folds contributing to each feature estimate is uneven. Some of the highest-ranked entries have only one contributing fold, and their reported standard deviation is unavailable. These entries should be treated as exploratory signals rather than stable, globally ranked explanations.

Among tracking channels, heading cosine (mean importance 0.0842) and relative time (0.0832) were among the strongest reported channels, followed by acceleration change (`da_dt`, 0.0467) and heading sine (0.0259). Channel permutation can disrupt the joint temporal structure of the inputs, so the resulting importance measures model sensitivity under a perturbation, not an isolated physical effect.

The temporal-edge ablation reported an importance value of 0.0408 with a standard deviation of 0.1732 across five folds. The small mean relative to its variability suggests that the measured contribution of temporal edges was inconsistent across folds. The exact interpretation of this value should follow the ablation metric definition in the experiment code/report.

[INSERT interpretability_physics_feature_permutation.png HERE]

[INSERT interpretability_tracking_channel_permutation.png HERE]

[INSERT interpretability_temporal_edge_ablation.png HERE]

Taken together, the interpretability analyses identify plausible movement descriptors for further investigation, but they do not show that any one drill variable causes longer careers. The small cohort, correlated features, and uneven fold support limit the strength of feature-level conclusions.

## 12. Discussion

The final experiments provide three main observations.

First, player-level biomechanical features provide a useful but limited representation of career longevity. The Physics MLP is competitive and achieves the lowest mean fold MAE under two of the three protocols. This is an important result: a carefully engineered tabular representation can be competitive with substantially more complex graph learning.

Second, temporal graph learning captures a different representation of movement, but its benefits are metric- and protocol-dependent. GraphSAGE produces the strongest mean fold R² under random and team-grouped validation and the lowest mean fold RMSE under all three protocols. This suggests that the graph representation may capture information useful for explaining variance, even when it does not minimize absolute error.

Third, combining the modalities does not produce a consistent improvement. The hybrid has the lowest mean fold MAE only under player-grouped validation. Its R² is not the best in any of the three Phase 5 protocols, and the paired bootstrap intervals do not establish a reliable MAE improvement. The hybrid should therefore be understood as a tested fusion strategy, not the winning architecture.

These results also highlight why validation protocol matters. Random KFold estimates performance under a random player-level partition. Player GroupKFold is effectively a player-level partition because each player contributes one target row. Team GroupKFold probes generalization across primary-team assignments, but does not fully isolate all historical team affiliations. The protocols answer related but distinct questions and should be reported separately.

The project’s main contribution is consequently methodological: it demonstrates a reproducible way to transform tracking sequences into interpretable biomechanical summaries and temporal graphs, then compare those representations under fold-local selection and multiple validation schemes. The empirical findings are appropriately modest. They motivate further research with larger cohorts, more seasons, richer covariates, and stricter external validation.

## 13. Limitations

Several limitations constrain the conclusions.

**Small player-level sample.** Although the tracking table contains hundreds of thousands of frames, the supervised cohort contains only 510 player-level outcomes. The effective sample size for career prediction is therefore 510, not the number of tracking frames. This limits model complexity, statistical power, and the stability of feature rankings.

**Limited target scope.** `career_games_active` is one measure of career participation. It does not fully represent player quality, availability, performance, role, or career value. The observed target may also reflect opportunities and contextual factors not represented by Combine tracking.

**Confounding and omitted variables.** Draft position, position, age, injuries, team context, coaching, roster competition, and opportunity may influence career outcomes. The biomechanical descriptors should not be interpreted as causal determinants.

**Team assignment.** The team-grouped protocol uses a primary-team assignment despite multi-team histories for some players. It is therefore not a strict holdout of every team associated with each player.

**Feature-selection uncertainty.** Fold-local selection reduces leakage from global target-informed feature selection, but selection remains sensitive to the small cohort and the chosen MI, bootstrap, and NMI settings. The earlier global Phase 3 selection should not be used as an unbiased outer-fold evaluation.

**Interpretability stability.** Some physics-feature permutation results are supported by only one fold. These should be presented as exploratory. Permutation importance can also be affected by correlated predictors and by the disruption introduced by the permutation procedure.

**Architecture and compute constraints.** The graph models are trained on CPU and use a custom temporal graph implementation. The experiments establish a practical comparison under the available compute budget, not an exhaustive search over all graph architectures or hyperparameters.

**No causal inference.** The analysis is predictive and descriptive. It does not establish that a measured movement pattern causes a longer or shorter NFL career.

## 14. Conclusion

This study investigated whether physics-informed biomechanical descriptors and temporal graph representations of NFL Combine tracking data contain useful information about career longevity. A pipeline transformed 463,189 tracking frames from 510 players into attempt-level and player-level features, applied fold-local feature selection, constructed temporal graphs, and compared Physics MLP, GraphSAGE, and Hybrid Physics GNN models under three five-fold validation protocols.

The results show that no architecture dominates all validation settings. Physics MLP achieves the lowest mean fold MAE under random and team-grouped validation, while the hybrid achieves the lowest mean fold MAE under player-grouped validation. GraphSAGE produces the strongest mean fold R² under random and team-grouped validation and the lowest mean fold RMSE across all three protocols. Paired bootstrap intervals do not establish a statistically reliable hybrid advantage.

The findings support further investigation of movement variability, drill-specific distance and displacement, sprint speed, and temporal movement representations as sources of information about career outcomes. At the same time, the modest predictive performance and small player-level sample reinforce the need for cautious interpretation. The value of this work lies not in claiming that a graph model solves career prediction, but in presenting an interpretable, physics-informed framework for studying how athletic movement data relates to professional longevity.

## Reproducibility and Artifact Availability

The project artifacts are organized under `/kaggle/working/`. The feature pipeline stores attempt-level, player-by-drill, and player-level Parquet outputs. Phase 3 stores feature-selection and stability artifacts. Phase 4 and Phase 4B store classical and deep-learning benchmark outputs. Phase 5 stores the final ablation benchmark, fold results, fold-specific feature selections, OOF predictions, bootstrap confidence intervals, paired comparisons, interpretability results, MLflow run exports, model checkpoints, and figures.

Key Phase 5 artifacts include:

- `phase5_ablation_benchmark.csv`
- `phase5_fold_results.csv`
- `phase5_fold_feature_selections.csv`
- `phase5_oof_predictions.csv`
- `phase5_oof_bootstrap_confidence_intervals.csv`
- `phase5_paired_bootstrap_comparisons.csv`
- `phase5_interpretability_fold_results.csv`
- `phase5_interpretability_summary.csv`
- `phase5_mlflow_runs.csv`
- `PHASE5_RESEARCH_REPORT.md`

The figure directory is `/kaggle/working/phase5/figures/`. The complete project and figure-only ZIP exports are separate archives. Exact software versions, random seeds, fold assignments, and full model configuration should be retained in the final notebook and run logs so that the manuscript can be reproduced.

## References

1. NFL Big Data Bowl 2027. Competition dataset and accompanying data dictionary/documentation. Kaggle.
2. Hamilton, W. L., Ying, R., & Leskovec, J. (2017). Inductive Representation Learning on Large Graphs. Advances in Neural Information Processing Systems.
3. Cover, T. M., & Thomas, J. A. (2006). Elements of Information Theory (2nd ed.). Wiley.
4. Kuhn, M., & Johnson, K. (2013). Applied Predictive Modeling. Springer.
5. The final bibliography should be extended with the exact references used to define the kinematic variables, bootstrap procedures, normalized mutual information estimator, and graph-learning implementation. Do not cite a source unless its bibliographic details have been verified.


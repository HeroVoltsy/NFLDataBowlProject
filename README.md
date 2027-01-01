# The Physics of Potential: Graph Learning for NFL Career Longevity

> A physics-informed graph learning framework using NFL Combine biomechanics to investigate player career longevity.

## 1. Project Overview

**The Physics of Potential** investigates whether biomechanical characteristics measured during NFL Combine drills contain meaningful information about professional football career longevity.

Traditional player evaluation often emphasizes aggregate athletic measurements such as sprint times, jump distances, and other Combine results. However, these measurements may not fully capture how an athlete moves, accelerates, decelerates, changes direction, or maintains movement efficiency throughout a drill.

This project takes a different approach: instead of relying exclusively on conventional athletic measurements, it transforms player tracking sequences into physics-informed representations and temporal graphs.

The framework combines:

- **Physics-informed feature engineering** to extract interpretable movement characteristics from tracking data.
- **Feature selection and stability analysis** to identify informative and reproducible biomechanical features.
- **Temporal graph learning** to represent movement as interconnected sequences of tracking frames.
- **Deep learning architectures** to investigate relationships between biomechanical representations and career longevity.
- **Rigorous validation and interpretability analysis** to evaluate model behavior and assess the reliability of observed patterns.

The objective is not simply to maximize predictive performance. It is to investigate whether movement dynamics provide useful information about player career longevity and whether graph-based representations offer advantages over conventional feature-based approaches.

---

## 2. Research Objectives

The project addresses the following research questions:

1. Can physics-informed biomechanical features extracted from NFL Combine tracking data provide information about professional career longevity?
2. Which movement characteristics exhibit the strongest associations with career longevity?
3. Can temporal graph representations capture useful movement patterns that conventional tabular representations may overlook?
4. How do physics-informed MLPs, GraphSAGE, and hybrid graph architectures compare under different validation protocols?
5. How stable are model results across validation folds, and how sensitive are predictions to individual features and temporal graph connections?

### Central hypothesis

Biomechanical movement characteristics may contain information associated with career longevity beyond conventional athletic measurements. Temporal graph learning may provide an alternative representation of these characteristics, although its practical advantages must be established empirically.

---

## 3. Dataset

The project uses the NFL Big Data Bowl 2027 competition dataset.

### Dataset location

Expected Kaggle input directory:

```text
/kaggle/input/competitions/nfl-big-data-bowl-2027/
└── nfl-big-data-bowl-2027/
```

### Primary data sources

| File | Description | Role |
|---|---|---|
| `combine_tracking.csv` | Frame-level Combine tracking measurements | Primary biomechanical data |
| `combine_results.csv` | Combine performance results | Player and drill information |
| `player_career_successes.csv` | Player career outcome information | Target variable |
| `players.csv` | Player metadata | Player identification |
| `player_play.csv` | Player participation and team information | Team assignment and supporting metadata |
| `games.csv` | Game information | Supporting metadata |
| `game_tracking_2023.csv` | NFL game tracking data | Additional dataset context |
| `game_tracking_2024.csv` | NFL game tracking data | Additional dataset context |
| `game_tracking_2025.csv` | NFL game tracking data | Additional dataset context |

### Target variable

The primary target is:

```text
career_games_active
```

This represents the number of games associated with a player's professional career longevity in the supplied competition target data.

The target is modeled as a continuous regression variable.

### Dataset characteristics

The initial dataset audit identified:

| Measurement | Result |
|---|---:|
| Tracking observations | 463,189 |
| Tracking columns | 14 |
| Unique tracked players | 510 |
| Player-level target observations | 510 |
| Players with positive target values | 422 |
| Players with zero target values | 88 |
| Median career games active | 17 |
| Maximum career games active | 51 |

Tracking frames are repeated measurements of players performing drills. They must not be treated as independent player-level target observations.

The experimental pipeline aggregates tracking information at the attempt and player levels before joining the career outcome data.

---

## 4. Methodology

The research pipeline is organized into five major phases.

### Phase 1 — Data inspection and preprocessing

The first phase establishes a consistent player-level analytical dataset.

Key operations include:

- Inspecting dataset schemas and data types.
- Identifying player and drill identifiers.
- Checking missing and invalid tracking measurements.
- Establishing player-to-target correspondence.
- Separating frame-level tracking data from player-level outcomes.
- Preserving the distinction between individual attempts and aggregated player characteristics.

The final modeling dataset contains 510 aligned player observations.

### Phase 2 — Physics-Informed Feature Engineering

This phase transforms raw tracking sequences into biomechanical representations.

Instead of treating tracking coordinates as isolated measurements, the framework derives movement characteristics using changes in position, speed, acceleration, and time.

#### Core movement characteristics

| Feature | Interpretation |
|---|---|
| Speed | Magnitude of player movement velocity |
| Acceleration | Change in movement speed |
| Total distance | Accumulated movement distance |
| Net displacement | Straight-line displacement between positions |
| Speed gain | Change in speed across an attempt |
| Speed loss | Reduction in movement speed |
| Acceleration variability | Variation in acceleration throughout movement |
| Speed variability | Variation in movement speed |
| Path efficiency | Relationship between net displacement and total distance |
| Speed utilization | Relationship between observed speed and the attempt's reference speed |
| Relative speed loss | Speed reduction relative to a reference measurement |
| Attempt duration | Duration of the recorded movement sequence |

The framework also derives temporal and directional characteristics from tracking observations.

#### Feature aggregation

The engineering pipeline operates at multiple levels:

1. **Frame level:** Extract movement information from individual tracking observations.
2. **Attempt level:** Aggregate movement characteristics within each drill attempt.
3. **Player-drill level:** Summarize repeated attempts for each player and drill.
4. **Player level:** Construct a wide biomechanical feature representation for downstream analysis.

#### Phase 2 output

| Artifact | Description |
|---|---|
| `attempt_physics_features.parquet` | Attempt-level biomechanical measurements |
| `player_drill_features.parquet` | Player-by-drill aggregated measurements |
| `combine_physics_features.parquet` | Wide player-level biomechanical feature matrix |
| `drill_identifier_mapping.parquet` | Drill identifier mapping and metadata |

The resulting feature matrix contains 510 players and 3,792 feature columns, excluding player metadata.

---

### Phase 3 — Feature Selection and Stability Analysis

The engineered feature space contains many potentially redundant measurements. Feature selection is therefore used to identify a smaller set of informative biomechanical representations.

The selection process incorporates:

- Mutual information-based relevance assessment.
- Normalized mutual information for redundancy analysis.
- Bootstrap-based feature stability evaluation.
- Redundancy filtering.
- Position coverage analysis.

#### Selection configuration

| Parameter | Value |
|---|---:|
| Original candidates | 250 |
| Stable candidates | 35 |
| Selected features | 31 |
| Bootstrap replicates | 30 |
| Minimum bootstrap frequency | 0.40 |
| Redundancy threshold | 0.85 |

The selected features include movement characteristics from sprinting, positional skill drills, and other Combine activities.

Several forty-yard dash features exhibited particularly strong selection stability.

**Important methodological distinction:** The initial Phase 3 selection was performed using the full target dataset. Phase 5 subsequently introduced fold-local feature selection to reduce target leakage during model evaluation. The Phase 5 nested evaluation should be treated as the more defensible experimental protocol.

---

### Phase 4 — Classical Machine Learning Benchmark

Classical regression models establish a performance baseline against which deep learning architectures can be compared.

The benchmark includes:

- Ridge Regression
- ElasticNet
- Random Forest
- Extra Trees
- Histogram Gradient Boosting
- XGBoost
- LightGBM
- CatBoost

The models are evaluated using multiple validation protocols.

This phase provides a reference for determining whether more complex neural architectures provide meaningful improvements over conventional machine learning methods.

---

### Phase 4B — Deep Learning and Temporal Graph Learning

This phase introduces neural architectures that process biomechanical features and tracking sequences.

#### Physics-based MLP

A multilayer perceptron processes the selected player-level biomechanical features.

It provides a tabular neural baseline for comparison with graph-based approaches.

#### Residual MLP

The residual architecture introduces skip connections to facilitate information flow across network layers.

#### GraphSAGE

GraphSAGE aggregates information from neighboring tracking-frame nodes to construct learned representations of movement sequences.

#### Graph Attention Network (GAT)

GAT introduces attention-based neighborhood aggregation, allowing the network to assign different importance to connected tracking observations.

#### HybridPhysicsGNN

The hybrid architecture combines learned graph representations with engineered physics-informed features.

Its purpose is to investigate whether combining explicit biomechanical summaries with learned temporal representations provides additional predictive information.

### Temporal graph construction

Each player's tracking sequence is represented as a graph.

**Nodes:** Individual tracking frames.

The node representation includes 12 tracking-derived channels:

- X position
- Y position
- Speed
- Acceleration
- Displacement
- Relative time
- X-direction velocity
- Y-direction velocity
- Speed derivative
- Acceleration derivative
- Heading cosine
- Heading sine

**Edges:** Consecutive tracking frames within the same attempt are connected bidirectionally.

This creates temporal relationships between neighboring observations while preserving the structure of individual attempts.

Graph-level representations are obtained using mean and maximum pooling.

The graph dataset contains approximately:

| Component | Count |
|---|---:|
| Tracking-frame nodes | 463,189 |
| Directed temporal edges | 913,776 |
| Physics-informed player features | 32 |
| Player observations | 510 |

The graph models were implemented using custom PyTorch components without requiring PyTorch Geometric.

---

## 5. Experimental Design

The project evaluates models under three validation protocols.

| Protocol | Purpose |
|---|---|
| Random K-Fold | Measures performance under ordinary randomized player-level partitioning |
| Player GroupKFold | Evaluates player-separated folds |
| Team GroupKFold | Investigates generalization across primary-team assignments |

Each protocol uses five folds.

### Leakage prevention

The final Phase 5 evaluation incorporates fold-local processing.

Within each outer fold:

1. The training partition is isolated.
2. Feature selection is performed using training data.
3. Imputation and scaling are fitted on training data.
4. Graph node preprocessing is fitted on training data.
5. Neural models are trained using the outer training partition.
6. Early stopping uses an internal validation subset.
7. The outer validation partition is reserved for evaluation.

The target is standardized using training-fold statistics and predictions are returned to the original target scale for reporting.

### Model optimization

The neural training pipeline uses:

- PyTorch
- AdamW optimization
- Huber loss
- ReduceLROnPlateau learning-rate scheduling
- Gradient clipping
- Early stopping
- Fold-specific checkpoints

### Experiment tracking

MLflow is used to record experimental configurations, metrics, and model runs.

The goal is to preserve experiment reproducibility and facilitate comparison across architectures and validation protocols.

---

## 6. Final Phase 5 Results

Phase 5 evaluates three principal neural architectures using nested feature selection and multiple validation protocols.

The primary metrics are:

- **MAE:** Mean Absolute Error
- **RMSE:** Root Mean Squared Error
- **R²:** Coefficient of Determination

Lower MAE and RMSE indicate smaller prediction errors. Higher R² indicates greater explained variance.

### Final benchmark

| Validation | Model | MAE | RMSE | R² |
|---|---|---:|---:|---:|
| Player GroupKFold | HybridPhysicsGNN | 12.2425 | 15.4342 | 0.0930 |
| Player GroupKFold | GraphSAGE | 12.3717 | 15.1221 | 0.1309 |
| Player GroupKFold | Physics MLP | 12.5715 | 15.4082 | 0.0962 |
| Random K-Fold | Physics MLP | 11.9338 | 14.9535 | 0.1481 |
| Random K-Fold | GraphSAGE | 12.0460 | 14.7533 | 0.1708 |
| Random K-Fold | HybridPhysicsGNN | 12.2552 | 15.6116 | 0.0654 |
| Team GroupKFold | Physics MLP | 12.2483 | 15.3398 | 0.0967 |
| Team GroupKFold | GraphSAGE | 12.3568 | 14.9636 | 0.1449 |
| Team GroupKFold | HybridPhysicsGNN | 12.7732 | 15.6964 | 0.0586 |

### Results interpretation

The results demonstrate that no single architecture consistently dominates across every validation protocol and evaluation metric.

GraphSAGE achieves the strongest R² under Random K-Fold and Team GroupKFold, while Physics MLP achieves the lowest mean MAE under those same protocols.

HybridPhysicsGNN achieves the lowest mean MAE under Player GroupKFold, but does not consistently outperform the other architectures.

These results suggest that graph representations can capture useful movement information, but the added complexity of hybrid graph learning does not automatically translate into better predictive performance.

---

## 7. Uncertainty and Statistical Comparisons

Mean performance alone does not fully characterize model reliability.

The final experiments therefore include out-of-fold predictions, bootstrap confidence intervals, and paired bootstrap comparisons.

### Paired bootstrap comparisons

The paired comparison measures the difference:

```text
HybridPhysicsGNN MAE - Baseline MAE
```

Negative values favor HybridPhysicsGNN, while positive values favor the baseline.

| Protocol | Comparison | Mean MAE Difference | 95% CI |
|---|---|---:|---:|
| Random K-Fold | Hybrid − Physics MLP | 0.3213 | [-0.1177, 0.7605] |
| Random K-Fold | Hybrid − GraphSAGE | 0.2091 | [-0.4459, 0.8684] |
| Player GroupKFold | Hybrid − Physics MLP | -0.3290 | [-0.8467, 0.1936] |
| Player GroupKFold | Hybrid − GraphSAGE | -0.1293 | [-0.7654, 0.5186] |
| Team GroupKFold | Hybrid − Physics MLP | 0.4940 | [-0.0676, 1.0046] |
| Team GroupKFold | Hybrid − GraphSAGE | 0.4241 | [-0.2052, 1.0473] |

All reported paired confidence intervals cross zero.

Consequently, the experiments do not establish a statistically reliable MAE advantage for HybridPhysicsGNN over either baseline.

This distinction is important: differences in observed average performance should not automatically be interpreted as meaningful improvements.

---

## 8. Interpretability Analysis

The project includes three complementary interpretability experiments.

### Physics-feature permutation

Selected biomechanical features are perturbed to investigate how sensitive model performance is to their information.

Some of the features showing notable importance include:

- Speed variability in offensive-line skill drills.
- Total distance in defensive-back movement drills.
- Net displacement in defensive-back transition drills.
- Initial speed during the forty-yard dash.
- Acceleration variability in sprinting.

Some high-ranked features were supported by only one fold. Their rankings should therefore be interpreted as exploratory rather than stable global importance estimates.

### Tracking-channel permutation

The tracking channels are evaluated to investigate the contribution of individual movement representations.

Notable observations include:

| Tracking channel | Importance mean |
|---|---:|
| Heading cosine | 0.0842 |
| Relative time | 0.0832 |
| Acceleration derivative | 0.0467 |
| Heading sine | 0.0259 |

The results suggest that directional and temporal information may contribute to learned graph representations.

### Temporal-edge ablation

Temporal graph connections are removed to evaluate their contribution.

Removing all temporal edges produced a mean performance change of approximately:

```text
0.0408
```

The result was variable across folds, indicating that the measured contribution of temporal connectivity was relatively small and not consistently strong in this experiment.

Permutation importance and ablation measure model sensitivity. They do not establish causal relationships between biomechanics and career longevity.

---

## 9. Key Findings

The experiments support several conclusions.

1. **Biomechanical feature engineering provides a useful analytical representation.** Raw tracking sequences can be transformed into interpretable movement characteristics suitable for player-level analysis.

2. **Feature selection is important.** The high-dimensional engineered feature space benefits from relevance assessment, redundancy analysis, and stability evaluation.

3. **Graph learning is a viable representation strategy.

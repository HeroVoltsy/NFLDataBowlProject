# Phase 5 — Nested Validation, Ablation and Interpretability

## Experimental design

- Target-informed feature selection is recomputed independently inside each outer training fold.
- Imputation, scaling, graph normalization and target normalization are fitted using outer-training observations only.
- Inner validation determines the training duration; the final fold model is refitted on the complete outer-training partition.
- Ablation models use identical outer splits and selected physics features.
- Uncertainty is estimated from player-level out-of-fold predictions.
- Graph interpretation uses held-out Team GroupKFold players.

## Ablation benchmark

| protocol          | model            |   mae_mean |   mae_std |   rmse_mean |   rmse_std |   r2_mean |    r2_std |   best_epoch_mean |   fit_time_mean |
|:------------------|:-----------------|-----------:|----------:|------------:|-----------:|----------:|----------:|------------------:|----------------:|
| Player_GroupKFold | HybridPhysicsGNN |    12.2425 |  0.657887 |     15.4342 |   0.584784 | 0.0929616 | 0.0892179 |               7.4 |        37.7817  |
| Player_GroupKFold | GraphSAGE        |    12.3717 |  0.605883 |     15.1221 |   0.329448 | 0.130921  | 0.0428965 |              31.8 |        92.0482  |
| Player_GroupKFold | Physics_MLP      |    12.5715 |  0.407165 |     15.4082 |   0.619465 | 0.0961843 | 0.0831254 |               9.2 |         3.54022 |
| Random_KFold      | Physics_MLP      |    11.9338 |  0.485732 |     14.9535 |   0.795833 | 0.148075  | 0.077371  |              12   |         3.99355 |
| Random_KFold      | GraphSAGE        |    12.046  |  0.629028 |     14.7533 |   0.502383 | 0.170804  | 0.0567581 |              30.6 |        89.3231  |
| Random_KFold      | HybridPhysicsGNN |    12.2552 |  0.756676 |     15.6116 |   0.989823 | 0.0654182 | 0.15986   |              12.8 |        50.3833  |
| Team_GroupKFold   | Physics_MLP      |    12.2483 |  1.31116  |     15.3398 |   1.17203  | 0.0967445 | 0.126974  |              18.8 |         5.1705  |
| Team_GroupKFold   | GraphSAGE        |    12.3568 |  0.711531 |     14.9636 |   0.869823 | 0.144872  | 0.0347198 |              25.4 |        77.2748  |
| Team_GroupKFold   | HybridPhysicsGNN |    12.7732 |  0.448782 |     15.6964 |   0.85442  | 0.05862   | 0.043401  |               8.6 |        40.4765  |

## OOF bootstrap confidence intervals

| protocol          | model            |   players |   oof_mae |   oof_rmse |    oof_r2 |   mae_ci_low |   mae_ci_high |   rmse_ci_low |   rmse_ci_high |   r2_ci_low |   r2_ci_high |
|:------------------|:-----------------|----------:|----------:|-----------:|----------:|-------------:|--------------:|--------------:|---------------:|------------:|-------------:|
| Random_KFold      | Physics_MLP      |       510 |   11.9338 |    14.9704 | 0.153278  |      11.1492 |       12.6932 |       14.074  |        15.8283 |   0.0679192 |     0.227372 |
| Random_KFold      | GraphSAGE        |       510 |   12.046  |    14.7601 | 0.176899  |      11.3157 |       12.8727 |       13.978  |        15.5584 |   0.111496  |     0.236982 |
| Random_KFold      | HybridPhysicsGNN |       510 |   12.2552 |    15.6367 | 0.0762277 |      11.4399 |       13.1464 |       14.6319 |        16.6279 |  -0.0302588 |     0.170002 |
| Player_GroupKFold | Physics_MLP      |       510 |   12.5715 |    15.4181 | 0.101874  |      11.7767 |       13.3799 |       14.564  |        16.2709 |   0.0243953 |     0.175269 |
| Player_GroupKFold | GraphSAGE        |       510 |   12.3717 |    15.125  | 0.135701  |      11.6512 |       13.0787 |       14.3447 |        15.8718 |   0.0660382 |     0.197872 |
| Player_GroupKFold | HybridPhysicsGNN |       510 |   12.2425 |    15.443  | 0.0989728 |      11.4392 |       13.0635 |       14.4782 |        16.38   |  -0.0121337 |     0.194636 |
| Team_GroupKFold   | Physics_MLP      |       510 |   12.2877 |    15.4122 | 0.102569  |      11.5    |       13.0797 |       14.5285 |        16.2991 |   0.0062828 |     0.186492 |
| Team_GroupKFold   | GraphSAGE        |       510 |   12.3576 |    14.9881 | 0.151279  |      11.6539 |       13.077  |       14.2247 |        15.7344 |   0.0853518 |     0.210079 |
| Team_GroupKFold   | HybridPhysicsGNN |       510 |   12.7817 |    15.7299 | 0.0651895 |      11.9787 |       13.5865 |       14.7692 |        16.6723 |  -0.0461855 |     0.160023 |

## Paired bootstrap comparisons

| protocol          | comparison                         |   mean_mae_difference |     ci_low |   ci_high |   bootstrap_probability_hybrid_better |
|:------------------|:-----------------------------------|----------------------:|-----------:|----------:|--------------------------------------:|
| Random_KFold      | HybridPhysicsGNN_minus_Physics_MLP |              0.321349 | -0.117719  |  0.760484 |                                0.0765 |
| Random_KFold      | HybridPhysicsGNN_minus_GraphSAGE   |              0.209117 | -0.445854  |  0.868447 |                                0.2725 |
| Player_GroupKFold | HybridPhysicsGNN_minus_Physics_MLP |             -0.329009 | -0.846728  |  0.193561 |                                0.886  |
| Player_GroupKFold | HybridPhysicsGNN_minus_GraphSAGE   |             -0.129261 | -0.765424  |  0.518605 |                                0.6475 |
| Team_GroupKFold   | HybridPhysicsGNN_minus_Physics_MLP |              0.494023 | -0.0676345 |  1.00458  |                                0.038  |
| Team_GroupKFold   | HybridPhysicsGNN_minus_GraphSAGE   |              0.424139 | -0.205178  |  1.04732  |                                0.091  |

## Interpretability summary

| interpretation_type          | feature                                                                                     |   importance_mean |   importance_std |   folds |   sample_players_mean |
|:-----------------------------|:--------------------------------------------------------------------------------------------|------------------:|-----------------:|--------:|----------------------:|
| physics_feature_permutation  | speed_variability_best_skill_drills_ol_five_yard_wave_drill_slide_and_shuffle_id_029        |       1.93063     |     nan          |       1 |                    32 |
| physics_feature_permutation  | distance_total_best_skill_drills_db_back_pedal_and_90_degree_break_to_ball_id_003           |       0.50956     |     nan          |       1 |                    32 |
| physics_feature_permutation  | net_displacement_best_skill_drills_db_back_pedal_and_transition_45_degree_reaction_id_004   |       0.352025    |     nan          |       1 |                    32 |
| physics_feature_permutation  | speed_initial_mean_forty_yard_dash_forty_yard_dash_id_001                                   |       0.264363    |     nan          |       1 |                    32 |
| physics_feature_permutation  | frame_count_best_skill_drills_dl_front_start_wave_drill_and_lateral_reaction_id_015         |       0.254548    |     nan          |       1 |                    32 |
| physics_feature_permutation  | speed_mean_mean_forty_yard_dash_forty_yard_dash_id_001                                      |       0.238889    |     nan          |       1 |                    32 |
| physics_feature_permutation  | acceleration_std_mean_forty_yard_dash_forty_yard_dash_id_001                                |       0.233272    |       0.339755   |       4 |                    32 |
| physics_feature_permutation  | acceleration_mean_best_skill_drills_db_back_pedal_and_transition_45_degree_reaction_id_004  |       0.228877    |       0.0180666  |       2 |                    32 |
| physics_feature_permutation  | speed_gain_best_forty_yard_dash_forty_yard_dash_id_001                                      |       0.210859    |       0.158317   |       3 |                    32 |
| physics_feature_permutation  | speed_utilization_consistency_forty_yard_dash_forty_yard_dash_id_001                        |       0.108916    |     nan          |       1 |                    32 |
| physics_feature_permutation  | frame_count_best_skill_drills_db_back_pedal_and_transition_45_degree_reaction_id_004        |       0.0974702   |     nan          |       1 |                    32 |
| tracking_channel_permutation | heading_cos                                                                                 |       0.0841931   |       0.0985742  |       5 |                    32 |
| tracking_channel_permutation | relative_time                                                                               |       0.0832139   |       0.148315   |       5 |                    32 |
| physics_feature_permutation  | distance_total_best_skill_drills_db_back_pedal_and_transition_45_degree_reaction_id_004     |       0.0781473   |       0.0724264  |       3 |                    32 |
| physics_feature_permutation  | speed_gain_mean_forty_yard_dash_forty_yard_dash_id_001                                      |       0.0634293   |     nan          |       1 |                    32 |
| physics_feature_permutation  | acceleration_range_best_skill_drills_db_back_pedal_and_transition_45_degree_reaction_id_004 |       0.0539151   |     nan          |       1 |                    32 |
| physics_feature_permutation  | speed_variability_best_forty_yard_dash_forty_yard_dash_id_001                               |       0.0516108   |       0.252066   |       5 |                    32 |
| tracking_channel_permutation | da_dt                                                                                       |       0.046726    |       0.120851   |       5 |                    32 |
| physics_feature_permutation  | frame_count_mean_skill_drills_db_back_pedal_and_transition_45_degree_reaction_id_004        |       0.0432956   |     nan          |       1 |                    32 |
| temporal_edge_ablation       | remove_all_temporal_edges                                                                   |       0.0408414   |       0.173193   |       5 |                    32 |
| physics_feature_permutation  | path_efficiency_mean_skill_drills_db_back_pedal_and_transition_45_degree_reaction_id_004    |       0.0272366   |     nan          |       1 |                    32 |
| tracking_channel_permutation | heading_sin                                                                                 |       0.0259448   |       0.118388   |       5 |                    32 |
| physics_feature_permutation  | speed_initial_best_forty_yard_dash_forty_yard_dash_id_001                                   |       0.0241902   |       0.0971654  |       4 |                    32 |
| tracking_channel_permutation | ds_dt                                                                                       |       0.0165464   |       0.0423271  |       5 |                    32 |
| tracking_channel_permutation | displacement                                                                                |       0.0126555   |       0.0663845  |       5 |                    32 |
| tracking_channel_permutation | x                                                                                           |       0.0116711   |       0.0470875  |       5 |                    32 |
| tracking_channel_permutation | dy_dt                                                                                       |       0.0108577   |       0.0669984  |       5 |                    32 |
| tracking_channel_permutation | speed                                                                                       |      -0.000219275 |       0.0731826  |       5 |                    32 |
| tracking_channel_permutation | y                                                                                           |      -0.00168805  |       0.168321   |       5 |                    32 |
| physics_feature_permutation  | speed_final_mean_forty_yard_dash_forty_yard_dash_id_001                                     |      -0.00305059  |       0.145655   |       4 |                    32 |
| tracking_channel_permutation | acceleration                                                                                |      -0.00432369  |       0.0920025  |       5 |                    32 |
| physics_feature_permutation  | acceleration_mean_mean_skill_drills_db_back_pedal_and_transition_45_degree_reaction_id_004  |      -0.00832321  |       1.00258    |       3 |                    32 |
| physics_feature_permutation  | distance_total_best_forty_yard_dash_forty_yard_dash_id_001                                  |      -0.00882005  |     nan          |       1 |                    32 |
| physics_feature_permutation  | net_displacement_best_forty_yard_dash_forty_yard_dash_id_001                                |      -0.0151095   |       0.773164   |       3 |                    32 |
| physics_feature_permutation  | acceleration_std_best_forty_yard_dash_forty_yard_dash_id_001                                |      -0.0224525   |       0.102555   |       2 |                    32 |
| tracking_channel_permutation | dx_dt                                                                                       |      -0.0256839   |       0.0804799  |       5 |                    32 |
| physics_feature_permutation  | speed_utilization_mean_skill_drills_dl_front_start_wave_drill_and_lateral_reaction_id_015   |      -0.0498101   |     nan          |       1 |                    32 |
| physics_feature_permutation  | speed_loss_best_skill_drills_db_back_pedal_and_transition_45_degree_reaction_id_004         |      -0.137073    |     nan          |       1 |                    32 |
| physics_feature_permutation  | distance_total_mean_skill_drills_db_back_pedal_and_transition_45_degree_reaction_id_004     |      -0.158682    |       0.20691    |       2 |                    32 |
| physics_feature_permutation  | speed_std_best_forty_yard_dash_forty_yard_dash_id_001                                       |      -0.1668      |     nan          |       1 |                    32 |
| physics_feature_permutation  | acceleration_std_mean_skill_drills_db_back_pedal_and_transition_45_degree_reaction_id_004   |      -0.24576     |     nan          |       1 |                    32 |
| physics_feature_permutation  | acceleration_range_consistency_forty_yard_dash_forty_yard_dash_id_001                       |      -0.2647      |     nan          |       1 |                    32 |
| physics_feature_permutation  | speed_variability_mean_forty_yard_dash_forty_yard_dash_id_001                               |      -0.280058    |     nan          |       1 |                    32 |
| physics_feature_permutation  | speed_final_consistency_forty_yard_dash_forty_yard_dash_id_001                              |      -0.283332    |       0.00765804 |       2 |                    32 |
| physics_feature_permutation  | speed_gain_mean_skill_drills_wr_dagger_route_left_id_050                                    |      -0.291849    |     nan          |       1 |                    32 |
| physics_feature_permutation  | distance_total_best_skill_drills_dl_front_start_wave_drill_and_lateral_reaction_id_015      |      -0.330405    |     nan          |       1 |                    32 |
| physics_feature_permutation  | speed_variability_mean_skill_drills_dl_front_start_wave_drill_and_lateral_reaction_id_015   |      -0.364678    |     nan          |       1 |                    32 |
| physics_feature_permutation  | acceleration_mean_consistency_forty_yard_dash_forty_yard_dash_id_001                        |      -0.729906    |     nan          |       1 |                    32 |

## Limitations

- The target has one observation per player; tracking frames do not constitute independent target observations.
- Team GroupKFold uses each player's most frequently represented team, not every historical team affiliation.
- Bootstrap confidence intervals quantify player-sample uncertainty conditional on the fitted OOF procedure; they do not eliminate all model-selection uncertainty.
- Permutation importance measures predictive sensitivity, not causal effects.
- Graph-channel permutation disrupts temporal structure and should be interpreted as a perturbation test, not a causal attribution.
- Feature selection is repeated within outer folds, but the candidate universe still uses the globally constructed canonical feature definitions and target-independent feature construction.

# Phase 8 ablation study — ton_iot

## Ablation variants

| variant_key             | variant_name             | description                                                                                       |
|:------------------------|:-------------------------|:--------------------------------------------------------------------------------------------------|
| full_proposed           | Full Proposed Method     | Complete FL-aware storage, suitability score, objective terms, and trigger-based reconfiguration. |
| no_federated_popularity | w/o FL Demand Popularity | Uses uniform popularity instead of federated demand/popularity estimates.                         |

## Metric table

### Scenario: fixed

| dataset   | variant_name             | scenario_variable   |   scenario_value |   node_count |   data_generation_rate_mbps |   storage_capacity_mb |   triggered_rounds |   accepted_migrations |   Average Data Access Latency (ms) |   Total Energy Consumption (J) |   Communication/Overhead Cost (KB) |   Data Storage/Retrieval Success Rate (%) |
|:----------|:-------------------------|:--------------------|-----------------:|-------------:|----------------------------:|----------------------:|-------------------:|----------------------:|-----------------------------------:|-------------------------------:|-----------------------------------:|------------------------------------------:|
| ton_iot   | Full Proposed Method     | fixed               |                0 |            8 |                           1 |                   120 |                  0 |                     0 |                            5.08854 |                        1.1589  |                            20758.9 |                                       100 |
| ton_iot   | w/o FL Demand Popularity | fixed               |                0 |            8 |                           1 |                   120 |                  0 |                     0 |                            5.4354  |                        1.31683 |                            23131.2 |                                       100 |


## Degradation against the full proposed method

| variant_key             | variant_name             |   mean_degradation__average_data_access_latency_ms |   max_degradation__average_data_access_latency_ms |   min_degradation__average_data_access_latency_ms |   mean_degradation__total_energy_consumption_joule |   max_degradation__total_energy_consumption_joule |   min_degradation__total_energy_consumption_joule |   mean_degradation__communication_overhead_kb |   max_degradation__communication_overhead_kb |   min_degradation__communication_overhead_kb |   mean_degradation__data_storage_retrieval_success_rate_percent |   max_degradation__data_storage_retrieval_success_rate_percent |   min_degradation__data_storage_retrieval_success_rate_percent |
|:------------------------|:-------------------------|---------------------------------------------------:|--------------------------------------------------:|--------------------------------------------------:|---------------------------------------------------:|--------------------------------------------------:|--------------------------------------------------:|----------------------------------------------:|---------------------------------------------:|---------------------------------------------:|----------------------------------------------------------------:|---------------------------------------------------------------:|---------------------------------------------------------------:|
| no_federated_popularity | w/o FL Demand Popularity |                                            6.81653 |                                           6.81653 |                                           6.81653 |                                            13.6271 |                                           13.6271 |                                           13.6271 |                                       11.4277 |                                      11.4277 |                                      11.4277 |                                                               0 |                                                              0 |                                                              0 |
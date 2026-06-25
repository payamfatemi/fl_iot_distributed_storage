# Phase 8 final validation report — ton_iot

## Validation scope

This report checks generated comparison and ablation outputs for metric completeness, finite values, non-negative latency/energy/communication values, and valid success-rate percentages.

## Metric columns

| metric_column                               | display_name                            |
| :------------------------------------------ | :-------------------------------------- |
| average_data_access_latency_ms              | Average Data Access Latency (ms)        |
| total_energy_consumption_joule              | Total Energy Consumption (J)            |
| communication_overhead_kb                   | Communication/Overhead Cost (KB)        |
| data_storage_retrieval_success_rate_percent | Data Storage/Retrieval Success Rate (%) |

## Comparison table checks

| provided |
| -------: |
|        0 |

## Ablation table checks

| missing_metric_columns | row_count | has_rows | all_metrics_present | finite_metrics | range_checks                                                                                                                                                                                                                                                                                                                                                                                                        | success_ratio_valid | non_negative_latency_energy_comm | all_basic_checks_passed |
| :--------------------- | --------: | :------- | :------------------ | :------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | :------------------ | :------------------------------- | :---------------------- |
| []                     |         3 | True     | True                | True           | {'average_data_access_latency_ms': {'finite': True, 'min': 4.889906259144848, 'max': 5.253196664739523}, 'total_energy_consumption_joule': {'finite': True, 'min': 1.0860991318995676, 'max': 1.1816659086724135}, 'communication_overhead_kb': {'finite': True, 'min': 18033.073120148754, 'max': 20815.02534150483}, 'data_storage_retrieval_success_rate_percent': {'finite': True, 'min': 100.0, 'max': 100.0}} | True                | True                             | True                    |

## Output summary

| key                   | value                                                     |
| :-------------------- | :-------------------------------------------------------- |
| ablation_summary_json | outputs/results/json/ton_iot_phase8_ablation_summary.json |

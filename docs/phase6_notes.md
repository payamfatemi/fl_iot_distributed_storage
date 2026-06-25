# Phase 6 Notes — Article Evaluation Scenarios

Phase 6 adds the article-level evaluation runner for the proposed method.

## Implemented scope

The article evaluates the proposed FL-aware distributed storage method against three independent variables:

1. number of IoT nodes: 50 to 500
2. data generation rate per node: 0.5 to 5 Mbps
3. storage capacity per node: 50 to 500 MB

Phase 6 varies one variable at a time while keeping the other two at reproducible base values.

## Implemented metrics

The following metrics match Section 4.3 of the article:

- average data access latency
- total energy consumption
- communication / overhead cost
- data storage / retrieval success rate

The formulas are implemented in `src/evaluation/metrics.py`.

## Outputs

The scenario runner writes:

- combined scenario CSV
- one CSV per independent variable
- Markdown tables
- JSON summary
- MD5 checksum files for generated CSV/Markdown outputs

## Notes

The article gives the evaluation ranges and metrics but does not provide all numeric simulator hyperparameters. Those values remain in `assumed_reproducibility_settings` inside `configs/article_config.yaml`.

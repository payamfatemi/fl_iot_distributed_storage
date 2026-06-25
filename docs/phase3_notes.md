# Phase 3 Notes — Storage Optimizer

Phase 3 implements the mathematical core of the proposed method.

Implemented article equations and algorithms:

- Binary placement matrix x[i][j] from Eq. (1)
- Multi-objective storage function J(x) from Eq. (4)
- Capacity, replication, energy, communication, migration, and binary constraints from Eqs. (5)–(10)
- Trigger condition from Eq. (11)
- Marginal placement score from Eq. (12)
- Initial feasible placement from Table 2
- Online joint storage-processing reconfiguration from Table 4

The exact mixed-integer problem is not solved globally at every round. The code follows the article's engineering design: a trigger-based online greedy approximation that ranks feasible nodes by the same cost terms used in the objective.

Phase 4 will replace the temporary synthetic popularity update with real federated demand prediction.

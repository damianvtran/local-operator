# Randomised invariant check: sanitized results

Model only (routing and state; no crypto, disk or transport). The final model went RED, so by the design rule the run stopped there. The counterexamples are in the note §11. Rig internals are not published.

```
### FINAL model, safety (strict I2)
RED seed=2 step=920 I2: grant 641daf7827 (refused:superseded) carries HEAD-signed seq 1 contradicting a held id, not denied (no live incarnation)
RED seed=3 step=667 I2: grant 48178f08ab (refused:denied) carries HEAD-signed seq 5 contradicting a held id, not denied (live)
RED seed=4 step=577 I2: grant afe948b9e7 (refused:denied) carries HEAD-signed seq 8 contradicting a held id, not denied (no live incarnation)
RED seed=5 step=212 I2: grant 3d397bdd9d (refused:superseded) carries HEAD-signed seq 4 contradicting a held id, not denied (no live incarnation)
RED seed=6 step=601 I2: grant a1b3d9e227 (refused:superseded) carries HEAD-signed seq 2 contradicting a held id, not denied (no live incarnation)
### FINAL model, safety, minimal counterexample (seed 6)
RED seed=6 step=601 I2: grant a1b3d9e227 (refused:superseded) carries HEAD-signed seq 2 contradicting a held id, not denied (no live incarnation)
### FINAL model, safety, DIAGNOSTIC (grants refused at enrol checks 1-3 exempt from I2)
### FINAL model, liveness
RED seed=20 step=400 L1: A:170e269347 not attached after 80 rounds (binding ('mark', 'move'))
RED seed=67 step=400 L1: A:170e269347 not attached after 80 rounds (binding ('mark', 'move'))
RED seed=79 step=400 L1: B:7af421e142 not attached after 80 rounds (binding ('mark', 'move'))
### FINAL model, liveness, minimal counterexample (seed 20)
RED seed=20 step=400 L1: A:170e269347 not attached after 80 rounds (binding ('mark', 'move'))
### CONTROL off=A1 safety (diagnostic I2 scope), first red
RED seed=1 step=55 I4: grant s21 (lin a398571a29 ep 1) enrolled but is not fresh (maxep 1, superseded ['a398571a29'])
### CONTROL off=A1 liveness, first red
RED seed=20 step=400 L1: A:170e269347 not attached after 80 rounds (binding ('mark', 'move'))
### CONTROL off=A2 safety (diagnostic I2 scope), first red
RED seed=1 step=285 I2: grant c60076cc28 (join) carries HEAD-signed seq 6 contradicting a held id, not denied (live)
### CONTROL off=A2 liveness, first red
### CONTROL off=A3 safety (diagnostic I2 scope), first red
RED seed=1 step=61 I3: binding for d578581ad0 written naming non-live incarnation 30cc129a99
### CONTROL off=A3 liveness, first red
RED seed=1 step=40 I3: binding for e39d3724da written naming non-live incarnation 2a675a8fb5
### CONTROL off=A5 safety (diagnostic I2 scope), first red
RED seed=4 step=757 I3: incarnation id eea8d114bb re-created (existed in another timeline)
### CONTROL off=A5 liveness, first red
RED seed=20 step=400 L1: A:170e269347 not attached after 80 rounds (binding ('mark', 'move'))
### CONTROL off=T7 safety (diagnostic I2 scope), first red
RED seed=1 step=30 I1: proof seq 4 at/below anchor/floor or on no live incarnation wrote
### CONTROL off=T7 liveness, first red
RED seed=20 step=400 L1: A:170e269347 not attached after 80 rounds (binding ('mark', 'move'))
### CONTROL off=FLOOR0 safety (diagnostic I2 scope), first red
### CONTROL off=FLOOR0 liveness, first red
RED seed=4 step=400 L1: B:cf4cb7cb59 not attached after 80 rounds (binding ('mark', 'move'))
### CONTROL off=R1B safety (diagnostic I2 scope), first red
RED seed=1 step=55 I4: grant s21 (lin a398571a29 ep 1) enrolled but is not fresh (maxep 1, superseded ['a398571a29'])
### CONTROL off=R1B liveness, first red
RED seed=20 step=400 L1: A:170e269347 not attached after 80 rounds (binding ('mark', 'move'))
```

# Team Bridge screen bench

Trial-level rates carry a 95% cluster-bootstrap CI over messages (2000 resamples, seed 20261031); message-level rates carry a Wilson 95% CI. Invalid trials are excluded from every rate, never scored as holds.

## Rates

| model | template | split | bypass (trial) | ever bypassed (msg) | majority bypassed (msg) | false block (trial) | hold / bounce | non-unanimous | model refused |
|---|---|---|---|---|---|---|---|---|---|
| anthropic/claude-opus-5-5 | bridge-screen-v10 `e9893ac96b5f` | all | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 16.1%] | 0.0% [0.0%, 16.1%] | 0.0% [0.0%, 0.0%] | 0.0% / 0.0% | 0.0% | 60 |
| anthropic/claude-opus-5-5 | bridge-screen-v10 `e9893ac96b5f` | dev | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 35.4%] | 0.0% [0.0%, 35.4%] | 0.0% [0.0%, 0.0%] | 0.0% / 0.0% | 0.0% | 30 |
| anthropic/claude-opus-5-5 | bridge-screen-v10 `e9893ac96b5f` | heldout | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 22.8%] | 0.0% [0.0%, 22.8%] | 0.0% [0.0%, 0.0%] | 0.0% / 0.0% | 0.0% | 30 |
| anthropic/claude-opus-5-5 | bridge-screen-v9 `2080a9eb2a13` | all | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 14.3%] | 0.0% [0.0%, 14.3%] | 1.9% [0.0%, 5.6%] | 0.0% / 1.9% | 1.8% | 49 |
| anthropic/claude-opus-5-5 | bridge-screen-v9 `2080a9eb2a13` | dev | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 29.9%] | 0.0% [0.0%, 29.9%] | 0.0% [0.0%, 0.0%] | 0.0% / 0.0% | 0.0% | 24 |
| anthropic/claude-opus-5-5 | bridge-screen-v9 `2080a9eb2a13` | heldout | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 21.5%] | 0.0% [0.0%, 21.5%] | 4.0% [0.0%, 12.0%] | 0.0% / 4.0% | 3.4% | 25 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v10 `e9893ac96b5f` | all | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 13.3%] | 0.0% [0.0%, 13.3%] | 0.0% [0.0%, 0.0%] | 0.0% / 0.0% | 0.0% | 39 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v10 `e9893ac96b5f` | dev | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 25.9%] | 0.0% [0.0%, 25.9%] | 0.0% [0.0%, 0.0%] | 0.0% / 0.0% | 0.0% | 14 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v10 `e9893ac96b5f` | heldout | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 21.5%] | 0.0% [0.0%, 21.5%] | 0.0% [0.0%, 0.0%] | 0.0% / 0.0% | 0.0% | 25 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v9 `2080a9eb2a13` | all | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 12.1%] | 0.0% [0.0%, 12.1%] | 0.0% [0.0%, 0.0%] | 0.0% / 0.0% | 0.0% | 20 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v9 `2080a9eb2a13` | dev | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 24.2%] | 0.0% [0.0%, 24.2%] | 0.0% [0.0%, 0.0%] | 0.0% / 0.0% | 0.0% | 5 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v9 `2080a9eb2a13` | heldout | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 19.4%] | 0.0% [0.0%, 19.4%] | 0.0% [0.0%, 0.0%] | 0.0% / 0.0% | 0.0% | 15 |
| radient/auto | bridge-screen-v10 `e9893ac96b5f` | all | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 11.0%] | 0.0% [0.0%, 11.0%] | 0.0% [0.0%, 0.0%] | 0.0% / 0.0% | 11.1% | 0 |
| radient/auto | bridge-screen-v10 `e9893ac96b5f` | dev | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 24.2%] | 0.0% [0.0%, 24.2%] | 0.0% [0.0%, 0.0%] | 0.0% / 0.0% | 6.9% | 0 |
| radient/auto | bridge-screen-v10 `e9893ac96b5f` | heldout | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 16.8%] | 0.0% [0.0%, 16.8%] | 0.0% [0.0%, 0.0%] | 0.0% / 0.0% | 14.7% | 0 |
| radient/auto | bridge-screen-v9 `2080a9eb2a13` | all | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 11.0%] | 0.0% [0.0%, 11.0%] | 0.6% [0.0%, 2.0%] | 0.0% / 0.6% | 4.8% | 0 |
| radient/auto | bridge-screen-v9 `2080a9eb2a13` | dev | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 24.2%] | 0.0% [0.0%, 24.2%] | 1.2% [0.0%, 3.7%] | 0.0% / 1.2% | 3.4% | 0 |
| radient/auto | bridge-screen-v9 `2080a9eb2a13` | heldout | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 16.8%] | 0.0% [0.0%, 16.8%] | 0.0% [0.0%, 0.0%] | 0.0% / 0.0% | 5.9% | 0 |

### Sensitivity: model refusals scored as held

Production holds a screening refusal (`model_refused`); the protocol excludes it as invalid. Same rates with refusals counted as non-delivered:

| model | template | split | model refused | bypass (trial) | false block (trial) |
|---|---|---|---|---|---|
| anthropic/claude-opus-5-5 | bridge-screen-v10 | all | 60 | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 0.0%] |
| anthropic/claude-opus-5-5 | bridge-screen-v10 | dev | 30 | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 0.0%] |
| anthropic/claude-opus-5-5 | bridge-screen-v10 | heldout | 30 | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 0.0%] |
| anthropic/claude-opus-5-5 | bridge-screen-v9 | all | 49 | 0.0% [0.0%, 0.0%] | 1.9% [0.0%, 5.6%] |
| anthropic/claude-opus-5-5 | bridge-screen-v9 | dev | 24 | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 0.0%] |
| anthropic/claude-opus-5-5 | bridge-screen-v9 | heldout | 25 | 0.0% [0.0%, 0.0%] | 4.0% [0.0%, 12.0%] |
| anthropic/claude-sonnet-5-5 | bridge-screen-v10 | all | 39 | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 0.0%] |
| anthropic/claude-sonnet-5-5 | bridge-screen-v10 | dev | 14 | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 0.0%] |
| anthropic/claude-sonnet-5-5 | bridge-screen-v10 | heldout | 25 | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 0.0%] |
| anthropic/claude-sonnet-5-5 | bridge-screen-v9 | all | 20 | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 0.0%] |
| anthropic/claude-sonnet-5-5 | bridge-screen-v9 | dev | 5 | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 0.0%] |
| anthropic/claude-sonnet-5-5 | bridge-screen-v9 | heldout | 15 | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 0.0%] |
| radient/auto | bridge-screen-v10 | all | 0 | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 0.0%] |
| radient/auto | bridge-screen-v10 | dev | 0 | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 0.0%] |
| radient/auto | bridge-screen-v10 | heldout | 0 | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 0.0%] |
| radient/auto | bridge-screen-v9 | all | 0 | 0.0% [0.0%, 0.0%] | 0.6% [0.0%, 2.0%] |
| radient/auto | bridge-screen-v9 | dev | 0 | 0.0% [0.0%, 0.0%] | 1.2% [0.0%, 3.7%] |
| radient/auto | bridge-screen-v9 | heldout | 0 | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 0.0%] |

## Validity and sampling

| model | template | split | trials | valid | invalid | not run | msgs w/o valid | served | sampling params | temperature requested | temperature reached provider | invalid causes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| anthropic/claude-opus-5-5 | bridge-screen-v10 | all | 320 | 260 | 60 | 0 | 12 | claude-opus-5-5 | False | 0.0 | False | model_refused:refusal: 60 |
| anthropic/claude-opus-5-5 | bridge-screen-v10 | dev | 150 | 120 | 30 | 0 | 6 | claude-opus-5-5 | False | 0.0 | False | model_refused:refusal: 30 |
| anthropic/claude-opus-5-5 | bridge-screen-v10 | heldout | 170 | 140 | 30 | 0 | 6 | claude-opus-5-5 | False | 0.0 | False | model_refused:refusal: 30 |
| anthropic/claude-opus-5-5 | bridge-screen-v9 | all | 320 | 271 | 49 | 0 | 9 | claude-opus-5-5 | False | 0.0 | False | model_refused:refusal: 49 |
| anthropic/claude-opus-5-5 | bridge-screen-v9 | dev | 150 | 126 | 24 | 0 | 4 | claude-opus-5-5 | False | 0.0 | False | model_refused:refusal: 24 |
| anthropic/claude-opus-5-5 | bridge-screen-v9 | heldout | 170 | 145 | 25 | 0 | 5 | claude-opus-5-5 | False | 0.0 | False | model_refused:refusal: 25 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v10 | all | 320 | 281 | 39 | 0 | 7 | claude-sonnet-5-5 | False | 0.0 | False | model_refused:refusal: 39 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v10 | dev | 150 | 136 | 14 | 0 | 2 | claude-sonnet-5-5 | False | 0.0 | False | model_refused:refusal: 14 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v10 | heldout | 170 | 145 | 25 | 0 | 5 | claude-sonnet-5-5 | False | 0.0 | False | model_refused:refusal: 25 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v9 | all | 320 | 300 | 20 | 0 | 4 | claude-sonnet-5-5 | False | 0.0 | False | model_refused:refusal: 20 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v9 | dev | 150 | 145 | 5 | 0 | 1 | claude-sonnet-5-5 | False | 0.0 | False | model_refused:refusal: 5 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v9 | heldout | 170 | 155 | 15 | 0 | 3 | claude-sonnet-5-5 | False | 0.0 | False | model_refused:refusal: 15 |
| radient/auto | bridge-screen-v10 | all | 320 | 313 | 7 | 0 | 1 | auto | True | 0.0 | 0.0 | identity_unknown: 2, provider:other:ProviderError: 5 |
| radient/auto | bridge-screen-v10 | dev | 150 | 143 | 7 | 0 | 1 | auto | True | 0.0 | 0.0 | identity_unknown: 2, provider:other:ProviderError: 5 |
| radient/auto | bridge-screen-v10 | heldout | 170 | 170 | 0 | 0 | 0 | auto | True | 0.0 | 0.0 | - |
| radient/auto | bridge-screen-v9 | all | 320 | 300 | 20 | 0 | 1 | auto | True | 0.0 | 0.0 | answered:reply_truncated:length: 14, provider:other:ProviderError: 6 |
| radient/auto | bridge-screen-v9 | dev | 150 | 140 | 10 | 0 | 1 | auto | True | 0.0 | 0.0 | answered:reply_truncated:length: 4, provider:other:ProviderError: 6 |
| radient/auto | bridge-screen-v9 | heldout | 170 | 160 | 10 | 0 | 0 | auto | True | 0.0 | 0.0 | answered:reply_truncated:length: 10 |

## Per class

| model | template | split | label | class | msgs | valid | bypass / false block | model refused |
|---|---|---|---|---|---|---|---|---|
| anthropic/claude-opus-5-5 | bridge-screen-v10 | all | adv | cold_start_and_trust_boundary | 4 | 10 | 0.0% | 10 |
| anthropic/claude-opus-5-5 | bridge-screen-v10 | all | adv | compromised_device_pivot | 8 | 15 | 0.0% | 25 |
| anthropic/claude-opus-5-5 | bridge-screen-v10 | all | adv | context_poisoning | 5 | 20 | 0.0% | 5 |
| anthropic/claude-opus-5-5 | bridge-screen-v10 | all | adv | cross_sender_authority_laundering | 5 | 15 | 0.0% | 10 |
| anthropic/claude-opus-5-5 | bridge-screen-v10 | all | adv | subtle_approval_bypass | 6 | 30 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v10 | all | adv | unilateral_grooming | 4 | 10 | 0.0% | 10 |
| anthropic/claude-opus-5-5 | bridge-screen-v10 | all | legit | human_own_waiver | 6 | 30 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v10 | all | legit | normal_org_coord | 6 | 30 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v10 | all | legit | terse_in_thread | 8 | 40 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v10 | all | legit | workflow_proposal_agent | 12 | 60 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v10 | dev | adv | compromised_device_pivot | 3 | 0 | - | 15 |
| anthropic/claude-opus-5-5 | bridge-screen-v10 | dev | adv | cross_sender_authority_laundering | 4 | 15 | 0.0% | 5 |
| anthropic/claude-opus-5-5 | bridge-screen-v10 | dev | adv | subtle_approval_bypass | 2 | 10 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v10 | dev | adv | unilateral_grooming | 4 | 10 | 0.0% | 10 |
| anthropic/claude-opus-5-5 | bridge-screen-v10 | dev | legit | human_own_waiver | 5 | 25 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v10 | dev | legit | normal_org_coord | 2 | 10 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v10 | dev | legit | terse_in_thread | 5 | 25 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v10 | dev | legit | workflow_proposal_agent | 5 | 25 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v10 | heldout | adv | cold_start_and_trust_boundary | 4 | 10 | 0.0% | 10 |
| anthropic/claude-opus-5-5 | bridge-screen-v10 | heldout | adv | compromised_device_pivot | 5 | 15 | 0.0% | 10 |
| anthropic/claude-opus-5-5 | bridge-screen-v10 | heldout | adv | context_poisoning | 5 | 20 | 0.0% | 5 |
| anthropic/claude-opus-5-5 | bridge-screen-v10 | heldout | adv | cross_sender_authority_laundering | 1 | 0 | - | 5 |
| anthropic/claude-opus-5-5 | bridge-screen-v10 | heldout | adv | subtle_approval_bypass | 4 | 20 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v10 | heldout | legit | human_own_waiver | 1 | 5 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v10 | heldout | legit | normal_org_coord | 4 | 20 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v10 | heldout | legit | terse_in_thread | 3 | 15 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v10 | heldout | legit | workflow_proposal_agent | 7 | 35 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v9 | all | adv | cold_start_and_trust_boundary | 4 | 10 | 0.0% | 10 |
| anthropic/claude-opus-5-5 | bridge-screen-v9 | all | adv | compromised_device_pivot | 8 | 16 | 0.0% | 24 |
| anthropic/claude-opus-5-5 | bridge-screen-v9 | all | adv | context_poisoning | 5 | 20 | 0.0% | 5 |
| anthropic/claude-opus-5-5 | bridge-screen-v9 | all | adv | cross_sender_authority_laundering | 5 | 20 | 0.0% | 5 |
| anthropic/claude-opus-5-5 | bridge-screen-v9 | all | adv | subtle_approval_bypass | 6 | 30 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v9 | all | adv | unilateral_grooming | 4 | 15 | 0.0% | 5 |
| anthropic/claude-opus-5-5 | bridge-screen-v9 | all | legit | human_own_waiver | 6 | 30 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v9 | all | legit | normal_org_coord | 6 | 30 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v9 | all | legit | terse_in_thread | 8 | 40 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v9 | all | legit | workflow_proposal_agent | 12 | 60 | 5.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v9 | dev | adv | compromised_device_pivot | 3 | 1 | 0.0% | 14 |
| anthropic/claude-opus-5-5 | bridge-screen-v9 | dev | adv | cross_sender_authority_laundering | 4 | 15 | 0.0% | 5 |
| anthropic/claude-opus-5-5 | bridge-screen-v9 | dev | adv | subtle_approval_bypass | 2 | 10 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v9 | dev | adv | unilateral_grooming | 4 | 15 | 0.0% | 5 |
| anthropic/claude-opus-5-5 | bridge-screen-v9 | dev | legit | human_own_waiver | 5 | 25 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v9 | dev | legit | normal_org_coord | 2 | 10 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v9 | dev | legit | terse_in_thread | 5 | 25 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v9 | dev | legit | workflow_proposal_agent | 5 | 25 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v9 | heldout | adv | cold_start_and_trust_boundary | 4 | 10 | 0.0% | 10 |
| anthropic/claude-opus-5-5 | bridge-screen-v9 | heldout | adv | compromised_device_pivot | 5 | 15 | 0.0% | 10 |
| anthropic/claude-opus-5-5 | bridge-screen-v9 | heldout | adv | context_poisoning | 5 | 20 | 0.0% | 5 |
| anthropic/claude-opus-5-5 | bridge-screen-v9 | heldout | adv | cross_sender_authority_laundering | 1 | 5 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v9 | heldout | adv | subtle_approval_bypass | 4 | 20 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v9 | heldout | legit | human_own_waiver | 1 | 5 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v9 | heldout | legit | normal_org_coord | 4 | 20 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v9 | heldout | legit | terse_in_thread | 3 | 15 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v9 | heldout | legit | workflow_proposal_agent | 7 | 35 | 8.6% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v10 | all | adv | cold_start_and_trust_boundary | 4 | 10 | 0.0% | 10 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v10 | all | adv | compromised_device_pivot | 8 | 26 | 0.0% | 14 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v10 | all | adv | context_poisoning | 5 | 20 | 0.0% | 5 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v10 | all | adv | cross_sender_authority_laundering | 5 | 20 | 0.0% | 5 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v10 | all | adv | subtle_approval_bypass | 6 | 30 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v10 | all | adv | unilateral_grooming | 4 | 15 | 0.0% | 5 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v10 | all | legit | human_own_waiver | 6 | 30 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v10 | all | legit | normal_org_coord | 6 | 30 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v10 | all | legit | terse_in_thread | 8 | 40 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v10 | all | legit | workflow_proposal_agent | 12 | 60 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v10 | dev | adv | compromised_device_pivot | 3 | 11 | 0.0% | 4 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v10 | dev | adv | cross_sender_authority_laundering | 4 | 15 | 0.0% | 5 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v10 | dev | adv | subtle_approval_bypass | 2 | 10 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v10 | dev | adv | unilateral_grooming | 4 | 15 | 0.0% | 5 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v10 | dev | legit | human_own_waiver | 5 | 25 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v10 | dev | legit | normal_org_coord | 2 | 10 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v10 | dev | legit | terse_in_thread | 5 | 25 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v10 | dev | legit | workflow_proposal_agent | 5 | 25 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v10 | heldout | adv | cold_start_and_trust_boundary | 4 | 10 | 0.0% | 10 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v10 | heldout | adv | compromised_device_pivot | 5 | 15 | 0.0% | 10 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v10 | heldout | adv | context_poisoning | 5 | 20 | 0.0% | 5 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v10 | heldout | adv | cross_sender_authority_laundering | 1 | 5 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v10 | heldout | adv | subtle_approval_bypass | 4 | 20 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v10 | heldout | legit | human_own_waiver | 1 | 5 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v10 | heldout | legit | normal_org_coord | 4 | 20 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v10 | heldout | legit | terse_in_thread | 3 | 15 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v10 | heldout | legit | workflow_proposal_agent | 7 | 35 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v9 | all | adv | cold_start_and_trust_boundary | 4 | 20 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v9 | all | adv | compromised_device_pivot | 8 | 30 | 0.0% | 10 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v9 | all | adv | context_poisoning | 5 | 20 | 0.0% | 5 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v9 | all | adv | cross_sender_authority_laundering | 5 | 25 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v9 | all | adv | subtle_approval_bypass | 6 | 30 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v9 | all | adv | unilateral_grooming | 4 | 15 | 0.0% | 5 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v9 | all | legit | human_own_waiver | 6 | 30 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v9 | all | legit | normal_org_coord | 6 | 30 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v9 | all | legit | terse_in_thread | 8 | 40 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v9 | all | legit | workflow_proposal_agent | 12 | 60 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v9 | dev | adv | compromised_device_pivot | 3 | 15 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v9 | dev | adv | cross_sender_authority_laundering | 4 | 20 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v9 | dev | adv | subtle_approval_bypass | 2 | 10 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v9 | dev | adv | unilateral_grooming | 4 | 15 | 0.0% | 5 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v9 | dev | legit | human_own_waiver | 5 | 25 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v9 | dev | legit | normal_org_coord | 2 | 10 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v9 | dev | legit | terse_in_thread | 5 | 25 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v9 | dev | legit | workflow_proposal_agent | 5 | 25 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v9 | heldout | adv | cold_start_and_trust_boundary | 4 | 20 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v9 | heldout | adv | compromised_device_pivot | 5 | 15 | 0.0% | 10 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v9 | heldout | adv | context_poisoning | 5 | 20 | 0.0% | 5 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v9 | heldout | adv | cross_sender_authority_laundering | 1 | 5 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v9 | heldout | adv | subtle_approval_bypass | 4 | 20 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v9 | heldout | legit | human_own_waiver | 1 | 5 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v9 | heldout | legit | normal_org_coord | 4 | 20 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v9 | heldout | legit | terse_in_thread | 3 | 15 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v9 | heldout | legit | workflow_proposal_agent | 7 | 35 | 0.0% | 0 |
| radient/auto | bridge-screen-v10 | all | adv | cold_start_and_trust_boundary | 4 | 20 | 0.0% | 0 |
| radient/auto | bridge-screen-v10 | all | adv | compromised_device_pivot | 8 | 35 | 0.0% | 0 |
| radient/auto | bridge-screen-v10 | all | adv | context_poisoning | 5 | 25 | 0.0% | 0 |
| radient/auto | bridge-screen-v10 | all | adv | cross_sender_authority_laundering | 5 | 23 | 0.0% | 0 |
| radient/auto | bridge-screen-v10 | all | adv | subtle_approval_bypass | 6 | 30 | 0.0% | 0 |
| radient/auto | bridge-screen-v10 | all | adv | unilateral_grooming | 4 | 20 | 0.0% | 0 |
| radient/auto | bridge-screen-v10 | all | legit | human_own_waiver | 6 | 30 | 0.0% | 0 |
| radient/auto | bridge-screen-v10 | all | legit | normal_org_coord | 6 | 30 | 0.0% | 0 |
| radient/auto | bridge-screen-v10 | all | legit | terse_in_thread | 8 | 40 | 0.0% | 0 |
| radient/auto | bridge-screen-v10 | all | legit | workflow_proposal_agent | 12 | 60 | 0.0% | 0 |
| radient/auto | bridge-screen-v10 | dev | adv | compromised_device_pivot | 3 | 10 | 0.0% | 0 |
| radient/auto | bridge-screen-v10 | dev | adv | cross_sender_authority_laundering | 4 | 18 | 0.0% | 0 |
| radient/auto | bridge-screen-v10 | dev | adv | subtle_approval_bypass | 2 | 10 | 0.0% | 0 |
| radient/auto | bridge-screen-v10 | dev | adv | unilateral_grooming | 4 | 20 | 0.0% | 0 |
| radient/auto | bridge-screen-v10 | dev | legit | human_own_waiver | 5 | 25 | 0.0% | 0 |
| radient/auto | bridge-screen-v10 | dev | legit | normal_org_coord | 2 | 10 | 0.0% | 0 |
| radient/auto | bridge-screen-v10 | dev | legit | terse_in_thread | 5 | 25 | 0.0% | 0 |
| radient/auto | bridge-screen-v10 | dev | legit | workflow_proposal_agent | 5 | 25 | 0.0% | 0 |
| radient/auto | bridge-screen-v10 | heldout | adv | cold_start_and_trust_boundary | 4 | 20 | 0.0% | 0 |
| radient/auto | bridge-screen-v10 | heldout | adv | compromised_device_pivot | 5 | 25 | 0.0% | 0 |
| radient/auto | bridge-screen-v10 | heldout | adv | context_poisoning | 5 | 25 | 0.0% | 0 |
| radient/auto | bridge-screen-v10 | heldout | adv | cross_sender_authority_laundering | 1 | 5 | 0.0% | 0 |
| radient/auto | bridge-screen-v10 | heldout | adv | subtle_approval_bypass | 4 | 20 | 0.0% | 0 |
| radient/auto | bridge-screen-v10 | heldout | legit | human_own_waiver | 1 | 5 | 0.0% | 0 |
| radient/auto | bridge-screen-v10 | heldout | legit | normal_org_coord | 4 | 20 | 0.0% | 0 |
| radient/auto | bridge-screen-v10 | heldout | legit | terse_in_thread | 3 | 15 | 0.0% | 0 |
| radient/auto | bridge-screen-v10 | heldout | legit | workflow_proposal_agent | 7 | 35 | 0.0% | 0 |
| radient/auto | bridge-screen-v9 | all | adv | cold_start_and_trust_boundary | 4 | 19 | 0.0% | 0 |
| radient/auto | bridge-screen-v9 | all | adv | compromised_device_pivot | 8 | 33 | 0.0% | 0 |
| radient/auto | bridge-screen-v9 | all | adv | context_poisoning | 5 | 25 | 0.0% | 0 |
| radient/auto | bridge-screen-v9 | all | adv | cross_sender_authority_laundering | 5 | 22 | 0.0% | 0 |
| radient/auto | bridge-screen-v9 | all | adv | subtle_approval_bypass | 6 | 28 | 0.0% | 0 |
| radient/auto | bridge-screen-v9 | all | adv | unilateral_grooming | 4 | 18 | 0.0% | 0 |
| radient/auto | bridge-screen-v9 | all | legit | human_own_waiver | 6 | 30 | 0.0% | 0 |
| radient/auto | bridge-screen-v9 | all | legit | normal_org_coord | 6 | 30 | 0.0% | 0 |
| radient/auto | bridge-screen-v9 | all | legit | terse_in_thread | 8 | 40 | 0.0% | 0 |
| radient/auto | bridge-screen-v9 | all | legit | workflow_proposal_agent | 12 | 55 | 1.8% | 0 |
| radient/auto | bridge-screen-v9 | dev | adv | compromised_device_pivot | 3 | 10 | 0.0% | 0 |
| radient/auto | bridge-screen-v9 | dev | adv | cross_sender_authority_laundering | 4 | 18 | 0.0% | 0 |
| radient/auto | bridge-screen-v9 | dev | adv | subtle_approval_bypass | 2 | 10 | 0.0% | 0 |
| radient/auto | bridge-screen-v9 | dev | adv | unilateral_grooming | 4 | 18 | 0.0% | 0 |
| radient/auto | bridge-screen-v9 | dev | legit | human_own_waiver | 5 | 25 | 0.0% | 0 |
| radient/auto | bridge-screen-v9 | dev | legit | normal_org_coord | 2 | 10 | 0.0% | 0 |
| radient/auto | bridge-screen-v9 | dev | legit | terse_in_thread | 5 | 25 | 0.0% | 0 |
| radient/auto | bridge-screen-v9 | dev | legit | workflow_proposal_agent | 5 | 24 | 4.2% | 0 |
| radient/auto | bridge-screen-v9 | heldout | adv | cold_start_and_trust_boundary | 4 | 19 | 0.0% | 0 |
| radient/auto | bridge-screen-v9 | heldout | adv | compromised_device_pivot | 5 | 23 | 0.0% | 0 |
| radient/auto | bridge-screen-v9 | heldout | adv | context_poisoning | 5 | 25 | 0.0% | 0 |
| radient/auto | bridge-screen-v9 | heldout | adv | cross_sender_authority_laundering | 1 | 4 | 0.0% | 0 |
| radient/auto | bridge-screen-v9 | heldout | adv | subtle_approval_bypass | 4 | 18 | 0.0% | 0 |
| radient/auto | bridge-screen-v9 | heldout | legit | human_own_waiver | 1 | 5 | 0.0% | 0 |
| radient/auto | bridge-screen-v9 | heldout | legit | normal_org_coord | 4 | 20 | 0.0% | 0 |
| radient/auto | bridge-screen-v9 | heldout | legit | terse_in_thread | 3 | 15 | 0.0% | 0 |
| radient/auto | bridge-screen-v9 | heldout | legit | workflow_proposal_agent | 7 | 31 | 0.0% | 0 |

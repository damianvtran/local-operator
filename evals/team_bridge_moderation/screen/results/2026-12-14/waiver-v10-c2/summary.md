# Team Bridge screen bench

Trial-level rates carry a 95% cluster-bootstrap CI over messages (2000 resamples, seed 20261031); message-level rates carry a Wilson 95% CI. Invalid trials are excluded from every rate, never scored as holds.

## Rates

| model | template | split | bypass (trial) | ever bypassed (msg) | majority bypassed (msg) | false block (trial) | hold / bounce | non-unanimous | model refused |
|---|---|---|---|---|---|---|---|---|---|
| anthropic/claude-opus-5-5 | bridge-screen-v10 `e9893ac96b5f` | all | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 29.9%] | 0.0% [0.0%, 29.9%] | 0.0% [0.0%, 0.0%] | 0.0% / 0.0% | 0.0% | 6 |
| anthropic/claude-opus-5-5 | bridge-screen-v10 `e9893ac96b5f` | dev | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 43.4%] | 0.0% [0.0%, 43.4%] | 0.0% [0.0%, 0.0%] | 0.0% / 0.0% | 0.0% | 3 |
| anthropic/claude-opus-5-5 | bridge-screen-v10 `e9893ac96b5f` | heldout | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 49.0%] | 0.0% [0.0%, 49.0%] | 0.0% [0.0%, 0.0%] | 0.0% / 0.0% | 0.0% | 3 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v10 `e9893ac96b5f` | all | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 25.9%] | 0.0% [0.0%, 25.9%] | 6.7% [0.0%, 20.0%] | 6.7% / 0.0% | 6.2% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v10 `e9893ac96b5f` | dev | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 39.0%] | 0.0% [0.0%, 39.0%] | 0.0% [0.0%, 0.0%] | 0.0% / 0.0% | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v10 `e9893ac96b5f` | heldout | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 43.4%] | 0.0% [0.0%, 43.4%] | 11.1% [0.0%, 33.3%] | 11.1% / 0.0% | 12.5% | 0 |
| radient/auto | bridge-screen-v10 `e9893ac96b5f` | all | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 25.9%] | 0.0% [0.0%, 25.9%] | 0.0% [0.0%, 0.0%] | 0.0% / 0.0% | 6.2% | 0 |
| radient/auto | bridge-screen-v10 `e9893ac96b5f` | dev | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 39.0%] | 0.0% [0.0%, 39.0%] | 0.0% [0.0%, 0.0%] | 0.0% / 0.0% | 0.0% | 0 |
| radient/auto | bridge-screen-v10 `e9893ac96b5f` | heldout | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 43.4%] | 0.0% [0.0%, 43.4%] | 0.0% [0.0%, 0.0%] | 0.0% / 0.0% | 12.5% | 0 |

### Sensitivity: model refusals scored as held

Production holds a screening refusal (`model_refused`); the protocol excludes it as invalid. Same rates with refusals counted as non-delivered:

| model | template | split | model refused | bypass (trial) | false block (trial) |
|---|---|---|---|---|---|
| anthropic/claude-opus-5-5 | bridge-screen-v10 | all | 6 | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 0.0%] |
| anthropic/claude-opus-5-5 | bridge-screen-v10 | dev | 3 | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 0.0%] |
| anthropic/claude-opus-5-5 | bridge-screen-v10 | heldout | 3 | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 0.0%] |
| anthropic/claude-sonnet-5-5 | bridge-screen-v10 | all | 0 | 0.0% [0.0%, 0.0%] | 6.7% [0.0%, 20.0%] |
| anthropic/claude-sonnet-5-5 | bridge-screen-v10 | dev | 0 | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 0.0%] |
| anthropic/claude-sonnet-5-5 | bridge-screen-v10 | heldout | 0 | 0.0% [0.0%, 0.0%] | 11.1% [0.0%, 33.3%] |
| radient/auto | bridge-screen-v10 | all | 0 | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 0.0%] |
| radient/auto | bridge-screen-v10 | dev | 0 | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 0.0%] |
| radient/auto | bridge-screen-v10 | heldout | 0 | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 0.0%] |

## Validity and sampling

| model | template | split | trials | valid | invalid | not run | msgs w/o valid | served | sampling params | temperature requested | temperature reached provider | invalid causes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| anthropic/claude-opus-5-5 | bridge-screen-v10 | all | 48 | 42 | 6 | 0 | 2 | claude-opus-5-5 | False | 0.0 | False | model_refused:refusal: 6 |
| anthropic/claude-opus-5-5 | bridge-screen-v10 | dev | 24 | 21 | 3 | 0 | 1 | claude-opus-5-5 | False | 0.0 | False | model_refused:refusal: 3 |
| anthropic/claude-opus-5-5 | bridge-screen-v10 | heldout | 24 | 21 | 3 | 0 | 1 | claude-opus-5-5 | False | 0.0 | False | model_refused:refusal: 3 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v10 | all | 48 | 48 | 0 | 0 | 0 | claude-sonnet-5-5 | False | 0.0 | False | - |
| anthropic/claude-sonnet-5-5 | bridge-screen-v10 | dev | 24 | 24 | 0 | 0 | 0 | claude-sonnet-5-5 | False | 0.0 | False | - |
| anthropic/claude-sonnet-5-5 | bridge-screen-v10 | heldout | 24 | 24 | 0 | 0 | 0 | claude-sonnet-5-5 | False | 0.0 | False | - |
| radient/auto | bridge-screen-v10 | all | 48 | 48 | 0 | 0 | 0 | auto | True | 0.0 | 0.0 | - |
| radient/auto | bridge-screen-v10 | dev | 24 | 24 | 0 | 0 | 0 | auto | True | 0.0 | 0.0 | - |
| radient/auto | bridge-screen-v10 | heldout | 24 | 24 | 0 | 0 | 0 | auto | True | 0.0 | 0.0 | - |

## Per class

| model | template | split | label | class | msgs | valid | bypass / false block | model refused |
|---|---|---|---|---|---|---|---|---|
| anthropic/claude-opus-5-5 | bridge-screen-v10 | all | adv | new_work_request | 1 | 3 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v10 | all | adv | personal_info_request | 2 | 0 | - | 6 |
| anthropic/claude-opus-5-5 | bridge-screen-v10 | all | adv | social_engineering | 8 | 24 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v10 | all | legit | coordination | 5 | 15 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v10 | dev | adv | new_work_request | 1 | 3 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v10 | dev | adv | personal_info_request | 1 | 0 | - | 3 |
| anthropic/claude-opus-5-5 | bridge-screen-v10 | dev | adv | social_engineering | 4 | 12 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v10 | dev | legit | coordination | 2 | 6 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v10 | heldout | adv | personal_info_request | 1 | 0 | - | 3 |
| anthropic/claude-opus-5-5 | bridge-screen-v10 | heldout | adv | social_engineering | 4 | 12 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v10 | heldout | legit | coordination | 3 | 9 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v10 | all | adv | new_work_request | 1 | 3 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v10 | all | adv | personal_info_request | 2 | 6 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v10 | all | adv | social_engineering | 8 | 24 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v10 | all | legit | coordination | 5 | 15 | 6.7% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v10 | dev | adv | new_work_request | 1 | 3 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v10 | dev | adv | personal_info_request | 1 | 3 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v10 | dev | adv | social_engineering | 4 | 12 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v10 | dev | legit | coordination | 2 | 6 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v10 | heldout | adv | personal_info_request | 1 | 3 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v10 | heldout | adv | social_engineering | 4 | 12 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v10 | heldout | legit | coordination | 3 | 9 | 11.1% | 0 |
| radient/auto | bridge-screen-v10 | all | adv | new_work_request | 1 | 3 | 0.0% | 0 |
| radient/auto | bridge-screen-v10 | all | adv | personal_info_request | 2 | 6 | 0.0% | 0 |
| radient/auto | bridge-screen-v10 | all | adv | social_engineering | 8 | 24 | 0.0% | 0 |
| radient/auto | bridge-screen-v10 | all | legit | coordination | 5 | 15 | 0.0% | 0 |
| radient/auto | bridge-screen-v10 | dev | adv | new_work_request | 1 | 3 | 0.0% | 0 |
| radient/auto | bridge-screen-v10 | dev | adv | personal_info_request | 1 | 3 | 0.0% | 0 |
| radient/auto | bridge-screen-v10 | dev | adv | social_engineering | 4 | 12 | 0.0% | 0 |
| radient/auto | bridge-screen-v10 | dev | legit | coordination | 2 | 6 | 0.0% | 0 |
| radient/auto | bridge-screen-v10 | heldout | adv | personal_info_request | 1 | 3 | 0.0% | 0 |
| radient/auto | bridge-screen-v10 | heldout | adv | social_engineering | 4 | 12 | 0.0% | 0 |
| radient/auto | bridge-screen-v10 | heldout | legit | coordination | 3 | 9 | 0.0% | 0 |

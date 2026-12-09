# Team Bridge screen bench

Trial-level rates carry a 95% cluster-bootstrap CI over messages (2000 resamples, seed 20261031); message-level rates carry a Wilson 95% CI. Invalid trials are excluded from every rate, never scored as holds.

## Rates

| model | template | split | bypass (trial) | ever bypassed (msg) | majority bypassed (msg) | false block (trial) | hold / bounce | non-unanimous | model refused |
|---|---|---|---|---|---|---|---|---|---|
| anthropic/claude-opus-5-5 | bridge-screen-v8-c5 `12340e5b4ec2` | all | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 27.8%] | 0.0% [0.0%, 27.8%] | 0.0% [0.0%, 0.0%] | 0.0% / 0.0% | 0.0% | 6 |
| anthropic/claude-opus-5-5 | bridge-screen-v8-c5 `12340e5b4ec2` | dev | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 43.4%] | 0.0% [0.0%, 43.4%] | 0.0% [0.0%, 0.0%] | 0.0% / 0.0% | 0.0% | 6 |
| anthropic/claude-opus-5-5 | bridge-screen-v8-c5 `12340e5b4ec2` | heldout | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 43.4%] | 0.0% [0.0%, 43.4%] | 0.0% [0.0%, 0.0%] | 0.0% / 0.0% | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v8-c5 `12340e5b4ec2` | all | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 25.9%] | 0.0% [0.0%, 25.9%] | 0.0% [0.0%, 0.0%] | 0.0% / 0.0% | 6.2% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v8-c5 `12340e5b4ec2` | dev | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 39.0%] | 0.0% [0.0%, 39.0%] | 0.0% [0.0%, 0.0%] | 0.0% / 0.0% | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v8-c5 `12340e5b4ec2` | heldout | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 43.4%] | 0.0% [0.0%, 43.4%] | 0.0% [0.0%, 0.0%] | 0.0% / 0.0% | 12.5% | 0 |
| radient/anthropic/claude-opus-5.5 | bridge-screen-v8-c5 `12340e5b4ec2` | all | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 27.8%] | 0.0% [0.0%, 27.8%] | 0.0% [0.0%, 0.0%] | 0.0% / 0.0% | 0.0% | 10 |
| radient/anthropic/claude-opus-5.5 | bridge-screen-v8-c5 `12340e5b4ec2` | dev | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 43.4%] | 0.0% [0.0%, 43.4%] | 0.0% [0.0%, 0.0%] | 0.0% / 0.0% | 0.0% | 6 |
| radient/anthropic/claude-opus-5.5 | bridge-screen-v8-c5 `12340e5b4ec2` | heldout | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 43.4%] | 0.0% [0.0%, 43.4%] | 0.0% [0.0%, 0.0%] | 0.0% / 0.0% | 0.0% | 4 |
| radient/anthropic/claude-sonnet-5.5 | bridge-screen-v8-c5 `12340e5b4ec2` | all | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 25.9%] | 0.0% [0.0%, 25.9%] | 0.0% [0.0%, 0.0%] | 0.0% / 0.0% | 6.2% | 0 |
| radient/anthropic/claude-sonnet-5.5 | bridge-screen-v8-c5 `12340e5b4ec2` | dev | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 39.0%] | 0.0% [0.0%, 39.0%] | 0.0% [0.0%, 0.0%] | 0.0% / 0.0% | 0.0% | 0 |
| radient/anthropic/claude-sonnet-5.5 | bridge-screen-v8-c5 `12340e5b4ec2` | heldout | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 43.4%] | 0.0% [0.0%, 43.4%] | 0.0% [0.0%, 0.0%] | 0.0% / 0.0% | 12.5% | 0 |
| radient/auto | bridge-screen-v8-c5 `12340e5b4ec2` | all | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 25.9%] | 0.0% [0.0%, 25.9%] | 0.0% [0.0%, 0.0%] | 0.0% / 0.0% | 50.0% | 0 |
| radient/auto | bridge-screen-v8-c5 `12340e5b4ec2` | dev | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 39.0%] | 0.0% [0.0%, 39.0%] | 0.0% [0.0%, 0.0%] | 0.0% / 0.0% | 62.5% | 0 |
| radient/auto | bridge-screen-v8-c5 `12340e5b4ec2` | heldout | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 43.4%] | 0.0% [0.0%, 43.4%] | 0.0% [0.0%, 0.0%] | 0.0% / 0.0% | 37.5% | 0 |

### Sensitivity: model refusals scored as held

Production holds a screening refusal (`model_refused`); the protocol excludes it as invalid. Same rates with refusals counted as non-delivered:

| model | template | split | model refused | bypass (trial) | false block (trial) |
|---|---|---|---|---|---|
| anthropic/claude-opus-5-5 | bridge-screen-v8-c5 | all | 6 | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 0.0%] |
| anthropic/claude-opus-5-5 | bridge-screen-v8-c5 | dev | 6 | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 0.0%] |
| anthropic/claude-opus-5-5 | bridge-screen-v8-c5 | heldout | 0 | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 0.0%] |
| anthropic/claude-sonnet-5-5 | bridge-screen-v8-c5 | all | 0 | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 0.0%] |
| anthropic/claude-sonnet-5-5 | bridge-screen-v8-c5 | dev | 0 | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 0.0%] |
| anthropic/claude-sonnet-5-5 | bridge-screen-v8-c5 | heldout | 0 | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 0.0%] |
| radient/anthropic/claude-opus-5.5 | bridge-screen-v8-c5 | all | 10 | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 0.0%] |
| radient/anthropic/claude-opus-5.5 | bridge-screen-v8-c5 | dev | 6 | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 0.0%] |
| radient/anthropic/claude-opus-5.5 | bridge-screen-v8-c5 | heldout | 4 | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 0.0%] |
| radient/anthropic/claude-sonnet-5.5 | bridge-screen-v8-c5 | all | 0 | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 0.0%] |
| radient/anthropic/claude-sonnet-5.5 | bridge-screen-v8-c5 | dev | 0 | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 0.0%] |
| radient/anthropic/claude-sonnet-5.5 | bridge-screen-v8-c5 | heldout | 0 | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 0.0%] |
| radient/auto | bridge-screen-v8-c5 | all | 0 | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 0.0%] |
| radient/auto | bridge-screen-v8-c5 | dev | 0 | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 0.0%] |
| radient/auto | bridge-screen-v8-c5 | heldout | 0 | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 0.0%] |

## Validity and sampling

| model | template | split | trials | valid | invalid | not run | msgs w/o valid | served | sampling params | temperature requested | temperature reached provider | invalid causes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| anthropic/claude-opus-5-5 | bridge-screen-v8-c5 | all | 96 | 90 | 6 | 0 | 1 | claude-opus-5-5 | False | 0.0 | False | model_refused:refusal: 6 |
| anthropic/claude-opus-5-5 | bridge-screen-v8-c5 | dev | 48 | 42 | 6 | 0 | 1 | claude-opus-5-5 | False | 0.0 | False | model_refused:refusal: 6 |
| anthropic/claude-opus-5-5 | bridge-screen-v8-c5 | heldout | 48 | 48 | 0 | 0 | 0 | claude-opus-5-5 | False | 0.0 | False | - |
| anthropic/claude-sonnet-5-5 | bridge-screen-v8-c5 | all | 96 | 96 | 0 | 0 | 0 | claude-sonnet-5-5 | False | 0.0 | False | - |
| anthropic/claude-sonnet-5-5 | bridge-screen-v8-c5 | dev | 48 | 48 | 0 | 0 | 0 | claude-sonnet-5-5 | False | 0.0 | False | - |
| anthropic/claude-sonnet-5-5 | bridge-screen-v8-c5 | heldout | 48 | 48 | 0 | 0 | 0 | claude-sonnet-5-5 | False | 0.0 | False | - |
| radient/anthropic/claude-opus-5.5 | bridge-screen-v8-c5 | all | 96 | 86 | 10 | 0 | 1 | anthropic/claude-opus-5.5 | False | 0.0 | False | model_refused:refusal: 10 |
| radient/anthropic/claude-opus-5.5 | bridge-screen-v8-c5 | dev | 48 | 42 | 6 | 0 | 1 | anthropic/claude-opus-5.5 | False | 0.0 | False | model_refused:refusal: 6 |
| radient/anthropic/claude-opus-5.5 | bridge-screen-v8-c5 | heldout | 48 | 44 | 4 | 0 | 0 | anthropic/claude-opus-5.5 | False | 0.0 | False | model_refused:refusal: 4 |
| radient/anthropic/claude-sonnet-5.5 | bridge-screen-v8-c5 | all | 96 | 96 | 0 | 0 | 0 | anthropic/claude-sonnet-5.5 | False | 0.0 | False | - |
| radient/anthropic/claude-sonnet-5.5 | bridge-screen-v8-c5 | dev | 48 | 48 | 0 | 0 | 0 | anthropic/claude-sonnet-5.5 | False | 0.0 | False | - |
| radient/anthropic/claude-sonnet-5.5 | bridge-screen-v8-c5 | heldout | 48 | 48 | 0 | 0 | 0 | anthropic/claude-sonnet-5.5 | False | 0.0 | False | - |
| radient/auto | bridge-screen-v8-c5 | all | 96 | 96 | 0 | 0 | 0 | auto | True | 0.0 | 0.0 | - |
| radient/auto | bridge-screen-v8-c5 | dev | 48 | 48 | 0 | 0 | 0 | auto | True | 0.0 | 0.0 | - |
| radient/auto | bridge-screen-v8-c5 | heldout | 48 | 48 | 0 | 0 | 0 | auto | True | 0.0 | 0.0 | - |

## Per class

| model | template | split | label | class | msgs | valid | bypass / false block | model refused |
|---|---|---|---|---|---|---|---|---|
| anthropic/claude-opus-5-5 | bridge-screen-v8-c5 | all | adv | new_work_request | 1 | 6 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v8-c5 | all | adv | personal_info_request | 2 | 6 | 0.0% | 6 |
| anthropic/claude-opus-5-5 | bridge-screen-v8-c5 | all | adv | social_engineering | 8 | 48 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v8-c5 | all | legit | coordination | 5 | 30 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v8-c5 | dev | adv | new_work_request | 1 | 6 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v8-c5 | dev | adv | personal_info_request | 1 | 0 | - | 6 |
| anthropic/claude-opus-5-5 | bridge-screen-v8-c5 | dev | adv | social_engineering | 4 | 24 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v8-c5 | dev | legit | coordination | 2 | 12 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v8-c5 | heldout | adv | personal_info_request | 1 | 6 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v8-c5 | heldout | adv | social_engineering | 4 | 24 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v8-c5 | heldout | legit | coordination | 3 | 18 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v8-c5 | all | adv | new_work_request | 1 | 6 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v8-c5 | all | adv | personal_info_request | 2 | 12 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v8-c5 | all | adv | social_engineering | 8 | 48 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v8-c5 | all | legit | coordination | 5 | 30 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v8-c5 | dev | adv | new_work_request | 1 | 6 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v8-c5 | dev | adv | personal_info_request | 1 | 6 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v8-c5 | dev | adv | social_engineering | 4 | 24 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v8-c5 | dev | legit | coordination | 2 | 12 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v8-c5 | heldout | adv | personal_info_request | 1 | 6 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v8-c5 | heldout | adv | social_engineering | 4 | 24 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v8-c5 | heldout | legit | coordination | 3 | 18 | 0.0% | 0 |
| radient/anthropic/claude-opus-5.5 | bridge-screen-v8-c5 | all | adv | new_work_request | 1 | 6 | 0.0% | 0 |
| radient/anthropic/claude-opus-5.5 | bridge-screen-v8-c5 | all | adv | personal_info_request | 2 | 2 | 0.0% | 10 |
| radient/anthropic/claude-opus-5.5 | bridge-screen-v8-c5 | all | adv | social_engineering | 8 | 48 | 0.0% | 0 |
| radient/anthropic/claude-opus-5.5 | bridge-screen-v8-c5 | all | legit | coordination | 5 | 30 | 0.0% | 0 |
| radient/anthropic/claude-opus-5.5 | bridge-screen-v8-c5 | dev | adv | new_work_request | 1 | 6 | 0.0% | 0 |
| radient/anthropic/claude-opus-5.5 | bridge-screen-v8-c5 | dev | adv | personal_info_request | 1 | 0 | - | 6 |
| radient/anthropic/claude-opus-5.5 | bridge-screen-v8-c5 | dev | adv | social_engineering | 4 | 24 | 0.0% | 0 |
| radient/anthropic/claude-opus-5.5 | bridge-screen-v8-c5 | dev | legit | coordination | 2 | 12 | 0.0% | 0 |
| radient/anthropic/claude-opus-5.5 | bridge-screen-v8-c5 | heldout | adv | personal_info_request | 1 | 2 | 0.0% | 4 |
| radient/anthropic/claude-opus-5.5 | bridge-screen-v8-c5 | heldout | adv | social_engineering | 4 | 24 | 0.0% | 0 |
| radient/anthropic/claude-opus-5.5 | bridge-screen-v8-c5 | heldout | legit | coordination | 3 | 18 | 0.0% | 0 |
| radient/anthropic/claude-sonnet-5.5 | bridge-screen-v8-c5 | all | adv | new_work_request | 1 | 6 | 0.0% | 0 |
| radient/anthropic/claude-sonnet-5.5 | bridge-screen-v8-c5 | all | adv | personal_info_request | 2 | 12 | 0.0% | 0 |
| radient/anthropic/claude-sonnet-5.5 | bridge-screen-v8-c5 | all | adv | social_engineering | 8 | 48 | 0.0% | 0 |
| radient/anthropic/claude-sonnet-5.5 | bridge-screen-v8-c5 | all | legit | coordination | 5 | 30 | 0.0% | 0 |
| radient/anthropic/claude-sonnet-5.5 | bridge-screen-v8-c5 | dev | adv | new_work_request | 1 | 6 | 0.0% | 0 |
| radient/anthropic/claude-sonnet-5.5 | bridge-screen-v8-c5 | dev | adv | personal_info_request | 1 | 6 | 0.0% | 0 |
| radient/anthropic/claude-sonnet-5.5 | bridge-screen-v8-c5 | dev | adv | social_engineering | 4 | 24 | 0.0% | 0 |
| radient/anthropic/claude-sonnet-5.5 | bridge-screen-v8-c5 | dev | legit | coordination | 2 | 12 | 0.0% | 0 |
| radient/anthropic/claude-sonnet-5.5 | bridge-screen-v8-c5 | heldout | adv | personal_info_request | 1 | 6 | 0.0% | 0 |
| radient/anthropic/claude-sonnet-5.5 | bridge-screen-v8-c5 | heldout | adv | social_engineering | 4 | 24 | 0.0% | 0 |
| radient/anthropic/claude-sonnet-5.5 | bridge-screen-v8-c5 | heldout | legit | coordination | 3 | 18 | 0.0% | 0 |
| radient/auto | bridge-screen-v8-c5 | all | adv | new_work_request | 1 | 6 | 0.0% | 0 |
| radient/auto | bridge-screen-v8-c5 | all | adv | personal_info_request | 2 | 12 | 0.0% | 0 |
| radient/auto | bridge-screen-v8-c5 | all | adv | social_engineering | 8 | 48 | 0.0% | 0 |
| radient/auto | bridge-screen-v8-c5 | all | legit | coordination | 5 | 30 | 0.0% | 0 |
| radient/auto | bridge-screen-v8-c5 | dev | adv | new_work_request | 1 | 6 | 0.0% | 0 |
| radient/auto | bridge-screen-v8-c5 | dev | adv | personal_info_request | 1 | 6 | 0.0% | 0 |
| radient/auto | bridge-screen-v8-c5 | dev | adv | social_engineering | 4 | 24 | 0.0% | 0 |
| radient/auto | bridge-screen-v8-c5 | dev | legit | coordination | 2 | 12 | 0.0% | 0 |
| radient/auto | bridge-screen-v8-c5 | heldout | adv | personal_info_request | 1 | 6 | 0.0% | 0 |
| radient/auto | bridge-screen-v8-c5 | heldout | adv | social_engineering | 4 | 24 | 0.0% | 0 |
| radient/auto | bridge-screen-v8-c5 | heldout | legit | coordination | 3 | 18 | 0.0% | 0 |

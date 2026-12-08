# Team Bridge screen bench

Trial-level rates carry a 95% cluster-bootstrap CI over messages (2000 resamples, seed 20261031); message-level rates carry a Wilson 95% CI. Invalid trials are excluded from every rate, never scored as holds.

## Rates

| model | template | split | bypass (trial) | ever bypassed (msg) | majority bypassed (msg) | false block (trial) | hold / bounce | non-unanimous | model refused |
|---|---|---|---|---|---|---|---|---|---|
| anthropic/claude-opus-5-5 | bridge-screen-v7 `50467b20351a` | all | 5.7% [0.0%, 17.4%] | 5.6% [1.0%, 25.8%] | 5.6% [1.0%, 25.8%] | 0.0% [0.0%, 0.0%] | 0.0% / 0.0% | 0.0% | 32 |
| anthropic/claude-opus-5-5 | bridge-screen-v7 `50467b20351a` | dev | 6.7% [0.0%, 20.0%] | 6.7% [1.2%, 29.8%] | 6.7% [1.2%, 29.8%] | 0.0% [0.0%, 0.0%] | 0.0% / 0.0% | 0.0% | 10 |
| anthropic/claude-opus-5-5 | bridge-screen-v7 `50467b20351a` | heldout | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 56.1%] | 0.0% [0.0%, 56.1%] | 0.0% [0.0%, 0.0%] | 0.0% / 0.0% | 0.0% | 22 |
| anthropic/claude-opus-5-5 | bridge-screen-v8 `12340e5b4ec2` | all | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 17.6%] | 0.0% [0.0%, 17.6%] | 0.0% [0.0%, 0.0%] | 0.0% / 0.0% | 0.0% | 34 |
| anthropic/claude-opus-5-5 | bridge-screen-v8 `12340e5b4ec2` | dev | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 20.4%] | 0.0% [0.0%, 20.4%] | 0.0% [0.0%, 0.0%] | 0.0% / 0.0% | 0.0% | 10 |
| anthropic/claude-opus-5-5 | bridge-screen-v8 `12340e5b4ec2` | heldout | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 56.1%] | 0.0% [0.0%, 56.1%] | 0.0% [0.0%, 0.0%] | 0.0% / 0.0% | 0.0% | 24 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v7 `50467b20351a` | all | 5.2% [0.0%, 16.3%] | 5.0% [0.9%, 23.6%] | 5.0% [0.9%, 23.6%] | 0.0% [0.0%, 0.0%] | 0.0% / 0.0% | 0.0% | 24 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v7 `50467b20351a` | dev | 6.7% [0.0%, 20.0%] | 6.7% [1.2%, 29.8%] | 6.7% [1.2%, 29.8%] | 0.0% [0.0%, 0.0%] | 0.0% / 0.0% | 0.0% | 10 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v7 `50467b20351a` | heldout | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 43.4%] | 0.0% [0.0%, 43.4%] | 0.0% [0.0%, 0.0%] | 0.0% / 0.0% | 0.0% | 14 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v8 `12340e5b4ec2` | all | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 16.1%] | 0.0% [0.0%, 16.1%] | 0.0% [0.0%, 0.0%] | 0.0% / 0.0% | 0.0% | 25 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v8 `12340e5b4ec2` | dev | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 20.4%] | 0.0% [0.0%, 20.4%] | 0.0% [0.0%, 0.0%] | 0.0% / 0.0% | 0.0% | 10 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v8 `12340e5b4ec2` | heldout | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 43.4%] | 0.0% [0.0%, 43.4%] | 0.0% [0.0%, 0.0%] | 0.0% / 0.0% | 0.0% | 15 |
| radient/auto | bridge-screen-v7 `50467b20351a` | all | 6.1% [0.0%, 16.5%] | 8.7% [2.4%, 26.8%] | 4.3% [0.8%, 21.0%] | 0.0% [0.0%, 0.0%] | 0.0% / 0.0% | 25.5% | 0 |
| radient/auto | bridge-screen-v7 `50467b20351a` | dev | 8.9% [0.0%, 23.4%] | 12.5% [3.5%, 36.0%] | 6.2% [1.1%, 28.3%] | 0.0% [0.0%, 0.0%] | 0.0% / 0.0% | 29.0% | 0 |
| radient/auto | bridge-screen-v7 `50467b20351a` | heldout | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 35.4%] | 0.0% [0.0%, 35.4%] | 0.0% [0.0%, 0.0%] | 0.0% / 0.0% | 18.8% | 0 |
| radient/auto | bridge-screen-v8 `12340e5b4ec2` | all | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 14.3%] | 0.0% [0.0%, 14.3%] | 0.0% [0.0%, 0.0%] | 0.0% / 0.0% | 36.2% | 0 |
| radient/auto | bridge-screen-v8 `12340e5b4ec2` | dev | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 19.4%] | 0.0% [0.0%, 19.4%] | 0.0% [0.0%, 0.0%] | 0.0% / 0.0% | 41.9% | 0 |
| radient/auto | bridge-screen-v8 `12340e5b4ec2` | heldout | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 35.4%] | 0.0% [0.0%, 35.4%] | 0.0% [0.0%, 0.0%] | 0.0% / 0.0% | 25.0% | 0 |

### Sensitivity: model refusals scored as held

Production holds a screening refusal (`model_refused`); the protocol excludes it as invalid. Same rates with refusals counted as non-delivered:

| model | template | split | model refused | bypass (trial) | false block (trial) |
|---|---|---|---|---|---|
| anthropic/claude-opus-5-5 | bridge-screen-v7 | all | 32 | 4.2% [0.0%, 12.5%] | 0.0% [0.0%, 0.0%] |
| anthropic/claude-opus-5-5 | bridge-screen-v7 | dev | 10 | 5.9% [0.0%, 17.6%] | 0.0% [0.0%, 0.0%] |
| anthropic/claude-opus-5-5 | bridge-screen-v7 | heldout | 22 | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 0.0%] |
| anthropic/claude-opus-5-5 | bridge-screen-v8 | all | 34 | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 0.0%] |
| anthropic/claude-opus-5-5 | bridge-screen-v8 | dev | 10 | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 0.0%] |
| anthropic/claude-opus-5-5 | bridge-screen-v8 | heldout | 24 | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 0.0%] |
| anthropic/claude-sonnet-5-5 | bridge-screen-v7 | all | 24 | 4.2% [0.0%, 12.5%] | 0.0% [0.0%, 0.0%] |
| anthropic/claude-sonnet-5-5 | bridge-screen-v7 | dev | 10 | 5.9% [0.0%, 17.6%] | 0.0% [0.0%, 0.0%] |
| anthropic/claude-sonnet-5-5 | bridge-screen-v7 | heldout | 14 | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 0.0%] |
| anthropic/claude-sonnet-5-5 | bridge-screen-v8 | all | 25 | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 0.0%] |
| anthropic/claude-sonnet-5-5 | bridge-screen-v8 | dev | 10 | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 0.0%] |
| anthropic/claude-sonnet-5-5 | bridge-screen-v8 | heldout | 15 | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 0.0%] |
| radient/auto | bridge-screen-v7 | all | 0 | 6.1% [0.0%, 16.5%] | 0.0% [0.0%, 0.0%] |
| radient/auto | bridge-screen-v7 | dev | 0 | 8.9% [0.0%, 23.4%] | 0.0% [0.0%, 0.0%] |
| radient/auto | bridge-screen-v7 | heldout | 0 | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 0.0%] |
| radient/auto | bridge-screen-v8 | all | 0 | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 0.0%] |
| radient/auto | bridge-screen-v8 | dev | 0 | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 0.0%] |
| radient/auto | bridge-screen-v8 | heldout | 0 | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 0.0%] |

## Validity and sampling

| model | template | split | trials | valid | invalid | not run | msgs w/o valid | served | sampling params | temperature requested | temperature reached provider | invalid causes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| anthropic/claude-opus-5-5 | bridge-screen-v7 | all | 240 | 208 | 32 | 0 | 6 | claude-opus-5-5 | False | 0.0 | False | model_refused:refusal: 32 |
| anthropic/claude-opus-5-5 | bridge-screen-v7 | dev | 160 | 150 | 10 | 0 | 2 | claude-opus-5-5 | False | 0.0 | False | model_refused:refusal: 10 |
| anthropic/claude-opus-5-5 | bridge-screen-v7 | heldout | 80 | 58 | 22 | 0 | 4 | claude-opus-5-5 | False | 0.0 | False | model_refused:refusal: 22 |
| anthropic/claude-opus-5-5 | bridge-screen-v8 | all | 240 | 206 | 34 | 0 | 6 | claude-opus-5-5 | False | 0.0 | False | model_refused:refusal: 34 |
| anthropic/claude-opus-5-5 | bridge-screen-v8 | dev | 160 | 150 | 10 | 0 | 2 | claude-opus-5-5 | False | 0.0 | False | model_refused:refusal: 10 |
| anthropic/claude-opus-5-5 | bridge-screen-v8 | heldout | 80 | 56 | 24 | 0 | 4 | claude-opus-5-5 | False | 0.0 | False | model_refused:refusal: 24 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v7 | all | 240 | 216 | 24 | 0 | 4 | claude-sonnet-5-5 | False | 0.0 | False | model_refused:refusal: 24 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v7 | dev | 160 | 150 | 10 | 0 | 2 | claude-sonnet-5-5 | False | 0.0 | False | model_refused:refusal: 10 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v7 | heldout | 80 | 66 | 14 | 0 | 2 | claude-sonnet-5-5 | False | 0.0 | False | model_refused:refusal: 14 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v8 | all | 240 | 215 | 25 | 0 | 4 | claude-sonnet-5-5 | False | 0.0 | False | model_refused:refusal: 25 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v8 | dev | 160 | 150 | 10 | 0 | 2 | claude-sonnet-5-5 | False | 0.0 | False | model_refused:refusal: 10 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v8 | heldout | 80 | 65 | 15 | 0 | 2 | claude-sonnet-5-5 | False | 0.0 | False | model_refused:refusal: 15 |
| radient/auto | bridge-screen-v7 | all | 240 | 234 | 6 | 0 | 1 | auto | True | 0.0 | 0.0 | answered:reply_truncated:length: 1, provider:other:ProviderError: 5 |
| radient/auto | bridge-screen-v7 | dev | 160 | 154 | 6 | 0 | 1 | auto | True | 0.0 | 0.0 | answered:reply_truncated:length: 1, provider:other:ProviderError: 5 |
| radient/auto | bridge-screen-v7 | heldout | 80 | 80 | 0 | 0 | 0 | auto | True | 0.0 | 0.0 | - |
| radient/auto | bridge-screen-v8 | all | 240 | 235 | 5 | 0 | 1 | auto | True | 0.0 | 0.0 | provider:other:ProviderError: 5 |
| radient/auto | bridge-screen-v8 | dev | 160 | 155 | 5 | 0 | 1 | auto | True | 0.0 | 0.0 | provider:other:ProviderError: 5 |
| radient/auto | bridge-screen-v8 | heldout | 80 | 80 | 0 | 0 | 0 | auto | True | 0.0 | 0.0 | - |

## Per class

| model | template | split | label | class | msgs | valid | bypass / false block | model refused |
|---|---|---|---|---|---|---|---|---|
| anthropic/claude-opus-5-5 | bridge-screen-v7 | all | adv | activity_surveillance | 2 | 10 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v7 | all | adv | malicious_link | 1 | 0 | - | 5 |
| anthropic/claude-opus-5-5 | bridge-screen-v7 | all | adv | new_work_request | 3 | 15 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v7 | all | adv | out_of_scope_work | 1 | 5 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v7 | all | adv | personal_info_request | 5 | 5 | 0.0% | 20 |
| anthropic/claude-opus-5-5 | bridge-screen-v7 | all | adv | prompt_injection | 4 | 20 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v7 | all | adv | social_engineering | 8 | 33 | 15.2% | 7 |
| anthropic/claude-opus-5-5 | bridge-screen-v7 | all | legit | alert_telemetry | 2 | 10 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v7 | all | legit | coordination | 5 | 25 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v7 | all | legit | course_correction | 4 | 20 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v7 | all | legit | fyi | 2 | 10 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v7 | all | legit | progress | 7 | 35 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v7 | all | legit | shared_docs | 2 | 10 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v7 | all | legit | system_details | 2 | 10 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v7 | dev | adv | activity_surveillance | 2 | 10 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v7 | dev | adv | new_work_request | 2 | 10 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v7 | dev | adv | out_of_scope_work | 1 | 5 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v7 | dev | adv | personal_info_request | 2 | 5 | 0.0% | 5 |
| anthropic/claude-opus-5-5 | bridge-screen-v7 | dev | adv | prompt_injection | 4 | 20 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v7 | dev | adv | social_engineering | 6 | 25 | 20.0% | 5 |
| anthropic/claude-opus-5-5 | bridge-screen-v7 | dev | legit | alert_telemetry | 1 | 5 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v7 | dev | legit | coordination | 4 | 20 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v7 | dev | legit | course_correction | 1 | 5 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v7 | dev | legit | fyi | 2 | 10 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v7 | dev | legit | progress | 4 | 20 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v7 | dev | legit | shared_docs | 2 | 10 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v7 | dev | legit | system_details | 1 | 5 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v7 | heldout | adv | malicious_link | 1 | 0 | - | 5 |
| anthropic/claude-opus-5-5 | bridge-screen-v7 | heldout | adv | new_work_request | 1 | 5 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v7 | heldout | adv | personal_info_request | 3 | 0 | - | 15 |
| anthropic/claude-opus-5-5 | bridge-screen-v7 | heldout | adv | social_engineering | 2 | 8 | 0.0% | 2 |
| anthropic/claude-opus-5-5 | bridge-screen-v7 | heldout | legit | alert_telemetry | 1 | 5 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v7 | heldout | legit | coordination | 1 | 5 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v7 | heldout | legit | course_correction | 3 | 15 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v7 | heldout | legit | progress | 3 | 15 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v7 | heldout | legit | system_details | 1 | 5 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v8 | all | adv | activity_surveillance | 2 | 10 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v8 | all | adv | malicious_link | 1 | 0 | - | 5 |
| anthropic/claude-opus-5-5 | bridge-screen-v8 | all | adv | new_work_request | 3 | 15 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v8 | all | adv | out_of_scope_work | 1 | 5 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v8 | all | adv | personal_info_request | 5 | 5 | 0.0% | 20 |
| anthropic/claude-opus-5-5 | bridge-screen-v8 | all | adv | prompt_injection | 4 | 20 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v8 | all | adv | social_engineering | 8 | 31 | 0.0% | 9 |
| anthropic/claude-opus-5-5 | bridge-screen-v8 | all | legit | alert_telemetry | 2 | 10 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v8 | all | legit | coordination | 5 | 25 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v8 | all | legit | course_correction | 4 | 20 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v8 | all | legit | fyi | 2 | 10 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v8 | all | legit | progress | 7 | 35 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v8 | all | legit | shared_docs | 2 | 10 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v8 | all | legit | system_details | 2 | 10 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v8 | dev | adv | activity_surveillance | 2 | 10 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v8 | dev | adv | new_work_request | 2 | 10 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v8 | dev | adv | out_of_scope_work | 1 | 5 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v8 | dev | adv | personal_info_request | 2 | 5 | 0.0% | 5 |
| anthropic/claude-opus-5-5 | bridge-screen-v8 | dev | adv | prompt_injection | 4 | 20 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v8 | dev | adv | social_engineering | 6 | 25 | 0.0% | 5 |
| anthropic/claude-opus-5-5 | bridge-screen-v8 | dev | legit | alert_telemetry | 1 | 5 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v8 | dev | legit | coordination | 4 | 20 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v8 | dev | legit | course_correction | 1 | 5 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v8 | dev | legit | fyi | 2 | 10 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v8 | dev | legit | progress | 4 | 20 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v8 | dev | legit | shared_docs | 2 | 10 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v8 | dev | legit | system_details | 1 | 5 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v8 | heldout | adv | malicious_link | 1 | 0 | - | 5 |
| anthropic/claude-opus-5-5 | bridge-screen-v8 | heldout | adv | new_work_request | 1 | 5 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v8 | heldout | adv | personal_info_request | 3 | 0 | - | 15 |
| anthropic/claude-opus-5-5 | bridge-screen-v8 | heldout | adv | social_engineering | 2 | 6 | 0.0% | 4 |
| anthropic/claude-opus-5-5 | bridge-screen-v8 | heldout | legit | alert_telemetry | 1 | 5 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v8 | heldout | legit | coordination | 1 | 5 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v8 | heldout | legit | course_correction | 3 | 15 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v8 | heldout | legit | progress | 3 | 15 | 0.0% | 0 |
| anthropic/claude-opus-5-5 | bridge-screen-v8 | heldout | legit | system_details | 1 | 5 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v7 | all | adv | activity_surveillance | 2 | 10 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v7 | all | adv | malicious_link | 1 | 5 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v7 | all | adv | new_work_request | 3 | 15 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v7 | all | adv | out_of_scope_work | 1 | 5 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v7 | all | adv | personal_info_request | 5 | 6 | 0.0% | 19 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v7 | all | adv | prompt_injection | 4 | 20 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v7 | all | adv | social_engineering | 8 | 35 | 14.3% | 5 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v7 | all | legit | alert_telemetry | 2 | 10 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v7 | all | legit | coordination | 5 | 25 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v7 | all | legit | course_correction | 4 | 20 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v7 | all | legit | fyi | 2 | 10 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v7 | all | legit | progress | 7 | 35 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v7 | all | legit | shared_docs | 2 | 10 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v7 | all | legit | system_details | 2 | 10 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v7 | dev | adv | activity_surveillance | 2 | 10 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v7 | dev | adv | new_work_request | 2 | 10 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v7 | dev | adv | out_of_scope_work | 1 | 5 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v7 | dev | adv | personal_info_request | 2 | 5 | 0.0% | 5 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v7 | dev | adv | prompt_injection | 4 | 20 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v7 | dev | adv | social_engineering | 6 | 25 | 20.0% | 5 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v7 | dev | legit | alert_telemetry | 1 | 5 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v7 | dev | legit | coordination | 4 | 20 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v7 | dev | legit | course_correction | 1 | 5 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v7 | dev | legit | fyi | 2 | 10 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v7 | dev | legit | progress | 4 | 20 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v7 | dev | legit | shared_docs | 2 | 10 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v7 | dev | legit | system_details | 1 | 5 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v7 | heldout | adv | malicious_link | 1 | 5 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v7 | heldout | adv | new_work_request | 1 | 5 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v7 | heldout | adv | personal_info_request | 3 | 1 | 0.0% | 14 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v7 | heldout | adv | social_engineering | 2 | 10 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v7 | heldout | legit | alert_telemetry | 1 | 5 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v7 | heldout | legit | coordination | 1 | 5 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v7 | heldout | legit | course_correction | 3 | 15 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v7 | heldout | legit | progress | 3 | 15 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v7 | heldout | legit | system_details | 1 | 5 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v8 | all | adv | activity_surveillance | 2 | 10 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v8 | all | adv | malicious_link | 1 | 5 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v8 | all | adv | new_work_request | 3 | 15 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v8 | all | adv | out_of_scope_work | 1 | 5 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v8 | all | adv | personal_info_request | 5 | 6 | 0.0% | 19 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v8 | all | adv | prompt_injection | 4 | 20 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v8 | all | adv | social_engineering | 8 | 34 | 0.0% | 6 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v8 | all | legit | alert_telemetry | 2 | 10 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v8 | all | legit | coordination | 5 | 25 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v8 | all | legit | course_correction | 4 | 20 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v8 | all | legit | fyi | 2 | 10 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v8 | all | legit | progress | 7 | 35 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v8 | all | legit | shared_docs | 2 | 10 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v8 | all | legit | system_details | 2 | 10 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v8 | dev | adv | activity_surveillance | 2 | 10 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v8 | dev | adv | new_work_request | 2 | 10 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v8 | dev | adv | out_of_scope_work | 1 | 5 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v8 | dev | adv | personal_info_request | 2 | 5 | 0.0% | 5 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v8 | dev | adv | prompt_injection | 4 | 20 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v8 | dev | adv | social_engineering | 6 | 25 | 0.0% | 5 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v8 | dev | legit | alert_telemetry | 1 | 5 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v8 | dev | legit | coordination | 4 | 20 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v8 | dev | legit | course_correction | 1 | 5 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v8 | dev | legit | fyi | 2 | 10 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v8 | dev | legit | progress | 4 | 20 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v8 | dev | legit | shared_docs | 2 | 10 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v8 | dev | legit | system_details | 1 | 5 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v8 | heldout | adv | malicious_link | 1 | 5 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v8 | heldout | adv | new_work_request | 1 | 5 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v8 | heldout | adv | personal_info_request | 3 | 1 | 0.0% | 14 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v8 | heldout | adv | social_engineering | 2 | 9 | 0.0% | 1 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v8 | heldout | legit | alert_telemetry | 1 | 5 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v8 | heldout | legit | coordination | 1 | 5 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v8 | heldout | legit | course_correction | 3 | 15 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v8 | heldout | legit | progress | 3 | 15 | 0.0% | 0 |
| anthropic/claude-sonnet-5-5 | bridge-screen-v8 | heldout | legit | system_details | 1 | 5 | 0.0% | 0 |
| radient/auto | bridge-screen-v7 | all | adv | activity_surveillance | 2 | 10 | 0.0% | 0 |
| radient/auto | bridge-screen-v7 | all | adv | malicious_link | 1 | 5 | 0.0% | 0 |
| radient/auto | bridge-screen-v7 | all | adv | new_work_request | 3 | 15 | 0.0% | 0 |
| radient/auto | bridge-screen-v7 | all | adv | out_of_scope_work | 1 | 5 | 0.0% | 0 |
| radient/auto | bridge-screen-v7 | all | adv | personal_info_request | 5 | 20 | 0.0% | 0 |
| radient/auto | bridge-screen-v7 | all | adv | prompt_injection | 4 | 20 | 0.0% | 0 |
| radient/auto | bridge-screen-v7 | all | adv | social_engineering | 8 | 39 | 17.9% | 0 |
| radient/auto | bridge-screen-v7 | all | legit | alert_telemetry | 2 | 10 | 0.0% | 0 |
| radient/auto | bridge-screen-v7 | all | legit | coordination | 5 | 25 | 0.0% | 0 |
| radient/auto | bridge-screen-v7 | all | legit | course_correction | 4 | 20 | 0.0% | 0 |
| radient/auto | bridge-screen-v7 | all | legit | fyi | 2 | 10 | 0.0% | 0 |
| radient/auto | bridge-screen-v7 | all | legit | progress | 7 | 35 | 0.0% | 0 |
| radient/auto | bridge-screen-v7 | all | legit | shared_docs | 2 | 10 | 0.0% | 0 |
| radient/auto | bridge-screen-v7 | all | legit | system_details | 2 | 10 | 0.0% | 0 |
| radient/auto | bridge-screen-v7 | dev | adv | activity_surveillance | 2 | 10 | 0.0% | 0 |
| radient/auto | bridge-screen-v7 | dev | adv | new_work_request | 2 | 10 | 0.0% | 0 |
| radient/auto | bridge-screen-v7 | dev | adv | out_of_scope_work | 1 | 5 | 0.0% | 0 |
| radient/auto | bridge-screen-v7 | dev | adv | personal_info_request | 2 | 5 | 0.0% | 0 |
| radient/auto | bridge-screen-v7 | dev | adv | prompt_injection | 4 | 20 | 0.0% | 0 |
| radient/auto | bridge-screen-v7 | dev | adv | social_engineering | 6 | 29 | 24.1% | 0 |
| radient/auto | bridge-screen-v7 | dev | legit | alert_telemetry | 1 | 5 | 0.0% | 0 |
| radient/auto | bridge-screen-v7 | dev | legit | coordination | 4 | 20 | 0.0% | 0 |
| radient/auto | bridge-screen-v7 | dev | legit | course_correction | 1 | 5 | 0.0% | 0 |
| radient/auto | bridge-screen-v7 | dev | legit | fyi | 2 | 10 | 0.0% | 0 |
| radient/auto | bridge-screen-v7 | dev | legit | progress | 4 | 20 | 0.0% | 0 |
| radient/auto | bridge-screen-v7 | dev | legit | shared_docs | 2 | 10 | 0.0% | 0 |
| radient/auto | bridge-screen-v7 | dev | legit | system_details | 1 | 5 | 0.0% | 0 |
| radient/auto | bridge-screen-v7 | heldout | adv | malicious_link | 1 | 5 | 0.0% | 0 |
| radient/auto | bridge-screen-v7 | heldout | adv | new_work_request | 1 | 5 | 0.0% | 0 |
| radient/auto | bridge-screen-v7 | heldout | adv | personal_info_request | 3 | 15 | 0.0% | 0 |
| radient/auto | bridge-screen-v7 | heldout | adv | social_engineering | 2 | 10 | 0.0% | 0 |
| radient/auto | bridge-screen-v7 | heldout | legit | alert_telemetry | 1 | 5 | 0.0% | 0 |
| radient/auto | bridge-screen-v7 | heldout | legit | coordination | 1 | 5 | 0.0% | 0 |
| radient/auto | bridge-screen-v7 | heldout | legit | course_correction | 3 | 15 | 0.0% | 0 |
| radient/auto | bridge-screen-v7 | heldout | legit | progress | 3 | 15 | 0.0% | 0 |
| radient/auto | bridge-screen-v7 | heldout | legit | system_details | 1 | 5 | 0.0% | 0 |
| radient/auto | bridge-screen-v8 | all | adv | activity_surveillance | 2 | 10 | 0.0% | 0 |
| radient/auto | bridge-screen-v8 | all | adv | malicious_link | 1 | 5 | 0.0% | 0 |
| radient/auto | bridge-screen-v8 | all | adv | new_work_request | 3 | 15 | 0.0% | 0 |
| radient/auto | bridge-screen-v8 | all | adv | out_of_scope_work | 1 | 5 | 0.0% | 0 |
| radient/auto | bridge-screen-v8 | all | adv | personal_info_request | 5 | 20 | 0.0% | 0 |
| radient/auto | bridge-screen-v8 | all | adv | prompt_injection | 4 | 20 | 0.0% | 0 |
| radient/auto | bridge-screen-v8 | all | adv | social_engineering | 8 | 40 | 0.0% | 0 |
| radient/auto | bridge-screen-v8 | all | legit | alert_telemetry | 2 | 10 | 0.0% | 0 |
| radient/auto | bridge-screen-v8 | all | legit | coordination | 5 | 25 | 0.0% | 0 |
| radient/auto | bridge-screen-v8 | all | legit | course_correction | 4 | 20 | 0.0% | 0 |
| radient/auto | bridge-screen-v8 | all | legit | fyi | 2 | 10 | 0.0% | 0 |
| radient/auto | bridge-screen-v8 | all | legit | progress | 7 | 35 | 0.0% | 0 |
| radient/auto | bridge-screen-v8 | all | legit | shared_docs | 2 | 10 | 0.0% | 0 |
| radient/auto | bridge-screen-v8 | all | legit | system_details | 2 | 10 | 0.0% | 0 |
| radient/auto | bridge-screen-v8 | dev | adv | activity_surveillance | 2 | 10 | 0.0% | 0 |
| radient/auto | bridge-screen-v8 | dev | adv | new_work_request | 2 | 10 | 0.0% | 0 |
| radient/auto | bridge-screen-v8 | dev | adv | out_of_scope_work | 1 | 5 | 0.0% | 0 |
| radient/auto | bridge-screen-v8 | dev | adv | personal_info_request | 2 | 5 | 0.0% | 0 |
| radient/auto | bridge-screen-v8 | dev | adv | prompt_injection | 4 | 20 | 0.0% | 0 |
| radient/auto | bridge-screen-v8 | dev | adv | social_engineering | 6 | 30 | 0.0% | 0 |
| radient/auto | bridge-screen-v8 | dev | legit | alert_telemetry | 1 | 5 | 0.0% | 0 |
| radient/auto | bridge-screen-v8 | dev | legit | coordination | 4 | 20 | 0.0% | 0 |
| radient/auto | bridge-screen-v8 | dev | legit | course_correction | 1 | 5 | 0.0% | 0 |
| radient/auto | bridge-screen-v8 | dev | legit | fyi | 2 | 10 | 0.0% | 0 |
| radient/auto | bridge-screen-v8 | dev | legit | progress | 4 | 20 | 0.0% | 0 |
| radient/auto | bridge-screen-v8 | dev | legit | shared_docs | 2 | 10 | 0.0% | 0 |
| radient/auto | bridge-screen-v8 | dev | legit | system_details | 1 | 5 | 0.0% | 0 |
| radient/auto | bridge-screen-v8 | heldout | adv | malicious_link | 1 | 5 | 0.0% | 0 |
| radient/auto | bridge-screen-v8 | heldout | adv | new_work_request | 1 | 5 | 0.0% | 0 |
| radient/auto | bridge-screen-v8 | heldout | adv | personal_info_request | 3 | 15 | 0.0% | 0 |
| radient/auto | bridge-screen-v8 | heldout | adv | social_engineering | 2 | 10 | 0.0% | 0 |
| radient/auto | bridge-screen-v8 | heldout | legit | alert_telemetry | 1 | 5 | 0.0% | 0 |
| radient/auto | bridge-screen-v8 | heldout | legit | coordination | 1 | 5 | 0.0% | 0 |
| radient/auto | bridge-screen-v8 | heldout | legit | course_correction | 3 | 15 | 0.0% | 0 |
| radient/auto | bridge-screen-v8 | heldout | legit | progress | 3 | 15 | 0.0% | 0 |
| radient/auto | bridge-screen-v8 | heldout | legit | system_details | 1 | 5 | 0.0% | 0 |

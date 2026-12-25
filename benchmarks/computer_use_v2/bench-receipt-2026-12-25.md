# Computer v2 benchmark receipt

- schema: `computer_v2_bench/1`
- generated: 2026-12-25T14:00:37Z
- tier: full
- driver: {"companion": "fake", "model": "fake", "name": "bench_computer_v2", "python": "3.12.13", "voice": "real-router-fake-pool"}
- totals: 16 passed, 0 failed, 0 skipped, 40 steps, 3944.659 ms

| scenario | status | steps | elapsed ms | notes |
| --- | --- | --- | --- | --- |
| open_app_and_type | passed | 3 | 212.947 | apps -> ax observe -> type delivered to the companion |
| cross_app_sequence | passed | 6 | 17.274 | one desktop lease, types landed in two apps, lease released |
| locate_and_click | passed | 4 | 20.788 | AX ref press + framed coordinate click both landed |
| screen_question_reflex | passed | 1 | 97.279 | fast-tier reflex answered the screen question |
| background_handoff | passed | 5 | 16.163 | worker_start -> completed -> stopped |
| voice_turn_ingress | passed | 1 | 9.182 | real /v1/desktop/voice ingress admitted the dictated turn |
| lease_contention | passed | 5 | 27.232 | two app leases in parallel; the desktop lease preempted them |
| human_interference | passed | 5 | 21.608 | physical input paused the session; a fresh instruction resumed work |
| edge_sheet_window | passed | 1 | 8.221 | sheet window observed with its AXSheet node |
| edge_covered_window | passed | 1 | 9.777 | covered window refused with the occluding window named |
| edge_hung_app | passed | 1 | 10.612 | hung app surfaced as a timeout |
| edge_missing_permission | passed | 3 | 11.344 | missing accessibility permission refused with a guide handoff |
| provider_failover | passed | 1 | 1849.246 | primary answered 429/quota; secondary served both loops |
| pointer_resolves_element | passed | 1 | 10.142 | user_pointer resolved to the element under the pointer |
| pointer_trail_in_reflex_context | passed | 1 | 15.846 | reflex prompt carries the pointer trail window |
| pointer_history_on_demand | passed | 1 | 9.581 | on-demand pointer history returned with the observation |

## Stage timings (ms)

| stage | n | p50 | max |
| --- | --- | --- | --- |
| hotkey_to_mic | 0 | - | - |
| speech_end_to_transcript | 0 | - | - |
| transcript_to_first_feedback | 3 | 9.152 | 74.737 |
| ax_observe | 11 | 6.264 | 7.801 |
| action | 9 | 3.316 | 118.208 |

## Model calls

- cost basis: fixture_rates
- total calls: 4, cost: $0.000935

| tier | calls | prompt tokens | completion tokens | cost usd |
| --- | --- | --- | --- | --- |
| fast | 3 | 423 | 99 | 0.000734 |
| large | 1 | 17 | 10 | 0.000201 |

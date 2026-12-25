# Local Operator GitHub metrics feed (`metrics-data`)

Machine-generated hourly snapshot of public repository stars and GitHub Traffic API series
(`github-metrics.json`). Consumed read-only over HTTPS by Radient `agent-server`'s user-metrics
collectors to backfill GitHub views and star history beyond GitHub's 14-day Traffic API window.

Published by `com.damian.lop-github-metrics` (local `launchd`) and `.github/workflows/metrics-snapshot.yml`.
Do not merge this branch into `main`.

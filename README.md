# Evidence for PR #4722 — TUI subagent composer (§4)

Frames rendered with the real OperatorApp (run_test + save_capture, env -u NO_COLOR TERM=xterm-256color, isolated HOME/config).
before-* at c83ff8ae8567 (merge base); after-* and real-* at 134ef057701e.
real-* come from attach_shot.py.txt: a real owner Session behind the production RuntimeServer, the production AttachedSession over a loopback socket, child launched via Session._launch_subagent.
Never merge this branch.

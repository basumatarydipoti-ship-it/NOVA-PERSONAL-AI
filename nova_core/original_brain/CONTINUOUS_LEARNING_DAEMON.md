# NOVA 24/7 study preparation service

This service is the first always-on layer for the isolated original brain. It is
not an autonomous tutor and must not be described as continuous neural learning.

## What it does
- Runs as a supervised background process and restarts after an unexpected exit.
- Polls a local approved-material inbox every five minutes.
- Imports only JSONL rows accepted by `ContinuousLearningLoop`, including the
  explicit `approved_for_study: true` marker, HTTPS provenance, Hindi/English
  language marker, and supported licence.
- Uses SQLite for durable material, task, and attempt records.
- Writes an atomic heartbeat/state report after each cycle.
- Stops cleanly on SIGTERM/SIGINT.

## What it does not do
- It does not download or approve content.
- It does not generate its own answers or semantically grade them.
- It does not train neural weights, promote checkpoints, access production, or
  change the Gemini-backed service.

## Local smoke test
```bash
python -m nova_core.original_brain.learning_daemon --once \
  --database /tmp/nova-study/study.sqlite3 \
  --approved-dir /tmp/nova-study/approved \
  --state-file /tmp/nova-study/state.json
```

## Linux systemd deployment
Review and adapt `deploy/nova-learning-daemon.service` for the actual host,
install it as `/etc/systemd/system/nova-learning-daemon.service`, ensure the
`nova` service account owns `/var/lib/nova`, then run:

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now nova-learning-daemon
sudo systemctl status nova-learning-daemon
journalctl -u nova-learning-daemon -f
```

Do not deploy this unit to the production NOVA service. Use a separate isolated
host or VM. The unit's CPU and memory limits are conservative starting points,
not guarantees; tune them to the host. The process is 24/7-capable only while
the host is available and powered.

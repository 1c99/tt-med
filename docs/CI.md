# Device CI and speed baselines

`tt-med ci-device` and `tt-med bench` run every port on a p150a host. They complement the host-only GitHub CI
(`.github/workflows/ci.yml`), which has no card. Each port describes its own runs in `packaging/ci/suite.yaml`, and
tt-med holds no per-port knowledge.

## The port manifest

`packaging/ci/suite.yaml` in each port has three parts:

- `device_suite`: the pytest invocations of the port's device tests, the same commands as its published p150a runs.
  tt-med adds `-p no:cacheprovider -rA --junitxml=...`.
- `expected_failures`: device tests that fail and that the card already says fail. Each entry names the step, the test
  (`<module>::<name>`, `*` is the only wildcard) and a quote from the card's `limitations`. A host test
  (`tests/test_port_suites.py`) checks that every quote is in the card.
- `bench`: commands that write a result file (`{out}`) with the card's N, and the card speed numbers read from it.

Placeholders: `{repo}` is the port clone, `{data}` is `$TT_MED_DATA_ROOT/<port>` (default `~/data/<port>`), `{out}` is
the output of the step or run, and `$VAR` comes from the environment. A step or run marked `ram: true` also holds the
host RAM lock.

## tt-med ci-device

```bash
source $TT_METAL_HOME/python_env/bin/activate
export TT_METAL_HOME TT_LOGGER_LEVEL=error LOGURU_LEVEL=WARNING TT_MED_PORTS_ROOT=~/ports
tt-med ci-device --out ci/$(date -u +%F)            # every port with a manifest
tt-med ci-device --ports rad-dino-p150 --list       # print the steps, run nothing
```

- It refuses to start (exit 2) unless `git -C $TT_METAL_HOME rev-parse HEAD` is the pinned tt-metal
  `18b718f8cc9c9f15ecec754e28489d1dc915dd81`, the version every published number was measured with.
- Each step holds the card lock (`--lock`, default `~/.p150.lock`, the lock `flock ~/.p150.lock <cmd>` takes) only
  while it runs, so other card jobs can run between steps.
- A failing test is EXPECTED only when the manifest lists it. Any other failure fails the run (exit 1). So do any
  error (setup or teardown, a listed test included), a crash, a timeout, a missing junit file and "no tests
  collected". An expected failure that passes is reported but
  does not fail the run, because the card may then be stale.
- Output: `summary.json`, `summary.md`, `junit.xml` (every step merged), `junit/<port>.<step>.xml` and
  `logs/<port>.<step>.log`. The home directory is written as `~`, and the host name as `--host-label`.

## tt-med bench

```bash
tt-med bench --out bench/$(date -u +%F)                     # one run per command, against the baselines
tt-med bench --repeat 2 --record-floor --out bench/aa       # A/A: store each metric's noise floor in the baselines
tt-med bench --seed-baselines --host-label <host>           # rewrite the baselines from the cited evidence (no card)
```

- **Baseline.** `packaging/ci/bench_baseline.json` holds one value per metric. The value is read from the committed
  evidence file the manifest cites, and `tests/test_port_suites.py` checks that the two are equal. The published
  evidence runs did not record AICLK, so the baselines carry `aiclk_mhz: null`.
- **Threshold.** A metric fails as REGRESSION when it is more than 15% slower than its baseline. For a throughput,
  slower means more than 15% below. A metric with no baseline fails as NO_BASELINE.
- **AICLK.** It is read from `/sys/class/tenstorrent/tenstorrent!0/tt_aiclk` before each run (idle) and every 0.25 s
  during it. Each run records the minimum, median and maximum.
- **Host load.** Before each run, bench waits up to 4 minutes for the 1-minute load average to fall to 2.0. It
  records the load before and after the run. If the host is still busy, the run is INCONCLUSIVE and fails.
- **A/A noise floor.** With `--repeat 2` or more, each command runs that many times back to back under one hold of
  the lock. The spread between repeats is the noise floor. A metric whose floor reaches 15% is NOISY, because the
  gate cannot resolve it there, and the run fails. `--record-floor` writes the floor into the baseline file.

## Scheduling on a borrowed host

There is no GitHub self-hosted runner. A host that runs the suite regularly can use cron or a systemd user timer.
Neither is installed by tt-med. Both write into a dated folder and leave the result in its `summary.md`.

```cron
# crontab -e: every Sunday 02:00, device suite then bench
0 2 * * 0  bash -lc 'source ~/tt-metal/python_env/bin/activate && export TT_METAL_HOME=~/tt-metal TT_MED_PORTS_ROOT=~/ports TT_LOGGER_LEVEL=error LOGURU_LEVEL=WARNING && d=~/tt-med-ci/$(date -u +\%F) && mkdir -p $d && tt-med ci-device --out $d/ci-device > $d/ci.log 2>&1; tt-med bench --out $d/bench > $d/bench.log 2>&1'
```

```ini
# ~/.config/systemd/user/tt-med-ci.service
[Unit]
Description=tt-med device suite and speed bench

[Service]
Type=oneshot
ExecStart=/bin/bash -lc 'source %h/tt-metal/python_env/bin/activate && export TT_METAL_HOME=%h/tt-metal TT_MED_PORTS_ROOT=%h/ports TT_LOGGER_LEVEL=error LOGURU_LEVEL=WARNING && d=%h/tt-med-ci/$(date -u +%%F) && mkdir -p $d && tt-med ci-device --out $d/ci-device; tt-med bench --out $d/bench'

# ~/.config/systemd/user/tt-med-ci.timer
[Unit]
Description=Weekly tt-med device CI

[Timer]
OnCalendar=Sun 02:00
Persistent=true

[Install]
WantedBy=timers.target
```

To enable the timer, run `systemctl --user daemon-reload && systemctl --user enable --now tt-med-ci.timer`. Add
`loginctl enable-linger $USER` if it should also run while nobody is logged in.

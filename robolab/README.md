# silos-0 on RoboLab

Client and policy server for **silos-0** (run name `sol200-flagshipv3b`), evaluated on 120 RoboLab tasks with 10 environments per task (1,200 episodes). The policy uses an API-hosted GPT-6.1 Sol planner, three RGB views, proprioception, stereo localization and analytical motion tools. It does not use a VLA or downloadable model checkpoint.

[Results and recordings](https://huggingface.co/datasets/TabTabTab/robolab-silos-0) · [Submission archive](https://huggingface.co/datasets/TabTabTab/robolab-silos-0/resolve/main/sol200-flagshipv3b-public-review.tar?download=true)

## API access: your endpoint or ours

You may supply your own compatible **LLM API endpoint and API key**. The endpoint must serve the OpenAI Responses protocol (`POST /responses`), vision inputs, function tools, high reasoning effort and the submitted model **`gpt-6.1-sol`**. An endpoint that only implements chat completions is not sufficient.

**If you do not have access, endpoint details and evaluation credentials will be shared privately with the organizers.** Contact the submission authors through the submission correspondence. Do not put keys in GitHub issues, pull requests or public files. Access to the required model is necessary; a different model is a different policy, not a reproduction of this result.

There are two distinct endpoints:

1. **Robot policy server:** run locally with this repository, normally `ws://127.0.0.1:8001`. RoboLab sends observations and receives action chunks here.
2. **LLM API:** configured by `UNIBOT_LLM_BASE_URL` and `UNIBOT_LLM_API_KEY`. The policy server calls this API. The simulator never needs the LLM credential.

This repository does not provision a hosted robot policy endpoint. Organizers can run the provided server themselves. No API credentials, private endpoints, automatic credential lookup, cloud provisioning or external telemetry are included. Decision logs are written locally under ignored `outputs/`; they can contain task inputs and model responses and should be reviewed before sharing.

## Start the policy server

Use Python **3.12** (the submitted server version). Python 3.13 is also covered by CPU tests. This server needs no GPU; the RoboLab simulator does.

```bash
git clone https://github.com/tabtabtabai/silos-0.git
cd silos-0/robolab
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e .
cp .env.example .env
```

Fill the two blank values in `.env` locally. `UNIBOT_LLM_BASE_URL` is the API base (including its version prefix); the server appends `/responses`. Do not include credentials in the URL. The optional `UNIBOT_LLM_MODEL` override is for a deployment alias that serves the same model.

```bash
set -a
source .env
set +a
silos-0-robolab-serve --config configs/submission.yaml
```

Startup makes one small, tool-bearing LLM request to verify access before opening the WebSocket port. It incurs API usage. Each rollout then has an independent planner conversation. There are no default credentials or fallback models.

Alternatively, run the CPU server in Docker:

```bash
docker build -t silos-0-robolab-policy .
docker run --rm --env-file .env -p 127.0.0.1:8001:8001 silos-0-robolab-policy
```

The Docker build copies only source, configuration, license and package metadata; `.env` is excluded. Bind to loopback or a trusted private network. This WebSocket service does not implement authentication or TLS. Use an SSH tunnel for a simulator on another host; do not expose it directly to the public Internet.

## Check the client/server contract

With the server running, in a second terminal with the environment activated:

```bash
silos-0-robolab-probe --url ws://127.0.0.1:8001
```

The probe sends blank synthetic RGB images, valid joint/gripper values and a hold instruction. It makes a real LLM request and verifies receipt of a finite **8 × 8** action chunk. It does not run a simulator or measure task success. The example request is in [`src/unibot/probe.py`](src/unibot/probe.py).

## Install the RoboLab client

On the simulator machine, install NVIDIA RoboLab with **Isaac Lab 2.2.0 / Isaac Sim 5.0**, including its assets and Git LFS files, following the [upstream installation instructions](https://github.com/NVlabs/RoboLab/blob/ad45d4f974725d020f82c2b0d77d78533aeba2b3/README.md). Use the exact upstream revision:

```bash
git -C /path/to/RoboLab checkout ad45d4f974725d020f82c2b0d77d78533aeba2b3
git -C /path/to/RoboLab lfs pull
python scripts/install_client.py /path/to/RoboLab
```

The installer adds `policies/matrix/` and the timing helper; it refuses a different RoboLab revision or conflicting destination files. It does not change upstream tracked source. Use RoboLab's simulator Python environment for the following commands, **not the policy server virtualenv**. Install the WebSocket dependency there if needed:

```bash
python -m pip install 'websockets>=13' msgpack
cd /path/to/RoboLab
PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" python policies/matrix/run.py \
  --remote-host 127.0.0.1 --remote-port 8001 \
  --task AnimalsInBinTask --num-envs 10 --num-runs 1 \
  --headless --instruction-type default --enable-subtask \
  --gripper-force-fix --open-loop-horizon 8 \
  --output-folder-name /absolute/path/to/new-results
```

For a different simulator host, first forward its localhost port 8001 to the policy server over SSH. Keep the LLM key on the policy server only.

The frozen task list is [`configs/tasks.json`](configs/tasks.json). To run all 120 tasks with 10 environments per task, from this repository using the simulator Python executable:

```bash
python scripts/run_eval.py --robolab /path/to/RoboLab \
  --python /path/to/simulator/python.sh \
  --output /absolute/path/to/new-results --dry-run
# Remove --dry-run to execute. --task AnimalsInBinTask selects a single task.
```

The full-run wrapper starts one process per task, stops on errors and refuses an existing output directory. It does not resume or silently skip failed episodes. It is a sequential reference launcher, not the distributed infrastructure used for the original run. LLM API calls are billed by the supplied endpoint.

## Frozen policy and simulator settings

- Planner: `gpt-6.1-sol`, high effort, **200 planner-call budget**, 4,000 maximum output tokens per request. Transport retries can make additional HTTP attempts.
- Actions: seven Franka joint-position targets plus Robotiq gripper command; **8 actions per chunk**, 15 Hz control. Motion speed multiplier 4; derived gripper settling is 8 control steps.
- Prompt/tool configuration: V3b, including the round-object rolling guidance; the tip-out/drill guidance is disabled (`no_tip_out`). The full prompts and tool definitions required to reproduce the policy are included.
- Simulator: upstream SHA above, default instructions, environment IDs 0–9, one run per task, upstream default seed, realtime renderer, subtask tracking enabled.
- **V3b runtime gripper override is required:** driven joint armature 0.02 kg·m², effort limit 2 N·m, compliant contact stiffness 20,000 and damping 25. `--gripper-force-fix` applies it before scene creation and saves the generated USD layer. Although upstream source is unchanged, this is a simulator configuration modification and must be disclosed.
- The runner disables Kit's wall-clock rate limiter; fixed simulation timestep and decimation remain unchanged. `MATRIX_ROBOLAB_RATE_LIMIT=1` restores the rate limiter.

The result files follow RoboLab's native output layout: task HDF5, videos, event logs, `env_cfg.json`, and `episode_results.jsonl`. HDF5 `obs` recording was disabled in the submitted run. Robot/object states and separate videos were recorded. `--record-image-data` enables observation tensors for a new run, with higher disk usage. See [upstream data documentation](https://github.com/NVlabs/RoboLab/blob/ad45d4f974725d020f82c2b0d77d78533aeba2b3/docs/data.md).

## Reproducibility and validation

[`SOURCE_MANIFEST.json`](SOURCE_MANIFEST.json) identifies the source revisions and original file hashes used to extract this package. Public packaging changes remove unrelated modes, private service setup and internal experiment annotations. They retain the submitted rendered prompt, active tools, kinematics, motion execution and Responses conversation behavior.

The recorded submission's rendered system-prompt SHA-256 is:

```text
f8cf317b38bf94ac786a06a213b051a68e94f50d2199c758ea909e6e5d041229
```

CPU tests assert that hash, the knowledge packet hash, execution settings, HTTP request settings, binary WebSocket exchange and episode isolation. They use a synthetic local API, require no key and incur no API usage:

```bash
pip install -e '.[test]'
python -m pytest -q
python ../scripts/check_public_files.py
```

These checks do not establish simulator replay equivalence or reproduce the leaderboard score. The newly extracted public bundle still needs an Isaac-equipped integration run. The original submission used the source revisions recorded in the manifest. API models are nondeterministic; repeated episode outcomes can vary.

## License

Apache-2.0; see [LICENSE](../LICENSE). RoboLab, Isaac Lab, Isaac Sim, robot assets and the hosted LLM remain subject to their respective licenses and access requirements. They are not redistributed in this repository.

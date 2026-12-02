# Local ACOT streaming evaluation

This suite sends multi-turn scenarios through the real FastAPI streaming endpoint in an isolated process. It uses ACOT's configured property records. The chat model, session writes, and market-refresh scheduler are disabled in that process.

- Promptfoo checks completed streams, session isolation, zero model tokens, structured filters, and changed replies and records.
- DeepEval checks the captured transcripts against local expectations for memory, calculations, and evidence. Its custom metric uses no judge model.
- Phoenix records the routing, calculation, memory, and retrieval calls and their selected filter attributes. It records case IDs and structured metadata.

## Run from Acot-AI-

Install the test tools once, using the existing ACOT Python environment and Node.js.

~~~powershell
$testTools = '..\outputs\acot-eval-tools'
npm.cmd install --prefix $testTools --no-audit --no-fund --save-exact promptfoo@0.126.0
.\AIVenv\Scripts\python.exe -m venv "$testTools\python"
& "$testTools\python\Scripts\python.exe" -m pip install -r .\evals\requirements.txt
~~~

Run all three tools against one set of requests.

~~~powershell
& '..\outputs\acot-eval-tools\python\Scripts\python.exe' -X utf8 .\evals\run_suite.py
~~~

The runner writes the Promptfoo report, the combined summary, and the exported Phoenix spans in a new directory under outputs. Both test services stop after the run. To reopen the dashboard, point PHOENIX_SQL_DATABASE_URL to the run's phoenix/traces.db SQLite file and start the local CLI with phoenix serve.

Add new conversation variants and expected checks to scenarios.json. Reference checks for live records can fail when the available records change. Browser rendering and live-model quality require separate test runs.

## Live semantic replay

`replay_semantic.py` uses the extracted workbook cases and the streaming runner in the QA output directories. It also runs the separate conversation groups in `semantic_cases.json`. This mode uses the configured model and property records. It records chat token counts and latency for each request. The Langfuse SDK exports route, metric and retrieval spans to a loopback receiver, which saves metadata to `langfuse-spans.jsonl` beside the responses.

Run from the repository using the same test environment above.

~~~powershell
$run = '..\outputs\acot-semantic-replay'
.\AIVenv\Scripts\python.exe -X utf8 .\evals\replay_semantic.py $run
& '..\outputs\acot-eval-tools\python\Scripts\python.exe' -X utf8 .\evals\deepeval_semantic.py "$run\responses.jsonl" "$run\deepeval.json"
$env:ACOT_REPLAY_PATH = (Resolve-Path "$run\responses.jsonl").Path
& '..\outputs\acot-eval-tools\node_modules\.bin\promptfoo.cmd' eval -c .\evals\semantic_promptfoo.cjs -o "$run\promptfoo.json"
.\AIVenv\Scripts\python.exe -X utf8 .\evals\semantic_repetition.py "$run\repetition.json" "$run\responses.jsonl"
~~~

The DeepEval run has its own model token count. Promptfoo reads the replay artifact and applies targeted checks without making model requests. The repetition screen compares every pair and flags comparable answers or overlapping returned record identities for review. The evaluator cannot verify a citation or a listing's actual availability independently.

## Router-only question understanding

`router_understanding.py` calls the existing contextual router directly. It supplies scripted preceding turns, saved-state fixtures and card references. It uses the configured production-model client without starting FastAPI, executing retrieval, writing sessions, or generating buyer-facing replies. Langfuse writes local, metadata-only observations. The development set contains 320 cases across 40 scenario families. The separate 36-case holdout uses new scenario combinations and wording.

~~~powershell
$run = '..\outputs\acot-nlu-development'
.\AIVenv\Scripts\python.exe -X utf8 .\evals\router_understanding.py .\evals\router_understanding_dev.jsonl $run
& '..\outputs\acot-eval-tools\python\Scripts\python.exe' -X utf8 .\evals\deepeval_understanding.py .\evals\router_understanding_dev.jsonl $run
$env:ACOT_NLU_RESULTS = (Resolve-Path "$run\understanding.jsonl").Path
& '..\outputs\acot-eval-tools\node_modules\.bin\promptfoo.cmd' eval -c .\evals\understanding_promptfoo.cjs -o "$run\promptfoo.json" --no-cache
~~~

The router call uses the configured OpenAI credentials. The downstream graders use deterministic field checks and run without a paid model judge. Use a fresh output directory for each run. The case specifications allow equivalent actions and recognized aliases where explicitly appropriate. Metric, entity, constraint, action, source, relationship, edit and clarification results are kept independently. A state-change check evaluates the proposed operation and value, while repository Pytest exercises execution. Keep the holdout separate from prompt tuning. Router scores describe interpretation only. Run the streaming suite separately to evaluate final answer behavior.

## Local response validation

The default is `ACOT_RESPONSE_JUDGE_ENABLED=0`. Use `1` on the isolated local AI process to buffer candidate text, source cards and voice until they can be delivered together. The review and optional correction share a 35-second budget after candidate generation. Override it for local QA with `ACOT_RESPONSE_JUDGE_TIMEOUT_SECONDS`. The existing chat token collector includes review and correction calls on the same configured model. Voice reads approved answer text.

The isolated replay uses synthetic conversations, captures candidate and verdict pairs locally, and exports stage and usage metadata through Langfuse to the loopback receiver. Use separate output directories per run. Keep candidate captures local.

~~~powershell
$env:ACOT_QA_DISABLE_RESPONSE_CACHE = '1'
$env:ACOT_RESPONSE_JUDGE_ENABLED = '0'
.\AIVenv\Scripts\python.exe -X utf8 .\evals\replay_semantic.py '..\outputs\judge-control' --response-judge-holdout
$env:ACOT_RESPONSE_JUDGE_ENABLED = '1'
.\AIVenv\Scripts\python.exe -X utf8 .\evals\replay_semantic.py '..\outputs\judge-enabled' --response-judge-holdout
~~~

Use `check_response_judge_evidence.py` for read-only reference facts. Grade the control reply, first candidate and delivered reply against those facts and the user's requirements independently of the in-path judge. `response_judge_metrics.py` combines the independent labels with the captured transcripts and Langfuse spans. The existing DeepEval and Promptfoo commands above can also read each holdout run.

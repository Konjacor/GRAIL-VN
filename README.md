# GRAIL-VN

**Graph-Grounded, Runtime-Verifiable Agentic Framework for Reliable Branching Visual Novel Script Generation**

GRAIL-VN models branching visual-novel script generation as an iterative update process over explicit narrative state. Instead of relying on the context window to implicitly carry story state, it keeps a persistent **Narrative World Graph (NWG)** that is read, validated against, and committed to *during* generation. The main components are:

- **NWG** — a property graph that serves as the persistent runtime state interface.
- **GIR** (Graph-Backed Iterative Runtime) — stepwise read–generate–commit scene expansion.
- **PGCR** (Plan–Graph-Align–Constrain–Realize) — pre-commit verification that rejects and repairs inconsistent candidate state updates before they are written back.
- **LBP** (Lookahead Branch Planning) — short-horizon rollout to rank and prune candidate branches.
- **JITC** (Just-In-Time Casting) — reuse-before-create dynamic character expansion.

> 📄 **Paper**: *GRAIL-VN: A Graph-Grounded Runtime-Verifiable Agentic Framework for Reliable Branching Visual Novel Script Generation* — Chuanru Wei, Kaili Chen. In *Proceedings of AIIDE 2026* (to appear).

![figure1](./figures/figure1.png)

---

## Repository layout

```
.
├── src/vngen/
│   ├── agents/         # Planner, Director, Actor, Judge, Casting, Compressor, ...
│   ├── compiler/       # script -> executable structure compilation
│   ├── config/         # settings.py, prompts.yaml (all prompts), schema.yaml
│   ├── evalops/        # metrics + run_* scripts + briefs/ (the 36-brief dataset)
│   ├── graph/          # Neo4j client, graph engine, context builder
│   ├── llm/            # provider factory + deepseek/openai/gemini/kimi/qwen/mock
│   ├── media/          # image provider (optional)
│   ├── orchestration/  # orchestrator, PCR pipeline, generators
│   ├── schema/         # graph models / schema registry
│   └── utils/
├── tests/              # pytest unit tests (run offline with the mock provider)
├── .env.example        # configuration template (copy to .env)
├── pyproject.toml
└── requirements.txt
```

---

## Requirements

- Python 3.10+
- A running **Neo4j** instance (the graph store). Easiest via Docker:

```bash
docker run -d --name grail-neo4j \
  -p 7474:7474 -p 7687:7687 \
  -e NEO4J_AUTH=neo4j/neo4j \
  neo4j:5
```

---

## Quick start

```bash
# 1. Create a virtual environment and install (editable, so `import vngen` works)
python -m venv .venv
# (activate it for your shell)
pip install -e ".[test]"

# 2. Configure
cp .env.example .env
# edit .env: fill DEEPSEEK_API_KEY (and QWEN_API_KEY for the judge), Neo4j creds.

# 3. Smoke-test offline (no API key, deterministic mock provider)
LLM_PROVIDER=mock pytest tests/
```

---

## Reproducing the paper's experiments

The evaluation suite lives in `src/vngen/evalops/`. The ablation configurations
(the paper's Table 1) are defined in `ABLATION_CONFIGS` inside `run_ablation.py`,
and the fixed seed `LLM_SEED=42` is applied there.

```bash
# Run the ablation matrix over the 36 briefs
cd src
python -m vngen.evalops.run_ablation --groups baseline pcr_only pcr_nsm pcr_nsm_judge mcts_full mcts_full_no_jit iterative_full

# (useful flags: --limit 5  --workers 4  --briefs path/to/briefs.json)

# External pairwise judge evaluation (Qwen, distinct from the generation model)
python -m vngen.evalops.run_judge_eval --group_a mcts_full --group_b text_memory_iterative \
  --output judge_out.json --evaluator qwen

# Goal-achievement evaluation
python -m vngen.evalops.run_goal_eval --evaluator qwen
```

The dataset of narrative briefs is in `src/vngen/evalops/briefs/`
(`all_briefs.json` is the full 36-brief set; `briefs_set{1,2,3}.json` are the
per-set splits). All agent prompts are in `src/vngen/config/prompts.yaml`, and
the graph schema is in `src/vngen/config/schema.yaml`.

---

## Tests

```bash
LLM_PROVIDER=mock pytest tests/
```

---

## Citation

```bibtex
@inproceedings{wei2026grailvn,
  title     = {GRAIL-VN: A Graph-Grounded Runtime-Verifiable Agentic Framework
               for Reliable Branching Visual Novel Script Generation},
  author    = {Wei, Chuanru and Chen, Kaili},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence
               and Interactive Digital Entertainment (AIIDE)},
  year      = {2026},
  note      = {to appear}
}
```

## License

MIT — see [LICENSE](LICENSE).

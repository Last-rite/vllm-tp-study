"""Rebuild the real tool interface from past messages only, and verify a source-only quality gate."""

from pathlib import Path
import json
import shlex
import shutil
import sys
import pyarrow.parquet as pq
from analysis.kv_cache_residency import digest, read
from analysis.kv_long_agent_external import keep
from analysis.kv_openhands_inputs import WORK as INPUT, HASHES, TOKENIZER, nonnull
from analysis.kv_worker_local_opportunities import DEST
from analysis.kv_recurrence_inputs import token_hash
from analysis.kv_overnight_screen import atomic_json
from analysis.kv_overnight_device import ssh, scp
from harness.kv_four_arm_quality import identity, tool_action

PUB = Path("results/kv/four_arm")
WORK = Path("../kv-four-arm-work/native-control")
PILOT = WORK.parent / "pilot"


def prepare():
    import transformers
    from transformers import AutoTokenizer

    WORK.mkdir(exist_ok=True)
    tdir = WORK.parent / "tokenizer"
    tdir.mkdir(exist_ok=True)
    files = [
        TOKENIZER,
        Path("../kv-sparse-timing-work/tokenizer_config.json"),
        Path("../kv-e1-inputs/config.json"),
    ]
    for p in files:
        path = tdir / p.name
        if not path.exists():
            path.symlink_to(p.resolve())
    tok = AutoTokenizer.from_pretrained(tdir, local_files_only=True)
    # Validate both the chat template and token table against the GPU model manifest.
    expected = {
        n.removeprefix("model/"): h
        for h, n in (
            l.split("  ") for l in (PILOT / "checksums").read_text().splitlines()
        )
        if n.startswith("model/")
    }
    assert all(digest(p) == expected[p.name] for p in files)
    selections = read(PUB / "quality-design.json")["reference"]
    targets = {
        r["source_row"]: r for r in read(DEST)["selected"] if r["issue"] in selections
    }
    meta = []
    packets = []
    global_index = 0
    shards = sorted(INPUT.glob("*.parquet"))
    assert tuple(map(digest, shards)) == HASHES
    for p in shards:
        table = pq.ParquetFile(p)
        for g in range(table.metadata.num_row_groups):
            size = table.metadata.row_group(g).num_rows
            chosen = [i for i in targets if global_index <= i < global_index + size]
            if chosen:
                chunk = table.read_row_group(
                    g, columns=["instance_id", "tools", "messages"]
                )
                for ix in chosen:
                    raw = chunk.slice(ix - global_index, 1).to_pylist()[0]
                    r = targets[ix]
                    assert raw["instance_id"] == r["issue"]
                    msgs = nonnull(raw["messages"])
                    step = [j for j, m in enumerate(msgs) if m["role"] == "assistant"][
                        r["turn"]
                    ]
                    gold = tool_action(
                        json.dumps({"tool_calls": msgs[step]["tool_calls"]})
                    )
                    assert identity(gold) == selections[r["issue"]]["hash"]
                    past = msgs[:step]
                    for m in past:
                        if m.get("content") is None:
                            m["content"] = ""
                        for c in m.get("tool_calls", []):
                            f = c["function"]
                            if isinstance(f["arguments"], str):
                                f["arguments"] = json.loads(f["arguments"])
                    tools = nonnull(raw["tools"])
                    for t in tools:
                        f = t["function"]
                        if isinstance(f.get("parameters"), str):
                            f["parameters"] = json.loads(f["parameters"])
                        assert "parameters" not in f or isinstance(
                            f["parameters"], dict
                        )
                    for variant, options in (
                        ("default", {}),
                        ("thinking_disabled", dict(enable_thinking=False)),
                    ):
                        text = tok.apply_chat_template(
                            past,
                            tools=tools,
                            tokenize=False,
                            add_generation_prompt=True,
                            **options,
                        )
                        ids = tok.encode(text, add_special_tokens=False)
                        assert (
                            len(ids) <= 40960 - 256
                            and "<tools>" in text
                            and "<tool_response>" in text
                        )
                        packets.append(
                            dict(issue=r["issue"], variant=variant, tokens=ids)
                        )
                        meta.append(
                            dict(
                                issue=r["issue"],
                                variant=variant,
                                tokens=len(ids),
                                messages=len(past),
                                tools=len(tools),
                                source_row=ix,
                                turn=r["turn"],
                                hash=token_hash(ids),
                            )
                        )
            global_index += size
    assert len(packets) == 2 * len(targets) == 8
    assert len({r["hash"] for r in meta}) == 8
    seal = PUB / "native-control-design.json"
    keep(
        seal,
        dict(
            quality=digest(PUB / "quality-design.json"),
            transformers=transformers.__version__,
            tokenizer_files={p.name: digest(p) for p in files},
            source_shards=list(HASHES),
            rows=meta,
        ),
    )
    atomic_json(WORK / "prompts.json.gz", dict(design=digest(seal), rows=packets))
    lines = []
    for line in (PILOT / "checksums").read_text().splitlines():
        h, n = line.split("  ")
        if n.startswith("model/"):
            lines.append(line)
        elif (
            n.startswith("kv_") and n.endswith(".py") and n != "kv_four_arm_receiver.py"
        ):
            assert digest(PILOT / n) == h
            shutil.copyfile(PILOT / n, WORK / n)
            lines.append(line)
    for n in ("kv_four_arm_quality.py", "kv_four_arm_native_control.py"):
        shutil.copyfile(Path("harness") / n, WORK / n)
    sh = (
        (WORK.parent / "quality/submit.sbatch")
        .read_text()
        .replace("kv-four-quality", "kv-tool-template")
        .replace("-u kv_four_arm_quality.py", "-u kv_four_arm_native_control.py")
    )
    (WORK / "submit.sbatch").write_text(sh)
    lines.extend(
        digest(WORK / n) + "  " + n
        for n in (
            "kv_four_arm_quality.py",
            "kv_four_arm_native_control.py",
            "submit.sbatch",
            "prompts.json.gz",
        )
    )
    (WORK / "checksums").write_text("\n".join(lines) + "\n")


def submit():
    assert not (WORK / "attempt").exists()
    s = read(PUB / "submission.json")
    remote = ssh(
        "mktemp -d "
        + shlex.quote(str(Path(s["remote"]).parent / "four-native-control-XXXXXXXX"))
    )
    scp([*[p for p in WORK.iterdir() if p.is_file()], "nano5:" + remote + "/"])
    (WORK / "attempt").write_text(remote + "\n")
    job = ssh(
        "cd "
        + shlex.quote(remote)
        + " && ln -s "
        + shlex.quote(s["remote"] + "/model")
        + " model && sbatch --parsable submit.sbatch >submitted-id && cat submitted-id"
    )
    assert job.isdigit()
    keep(
        PUB / "native-control-submission.json",
        dict(
            remote=remote,
            job=job,
            design=digest(PUB / "native-control-design.json"),
            inputs=digest(WORK / "checksums"),
        ),
    )
    print(job)


def collect():
    from tokenizers import Tokenizer

    s = read(PUB / "native-control-submission.json")
    j = s["job"]
    a = ssh(
        f"sacct -X -n -P -j {j} -o JobIDRaw,State,ExitCode,ElapsedRaw,AllocTRES"
    ).split("|")
    assert a[:3] == [j, "COMPLETED", "0:0"] and "gres/gpu=1" in a[4].split(",")
    for f in ("checksums", "native-control.json", f"slurm-{j}.log"):
        scp(["nano5:" + s["remote"] + "/" + f, WORK / f])
    raw = read(WORK / "native-control.json")
    assert (
        raw["job"] == j
        and "H100" in raw["gpu"]
        and raw["design"] == s["design"] == digest(PUB / "native-control-design.json")
    )
    assert digest(WORK / "checksums") == s["inputs"]
    refs = read(PUB / "quality-design.json")["reference"]
    tok = Tokenizer.from_file(str(TOKENIZER))
    rows = []
    for r, d in zip(
        raw["rows"], read(PUB / "native-control-design.json")["rows"], strict=True
    ):
        assert (r["issue"], r["variant"]) == (d["issue"], d["variant"])
        assert len(r["ids"]) == r["tokens"] <= 256
        obs = tool_action(tok.decode(r["ids"], skip_special_tokens=False))
        assert (
            r["action"] == obs and (identity(obs) if obs else None) == r["action_hash"]
        )
        rows.append(
            {k: v for k, v in r.items() if k not in ("action", "ids")}
            | dict(
                tool_names=[x[0] for x in obs or []],
                match_recorded=r["action_hash"] == refs[r["issue"]]["hash"],
            )
        )
    keep(
        PUB / "native-control-results.json",
        dict(
            job=j,
            accounting=a,
            su=int(a[3]) / 72,
            raw=digest(WORK / "native-control.json"),
            rows=rows,
        ),
    )


if __name__ == "__main__":
    {"prepare": prepare, "submit": submit, "collect": collect}[sys.argv[1]]()

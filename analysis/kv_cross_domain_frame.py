"""Reproduce the input-only screening in KV_CROSS_DOMAIN_BENCHMARK.md on a workstation."""

import argparse
from array import array
from bisect import bisect_left
from collections import Counter, defaultdict
from functools import lru_cache
import gzip
import hashlib
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1]
CHAT = "https://huggingface.co/datasets/nvidia/ChatRAG-Bench/resolve/22ece8bb870ddcf3f7aacfd5b6b0446d112a1e92"
TAU = "https://raw.githubusercontent.com/sierra-research/tau-bench/59a200c6d575d595120f1cb70fea53cef0632f6b/historical_trajectories"
S3 = "https://swe-bench-submissions.s3.amazonaws.com/"
WEB = "https://huggingface.co/datasets/McGill-NLP/weblinx/resolve/a30ff2cbecb75f2d04fac75a2b92721c6c9e3f13"
WEB_FILES = {
    "weblinx-template.txt": (
        WEB + "/template.txt",
        "91da4c4194fa69a38aa695410dc1a1ef211196dea85d476709db74b2724fa969",
    ),
    "weblinx-valid.json.gz": (
        WEB + "/data/chat/valid.json.gz",
        "086adc2ee12e711893a59e47822c08cf05cbf8c021db1e7a39f6fbc8d8cef7ab",
    ),
    "weblinx-test_iid.json.gz": (
        WEB + "/data/chat/test_iid.json.gz",
        "0bbdd414f371fea6b4e6741f821bd60aeaf13ba5114456d4cb901bd0e6617ba7",
    ),
    "weblinx-test_web.json.gz": (
        WEB + "/data/chat/test_web.json.gz",
        "10d780712da997da9ff2d15d642aa199410ebe5d30d2ea3f9ba56fb044a745db",
    ),
}
PREFIX = "bash-only/20250726_mini-v1.0.0_gpt-4.1-2025-04-14/trajs/"
FILES = {
    "topiocqa-dev.json": (
        CHAT + "/data/topiocqa/dev.json",
        "aeb35313060fa2a55623800d2fd21bc2d30f9513fb73c2ff52b66ba5225674cc",
    ),
    "gpt-4o-airline.json": (
        TAU + "/gpt-4o-airline.json",
        "e9e6c0297660c537f83d4fd9c476ce7a9a86ecd2784874b7bfc13be598e37bfa",
    ),
    "gpt-4o-retail.json": (
        TAU + "/gpt-4o-retail.json",
        "df01707894836168ff0ec9616b0bf08f66c7e5afcf313e5fe4f7a2f5c2ec938b",
    ),
}
MINI_SHA = "1f00c5123111b40fff4476c0ae562f8853d0261262973f1ebc86b47a28ca22fe"
TOKEN_SHA = {
    "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    "tokenizer_config.json": "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101",
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verified_mini(folder):
    files = sorted((folder / "mini").glob("*.traj.json"))
    manifest = "".join(f"{p.name} {digest(p)}\n" for p in files)
    if len(files) != 500 or hashlib.sha256(manifest.encode()).hexdigest() != MINI_SHA:
        raise ValueError(
            "mini-SWE-agent release differs from the pinned 500-file manifest"
        )
    return files


def fetch(folder):
    from concurrent.futures import ThreadPoolExecutor
    from shutil import copyfileobj

    def download(item):
        url, path = item
        if path.exists():
            return
        partial = path.with_name(path.name + ".partial")
        with urlopen(url, timeout=60) as src, partial.open("wb") as dst:
            copyfileobj(src, dst)
        partial.replace(path)

    (folder / "mini").mkdir(parents=True, exist_ok=True)
    for name, (url, sha) in (FILES | WEB_FILES).items():
        path = folder / name
        download((url, path))
        if digest(path) != sha:
            raise ValueError(f"source checksum mismatch: {path}")
    listing = S3 + "?" + urlencode({"list-type": "2", "prefix": PREFIX})
    with urlopen(listing, timeout=45) as stream:
        tree = ElementTree.parse(stream).getroot()
    if tree.findtext("{*}IsTruncated") != "false":
        raise ValueError("upstream listing changed")
    items = []
    for key in tree.findall(".//{*}Key"):
        name = Path(key.text)
        if name.name == name.parent.name + ".traj.json":
            items.append((S3 + key.text, folder / "mini" / name.name))
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(download, items))
    verified_mini(folder)


def percentiles(values):
    values = sorted(values)
    return {f"p{p}": values[(p * (len(values) - 1)) // 100] for p in (50, 90)}


def topi(rows, length):
    counts = Counter()
    sizes = []
    previous = None
    for row in rows:
        candidates = [(c["title"], c["text"]) for c in row["ctxs"][:5]]
        assert len(row["ctxs"]) == 100 and len(candidates) == len(set(candidates))
        sizes.extend(length(title + "\n" + text) for title, text in candidates)
        if len(row["messages"]) == 1:
            counts["dialogues"] += 1
        else:
            assert row["messages"][:-2] == previous["messages"]
            old = [(c["title"], c["text"]) for c in previous["ctxs"][:5]]
            common = set(old).intersection(candidates)
            moved = [c for c in common if old.index(c) != candidates.index(c)]
            counts["followups"] += 1
            counts["any_identical_passage"] += bool(common)
            counts["any_identical_passage_at_new_rank"] += bool(moved)
            counts["first_changed_with_shared_passage"] += (
                bool(common) and old[0] != candidates[0]
            )
            counts["identical_ordered_five"] += candidates == old
            for span in (512, 2048):
                counts[f"moved_single_passage_at_least_{span + 32}_tokens"] += any(
                    length(t + "\n" + s) >= span + 32 for t, s in moved
                )
        previous = row
    return dict(requests=len(rows), **counts, passage_tokens=percentiles(sizes))


def tau(rows, length, tok):
    roles = Counter(m["role"] for r in rows for m in r["traj"])
    sizes = [
        length(m["content"]) for r in rows for m in r["traj"] if m["role"] == "tool"
    ]
    history = defaultdict(set)
    repeated = Counter()
    all_long = Counter()
    tasks = defaultdict(set)
    keys = defaultdict(set)
    first_trial_assistant = 0
    for row in rows:
        if row["trial"] != 0:
            continue
        task = row["task_id"]
        for m in row["traj"]:
            first_trial_assistant += m["role"] == "assistant"
            if m["role"] != "tool" or length(m["content"]) < 544:
                continue
            name = m["name"]
            key = (
                name,
                tuple(tok.encode(m["content"], add_special_tokens=False).ids[:544]),
            )
            all_long[name] += 1
            if history[key] - {task}:
                repeated[name] += 1
                tasks[name].add(task)
                keys[name].add(key)
            history[key].add(task)
    return dict(
        tasks=len({r["task_id"] for r in rows}),
        trajectories=len(rows),
        assistant_messages=roles["assistant"],
        tool_results=len(sizes),
        tool_tokens=percentiles(sizes),
        tool_results_at_least_544=sum(n >= 544 for n in sizes),
        tool_results_at_least_2080=sum(n >= 2080 for n in sizes),
        first_trial_assistant_messages=first_trial_assistant,
        first_trial_544_by_tool={
            name: dict(
                long_results=count,
                repeated_after_other_task=repeated[name],
                affected_tasks=len(tasks[name]),
                distinct_repeated_blocks=len(keys[name]),
            )
            for name, count in all_long.items()
        },
    )


def mini(files, tokenizer, length):
    marker = "<|im_start|>"
    assert tokenizer.encode(marker, add_special_tokens=False) == [
        tokenizer.convert_tokens_to_ids(marker)
    ]
    old = json.loads(
        (ROOT / "results/kv/openhands_fresh_cpu/issue-denominators.json").read_bytes()
    )
    excluded = json.loads(
        (ROOT / "results/kv/openhands_fresh_cpu/coverage.json").read_bytes()
    )["excluded_issues"]
    previous_issues = {key.casefold() for key in [*old, *excluded]}
    n_overlap = 0
    sizes = []
    counts = Counter()
    observations = []
    groups = Counter()
    for index, path in enumerate(files):
        row = json.loads(path.read_bytes())
        instance = row["instance_id"]
        assert path.name == instance + ".traj.json"
        n_overlap += instance.casefold() in previous_issues
        groups[instance.rsplit("-", 1)[0]] += 1
        ms = row["messages"]
        for i, m in enumerate(ms):
            if m["role"] != "assistant":
                continue
            prompt = tokenizer.apply_chat_template(
                ms[:i],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            # An atomic special token separates the segments. Cache repeated chat turns.
            segments = prompt.split(marker)
            n = sum(length(s) for s in segments) + len(segments) - 1
            if index % 37 == 0 and (i == 2 or i >= len(ms) - 2):
                assert n == length(prompt)
                counts["full_encoding_crosschecks"] += 1
            sizes.append(n)
            if i > 2 and ms[i - 1]["role"] == "user":
                observations.append(length(ms[i - 1]["content"]))
        counts["issues_with_assistant_message"] += any(
            m["role"] == "assistant" for m in ms
        )
    return dict(
        trajectories=len(files),
        repositories=len(groups),
        shared_issue_ids_with_openhands=n_overlap,
        **counts,
        assistant_messages=len(sizes),
        prompt_tokens=percentiles(sizes),
        admitted_at={
            str(limit): sum(n <= limit for n in sizes)
            for limit in (12288, 24576, 32768)
        },
        preceding_shell_observations=len(observations),
        preceding_observations_at_least_544=sum(n >= 544 for n in observations),
        preceding_observations_at_least_2080=sum(n >= 2080 for n in observations),
    )


def weblinx(folder, meta, tok):
    template = (folder / "weblinx-template.txt").read_text()
    marker = "INPUT_GOES_HERE"
    opening, closing = meta.apply_chat_template(
        [{"role": "user", "content": marker}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    ).split(marker)
    report = {}
    for split in ("valid", "test_iid", "test_web"):
        demos = defaultdict(list)
        with gzip.open(folder / f"weblinx-{split}.json.gz", "rt") as stream:
            for line in stream:
                row = json.loads(line)
                demos[row["demo"]].append(row)
        result = {"requests": sum(map(len, demos.values())), "demos": len(demos)}
        if split == "valid":
            matches = Counter()
            lengths = []
            for turns in demos.values():
                cache = defaultdict(list)
                previous = []
                for row in sorted(turns, key=lambda r: r["turn"]):
                    prompt = opening + template.format(**row) + closing
                    encoded = tok.encode(prompt, add_special_tokens=False)
                    ids = encoded.ids
                    lengths.append(len(ids))
                    starts = [s for s, _ in encoded.offsets]
                    ends = [e for _, e in encoded.offsets]
                    marked = []
                    for field in ("clean_html", "candidates"):
                        if not row[field]:
                            continue
                        head = template.split("{" + field + "}", 1)[0].format(**row)
                        start = len(opening) + len(head)
                        end = start + len(row[field])
                        pos = bisect_left(starts, start)
                        for n in (512, 2048):
                            stop = pos + n + 32
                            if stop <= len(ids) and ends[stop - 1] <= end:
                                marked.append((pos, n, tuple(ids[pos:stop])))
                    for n in (512, 2048):
                        found = False
                        for pos, size, key in marked:
                            if size == n and any(
                                prior[:pos] != ids[:pos] for prior in cache[key]
                            ):
                                found = True
                                break
                        matches[
                            f"turns_prior_same_demo_field_start_outside_prefix_{n}"
                        ] += found
                    for _, _, key in marked:
                        cache[key].append(ids)
                    if previous:
                        lcp = next(
                            (
                                i
                                for i, (a, b) in enumerate(zip(previous, ids))
                                if a != b
                            ),
                            min(len(previous), len(ids)),
                        )
                        # Independent structural diagnostic. Search aligned Qwen token strings
                        # wholly beyond the two prompts' common prefix in the previous turn.
                        old = array("I", previous[lcp:])
                        new = array("I", ids[lcp:])
                        data = old.tobytes()
                        for n in (512, 2048):
                            span = n + 32
                            seen = False
                            if min(len(new), len(old)) >= span:
                                for i in range(len(new) - span + 1):
                                    needle = new[i : i + span].tobytes()
                                    at = data.find(needle)
                                    while at >= 0 and at % old.itemsize:
                                        at = data.find(needle, at + 1)
                                    if at >= 0:
                                        seen = True
                                        break
                            matches[f"followups_any_common_interior_run_{n}"] += seen
                    previous = ids
            result.update(matches, prompt_tokens=percentiles(lengths))
        report[split] = result
    return report


def screen(folder, tokdir):
    from tokenizers import Tokenizer
    from transformers import AutoTokenizer

    for name, sha in TOKEN_SHA.items():
        if digest(tokdir / name) != sha:
            raise ValueError(f"wrong tokenizer file: {name}")
    meta = AutoTokenizer.from_pretrained(tokdir, local_files_only=True)
    tok = Tokenizer.from_file(str(tokdir / "tokenizer.json"))

    @lru_cache(maxsize=4096)
    def length(text):
        return len(tok.encode(text, add_special_tokens=False).ids)

    data = {}
    for name, (_, sha) in FILES.items():
        path = folder / name
        if digest(path) != sha:
            raise ValueError(f"wrong source: {name}")
        rows = json.loads(path.read_bytes())
        data[name] = (
            topi(rows, length)
            if name == "topiocqa-dev.json"
            else tau(rows, length, tok)
        )
    data["mini_swe_agent"] = mini(verified_mini(folder), meta, length)
    for name, (_, sha) in WEB_FILES.items():
        if digest(folder / name) != sha:
            raise ValueError(f"wrong WebLINX source: {name}")
    data["weblinx"] = weblinx(folder, meta, tok)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("fetch").add_argument("data", type=Path)
    cmd = sub.add_parser("screen")
    cmd.add_argument("data", type=Path)
    cmd.add_argument("tokenizer", type=Path)
    args = parser.parse_args()
    if args.action == "fetch":
        fetch(args.data)
        print("Verified all releases and the 500-trajectory coding manifest.")
    else:
        print(json.dumps(screen(args.data, args.tokenizer), indent=2, sort_keys=True))

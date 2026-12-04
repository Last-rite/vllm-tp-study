"""Count routing opportunities on timestamped short editor contexts using CPU only."""

from array import array
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import lru_cache
import gzip
import io
import json
from pathlib import Path
from statistics import median

from tokenizers import Tokenizer
from analysis.kv_cache_residency import Event, PrefixCache, digest
from analysis.kv_ide_sources import WORK, REV, HREV, rank
from analysis.kv_openhands_replay import blocks, key, Sidecar

TOKENIZER = Path("../kv-four-arm-work/tokenizer/tokenizer.json")
OUT = Path("results/kv/ide_screen")
SIZES = (512, 2048)
LIMIT = 2560
csv.field_size_limit(32_000_000)


@lru_cache(maxsize=1)
def tokenizer():
    return Tokenizer.from_file(str(TOKENIZER))


@lru_cache(maxsize=64)
def encode(text, right):
    if not text:
        return b""
    ids = tokenizer().encode(text, add_special_tokens=False).ids
    return array("I", ids[:LIMIT] if right else ids[-LIMIT:]).tobytes()


def marker(name):
    return array("I", [tokenizer().token_to_id(f"<|fim_{name}|>")]).tobytes()


class Replay:
    def __init__(self, sticky):
        self.sticky = sticky
        self.cache = [PrefixCache(32768), PrefixCache(32768)]
        self.donors = {n: Sidecar(n) for n in SIZES}
        self.counts = {n: Counter() for n in SIZES}
        self.placed = [0, 0]

    def record(self, ev, unit, before, right, start, tie, observe=None):
        pre = [16 * c.match(ev) for c in self.cache]
        if self.sticky and pre[0] != pre[1]:
            w = int(pre[1] > pre[0])
        else:
            w = (
                tie
                if self.placed[0] == self.placed[1]
                else int(self.placed[0] > self.placed[1])
            )
        self.placed[w] += 1
        for n in SIZES:
            c = self.counts[n]
            if len(right) // 4 < n or start + n + 32 > ev.length:
                continue
            c["fits"] += 1
            span = ((unit, key(right[: 4 * n])), before, start)
            bank = self.donors[n]
            donor, hist = [], []
            for j, cache in enumerate(bank.workers):
                entry = cache.get(span[0])
                ready = bool(entry and entry[0] != before and pre[j] <= start)
                donor.append(ready)
                hist.append(
                    bool(
                        ready
                        and entry[3] is not None
                        and len({entry[0], entry[1], before}) == 3
                    )
                )
            c["any"] += any(donor)
            c["both"] += all(donor)
            c["prior_eligible"] += any(hist)
            c["two_prior_eligible"] += all(hist)
            c["whole_block_already_prefix"] += max(pre) >= start + n
            if sum(donor) == 1:
                j = donor.index(True)
                if pre[j] < pre[1 - j]:
                    c["only_shorter"] += 1
                    if max(pre) <= start:
                        c["only_shorter_uncovered"] += 1
                        c["prefix_sacrificed_sum"] += pre[1 - j] - pre[j]
                elif pre[j] == pre[1 - j]:
                    c["only_one_tied"] += 1
                    c["only_one_tied_zero_prefix"] += pre[j] == 0
                    c["only_one_tied_with_prior"] += hist[j]
                    c["only_one_tied_default_misses"] += w != j
            if observe is not None and any(donor):
                entries = [cache.get(span[0]) for cache in bank.workers]
                observe(
                    n,
                    pre,
                    w,
                    [
                        (entry[2], entry[3] if prior else None) if available else None
                        for entry, available, prior in zip(entries, donor, hist)
                    ],
                )
            bank.finish(bank.inspect(span, pre, w, ev.prompt, unit), w)
        self.cache[w].dense_completion(ev)


def replay(events, tag, sink=None):
    sims = [Replay(False), Replay(True)]
    lens, times = [], []
    unique = set()
    index = {}
    for sequence, ms, unit, left, right in events:
        lft, rgt = encode(left, False), encode(right, True)
        head = marker("prefix") + lft + marker("suffix")
        raw = head + rgt + marker("middle")
        length = len(raw) // 4
        if sink is not None:
            record = dict(
                session=tag,
                sequence=sequence,
                time_ms=ms,
                file_key=rank(tag + "/" + unit),
                right_start=len(head) // 4,
                tokens=array("I", raw).tolist(),
            )
            sink.write((json.dumps(record, separators=(",", ":")) + "\n").encode())
        event = Event(tag, "ide", length, blocks(raw, index), sequence, None, 0, True)
        before = key(head)
        tie = key(f"ide-neutral/{tag}/{sequence}".encode())[0] % 2
        for sim in sims:
            sim.record(event, unit, before, rgt, len(head) // 4, tie)
        lens.append(length)
        times.append(ms)
        unique.add(key(raw))
    return dict(
        lengths=lens,
        gaps=[b - a for a, b in zip(times, times[1:])],
        unique=len(unique),
        neutral=sims[0].counts,
        affinity=sims[1].counts,
    )


def from_csv(text):
    # csv.DictReader already removes doubled quotes. The recorder escaped control
    # characters without escaping literal backslashes, so audit against selections.
    return text.replace(r"\r", "\r").replace(r"\n", "\n").replace(r"\t", "\t")


def edits(path, stats, broken):
    files, invalid = {}, set()
    last_call = None
    with path.open(newline="") as f:
        for r in csv.DictReader(f):
            if r["Language"] != "python":
                continue
            typ, name = r["Type"], r["File"]
            if typ == "tab":
                if name not in files or r["Text"]:
                    files[name] = from_csv(r["Text"]).encode("utf-16-le")
                    invalid.discard(name)
                continue
            if typ == "content":
                stats["python_edit_events"] += 1
            if name not in files or name in invalid:
                if typ == "content":
                    stats["edits_missing_or_invalid_state"] += 1
                continue
            if typ != "content" and not typ.startswith("selection"):
                continue
            start = 2 * int(r["RangeOffset"])
            stop = start + 2 * int(r["RangeLength"])
            added = from_csv(r["Text"]).encode("utf-16-le")
            data = files[name]
            if not (0 <= start <= stop <= len(data)) or (
                typ != "content" and data[start:stop] != added
            ):
                stats["detected_invalid_states"] += 1
                stats["edits_missing_or_invalid_state"] += typ == "content"
                invalid.add(name)
                broken.add(name)
                continue
            if typ != "content":
                stats["matched_nonempty_selections"] += bool(added)
                continue
            if data[start:stop] == added:
                stats["noop_edits"] += 1
                continue
            files[name] = data[:start] + added + data[stop:]
            t = int(r["Time"])
            if last_call is not None and t < last_call + 1000:
                stats["throttled_edits"] += 1
                continue
            try:
                left = (data[:start] + added).decode("utf-16-le")
                right = data[stop:].decode("utf-16-le")
            except UnicodeDecodeError:
                invalid.add(name)
                broken.add(name)
                stats["edits_missing_or_invalid_state"] += 1
                continue
            last_call = t
            yield int(r["Sequence"]), t, name, left, right


def crowd(source):
    tag = rank(source)
    path = WORK / (tag + ".csv")
    stats = Counter()
    broken = set()
    stream = io.BytesIO()
    with gzip.GzipFile(fileobj=stream, mode="wb", mtime=0, compresslevel=2) as sink:
        result = replay(edits(path, stats, broken), tag, sink)
    if broken:
        checked = (e for e in edits(path, Counter(), set()) if e[2] not in broken)
        result["strict"] = replay(checked, tag)
    else:
        result["strict"] = result.copy()
    result["stream"] = stream.getvalue()
    result.update(source=tag, sha256=digest(path), reconstruction=stats)
    return result


def human():
    with (WORK / "realhuman.csv").open(newline="") as f:
        data = sorted(
            enumerate(csv.DictReader(f)),
            key=lambda row: (float(row[1]["timestamp"]), row[0]),
        )
    rows = (
        (
            i,
            float(r["timestamp"]),
            (r["programmer_id"], r["task_name"]),
            r["prefix_code"],
            r["suffix_code"],
        )
        for i, r in data
    )
    return replay(rows, "realhuman")


def summarize(rows):
    lengths = sorted(n for r in rows for n in r["lengths"])
    counters = {}
    for layout in ("neutral", "affinity"):
        counters[layout] = {}
        for n in SIZES:
            total = Counter()
            for r in rows:
                total.update(r[layout][n])
            counters[layout][n] = dict(
                total,
                sessions_with_candidate=sum(r[layout][n]["any"] > 0 for r in rows),
                sessions_with_prior=sum(
                    r[layout][n]["prior_eligible"] > 0 for r in rows
                ),
                sessions_with_one_tied=sum(
                    r[layout][n]["only_one_tied"] > 0 for r in rows
                ),
            )
    gaps = [t for r in rows for t in r["gaps"]]
    return dict(
        requests=len(lengths),
        sessions=len(rows),
        nonempty=sum(bool(r["lengths"]) for r in rows),
        unique_within_sessions=sum(r["unique"] for r in rows),
        median_tokens=median(lengths),
        p90_tokens=lengths[(9 * len(lengths) - 1) // 10],
        max_tokens=max(lengths),
        median_within_stream_gap_ms=median(gaps) if gaps else None,
        **counters,
    )


def main():
    paths = json.loads((WORK / "sessions.json").read_text())[:128]
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(crowd, paths))
    reconstruct = Counter()
    for row in rows:
        reconstruct.update(row["reconstruction"])
    h = human()
    trace = WORK / "crowd-python-discovery.jsonl.gz"
    with trace.open("wb") as out:
        for r in rows:
            out.write(r["stream"])
    result = dict(
        tokenizer=digest(TOKENIZER),
        crowd_revision=REV,
        human_revision=HREV,
        human_source_sha256=digest(WORK / "realhuman.csv"),
        crowd_source_hashes={r["source"]: r["sha256"] for r in rows},
        crowd=summarize(rows),
        crowd_replay_sha256=digest(trace),
        crowd_excluding_ever_inconsistent_files=summarize([r["strict"] for r in rows]),
        human=summarize([h]),
        reconstruction=reconstruct,
        crowd_sessions=[
            dict(
                source=r["source"],
                arrivals=len(r["lengths"]),
                neutral=r["neutral"],
                affinity=r["affinity"],
            )
            for r in rows
        ],
    )
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "discovery.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
    for label in ("crowd", "human", "reconstruction"):
        print(label, json.dumps(result[label]))


if __name__ == "__main__":
    main()

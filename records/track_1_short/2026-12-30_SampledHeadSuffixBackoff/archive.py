# Derived from PR #459, records/track_1_short/2026-12-29_PackedShortWindows.
"""Copy certified runs without losing a seed, and preserve original source logs in the evidence bundle."""

from pathlib import Path
import re, shutil, sys, json, hashlib, os
import statistics_track1 as stats
from runner import code_hash


def check_source(tree, source):
    chunks = []
    for f in [tree / "train_gpt.py", *sorted((tree / "track_1_short").rglob("*.py"))]:
        if chunks:
            chunks.append(f"\n\n{'-'*40}\n# {f.relative_to(tree)}\n{'-'*40}\n\n")
        chunks.append(f.read_text())
    code = "".join(chunks).encode()
    assert source.startswith(code + b"\n" + b"=" * 100 + b"\nRunning Python ")
    return hashlib.sha256(code).hexdigest()


def archive(raw, root, full):
    meta = json.loads((raw / "manifest.json").read_text())
    assert (raw / "complete").is_file()
    assert meta["blocks"] == [[arm, seeds] for arm, seeds in stats.ORDER]
    checks = []
    for arm, folder in stats.ARMS.items():
        assert code_hash(raw.parent / arm) == meta["code"][arm]
        (root / folder).mkdir(parents=True)
        (full / folder).mkdir(parents=True)
    for i, (arm, seeds) in enumerate(stats.ORDER, 1):
        block = raw / f"block{i}"
        public = root / stats.ARMS[arm]
        private = full / stats.ARMS[arm]
        assert (block / "exit").read_text().strip() == "0"
        console = (block / "stdout.txt").read_bytes()
        assert b"G3 forward ping-pong 1, grouped MoE G3 True" in console
        assert b"dense G3 (Gluon fused linear-relu-square) True" in console
        assert b"peak memory allocated:" in console
        assert console.count(b"CUDA graphs sealed:") == len(seeds)
        [runfile] = [p for p in block.glob("*.txt") if p.name != "stdout.txt"]
        source = runfile.read_bytes()
        digest = check_source(raw.parent / arm, source)
        checks.append(
            dict(
                block=i,
                arm=arm,
                seeds=seeds,
                source_sha256=digest,
                tree_sha256=meta["code"][arm],
                stdout_sha256=hashlib.sha256(console).hexdigest(),
                source_log_sha256=hashlib.sha256(source).hexdigest(),
            )
        )
        assert b"Running PyTorch 2.10.0+cu128" in source
        assert source.count(b"\nSCREEN_BEGIN {") == len(seeds)
        assert b"train_time:" in source
        shutil.copy2(block / "stdout.txt", private / f"{arm}_block{i}.stdout.txt")
        shutil.copy2(runfile, private / f"{arm}_block{i}.source.txt")
        # Normalize only launch diagnostics and trailing spaces in the shared preamble.
        text = console.decode()
        header, trials = text.split("SCREEN_BEGIN {", 1)
        header = re.sub("/(?:[a-zA-Z0-9_.-]+/)+modded_nanogpt_work/", "$WORK/", header)
        if os.environ.get("DATA_PATH"):
            header = header.replace(os.environ["DATA_PATH"], "$DATA_PATH")
        header = re.sub(r"[ \t]+$", "", header, flags=re.M)
        text = header + "SCREEN_BEGIN {" + trials
        (public / f"{arm}_block{i}.stdout.txt").write_text(text)
        starts = list(re.finditer(r"^SCREEN_BEGIN (\{.*\})$", text, re.M))
        assert len(starts) == len(seeds)
        first_src = source.index(b"\nSCREEN_BEGIN {") + 1
        shared = source[:first_src]
        raw_trials = source[first_src:].split(b"SCREEN_BEGIN {")[1:]
        for idx, (seed, m) in enumerate(zip(seeds, starts)):
            label = f"{arm}_s{seed}"
            assert json.loads(m[1])["name"] == label
            end = text.index("\n", text.index("SCREEN_RESULT {", m.start())) + 1
            line = text[m.start() : end]
            assert line.encode() in console
            assert line.count("SCREEN_BEGIN") == line.count("SCREEN_RESULT") == 1
            assert line.count("train_time:") == 62
            body = b"SCREEN_BEGIN {" + raw_trials[idx]
            through_val = body[: body.index(b"val_loss:", body.index(b"step:1495/1495 val_loss:"))]
            assert through_val in line.encode()
            assert all((block / f"{label}.r{rank}.audit").stat().st_size for rank in range(8))
            (public / f"{label}.log").write_text(line)
            shutil.copy2(block / f"{label}.json", public)
            # Lossless source + environment + this seed's complete internal log and stdout span.
            with (private / f"{label}.full.log").open("xb") as fout:
                fout.write(shared + b"SCREEN_BEGIN {" + raw_trials[idx])
                fout.write(b"\n--- stdout, this seed ---\n" + line.encode())
    (root / "provenance.json").write_text(
        json.dumps(
            dict(start=meta["start"], end=(raw / "complete").read_text().strip(), blocks=checks), indent=2
        )
        + "\n"
    )
    for name in ["runner.py", "statistics_track1.py", "archive.py"]:
        shutil.copyfile(Path(__file__).with_name(name), root / name)
    stats.run(root, save=True)
    with (root / "SHA256SUMS").open("w") as f:
        for p in sorted(root.rglob("*")):
            if p.is_file() and p.name != "SHA256SUMS":
                print(hashlib.sha256(p.read_bytes()).hexdigest(), " " + str(p.relative_to(root)), file=f)


if __name__ == "__main__":
    archive(*map(Path, sys.argv[1:]))

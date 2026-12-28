# SPDX-License-Identifier: MIT OR Apache-2.0
"""A bake that outlives a hang of the graphics. Pass physika_engine_fault, whose driver fails when asked to (fault.h)."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory

engine = Path(sys.argv[1]).resolve()
source = Path(__file__).with_name("fire.vsim")
SENTENCE = "The Mac's graphics stopped answering.", "Close other programs that use them, then bake again."


def start(target, plan="", interval=None, *options, take=source):
    env = dict(os.environ, PHYSIKA_TEST_FAULT=plan)
    if interval is not None:
        env["PHYSIKA_TEST_INTERVAL"] = str(interval)
    return subprocess.Popen([engine, take, target, *options], env=env, text=True, encoding="utf8",
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def bake(target, plan="", interval=None, *options, code=0, take=source):
    process = start(target, plan, interval, *options, take=take)
    out, err = process.communicate(timeout=60)
    assert process.returncode == code, (plan, out, err)
    assert err.count("FAULT ") == len(plan.split()), (plan, err)
    done = [int(line.split()[1]) for line in out.splitlines() if line.startswith("PROGRESS ")]
    assert done == list(range(done[0], done[-1] + 1)), done  # each frame once, and in order
    report = json.loads((target / "report.json").read_bytes())
    for row in report.get("recoveries", []):
        # The driver reported what was planted and nothing of its own.
        assert row["detail"].count("kIOGPUCommandBufferCallbackError") == 1, row
    return report, err


def files(take):
    return {p.relative_to(take).as_posix(): p.read_bytes() for p in take.rglob("*") if p.is_file() and p.name != "report.json"}


with TemporaryDirectory() as tmp:
    root = Path(tmp)
    count = iter(range(1000))
    fresh = lambda: root / str(next(count))
    straight = fresh()
    whole, _ = bake(straight)
    if whole.get("gas_skipped"):
        sys.exit(77)
    expected = files(straight)
    last = whole["last_tick"]
    assert len([n for n in expected if n.startswith("vdb/")]) == last + 1 and "recoveries" not in whole

    def same(plan, interval, *tries):
        target = fresh()
        report, _ = bake(target, plan, interval)
        assert files(target) == expected, (plan, interval)
        assert [(r["code"], r["tick"], r["from"]) for r in report["recoveries"]] == list(tries), report["recoveries"]
        assert all((r["message"], r["fix"]) == SENTENCE for r in report["recoveries"])
        assert report["warnings"] == [f"The graphics stopped. Going on from tick {again}." for _, _, again in tries]
        times = {"recoveries", "warnings", "timings", "take", "outputs", "peak_bytes", "parse_seconds", "build_seconds", "sim_seconds"}
        assert {k: v for k, v in report.items() if k not in times} == {k: v for k, v in whole.items() if k not in times}

    # From the latest checkpoint, or from the start if the minute isn't over.
    same("hang:9:3", 0, ("gpu.hang", 9, 9))
    same("hang:9:3", None, ("gpu.hang", 9, 0))
    same("ignored:9:1", 0, ("gpu.hang", 9, 9))
    same(f"hang:{last}:1", 0, ("gpu.hang", last, last))
    # Twice as the victim of another program, the second time within the
    # frames that are solved again, and one hang of ours besides.
    same("victim:9:2 victim:4:1", None, ("gpu.victim", 9, 0), ("gpu.victim", 9, 0))
    same("victim:9:2 victim:9:1 hang:12:2", 0, ("gpu.victim", 9, 9), ("gpu.victim", 9, 9), ("gpu.hang", 12, 12))
    print("PASS the same bytes after a hang", flush=True)

    for plan, name in (("hang:9:3 hang:9:1", "gpu.hang"), ("hang:9:3 hang:12:1", "gpu.hang"),
                       ("victim:9:1 victim:9:1 victim:9:1", "gpu.victim"), ("fault:9:1", "gpu.driver")):
        target = fresh()
        report, err = bake(target, plan, 0, code=1)
        error = json.loads(err.splitlines()[-1].removeprefix("ERROR "))
        assert error["code"] == name and not report["ok"] and report["error"]["detail"] == error["detail"]
        if name != "gpu.driver":
            assert (error["message"], error["fix"]) == SENTENCE
        # Every frame made so far stays, and the take goes on from there.
        tick = int(plan.split()[-1].split(":")[1])
        assert report["last_tick"] == report["resume_tick"] == tick - 1 and report["resumable"]
        kept = files(target)
        assert len([n for n in kept if n.startswith("vdb/")]) == tick
        assert all(expected[n] == data for n, data in kept.items() if "checkpoint" not in n)
        assert len([n for n in kept if n.startswith("checkpoints/")]) == 1
        continued = fresh()
        bake(continued, "", None, "--resume", str(tick - 1), take=target)
        assert files(continued) == expected
    print("PASS a second hang ends the bake and keeps its frames", flush=True)

    # Unless all frames are there and only the last checkpoint is missing.
    target = fresh()
    report, _ = bake(target, f"hang:9:1 hang:{last}:0", 0)
    frames = lambda taken: {n: data for n, data in taken.items() if "checkpoint" not in n}
    assert report["ok"] and frames(files(target)) == frames(expected) and len(report["recoveries"]) == 1
    assert report["checkpoint_error"]["code"] == "gpu.hang" and report["resume_tick"] == last - 1
    assert report["warnings"][1:] == [f"Checkpoint {last} could not be saved: The Mac's graphics stopped answering. No frame is missing."]
    print("PASS a hang after the last frame costs none", flush=True)

    # The process that Blender keeps: each bake of its own, on one device.
    takes = [fresh() for _ in range(3)]
    request = "".join(f"bake\0{source}\0{take}\0" for take in takes)
    worker = subprocess.run([engine, "--worker-v1"], input=request, capture_output=True, text=True, encoding="utf8", timeout=60,
                            env=dict(os.environ, PHYSIKA_TEST_FAULT=f"hang:{last}:1", PHYSIKA_TEST_INTERVAL="0"))
    assert worker.returncode == 0 and worker.stdout.count("\nEND\n") == 3 and worker.stderr.count("FAULT ") == 3, worker
    for take in takes:
        found, wanted = files(take), frames(expected)
        assert found.keys() == wanted.keys(), ("too many", sorted(found.keys() - wanted.keys()), "missing", sorted(wanted.keys() - found.keys()))
        assert found == wanted, [n for n in wanted if found[n] != wanted[n]]
        report = json.loads((take / "report.json").read_bytes())
        assert len(report["recoveries"]) == 1 and not report["resumable"], (report["recoveries"], report["resumable"])
    print("PASS bakes one after another", flush=True)

    target = fresh()
    process = start(target, "hang:9:3", 0)
    assert process.stderr.readline().startswith("FAULT ")
    process.send_signal(signal.SIGINT)
    out, err = process.communicate(timeout=20)
    report = json.loads((target / "report.json").read_bytes())
    assert process.returncode == 2 and err == "WARNING The graphics stopped. Going on from tick 9.\n" and report["cancelled"] and report["last_tick"] == 8 and report["resumable"], (out, err)
    print("PASS cancel during recovery", flush=True)

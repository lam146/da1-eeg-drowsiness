"""Build the blink-guard edition from the reviewed N16 Monitor Windows package."""

import argparse
import hashlib
import json
import marshal
import struct
import sys
import zlib
from pathlib import Path

from PyInstaller.archive.readers import CArchiveReader
from PyInstaller.archive.writers import CArchiveWriter

ENTRY = "n16_live_app"
MANIFEST = "n16_release\\release.json"
SUPPORTED_RELEASES = {"N16_Welch_Anchored_4": .545, "N16_Welch_HaiTocDo": .565}

BOOTSTRAP = """
import marshal as _n16_marshal

def _n16_original():
    namespace = globals()
    previous_name = namespace["__name__"]
    namespace["__name__"] = "_n16_embedded_monitor"
    try:
        exec(_n16_marshal.loads(ORIGINAL_ENTRY), namespace)
    finally:
        namespace["__name__"] = previous_name

_n16_original()
_n16_load_detector = load_detector

def load_detector(directory, variant="LowRepeat"):
    detector = _n16_load_detector(directory, variant)
    manifest = json.loads((directory / "release.json").read_text(encoding="utf-8-sig"))
    profile = manifest["variants"][variant]
    estimator = profile.get("runtime_spectral_estimator")
    if estimator is not None:
        detector.spectral_estimator = estimator
    options = profile.get("blink_burst_guard")
    if options is not None:
        install_blink_guard(detector, options)
    return detector

main()
"""


def build(source, output, settings, policy=None, hud_source=None, model_source=None, blink_policy=None):
    archive = CArchiveReader(str(source))
    binary = source.read_bytes()
    if archive._end_offset != len(binary):
        raise ValueError("Expected an unsigned N16 onefile executable without a trailing overlay")
    cookie_start = archive._end_offset - archive._COOKIE_LENGTH
    magic, _, _, _, python_version, library = struct.unpack_from(archive._COOKIE_FORMAT, binary, cookie_start)
    if python_version != sys.version_info.major * 100 + sys.version_info.minor:
        raise ValueError("Use the same Python version that built the original EXE")
    manifest = json.loads(archive.extract(MANIFEST))
    variant = manifest["variants"]["LowRepeat"]
    model = archive.extract("n16_release\\" + variant["file"])
    if hashlib.sha256(model).hexdigest() != variant["sha256"]:
        raise ValueError("The embedded N16 candidate hash does not match the manifest")
    if SUPPORTED_RELEASES.get(manifest["release"]) != variant["threshold"]:
        raise ValueError("The supplied EXE is not the reviewed N16 Welch monitor")
    if model_source is not None and policy is None:
        raise ValueError("A new model requires a calibrated alarm policy")
    if policy is not None:
        if manifest["release"] != "N16_Welch_HaiTocDo":
            raise ValueError("Two-speed policy overrides require the HaiTocDo monitor")
        slow, count, fast, fast_count, release, release_count = policy
        if not 0 <= release <= slow < fast <= 1 or min(count, fast_count, release_count) < 1:
            raise ValueError("Invalid two-speed thresholds or confirmation counts")
        manifest["consecutive"] = count
        variant.update(threshold=slow, release_threshold=release, release_consecutive=release_count)
        if fast_count < count:
            variant.update(fast_threshold=fast, fast_consecutive=fast_count)
        else:
            # A higher threshold with at least as many consecutive samples cannot trigger first.
            variant.pop("fast_threshold", None)
            variant.pop("fast_consecutive", None)
        model_payload = json.loads(model if model_source is None else model_source.read_bytes())
        if model_source is not None:
            if model_payload.get("spectral_estimator") != "welch_blend":
                raise ValueError("The new model must use the packaged Welch features")
            variant["runtime_spectral_estimator"] = "welch_blend"
        model_payload["threshold"] = slow
        model = (json.dumps(model_payload, ensure_ascii=False, indent=2) + "\n").encode()
        variant["sha256"] = hashlib.sha256(model).hexdigest()
        manifest["release"] += "_S02Trial" if model_source is None else "_Retrained"
    else:
        manifest["release"] += "_BlinkGuard"
    if settings is not None:
        variant["blink_burst_guard"] = settings
    guard = Path(__file__).with_name("monitor_blink_guard.py").read_text(encoding="utf-8")
    original = archive.extract(ENTRY)
    bootstrap = BOOTSTRAP
    if hud_source is not None or blink_policy is not None:
        startup, separator, tail = BOOTSTRAP.rpartition("\nmain()\n")
        if not separator or tail:
            raise RuntimeError("Cannot locate the monitor entry point")
        additions = []
        if blink_policy is not None:
            additions.append(Path(__file__).with_name("monitor_blink_count.py").read_text(encoding="utf-8"))
            additions.append("N16_BLINK_POLICY = " + repr(json.loads(blink_policy.read_bytes())))
        if hud_source is not None:
            additions.append(hud_source.read_text(encoding="utf-8"))
        run = "main()"
        if blink_policy is not None:
            run = (
                'if len(sys.argv) == 4 and sys.argv[1] == "--blink-count":\n'
                '    blink_csv(sys.argv[2], sys.argv[3], N16_BLINK_POLICY)\n'
                'elif len(sys.argv) == 4 and sys.argv[1] == "--eye-live-replay":\n'
                '    replay_eye_csv(sys.argv[2], sys.argv[3], N16_BLINK_POLICY)\n'
                'elif len(sys.argv) == 4 and sys.argv[1] == "--blink-live-replay":\n'
                '    replay_live_blinks(sys.argv[2], sys.argv[3], N16_BLINK_POLICY)\n'
                'else:\n'
                '    main()'
            )
        bootstrap = "\n".join([startup, *additions, run, ""])
    wrapper = guard + "\nORIGINAL_ENTRY = " + repr(original) + "\n" + bootstrap
    replacements = {
        ENTRY: marshal.dumps(compile(wrapper, "n16_monitor_blink_guard.py", "exec")),
        MANIFEST: (json.dumps(manifest, indent=2) + "\n").encode(),
    }
    if policy is not None:
        replacements["n16_release\\" + variant["file"]] = model
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        stream.write(binary[:archive._start_offset])
        start = stream.tell()
        toc = []
        for name, (offset, length, expanded_length, compressed, kind) in archive.toc.items():
            if name in replacements:
                content = replacements[name]
                expanded_length = len(content)
                packed = zlib.compress(content, 9) if compressed else content
            else:
                first = archive._start_offset + offset
                packed = binary[first:first+length]
            toc.append((stream.tell() - start, len(packed), expanded_length, compressed, kind, name))
            stream.write(packed)
        toc.extend((0, 0, 0, 0, "o", name) for name in archive.options)
        toc_start = stream.tell() - start
        toc_data = CArchiveWriter._serialize_toc(toc)
        stream.write(toc_data)
        stream.write(struct.pack(archive._COOKIE_FORMAT, magic,
                    toc_start + len(toc_data) + archive._COOKIE_LENGTH, toc_start, len(toc_data),
                    python_version, library))
    built = CArchiveReader(str(output))
    if set(built.toc) != set(archive.toc) or built.options != archive.options:
        raise RuntimeError("The rebuilt package changed the original inventory")
    for name, expected in replacements.items():
        if built.extract(name) != expected:
            raise RuntimeError(f"Cannot verify the embedded resource {name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--minimum-peak", type=float, default=35.)
    parser.add_argument("--pair-peak", type=float)
    parser.add_argument("--hold-windows", type=int, default=0)
    parser.add_argument("--guard-mode", choices=("off", "fast", "all"), default="all")
    parser.add_argument("--policy", type=Path, help="JSON object with a six-element params array")
    parser.add_argument("--hud-source", type=Path, help="Optional Tk dashboard override")
    parser.add_argument("--model-source", type=Path, help="Optional fitted logistic or native RBF model JSON")
    parser.add_argument("--blink-policy", type=Path, help="Optional standalone blink-event counter policy")
    settings = vars(parser.parse_args())
    source, output = settings.pop("source"), settings.pop("output")
    policy = settings.pop("policy")
    hud_source = settings.pop("hud_source")
    model_source = settings.pop("model_source")
    blink_policy = settings.pop("blink_policy")
    mode = settings.pop("guard_mode")
    settings["fast_only"] = mode == "fast"
    build(source, output, settings if mode != "off" else None,
          json.loads(policy.read_text(encoding="utf-8-sig"))["params"] if policy else None,
          hud_source=hud_source, model_source=model_source, blink_policy=blink_policy)

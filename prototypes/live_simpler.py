"""Write one Ableton Simpler preset (.adv) that plays all slices of a pitch-splitter export, each on its own keys.
Live's own Grand Piano holds its samples this way, and that is made of Simplers only, which Live Lite has.
usage: live_simpler.py BLANK_SIMPLER.adv EXPORT_FOLDER
BLANK_SIMPLER.adv is an empty Simpler saved as a preset from Live 12."""
import csv, gzip, sys, xml.etree.ElementTree as ET
from pathlib import Path
import soundfile as sf
sys.path[:0] = [str(Path(__file__).resolve().parents[1])]
from pitch_splitter.export import key_zones

def add(parent, tag, value=None, **attributes):
    e = ET.SubElement(parent, tag, attributes)
    if value is not None: e.set("Value", str(value).lower() if isinstance(value, bool) else str(value))
    return e

def sample_part(number, wav, root, low, high, low_velocity=1, high_velocity=127):
    """One sample of the instrument: its keys, its root note, and where its file is."""
    info = sf.info(str(wav)); last = info.frames - 1
    p = ET.Element("MultiSamplePart", Id=str(number), InitUpdateAreSlicesFromOnsetsEditableAfterRead="false", HasImportedSlicePoints="true", NeedsAnalysisData="true")
    for tag, value in (("LomId", 0), ("Name", wav.stem), ("Selection", number == 0), ("IsActive", True), ("Solo", False)): add(p, tag, value)
    for tag, a, b in (("KeyRange", low, high), ("VelocityRange", low_velocity, high_velocity), ("SelectorRange", 0, 127)):
        r = add(p, tag)
        for name, value in (("Min", a), ("Max", b), ("CrossfadeMin", a), ("CrossfadeMax", b)): add(r, name, value)
    for tag, value in (("RootKey", root), ("Detune", 0), ("TuneScale", 100), ("Panorama", 0), ("Volume", 1), ("Link", False), ("SampleStart", 0), ("SampleEnd", last)): add(p, tag, value)
    for tag, mode in (("SustainLoop", 0), ("ReleaseLoop", 3)):          # both off
        loop = add(p, tag)
        for name, value in (("Start", 0), ("End", last), ("Mode", mode), ("Crossfade", 0), ("Detune", 0)): add(loop, name, value)
    ref = add(p, "SampleRef"); file = add(ref, "FileRef")
    for tag, value in (("RelativePathType", 0), ("RelativePath", ""), ("Path", wav.resolve()), ("Type", 1), ("LivePackName", ""), ("LivePackId", ""), ("OriginalFileSize", 0), ("OriginalCrc", 0)): add(file, tag, value)
    add(ref, "LastModDate", 0); add(ref, "SourceContext")
    for tag, value in (("SampleUsageHint", 0), ("DefaultDuration", info.frames), ("DefaultSampleRate", info.samplerate), ("SamplesToAutoWarp", 0)): add(ref, tag, value)
    return p

def write_simpler(blank, folder, name):
    root = ET.fromstring(gzip.open(blank).read()); simpler = root.find("OriginalSimpler")
    rows = sorted(csv.DictReader(open(folder / "metadata.csv", newline="")), key=lambda r: (int(r["midi_note"]), int(r["take_rank"]))); best = {}
    for r in rows: best.setdefault(int(r["midi_note"]), folder / r["filename"])
    parts = simpler.find("Player/MultiSampleMap/SampleParts"); parts.clear()
    for number, (note, (low, high)) in enumerate(key_zones(list(best), "spread").items()): parts.append(sample_part(number, best[note], note, low, high))
    def put(path, value): simpler.find(path).set("Value", value)
    put("UserName", name)
    put("Player/LoopModulators/IsModulated", "false"); put("Player/LoopModulators/LoopOn/Manual", "false")   # as in the Grand Piano: every sample has its own start and end
    put("Globals/NumVoices", "14")                                                                             # the 15th choice, 32 voices
    out = folder / f"{name}.adv"
    with gzip.open(out, "wb") as f: f.write(b'<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(root, encoding="utf-8"))
    return out, parts

if __name__ == "__main__":
    folder = Path(sys.argv[2]); out, parts = write_simpler(sys.argv[1], folder, folder.name.replace("_slices", "")); print(out.name, out.stat().st_size, "bytes,", len(parts), "samples")

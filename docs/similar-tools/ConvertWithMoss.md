# ConvertWithMoss: what pitch-splitter can learn

ConvertWithMoss shows that pitch-splitter's zones already hold nearly everything other samplers need. Best steps, in order: build one shared Instrument model in export.py; write DecentSampler and Bitwig files (small XML, a day or less each); put the root note into each WAV with a smpl chunk; then add an Ableton Sampler .adv. This code writes only the Sampler device, never Simpler, so its Ableton route needs Live Suite. It reads Simpler presets, whose sample-map structure is the same, so a one-sample Simpler preset looks possible, but only from a template saved in the user's own Live. Nothing Ableton-related can be proven without Live. Format facts can be reimplemented; the .adv template files are LGPL.

## 1. One Instrument description that every writer shares
*architecture · impact 4/5 · effort S · idea only*

**What they do.** Every reader fills the same model (source > groups > zones > loops) and every creator writes from it. Limits of a target format are handled inside that format's creator, for example OP-XY's 24-region limit.

**What pitch-splitter could do.** In export.py add frozen dataclasses Zone and Instrument plus build_instrument(takes, sr, mode, export_mode, release_s), which calls group_by_pitch, key_zones and velocity_ranges once. Rewrite write_sfz and write_sampler_map to take an Instrument; tests/test_export.py should keep the same output. In pipeline.py replace the per-file if blocks (lines 413-434) with a WRITERS table of setting name, file name and function. Move each new format into its own small function. Do this before adding any format.

Evidence:
- `ReposToStudy/ConvertWithMoss-main/src/main/java/de/mossgrabers/convertwithmoss/core/IMultisampleSource.java:76 - getGroups() is the root of the model`
- `ReposToStudy/ConvertWithMoss-main/src/main/java/de/mossgrabers/convertwithmoss/core/model/ISampleZone.java:58-393 - play logic, sequence position, start/stop, loops, key and velocity range, root, gain, tuning`
- `ReposToStudy/ConvertWithMoss-main/src/main/java/de/mossgrabers/convertwithmoss/format/teenage/opxy/OpXyCreator.java:138-141 - format limit handled in the writer`
- `pitch_splitter/export.py:86-101 - write_sfz builds groups, zones and velocity ranges itself`
- `pitch_splitter/export.py:116-139 - write_sampler_map builds the same things again`

## 2. DecentSampler .dspreset
*export · impact 4/5 · effort S · reimplement from the method*

**What they do.** Writes a small XML file: DecentSampler > groups > group > sample, with sample paths relative to the preset. The large UI template is an optional extra. DecentSampler is described in the docs as a free plugin.

**What pitch-splitter could do.** Add write_dspreset(path, instrument) to export.py using xml.etree.ElementTree, with one <group> per pitch, bare file names as paths, loopEnabled="false", and the release time on <groups>. Add a write_dspreset option in settings.py; list it in cli.py line 147 and gui/settings_panel.py lines 44-45. Test by parsing the XML back, then open one file in the free plugin.

Evidence:
- `ReposToStudy/ConvertWithMoss-main/src/main/java/de/mossgrabers/convertwithmoss/format/decentsampler/DecentSamplerCreator.java:316-326 - root element, minVersion 1.11, groups`
- `ReposToStudy/ConvertWithMoss-main/src/main/java/de/mossgrabers/convertwithmoss/format/decentsampler/DecentSamplerCreator.java:635-679 - sample attributes`
- `ReposToStudy/ConvertWithMoss-main/src/main/java/de/mossgrabers/convertwithmoss/format/decentsampler/DecentSamplerCreator.java:686-689 - comment that loops are on by default, so loopEnabled=false is written`
- `ReposToStudy/ConvertWithMoss-main/src/main/java/de/mossgrabers/convertwithmoss/format/decentsampler/DecentSamplerCreator.java:380-383 - seqMode and seqLength on the group`
- `ReposToStudy/ConvertWithMoss-main/documentation/README-FORMATS.md:375 - free plugin`

## 3. Root note and fine tuning inside every WAV (smpl chunk)
*export · impact 4/5 · effort S · reimplement from the method*

**What they do.** Can write a smpl chunk with root note, fine tuning and loops, and an inst chunk with root, tuning, gain, key range and velocity range. A smpl chunk with zero loops is still written, so it can carry the root alone.

**What pitch-splitter could do.** Add add_smpl_chunk(path, root, cents) in export.py, called right after sf.write in pipeline.py. With struct, append 'smpl' (36 bytes, zero loops) after the data chunk and its pad byte, then correct the RIFF size. Leave inst off by default because some parsers are strict. Test against fixed expected bytes, not only a round trip, and include an odd-length 24-bit mono file and a negative tuning. Whether Live reads the root from smpl is not stated in this repo; check it in Live.

Evidence:
- `ReposToStudy/ConvertWithMoss-main/src/main/java/de/mossgrabers/convertwithmoss/core/creator/AbstractWavCreator.java:282-312 - smpl fields`
- `ReposToStudy/ConvertWithMoss-main/src/main/java/de/mossgrabers/convertwithmoss/core/creator/AbstractWavCreator.java:321-337 - inst fields`
- `ReposToStudy/ConvertWithMoss-main/src/main/java/de/mossgrabers/convertwithmoss/file/wav/SampleChunk.java:231-256 - folding negative cents into the next higher note`
- `ReposToStudy/ConvertWithMoss-main/documentation/CHANGELOG.md:898 - their own past error: two sign bugs that cancelled in round trips`
- `ReposToStudy/ConvertWithMoss-main/documentation/CHANGELOG.md:101 - missing pad byte after an odd-sized chunk, for example 24-bit mono data`
- `pitch_splitter/pipeline.py:424 - sf.write writes plain WAV`

## 4. Ableton Sampler preset (.adv), for Live Suite
*export · impact 4/5 · effort M · reimplement from the method*

**What they do.** Fills a complete saved Sampler preset (about 1,470 lines of XML) with one MultiSamplePart per zone, then gzips it. It writes a Samples/Imported and Presets/Instruments/Sampler folder pair to copy into the User Library.

**What pitch-splitter could do.** Do not copy their templates. Have the user save one Sampler preset with a single sample from their own Live, unzip it, and use that as the template. write_adv(instrument, user_library) clones the MultiSamplePart for each zone with ElementTree and gzips the result. Write WAVs and preset into the User Library layout, and also fill <Path> with the real absolute path instead of their fixed dummy. Say 'needs Live Suite' in the setting's help text. Budget time for trying files in Live.

Evidence:
- `ReposToStudy/ConvertWithMoss-main/src/main/java/de/mossgrabers/convertwithmoss/format/ableton/AbletonCreator.java:94-122 - folders and gzip`
- `ReposToStudy/ConvertWithMoss-main/src/main/java/de/mossgrabers/convertwithmoss/format/ableton/AbletonCreator.java:593-676 - per-zone fields`
- `ReposToStudy/ConvertWithMoss-main/src/main/resources/de/mossgrabers/convertwithmoss/templates/adv/ADV12-Template.xml:2-3 - version fields and MultiSampler device`
- `ReposToStudy/ConvertWithMoss-main/src/main/resources/de/mossgrabers/convertwithmoss/templates/adv/ADV-MultiSamplePart-Template.xml:47-62 - sample reference`
- `ReposToStudy/ConvertWithMoss-main/documentation/README-FORMATS.md:178 - files must sit in the User Library`
- `ReposToStudy/ConvertWithMoss-main/documentation/README-FORMATS.md:186 - version 12 files do not load in Live 11`

## 5. Simpler preset for every Live edition: try it before building it
*export · impact 3/5 · effort M · idea only*

**What they do.** Only reads Simpler (OriginalSimpler). It reads Simpler and Sampler through the same path, Player > MultiSampleMap > SampleParts > MultiSamplePart, so one part per file is the likely shape. No Simpler writer exists.

**What pitch-splitter could do.** Experiment first: save two Simpler presets from Live, one classic and one in slicing mode with manual slices, unzip them, and swap in another WAV. If Live opens them, add a one-sample Simpler preset for the best take, reusing the .adv code. A sliced version would point at the original recording with note starts as slice points; the slicing mode value is not in this repo, so read it from the saved file. A Simpler preset holds one sample, so it cannot replace a key-mapped instrument.

Evidence:
- `ReposToStudy/ConvertWithMoss-main/src/main/java/de/mossgrabers/convertwithmoss/format/ableton/AbletonTag.java:18 - OriginalSimpler tag`
- `ReposToStudy/ConvertWithMoss-main/src/main/java/de/mossgrabers/convertwithmoss/format/ableton/AbletonDetector.java:1511-1522 - either device accepted`
- `ReposToStudy/ConvertWithMoss-main/src/main/java/de/mossgrabers/convertwithmoss/format/ableton/AbletonDetector.java:612-619 - same map elements for both`
- `ReposToStudy/ConvertWithMoss-main/documentation/README-FORMATS.md:169 - reads Sampler and Simpler, writes ADV`
- `ReposToStudy/ConvertWithMoss-main/src/main/resources/de/mossgrabers/convertwithmoss/templates/adv/ADV-MultiSamplePart-Template.xml:63-66,101-108 - slicing fields and SlicePoint shape`

## 6. Bitwig .multisample
*export · impact 3/5 · effort S · reimplement from the method*

**What they do.** Writes an uncompressed zip holding multisample.xml and the WAVs. The docs say the stock sampler in Bitwig Studio and Presonus Studio One both support it.

**What pitch-splitter could do.** Add write_multisample(path, instrument) in export.py with zipfile.ZIP_STORED and ElementTree, reading the WAVs just written. Set zone-logic="round-robin" when a pitch has several takes in round-robin mode. Leave it off by default, as it stores a second copy of the audio.

Evidence:
- `ReposToStudy/ConvertWithMoss-main/src/main/java/de/mossgrabers/convertwithmoss/format/bitwig/BitwigMultisampleCreator.java:79-84 - stored zip and file name`
- `ReposToStudy/ConvertWithMoss-main/src/main/java/de/mossgrabers/convertwithmoss/format/bitwig/BitwigMultisampleCreator.java:104-128 - header elements`
- `ReposToStudy/ConvertWithMoss-main/src/main/java/de/mossgrabers/convertwithmoss/format/bitwig/BitwigMultisampleCreator.java:205-243 - sample, key and velocity elements`
- `ReposToStudy/ConvertWithMoss-main/documentation/README-FORMATS.md:337 - Bitwig and Studio One, zip archive`

## 7. Three small SFZ additions
*export · impact 3/5 · effort S · reimplement from the method*

**What they do.** Always states the loop mode, writes leftover tuning per region, and can switch velocity-to-volume tracking down.

**What pitch-splitter could do.** In write_sfz, write loop_mode=no_loop on each group, or one_shot through a new setting. Write tune=-(offset + shift) when a measured remainder exists; take.processing already has both numbers. Only do this if the measured offset is trusted, since pYIN is often wrong on dense slices. Offer amp_veltrack as a setting for velocity layers, whose recorded levels already differ. Use the same tuning value in the smpl chunk and the other writers.

Evidence:
- `ReposToStudy/ConvertWithMoss-main/src/main/java/de/mossgrabers/convertwithmoss/format/sfz/SfzCreator.java:513-516 - loop_mode one_shot or no_loop`
- `ReposToStudy/ConvertWithMoss-main/src/main/java/de/mossgrabers/convertwithmoss/format/sfz/SfzCreator.java:397-407 - transpose and tune`
- `ReposToStudy/ConvertWithMoss-main/src/main/java/de/mossgrabers/convertwithmoss/format/sfz/SfzCreator.java:572-576 - amp_veltrack`
- `pitch_splitter/export.py:91-101 - none of these are written`
- `pitch_splitter/processing.py:246-252 - offsets inside the tolerance are measured, then left in the audio`

## 8. Measure the click at a loop point before writing a loop
*sound · impact 2/5 · effort S · reimplement from the method*

**What they do.** Compares the jump at the loop point with normal sample-to-sample movement nearby. A loop is reported only if the jump is at least 8 times the median, at least 2% of the local peak, and also breaks the curve of the wave. Clean loops are never moved.

**What pitch-splitter could do.** Only if loops are ever added: a loop_click(audio, start, end) function in processing.py as a pass or fail gate, so a slice gets a loop only when it passes and is otherwise written without one. Since loops rarely work on slices from real songs, keep this last.

Evidence:
- `ReposToStudy/ConvertWithMoss-main/src/main/java/de/mossgrabers/convertwithmoss/core/algorithm/LoopClickDetector.java:45-52 - thresholds`
- `ReposToStudy/ConvertWithMoss-main/src/main/java/de/mossgrabers/convertwithmoss/core/algorithm/LoopClickDetector.java:181-186 - both tests required`
- `ReposToStudy/ConvertWithMoss-main/src/main/java/de/mossgrabers/convertwithmoss/core/algorithm/LoopZeroSnapper.java:52-67 - limits; a move must cut the click to 70% or less`
- `ReposToStudy/ConvertWithMoss-main/src/main/java/de/mossgrabers/convertwithmoss/core/algorithm/LoopZeroSnapper.java:143-145 - loops that wrap cleanly are left alone`

## 9. OP-XY preset folder
*export · impact 2/5 · effort S · reimplement from the method*

**What they do.** Writes a folder ending in .preset with the WAVs and a patch.json. It keeps one velocity layer and at most 24 regions, and warns about samples over 20 seconds.

**What pitch-splitter could do.** Add write_opxy(out_dir, instrument) with json.dumps, using the best take per pitch and the 24 best-scored pitches. Only worth doing if a user with the device can test it.

Evidence:
- `ReposToStudy/ConvertWithMoss-main/src/main/java/de/mossgrabers/convertwithmoss/format/teenage/opxy/OpXyCreator.java:181-202 - top-level fields`
- `ReposToStudy/ConvertWithMoss-main/src/main/java/de/mossgrabers/convertwithmoss/format/teenage/opxy/OpXyCreator.java:259-291 - region fields`
- `ReposToStudy/ConvertWithMoss-main/documentation/README-FORMATS.md:1302-1306 - open format and limits, as stated by the authors`

# Questions and answers

## 1. What does a valid Ableton preset need here, what can't be checked without Live, and is a Simpler preset possible?

Container: UTF-8 XML, gzipped, ending .adv. Root <Ableton> has MajorVersion 5, MinorVersion (12.0_12203 or 11.0_11300), SchemaChangeCount 3, Creator (Ableton Live 12.2.7 or 11.3.22) and Revision. The child device is <MultiSampler>, which is Sampler, not Simpler. LastPresetRef names the preset; UserName is its title. Zones sit in Player > MultiSampleMap > SampleParts. The Live 12 template differs from 11 only in the header and four RoundRobin tags; the docs say a 12 file won't load in 11.

Per zone (MultiSamplePart Id=n): Name; KeyRange, VelocityRange and SelectorRange, each Min, Max, CrossfadeMin, CrossfadeMax; RootKey; Detune in cents; TuneScale 100; Panorama; Volume (linear, 1 = 0 dB, computed as 2^(dB/6)); SampleStart and SampleEnd in frames; SustainLoop (mode 0 off, 1 forward, 2 alternating); ReleaseLoop (3 off); SampleRef; then fixed slicing and warp blocks.

Sample reference: FileRef with RelativePathType 1, RelativePath ../../../Samples/Imported/<name>/<file>, an absolute Path, Type 1, OriginalFileSize; then LastModDate in seconds, DefaultDuration in frames and DefaultSampleRate. Their absolute path is a dummy (/Volumes/data/...), so they rely on the relative path and the User Library folders.

Round robins: native flag in Live 12. In Live 11 the takes are spread over the selector range and only the first sounds by default.

Needs Live to check: whether it opens at all, which tags can be left out, whether other relative paths work (for example WAVs beside the preset), whether size and date must match, whether SampleEnd is inclusive, and whether newer Live versions accept the old header.

Simpler: this code cannot write it. It reads OriginalSimpler through the same sample-map elements, so a one-sample preset is plausible from a template saved in Live. A sliced preset is less certain: the slice point shape is visible, but the slicing mode value was not found.

Evidence:
- `ReposToStudy/ConvertWithMoss-main/src/main/java/de/mossgrabers/convertwithmoss/format/ableton/AbletonCreator.java:94-122`
- `ReposToStudy/ConvertWithMoss-main/src/main/java/de/mossgrabers/convertwithmoss/format/ableton/AbletonCreator.java:140-146`
- `ReposToStudy/ConvertWithMoss-main/src/main/java/de/mossgrabers/convertwithmoss/format/ableton/AbletonCreator.java:606-673`
- `ReposToStudy/ConvertWithMoss-main/src/main/resources/de/mossgrabers/convertwithmoss/templates/adv/ADV12-Template.xml:2-3,23-59`
- `ReposToStudy/ConvertWithMoss-main/src/main/resources/de/mossgrabers/convertwithmoss/templates/adv/ADV11-Template.xml:2`
- `ReposToStudy/ConvertWithMoss-main/src/main/resources/de/mossgrabers/convertwithmoss/templates/adv/ADV-MultiSamplePart-Template.xml:1-109`
- `ReposToStudy/ConvertWithMoss-main/documentation/README-FORMATS.md:178-186`
- `ReposToStudy/ConvertWithMoss-main/src/main/java/de/mossgrabers/convertwithmoss/format/ableton/AbletonDetector.java:612-619,663-673,1511-1522`

## 2. The exact smpl and inst chunk rules, and which samplers read them?

smpl: 36 bytes plus 24 per loop, little-endian 32-bit fields. 0x00 manufacturer 0; 0x04 product 0; 0x08 sample period = round(1e9 / sample rate); 0x0C root note; 0x10 pitch fraction = cents / 100 * 2^32; 0x14 and 0x18 SMPTE 0; 0x1C loop count; 0x20 sampler data size 0 (not the loop list size, a bug they fixed). Each loop: cue ID, type (0 forward, 1 alternating, 2 backward), start, end, fraction, play count.

Loop end: inclusive. The model and the chunk comment both say the end frame is played. The comment calls these byte offsets, but the code writes the model's frame numbers unchanged.

Fine tuning: the fraction only goes up. A sample needing -20 cents is stored as root + 1 with +80 cents. A slice that sounds 20 cents sharp needs -20.

Play count: never set by the writers, so it stays 0, which means loop until released.

inst: 7 bytes: root, fine tune (signed, limited to -50..50 cents), gain in whole dB (signed), low key, high key, low velocity, high velocity. Seven is odd, so it needs a pad byte.

Defaults: smpl and inst are off for SFZ, DecentSampler, Ableton and Bitwig.

Readers named in the docs: Akai AKP samplers take root and loops from smpl; the MPC seems always to read loops from it (the authors' wording); ISLA S2400 loops are stored there; Elektron Tonverk uses it and has a strict parser that expects only fmt, data and smpl. Whether Ableton, Bitwig or DecentSampler read smpl roots: not found.

Evidence:
- `ReposToStudy/ConvertWithMoss-main/src/main/java/de/mossgrabers/convertwithmoss/file/wav/SampleChunk.java:30-32,231-256,316,465-526`
- `ReposToStudy/ConvertWithMoss-main/src/main/java/de/mossgrabers/convertwithmoss/core/creator/AbstractWavCreator.java:282-337`
- `ReposToStudy/ConvertWithMoss-main/src/main/java/de/mossgrabers/convertwithmoss/core/model/ISampleLoop.java:74`
- `ReposToStudy/ConvertWithMoss-main/src/main/java/de/mossgrabers/convertwithmoss/file/wav/InstrumentChunk.java:19,52-204`
- `ReposToStudy/ConvertWithMoss-main/src/main/java/de/mossgrabers/convertwithmoss/core/settings/WavChunkSettingsUI.java:63-66`
- `ReposToStudy/ConvertWithMoss-main/src/main/java/de/mossgrabers/convertwithmoss/format/ableton/AbletonCreatorUI.java:43`
- `ReposToStudy/ConvertWithMoss-main/documentation/README-FORMATS.md:195`
- `ReposToStudy/ConvertWithMoss-main/documentation/README-FORMATS.md:737`
- `ReposToStudy/ConvertWithMoss-main/documentation/CHANGELOG.md:105`
- `ReposToStudy/ConvertWithMoss-main/documentation/CHANGELOG.md:465`
- `ReposToStudy/ConvertWithMoss-main/documentation/CHANGELOG.md:1097`

## 3. The smallest DecentSampler preset and Bitwig .multisample, field by field

These are the smallest sets I would write, taken from what the creators write; the repo has no list of which fields are truly required, so test them in the players.

DecentSampler (.dspreset, plain XML): <DecentSampler minVersion="1.11"> > <groups release="0.05"> > one <group> per pitch > <sample path="C3.wav" rootNote="60" loNote="59" hiNote="61" loVel="1" hiVel="127" loopEnabled="false"/>. loopEnabled=false matters because loops are on by default. For round robins put seqMode="round_robin" and seqLength on the group and seqPosition on each sample. Optional: tuning in semitones, volume="-3dB", start, end, ampVelTrack on the group, ampEnvEnabled="false" for one-shots. No <ui> is needed for the mapping. A .dslibrary is a zip of presets and samples.

Bitwig (.multisample, uncompressed zip): multisample.xml plus the WAVs at the top level. <multisample name="..."> with text elements generator, category, creator, description and a keywords element; optional <group name color>. Per file: <sample file="C3.wav" sample-start="0.000" sample-stop="N" reverse="false"> with <key low root high track="1" low-fade="0" high-fade="0"/> and <velocity low high low-fade="0" high-fade="0"/>. Optional: group index, gain in dB, tune in semitones on <key>, zone-logic="round-robin" on <sample>, and <loop mode start stop fade>. It has no release time field in this writer.

Caution: the exact seqMode text comes from a constant I did not open; check it in DecentSamplerTag.java before use.

Evidence:
- `ReposToStudy/ConvertWithMoss-main/src/main/java/de/mossgrabers/convertwithmoss/format/decentsampler/DecentSamplerCreator.java:287-292,316-383,635-707`
- `ReposToStudy/ConvertWithMoss-main/src/main/java/de/mossgrabers/convertwithmoss/format/decentsampler/DecentSamplerTag.java:22-24,182-196,220,245-294`
- `ReposToStudy/ConvertWithMoss-main/src/main/java/de/mossgrabers/convertwithmoss/format/bitwig/BitwigMultisampleCreator.java:79-84`
- `ReposToStudy/ConvertWithMoss-main/src/main/java/de/mossgrabers/convertwithmoss/format/bitwig/BitwigMultisampleCreator.java:104-128`
- `ReposToStudy/ConvertWithMoss-main/src/main/java/de/mossgrabers/convertwithmoss/format/bitwig/BitwigMultisampleCreator.java:205-273`

## 4. Which SFZ opcodes does it write that export.py doesn't, and which matter?

export.py writes sample, lokey, hikey, pitch_keycenter, ampeg_release, seq_length, seq_position, lovel and hivel.

Extra ones here: group_label, global_label, polyphony, trigger, direction, key, key and velocity crossfades (xfin/xfout), offset, end, transpose, tune, pitch_keytrack, volume, amp_veltrack, amp_velcurve_N, amp_keytrack, amp_keycenter, pan, bend_up, bend_down, the rest of the amp envelope, pitch envelope, pitch and volume LFOs, loop_mode, loop_type, loop_start, loop_end, loop_crossfade, loop_tune, group and off_by, filter settings and key-switches.

Worth having: loop_mode (no_loop, or one_shot for short hits); tune, for the small error left when correction is skipped inside the tolerance; amp_veltrack, for velocity layers whose recorded loudness already differs.

Maybe: velocity crossfades, but overlapping two takes from a song can sound phasey, so off by default. loop_* only if loops are added.

Skip: filters, LFOs, pitch envelopes, key-switches and labels. The value judgements are mine, not the repo's.

Evidence:
- `pitch_splitter/export.py:91-101`
- `ReposToStudy/ConvertWithMoss-main/src/main/java/de/mossgrabers/convertwithmoss/format/sfz/SfzCreator.java:205-283`
- `ReposToStudy/ConvertWithMoss-main/src/main/java/de/mossgrabers/convertwithmoss/format/sfz/SfzCreator.java:304-425`
- `ReposToStudy/ConvertWithMoss-main/src/main/java/de/mossgrabers/convertwithmoss/format/sfz/SfzCreator.java:433-554`
- `ReposToStudy/ConvertWithMoss-main/src/main/java/de/mossgrabers/convertwithmoss/format/sfz/SfzCreator.java:571-620`
- `ReposToStudy/ConvertWithMoss-main/src/main/java/de/mossgrabers/convertwithmoss/format/sfz/SfzCreator.java:676-693`
- `pitch_splitter/processing.py:246-252`

## 5. What is the smallest Python equivalent of its shared model?

Two frozen dataclasses and plain functions; no interfaces, groups class, filters or envelopes.

Zone: filename, frames, root, lokey, hikey, lovel=1, hivel=127, seq_position=0, tune_cents=0.0, take (for the JSON map's score fields), loop=None (start and inclusive end).

Instrument: name, sample_rate, channels, release_s, export_mode, zones.

build_instrument(takes, ...) does the grouping, key zones and velocity ranges once. Each writer is write_x(path, instrument). A table maps setting name to file name and writer. Writers group zones by root where a format needs it. Fix three conventions in the docstring: frames, inclusive ends, and tune_cents meaning the change to apply at playback (positive = higher). About 60 lines, my estimate.

Evidence:
- `ReposToStudy/ConvertWithMoss-main/src/main/java/de/mossgrabers/convertwithmoss/core/IMultisampleSource.java:76`
- `ReposToStudy/ConvertWithMoss-main/src/main/java/de/mossgrabers/convertwithmoss/core/model/IGroup.java:187`
- `ReposToStudy/ConvertWithMoss-main/src/main/java/de/mossgrabers/convertwithmoss/core/model/ISampleZone.java:58-393`
- `ReposToStudy/ConvertWithMoss-main/src/main/java/de/mossgrabers/convertwithmoss/core/model/ISampleZone.java:104-112`
- `pitch_splitter/export.py:34-71`
- `pitch_splitter/export.py:86-101`
- `pitch_splitter/export.py:116-149`

## 6. Rank other cheap formats (text, XML, zip) by value to musicians

My ranking; the format facts are from the docs. DecentSampler and Bitwig come first and are covered above.
1. TX16Wx .txprog: XML with separate samples; free plugin for Windows and macOS. Their writer is 1,058 lines, though a plain mapping would need far less.
2. Renoise .xrni: zip with Instrument.xml and FLAC samples; useful to tracker users; notes stop at 119.
3. OP-XY .preset: folder with patch.json, very cheap, but few owners, 24 zones, no velocity layers.
4. TAL Sampler .talsmpl: one preset file plus a sample folder, but it has no overlapping samples, so zones must be spread over 4 layers.
5. disting EX: mapping is mostly in the file names, with velocity and round robins; a niche Eurorack module.
Not cheap: FL Studio DirectWave .dwp is a binary structure.

Evidence:
- `ReposToStudy/ConvertWithMoss-main/documentation/README-FORMATS.md:356-360`
- `ReposToStudy/ConvertWithMoss-main/documentation/README-FORMATS.md:958-966`
- `ReposToStudy/ConvertWithMoss-main/documentation/README-FORMATS.md:1302-1306`
- `ReposToStudy/ConvertWithMoss-main/documentation/README-FORMATS.md:1289-1290`
- `ReposToStudy/ConvertWithMoss-main/documentation/README-FORMATS.md:638-639`
- `ReposToStudy/ConvertWithMoss-main/documentation/README-FORMATS.md:676`

# Avoid

- Copying the .adv template files or the DecentSampler ui.xml: they are part of an LGPL project. Save templates from your own Live instead.
- Calling the .adv 'Ableton support' without saying it needs Sampler (Live Suite). For other editions the WAV files remain the route unless the Simpler experiment works.
- Testing smpl writing only by reading it back with your own reader. Their two sign errors cancelled out that way (CHANGELOG.md:898). Compare with fixed expected bytes.
- Copying their frame-count habits blindly: the model says ends are inclusive (ISampleZone.java:104-112), yet a WAV's stop is set to the full length (WavFileSampleData.java:214) and loop length is end minus start (DefaultSampleLoop.java:121).
- Writing inst and other extra chunks by default: at least one device parser is reported as strict (CHANGELOG.md:1097).
- Using selector ranges for round robins in Live 11 files without a warning: only the first take is heard by default (README-FORMATS.md:180).
- Building filters, LFOs, key-switches or readers for other formats. They fill most of this code and add nothing to slices cut from songs.
- Adding loops to song slices just because the formats allow them.

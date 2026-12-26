"""The values to edit: the defaults of the settings, which flags, presets and the window
override, and a few numbers that can only be changed here."""

MIN_NOTE_DURATION_S = 0.15  # drop notes shorter than this (seconds)
MIN_CONFIDENCE = 0.3        # drop notes whose basic-pitch amplitude is below this (0-1)
AUDIBLE_ONLY = True         # leave out overtones and join split notes, as a listener would
ONE_PER_CHORD = False       # give each chord only one slice, for the note heard most strongly
SNAP_EDGES = False          # start slices at the audible attack, end them before the next one
PRE_ROLL_MS = 5.0           # padding kept before each detected onset (ms)
TAIL_MS = 5.0               # padding kept after each detected offset (ms)
FADE_MS = 5.0               # legacy symmetric fade length used by --raw / --fade-ms (ms)
FADE_IN_MS = 2.0            # short fade-in to preserve transients (ms)
FADE_OUT_MS = 10.0          # gentle fade-out to avoid abrupt cutoffs (ms)
FADE_CURVE = "cosine"       # cosine | linear
OUTPUT_SUBTYPE = "PCM_24"   # uncompressed 24-bit PCM WAV

# Detector sensitivity (0.05-0.95): how sure basic-pitch must be
ONSET_THRESHOLD = 0.5       # ... that a note starts; lower splits more, higher merges more
FRAME_THRESHOLD = 0.3       # ... that a note is sounding; lower finds more and longer notes

# Filtering and deduplication
MIN_NOTE = None             # optional minimum MIDI pitch (0-127 or name like C1)
MAX_NOTE = None             # optional maximum MIDI pitch (0-127 or name like C6)
MAX_OVERLAP = None          # drop notes overlapping other notes more than this (0-1)
MERGE_GAP_MS = None         # merge same-pitch detections separated by <= this gap (ms)

# Take selection (per MIDI pitch)
TAKES_PER_PITCH = 1         # keep the N best takes of each pitch; 0 = keep all
RANK_BY = "score"           # score | isolation | rms | peak | confidence | duration
# Weights of the composite "score". Each metric is scaled to 0-1 within the pitch.
SCORE_WEIGHTS = {
    "confidence": 0.30,
    "isolation": 0.30,
    "rms": 0.20,
    "duration": 0.15,
    "peak": 0.05,
}
MAX_SCORE_DURATION_S = 4.0  # cap duration contribution so merged pads don't dominate

# Filling in notes that have no slice, with pitch-shifted copies of the nearest slices
FILL_MISSING = False
FILL_RANGE = "gaps"         # gaps: lowest to highest slice; octaves: out to a C at both ends
FILL_LOW = None             # where to start instead (0-127 or name like C1); None = FILL_RANGE
FILL_HIGH = None            # where to stop instead (0-127 or name like C6); None = FILL_RANGE
FILL_MAX_SHIFT = 12         # leave notes missing that are further than this from any slice

# Processing: on by default with conservative settings (--raw turns it all off)
GATE_THRESHOLD_DB = None    # noise gate: silence what stays below this level (dBFS); None = off
NORMALIZE_LUFS = -18.0      # loudness target for each slice; None = off
MAX_GAIN_DB = 24.0          # cap positive normalization boost to avoid raising noise floor
COMPRESS = True
COMP_THRESHOLD_DB = -12.0   # gentle: only peaks above this are reduced
COMP_RATIO = 2.0
COMP_ATTACK_MS = 10.0       # slow enough to let each note's attack through
COMP_RELEASE_MS = 100.0
COMP_MAKEUP_DB = None       # dB after compression; None = auto (restore pre-comp loudness)
PITCH_CORRECT = True        # snap slices to the nearest semitone (formant-preserving)
PITCH_TOLERANCE_CENTS = 5.0 # leave slices this close to the semitone untouched
SKIP_BEND_CENTS = None      # skip pitch correction if basic-pitch bend range >= this (cents)
MAX_PITCH_ANALYSIS_S = 3.0  # cap audio window sent to pYIN so long pads stay fast
MIN_PITCH_PERIOD_SAMPLES = 16  # upsample before pYIN when a note's period is shorter than this
PITCH_CORRECT_STAGE = "after"  # after: each slice separately; before: whole recording once
PEAK_CEILING_DB = -1.0      # peak limit applied after any processing (dBFS)
TRUE_PEAK = False           # measure 4x-oversampled inter-sample peak for ceiling (needs scipy)

# Sampler mapping
ZONE_MODE = "spread"        # spread: fill key gaps between roots; root: one key per root
ZONE_EDGE_SEMITONES = 12    # in spread mode, how far the lowest/highest zones extend
EXPORT_MODE = "round-robin" # round-robin | velocity
AMPEG_RELEASE_S = 0.05      # SFZ ampeg_release (seconds)

# Naming and exports
NOTE_NAMING = "ableton"     # ableton: MIDI 60 = C3; standard: MIDI 60 = C4
WRITE_METADATA = True       # metadata.csv
WRITE_SAMPLER_MAP = True    # sampler_map.json
WRITE_SFZ = True            # <stem>.sfz

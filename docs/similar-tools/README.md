# What we learned from similar tools

A study from 26 December 2026: four related repos were read, and their most promising ideas rebuilt as small experiments. What follows from it is in the [roadmap](../roadmap.md). This page keeps the background.

## The four repos

| Repo | Worth taking | Licence, and what may be used |
|---|---|---|
| [PitchNet](https://github.com/SessionLoops/PitchNet), a pitch editor ([notes](PitchNet.md)) | Following a note's overtones as its pitch moves, overtones on hover, dashed rejected notes, split by click | AGPL-3.0: ideas only, no code |
| [StemDeck](https://github.com/stemdeckapp/stemdeck), a stem and MIDI app ([notes](StemDeck.md)) | Testing on music it wasn't tuned on, with results written beside each setting. The strongest-note fix, one note at a time, Guide mode, useful error messages | AGPL-3.0: ideas only, no code |
| [ConvertWithMoss](https://github.com/git-moss/ConvertWithMoss), a sampler format converter ([notes](ConvertWithMoss.md)) | One instrument description for all formats, exact format details, tests that compare files byte by byte | LGPL-3.0: format facts, no code or templates |
| [sample_tools](https://github.com/robotmitchum/sample_tools), Python sampling scripts ([notes](sample_tools.md)) | Velocity from loudness | MIT, stated in its README: code may be copied with its notice, but its WAV writer gets file sizes wrong |

The versions read were ZIP downloads from late December 2026: PitchNet and sample_tools (1.4.1) from `master`, StemDeck and ConvertWithMoss (22.2.0 in progress) from `main`. Paths in the notes that start with `ReposToStudy/<name>-main/` or `-master/` point into those downloads, which aren't kept. To look one up, open the same path on GitHub. Line numbers can be off by now.

## The listening test

One listener compared 24 slices blind, as they were cut and with other notes removed:

| Slices | As now | Gently cleaned | Fully cleaned | No difference |
|---|---|---|---|---|
| Clean (under 10% covered) | 1 | 0 | 0 | 7 |
| Partly covered | 2 | 0 | 4 | 2 |
| Heavily covered (60% or more) | 1 | 0 | 7 | 0 |

By guessing, 7 of 8 happens about once in 400 tries. But this is one person, and the groups were read after seeing the results, so it should be repeated. The two lowest notes (MIDI 37 and 39) were preferred as they are now.

The replay score is less clear. Cleaning raised it on all 12 test pieces, by 0.01 to 0.21, but on six real recordings it changed by only −0.01 to +0.02. Most slices in the dense test pieces are heavily covered, against 0 to 42% in the real recordings, so gains on test pieces are an upper limit.

## Other tools on the market

No tool was found that turns a finished song into a ready instrument with one sample per note. The closest:

| Tool | What it does | What's missing |
|---|---|---|
| [RipX DAW](https://hitnmix.com/ripx-daw/) | Splits a song into notes, and makes an instrument from any single extracted sound | No export to SFZ or to one file per note was found |
| Samplab | Edited single notes inside chords | [Bought by Apple](https://musictech.com/news/industry/why-did-apple-buy-ai-music-startup-samplab-and-how-might-this-impact-logic-pro/) in 2026, and its website is gone |
| [Xampler](https://hliuma.org/) | Turns one recording into a mapped instrument, with SFZ export, in the browser | Splits at silences and note starts, so it needs notes played one after another |
| [Logic's Sampler](https://support.apple.com/en-ca/102060) | Finds root notes and maps samples | Splits at silences, not inside chords |

A gap isn't proof of demand: nobody was found asking for exactly this, though Reddit couldn't be searched. Dense songs give slices of about 0.5 s, so the result is best described as plucks, stabs, voices and textures.

## Neural alternatives

- **[NoteSep](https://arxiv.org/abs/2609.29071)** separates single notes, and reports 7.4 dB against 2.5 dB for the kind of filter planned here. Its [code and weights](https://github.com/ben2002chou/notesep) are under the AGPL, and it only works at 16 kHz. Good for a comparison, not for shipping. Keep the cleaning step replaceable.
- **Dettato** could replace basic-pitch, but recommends an Nvidia card and needs gigabytes of memory for long songs.

## Second opinions

ChatGPT, Gemini and Claude were asked separately about cleaning, the window and the order of work. All three recommended the same method for cleaning, staying with Tkinter for now, and small sound fixes first. ChatGPT would build editing before cleaning, and the listening test decided against that, for covered slices. Gemini wanted to limit how much is removed, but the gentle version did about that and was never picked.

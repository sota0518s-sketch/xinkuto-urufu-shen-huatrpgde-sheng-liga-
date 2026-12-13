#!/usr/bin/env python3
"""
Compose, render, and master a Call of Cthulhu 7th Edition victory BGM:
「陽炎の陰陽師 ～黎明の焔、正義の裁き～」
(Solar Onmyoji: Flame of Dawn, Verdict of Justice)

Character & Theme:
- A cute, pure-hearted female Onmyoji investigator overflowing with justice
- Unconsciously worships the Sun God (Cthugha, The Living Flame)
- Arc: Calm solo piano -> Rising awakening -> Passionate fiery chorus ->
       Cosmic solar blessing & key-change climax -> Beautiful serene piano outro
"""

import math
import os
import random
import subprocess
import tempfile
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import mido
import numpy as np
from scipy import signal
from scipy.io import wavfile

# ---------------------------------------------------------------------------
# Constants & Configuration
# ---------------------------------------------------------------------------
PPQ = 480  # Ticks per quarter note
SAMPLE_RATE = 48000
SOUNDFONT_PATH = "/usr/share/sounds/sf3/MuseScore_General_Full.sf3"
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))
MIDI_OUT = os.path.join(OUTPUT_DIR, "bgm_solar_onmyoji_victory.mid")
MP3_OUT = os.path.join(OUTPUT_DIR, "bgm_solar_onmyoji_victory.mp3")

rng = random.Random(20261213)  # Deterministic humanization

# ---------------------------------------------------------------------------
# Pitch & Timing Helpers
# ---------------------------------------------------------------------------
NOTE_OFFSETS = {
    "C": 0, "C#": 1, "Db": 1,
    "D": 2, "D#": 3, "Eb": 3,
    "E": 4, "Fb": 4, "E#": 5,
    "F": 5, "F#": 6, "Gb": 6,
    "G": 7, "G#": 8, "Ab": 8,
    "A": 9, "A#": 10, "Bb": 10,
    "B": 11, "Cb": 11, "B#": 0,
}


def n(name: str, transpose: int = 0) -> int:
    """Convert scientific pitch name like 'F#5' or 'Bb3' to MIDI note number."""
    if len(name) >= 3 and name[1] in ("#", "b"):
        pc, octave = name[:2], int(name[2:])
    else:
        pc, octave = name[0], int(name[1:])
    return (octave + 1) * 12 + NOTE_OFFSETS[pc] + transpose


def beat_to_tick(bar_1based: int, beat_0based: float = 0.0) -> int:
    """4/4 meter: bar 1, beat 0.0 -> tick 0."""
    return int(round(((bar_1based - 1) * 4.0 + beat_0based) * PPQ))


def dur_to_ticks(beats: float) -> int:
    return max(1, int(round(beats * PPQ)))


def clamp(v: int, lo: int = 0, hi: int = 127) -> int:
    return max(lo, min(hi, int(round(v))))


# ---------------------------------------------------------------------------
# Event Container
# ---------------------------------------------------------------------------
@dataclass
class TrackBuilder:
    name: str
    channel: int
    program: int
    pan: int = 64
    volume: int = 100
    reverb: int = 40
    chorus: int = 15
    stem: str = "orch"  # piano | wafu | orch | perc
    events: List[Tuple[int, int, mido.Message]] = field(default_factory=list)
    # tuple: (abs_tick, priority, message) — lower priority runs first at same tick

    def add_cc(self, tick: int, control: int, value: int, priority: int = 1):
        self.events.append((
            max(0, tick),
            priority,
            mido.Message("control_change", channel=self.channel,
                         control=control, value=clamp(value), time=0),
        ))

    def add_note(
        self,
        bar: int,
        beat: float,
        pitch: int,
        dur_beats: float,
        vel: int,
        humanize_ticks: int = 0,
        humanize_vel: int = 0,
        tick_offset: int = 0,
    ):
        t0 = beat_to_tick(bar, beat) + tick_offset
        if humanize_ticks > 0:
            t0 += rng.randint(-humanize_ticks, humanize_ticks)
        t0 = max(0, t0)
        v = vel + (rng.randint(-humanize_vel, humanize_vel) if humanize_vel > 0 else 0)
        v = clamp(v, 1, 127)
        t1 = t0 + dur_to_ticks(dur_beats)
        # Note off gets priority 0 so re-articulated same-pitch notes turn off before on
        self.events.append((
            t0, 2,
            mido.Message("note_on", channel=self.channel, note=clamp(pitch), velocity=v, time=0),
        ))
        self.events.append((
            t1, 0,
            mido.Message("note_off", channel=self.channel, note=clamp(pitch), velocity=0, time=0),
        ))

    def add_pedal(self, bar: int, beat: float, dur_beats: float, clear_before: int = 24):
        """Press sustain pedal slightly after beat, lift slightly before end."""
        t0 = beat_to_tick(bar, beat) + 18
        t1 = beat_to_tick(bar, beat + dur_beats) - clear_before
        if t1 > t0:
            self.add_cc(t0, 64, 127, priority=3)
            self.add_cc(t1, 64, 0, priority=0)

    def add_expression_ramp(
        self,
        bar_start: int,
        beat_start: float,
        bar_end: int,
        beat_end: float,
        val_start: int,
        val_end: int,
        steps: int = 12,
    ):
        t0 = beat_to_tick(bar_start, beat_start)
        t1 = beat_to_tick(bar_end, beat_end)
        for i in range(steps + 1):
            frac = i / max(1, steps)
            t = int(round(t0 + (t1 - t0) * frac))
            v = int(round(val_start + (val_end - val_start) * frac))
            self.add_cc(t, 11, v, priority=1)

    def to_midi_track(self) -> mido.MidiTrack:
        tr = mido.MidiTrack()
        tr.append(mido.MetaMessage("track_name", name=self.name, time=0))
        if self.channel != 9:
            tr.append(mido.Message("program_change", channel=self.channel, program=self.program, time=0))
        else:
            # Drum channel: select Orchestra Kit or Standard Kit via program change
            tr.append(mido.Message("program_change", channel=9, program=self.program, time=0))
        tr.append(mido.Message("control_change", channel=self.channel, control=7, value=self.volume, time=0))
        tr.append(mido.Message("control_change", channel=self.channel, control=10, value=self.pan, time=0))
        tr.append(mido.Message("control_change", channel=self.channel, control=11, value=110, time=0))
        tr.append(mido.Message("control_change", channel=self.channel, control=91, value=self.reverb, time=0))
        tr.append(mido.Message("control_change", channel=self.channel, control=93, value=self.chorus, time=0))

        sorted_ev = sorted(self.events, key=lambda x: (x[0], x[1]))
        prev_tick = 0
        for tick, _, msg in sorted_ev:
            delta = max(0, tick - prev_tick)
            tr.append(msg.copy(time=delta))
            prev_tick = tick
        tr.append(mido.MetaMessage("end_of_track", time=PPQ * 4))
        return tr


# ---------------------------------------------------------------------------
# Musical Composition
# ---------------------------------------------------------------------------
def build_tempo_track() -> mido.MidiTrack:
    """Expressive tempo map with subtle rubato in Intro/Outro and exciting accelerando."""
    tr = mido.MidiTrack()
    tr.append(mido.MetaMessage("track_name", name="Tempo & Conductor", time=0))
    tr.append(mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0))
    tr.append(mido.MetaMessage("key_signature", key="D", time=0))

    # (bar, beat, bpm)
    tempo_points = [
        # Section 1: Calm Piano Intro (D major, breathing rubato around 88 BPM)
        (1, 0.0, 86.0),
        (4, 2.0, 82.0),
        (5, 0.0, 87.0),
        (7, 2.0, 83.0),
        (8, 2.0, 79.0),
        (9, 0.0, 88.0),
        (12, 2.0, 85.0),
        (13, 0.0, 90.0),
        (15, 2.0, 86.0),
        (16, 2.0, 82.0),
        # Section 2: Awakening & Ignition (Accelerando!)
        (17, 0.0, 108.0),
        (18, 0.0, 114.0),
        (19, 0.0, 120.0),
        (20, 0.0, 124.0),
        (21, 0.0, 128.0),
        (22, 0.0, 132.0),
        (23, 0.0, 135.0),
        (24, 0.0, 138.0),
        # Section 3: Chorus 1 (Passionate Heroic 138 BPM)
        (25, 0.0, 138.0),
        # Section 4: Solar Blessing & Modulation (138 BPM, slight breath before climax)
        (41, 0.0, 138.0),
        (48, 2.5, 134.0),
        # Section 5: Final Chorus Climax (E Major, Blazing 140 BPM!)
        (49, 0.0, 140.0),
        (63, 2.0, 134.0),
        (64, 0.0, 122.0),
        # Section 6: Beautiful Calm Piano Outro (E Major, graceful ritardando)
        (65, 0.0, 98.0),
        (66, 0.0, 92.0),
        (67, 0.0, 88.0),
        (68, 0.0, 84.0),
        (69, 0.0, 84.0),
        (72, 2.0, 79.0),
        (73, 0.0, 82.0),
        (76, 2.0, 76.0),
        (77, 0.0, 74.0),
        (78, 0.0, 70.0),
        (79, 0.0, 66.0),
        (80, 0.0, 60.0),
        (81, 0.0, 54.0),
        (82, 0.0, 48.0),
    ]

    # Key signature change at bar 49 -> E major
    events: List[Tuple[int, mido.MetaMessage]] = []
    for bar, beat, bpm in tempo_points:
        events.append((beat_to_tick(bar, beat), mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm), time=0)))
    events.append((beat_to_tick(49, 0.0), mido.MetaMessage("key_signature", key="E", time=0)))

    events.sort(key=lambda x: x[0])
    prev = 0
    for tick, msg in events:
        tr.append(msg.copy(time=max(0, tick - prev)))
        prev = tick
    tr.append(mido.MetaMessage("end_of_track", time=PPQ * 4))
    return tr


def compose_all_tracks() -> List[TrackBuilder]:
    # Initialize richly orchestrated instrument palette
    piano = TrackBuilder("Concert Grand Piano", channel=0, program=0, pan=64, volume=114, reverb=48, chorus=8, stem="piano")
    koto = TrackBuilder("Onmyoji Koto", channel=1, program=107, pan=88, volume=96, reverb=45, chorus=12, stem="wafu")
    celesta = TrackBuilder("Solar Celesta", channel=2, program=8, pan=78, volume=88, reverb=62, chorus=20, stem="wafu")
    harp = TrackBuilder("Celestial Harp", channel=3, program=46, pan=38, volume=86, reverb=55, chorus=12, stem="wafu")
    shakuhachi = TrackBuilder("Flute & Shakuhachi", channel=4, program=73, pan=70, volume=88, reverb=56, chorus=16, stem="wafu")
    violin = TrackBuilder("Heroic Solo Violin", channel=5, program=40, pan=54, volume=98, reverb=52, chorus=14, stem="orch")
    strings_fast = TrackBuilder("Orchestral Strings", channel=6, program=48, pan=44, volume=94, reverb=58, chorus=18, stem="orch")
    strings_slow = TrackBuilder("Lush Warm Strings", channel=7, program=49, pan=82, volume=84, reverb=68, chorus=22, stem="orch")
    cello = TrackBuilder("Warm Cello", channel=8, program=42, pan=50, volume=92, reverb=48, chorus=10, stem="orch")
    drums = TrackBuilder("Orchestral Percussion", channel=9, program=0, pan=64, volume=96, reverb=32, chorus=0, stem="perc")
    horns = TrackBuilder("Justice French Horns", channel=10, program=60, pan=46, volume=94, reverb=58, chorus=10, stem="orch")
    choir = TrackBuilder("Solar Choir Aahs", channel=11, program=52, pan=64, volume=82, reverb=82, chorus=28, stem="orch")
    bass = TrackBuilder("Heroic Bass", channel=12, program=33, pan=64, volume=94, reverb=20, chorus=5, stem="orch")
    taiko = TrackBuilder("Festival Taiko", channel=13, program=116, pan=64, volume=104, reverb=36, chorus=0, stem="perc")
    timpani = TrackBuilder("Orchestral Timpani", channel=14, program=47, pan=56, volume=96, reverb=42, chorus=0, stem="perc")
    bells = TrackBuilder("Sacred Shrine Bells", channel=15, program=14, pan=74, volume=84, reverb=72, chorus=15, stem="wafu")

    # =======================================================================
    # SECTION 1: INTRO — 静寂の祈り (Bars 1–16, D Major, Calm Solo Piano -> Gentle Glow)
    # =======================================================================
    # Delicate rolled arpeggio helper for piano LH
    def piano_calm_arp(bar: int, notes_8th: List[str], vel_base: int = 58, transpose: int = 0):
        piano.add_pedal(bar, 0.0, 4.0)
        for i, nm in enumerate(notes_8th):
            if nm is None:
                continue
            b = i * 0.5
            # Natural phrasing swell in the middle of the bar
            contour = [4, -4, 0, 3, -2, 2, -4, -6][i % 8]
            dur = 1.6 if i == 0 else (1.0 if i < 6 else 0.75)
            piano.add_note(bar, b, n(nm, transpose), dur, vel_base + contour, humanize_ticks=7, humanize_vel=3)

    # Bars 1-8: Pure Solo Piano (Intimate, pure, sunlit prayer)
    intro_lh_1 = {
        1: ["D3", "A3", "E4", "F#4", "A3", "E4", "F#4", "A3"],   # Dmaj9
        2: ["B2", "F#3", "B3", "D4", "F#3", "B3", "D4", "F#3"],  # Bm7
        3: ["G2", "D3", "A3", "B3", "D3", "A3", "B3", "D3"],     # Gmaj9
        4: ["A2", "E3", "A3", "D4", "E3", "A3", "C#4", "E3"],    # Asus4 -> A
        5: ["B2", "F#3", "C#4", "D4", "F#3", "A3", "D4", "F#3"], # Bm9
        6: ["F#2", "C#3", "F#3", "A3", "C#3", "F#3", "A3", "C#3"], # F#m7
        7: ["G2", "D3", "G3", "B3", "D3", "A3", "C#4", "B3"],    # Gmaj9#11 (subtle Cthugha Lydian spark!)
        8: ["A2", "E3", "B3", "D4", "E3", "A3", "C#4", None],    # A13sus4 -> A7
    }
    for bar, arp in intro_lh_1.items():
        piano_calm_arp(bar, arp, vel_base=55 if bar <= 4 else 59)

    # Intro RH Melody (Bars 1-8): Singing, pure, cute pentatonic grace
    intro_mel_1 = [
        # (bar, beat, note, dur, vel)
        (1, 2.5, "A4", 0.5, 62), (1, 3.0, "B4", 0.5, 66), (1, 3.5, "D5", 0.5, 68),
        (2, 0.0, "F#5", 1.5, 74), (2, 1.5, "E5", 0.5, 66), (2, 2.0, "D5", 1.0, 68), (2, 3.0, "A4", 1.0, 62),
        (3, 0.0, "B4", 1.0, 67), (3, 1.0, "D5", 0.5, 70), (3, 1.5, "E5", 0.5, 72), (3, 2.0, "F#5", 1.0, 76), (3, 3.0, "E5", 1.0, 68),
        (4, 0.0, "D5", 1.0, 68), (4, 1.0, "B4", 0.5, 63), (4, 1.5, "A4", 0.5, 60), (4, 2.0, "E5", 1.8, 70),
        (5, 0.0, "F#5", 1.0, 74), (5, 1.0, "A5", 0.5, 78), (5, 1.5, "B5", 0.5, 80), (5, 2.0, "A5", 1.0, 76), (5, 3.0, "F#5", 1.0, 70),
        (6, 0.0, "E5", 1.5, 72), (6, 1.5, "D5", 0.5, 66), (6, 2.0, "C#5", 1.0, 68), (6, 3.0, "A4", 1.0, 62),
        (7, 0.0, "B4", 1.0, 68), (7, 1.0, "D5", 0.5, 72), (7, 1.5, "F#5", 0.5, 76), (7, 2.0, "G#5", 0.5, 74), (7, 2.5, "A5", 0.5, 78), (7, 3.0, "F#5", 1.0, 72),
        (8, 0.0, "E5", 2.0, 70), (8, 2.0, "D5", 1.0, 64), (8, 3.0, "E5", 0.9, 66),
    ]
    for bar, beat, nm, dur, vel in intro_mel_1:
        piano.add_note(bar, beat, n(nm), dur * 0.98, vel, humanize_ticks=8, humanize_vel=3)

    # Bars 9-16: Intro Part 2 — Piano deepens, Celesta sparkles, Koto whispers, Cello cradles
    intro_lh_2 = {
        9:  ["D3", "A3", "E4", "F#4", "A3", "E4", "F#4", "A3"],
        10: ["C#3", "A3", "E4", "F#4", "B2", "F#3", "B3", "D4"],  # A/C# -> Bm7
        11: ["G2", "D3", "A3", "B3", "D3", "A3", "B3", "D3"],
        12: ["F#2", "C#3", "A3", "B3", "E2", "B2", "G3", "B3"],   # F#m7 -> Em7
        13: ["G2", "D3", "A3", "B3", "D3", "G3", "B3", "D4"],
        14: ["F#2", "C#3", "F#3", "A3", "B2", "F#3", "B3", "D4"], # F#m7 -> Bm7
        15: ["E2", "B2", "E3", "G3", "G2", "D3", "G3", "B3"],     # Em7 -> G
        16: ["A2", "E3", "A3", "D4", "A2", "E3", "A3", "C#4"],    # Asus4 -> A7
    }
    for bar, arp in intro_lh_2.items():
        if bar in (10, 12, 14, 15):
            piano.add_pedal(bar, 0.0, 2.0)
            piano.add_pedal(bar, 2.0, 2.0)
        else:
            piano.add_pedal(bar, 0.0, 4.0)
        for i, nm in enumerate(arp):
            b = i * 0.5
            piano.add_note(bar, b, n(nm), 1.2 if i in (0, 4) else 0.85, 64 + (3 if i in (0, 4) else -2), humanize_ticks=6, humanize_vel=3)

    intro_mel_2 = [
        (9, 0.0, "F#5", 1.5, 78), (9, 1.5, "E5", 0.5, 72), (9, 2.0, "D5", 1.0, 74), (9, 3.0, "A4", 0.5, 68), (9, 3.5, "B4", 0.5, 70),
        (10, 0.0, "E5", 1.5, 78), (10, 1.5, "F#5", 0.5, 76), (10, 2.0, "D5", 1.5, 74), (10, 3.5, "A4", 0.5, 68),
        (11, 0.0, "B4", 1.0, 72), (11, 1.0, "D5", 0.5, 74), (11, 1.5, "E5", 0.5, 76), (11, 2.0, "F#5", 1.0, 80), (11, 3.0, "A5", 1.0, 82),
        (12, 0.0, "A5", 1.0, 78), (12, 1.0, "F#5", 1.0, 74), (12, 2.0, "G5", 1.0, 76), (12, 3.0, "E5", 1.0, 72),
        (13, 0.0, "F#5", 1.0, 80), (13, 1.0, "A5", 0.5, 82), (13, 1.5, "B5", 0.5, 84), (13, 2.0, "D6", 1.0, 86), (13, 3.0, "B5", 1.0, 80),
        (14, 0.0, "A5", 1.5, 82), (14, 1.5, "F#5", 0.5, 76), (14, 2.0, "F#5", 1.0, 76), (14, 3.0, "D5", 1.0, 72),
        (15, 0.0, "E5", 1.0, 76), (15, 1.0, "F#5", 0.5, 78), (15, 1.5, "G5", 0.5, 80), (15, 2.0, "A5", 1.0, 82), (15, 3.0, "B5", 1.0, 84),
        (16, 0.0, "A5", 2.0, 82), (16, 2.0, "G5", 0.5, 76), (16, 2.5, "F#5", 0.5, 74), (16, 3.0, "E5", 1.0, 76),
    ]
    for bar, beat, nm, dur, vel in intro_mel_2:
        piano.add_note(bar, beat, n(nm), dur * 0.98, vel, humanize_ticks=7, humanize_vel=3)

    # Gentle Koto & Celesta morning sunlight sparkles in Bars 9-16
    koto_sparkles = [
        (9, 2.0, ["A5", "F#5", "E5", "D5"], 0.25, 58),
        (11, 2.0, ["D5", "E5", "F#5", "A5", "B5", "D6"], 0.25, 62),
        (13, 2.5, ["A5", "B5", "D6", "F#6"], 0.25, 64),
        (15, 2.0, ["G5", "A5", "B5", "D6", "E6"], 0.25, 66),
        (16, 2.5, ["A5", "B5", "C#6", "E6"], 0.25, 68),
    ]
    for bar, start_b, seq, step, vel in koto_sparkles:
        for i, nm in enumerate(seq):
            koto.add_note(bar, start_b + i * step, n(nm), 1.4, vel + i * 2, humanize_ticks=5)

    celesta_twinkles = [
        (9, 0.0, "F#6", 1.5, 52), (10, 2.0, "D6", 1.5, 50),
        (11, 3.0, "A6", 1.2, 54), (13, 2.0, "D6", 1.5, 56), (13, 3.0, "F#6", 1.2, 52),
        (15, 3.0, "B6", 1.2, 56), (16, 0.0, "A6", 2.0, 58),
    ]
    for bar, beat, nm, dur, vel in celesta_twinkles:
        celesta.add_note(bar, beat, n(nm), dur, vel)

    # Warm Cello & Soft Strings cradling Bars 11-16
    strings_slow.add_expression_ramp(11, 0.0, 16, 3.5, 42, 92, steps=16)
    cello.add_expression_ramp(11, 0.0, 16, 3.5, 48, 94, steps=16)
    intro_pads = [
        (11, 4.0, "G2", ["D4", "G4", "B4"]),
        (12, 2.0, "F#2", ["C#4", "F#4", "A4"]),
        (12, 2.0, "E2", ["B3", "E4", "G4"]),  # beat 2
        (13, 4.0, "G2", ["D4", "G4", "B4"]),
        (14, 2.0, "F#2", ["C#4", "F#4", "A4"]),
        (14, 2.0, "B2", ["D4", "F#4", "B4"]),
        (15, 2.0, "E2", ["E4", "G4", "B4"]),
        (15, 2.0, "G2", ["D4", "G4", "B4"]),
        (16, 4.0, "A2", ["E4", "A4", "C#5"]),
    ]
    # Emit pad chords cleanly
    pad_schedule = [
        (11, 0.0, 4.0, "G2", ["D4", "G4", "B4"]),
        (12, 0.0, 2.0, "F#2", ["C#4", "F#4", "A4"]),
        (12, 2.0, 2.0, "E2", ["B3", "E4", "G4"]),
        (13, 0.0, 4.0, "G2", ["D4", "G4", "B4"]),
        (14, 0.0, 2.0, "F#2", ["C#4", "F#4", "A4"]),
        (14, 2.0, 2.0, "B2", ["D4", "F#4", "B4"]),
        (15, 0.0, 2.0, "E2", ["E4", "G4", "B4"]),
        (15, 2.0, 2.0, "G2", ["D4", "G4", "B4"]),
        (16, 0.0, 4.0, "A2", ["E4", "A4", "C#5"]),
    ]
    for bar, beat, dur, c_note, s_notes in pad_schedule:
        cello.add_note(bar, beat, n(c_note) + 12, dur * 0.98, 66)
        for sn in s_notes:
            strings_slow.add_note(bar, beat, n(sn), dur * 0.98, 58)

    # =======================================================================
    # SECTION 2: AWAKENING / PRE-CHORUS — 霊符、天を衝く (Bars 17–24, Accelerando!)
    # =======================================================================
    # Harmony: Bm7 | A/C# | D | Gmaj7 | Em7 | F#m7 | Gmaj7 | A7sus4 -> A7
    pre_chords = [
        (17, "B2",  ["B3", "D4", "F#4", "A4"]),
        (18, "C#3", ["A3", "C#4", "E4", "A4"]),
        (19, "D3",  ["A3", "D4", "F#4", "A4"]),
        (20, "G2",  ["G3", "B3", "D4", "F#4"]),
        (21, "E2",  ["G3", "B3", "D4", "E4"]),
        (22, "F#2", ["A3", "C#4", "E4", "F#4"]),
        (23, "G2",  ["B3", "D4", "F#4", "G4"]),
        (24, "A2",  ["A3", "C#4", "E4", "G4"]),
    ]

    strings_fast.add_expression_ramp(17, 0.0, 24, 3.5, 72, 122, steps=16)
    horns.add_expression_ramp(19, 0.0, 24, 3.0, 68, 118, steps=12)
    choir.add_expression_ramp(21, 0.0, 24, 3.5, 45, 108, steps=12)

    for idx, (bar, bass_nm, chord_nms) in enumerate(pre_chords):
        intensity = 76 + idx * 5
        # Piano: Driving heroic 8th-note rhythmic pulse!
        piano.add_pedal(bar, 0.0, 2.0)
        if bar < 24:
            piano.add_pedal(bar, 2.0, 2.0)
        for b_step in range(8):
            if bar == 24 and b_step >= 4:
                break
            b = b_step * 0.5
            accent = 8 if b_step in (0, 3, 6) else 0
            # Left hand octave pulse
            if b_step in (0, 2, 4, 6):
                piano.add_note(bar, b, n(bass_nm), 0.45, intensity + accent)
                piano.add_note(bar, b, n(bass_nm) - 12, 0.45, intensity - 4)
            # Inner rhythmic chord
            for cn in chord_nms[:3]:
                piano.add_note(bar, b, n(cn), 0.35, intensity - 8 + accent, humanize_ticks=4)

        # Bass & Cello driving 8ths
        for b_step in range(8):
            if bar == 24 and b_step >= 4:
                break
            vel_b = intensity - 6 + (6 if b_step % 2 == 0 else -4)
            bass.add_note(bar, b_step * 0.5, n(bass_nm), 0.44, vel_b)
            if b_step % 2 == 0:
                cello.add_note(bar, b_step * 0.5, n(bass_nm) + 12, 0.9, vel_b)

        # Fast Strings building excitement (spiccato-like 8ths + sustained top)
        for b_step in range(8):
            if bar == 24 and b_step >= 4:
                break
            for cn in chord_nms[1:]:
                strings_fast.add_note(bar, b_step * 0.5, n(cn) + 12, 0.35, intensity - 10 + (6 if b_step % 2 == 0 else 0))

        # Koto rapid rising spiritual energy arpeggios
        koto_seq = chord_nms + [chord_nms[0][:-1] + str(int(chord_nms[0][-1]) + 1)]
        for step_i in range(8):
            if bar == 24 and step_i >= 4:
                break
            nm = koto_seq[step_i % len(koto_seq)]
            koto.add_note(bar, step_i * 0.5, n(nm) + 12, 0.65, intensity - 6 + step_i * 2)

        # Taiko rising heartbeat -> war drum roll!
        if bar < 21:
            for tb in [0.0, 1.5, 2.0, 3.0]:
                taiko.add_note(bar, tb, n("D3"), 0.4, 72 + idx * 5)
        elif bar < 24:
            for tb_i in range(8):
                taiko.add_note(bar, tb_i * 0.5, n("D3") if tb_i % 2 == 0 else n("A3"), 0.35, 82 + idx * 4 + tb_i)
            # Timpani hits
            timpani.add_note(bar, 0.0, n(bass_nm), 0.9, 86 + idx * 3)
            timpani.add_note(bar, 2.0, n(bass_nm), 0.9, 88 + idx * 3)

        # Choir subtle solar glow entering at bar 21
        if bar >= 21:
            dur_c = 2.0 if bar == 24 else 3.9
            for cn in chord_nms[1:3]:
                choir.add_note(bar, 0.0, n(cn) + 12, dur_c, 68 + (bar - 21) * 8)
            # French horn heroic swell
            horns.add_note(bar, 0.0, n(chord_nms[2]), dur_c, 78 + (bar - 21) * 8)

    # Pre-chorus Melody (Piano top + Violin + Shakuhachi/Flute)
    pre_mel = [
        (17, 0.0, "D5", 0.5, 82), (17, 0.5, "E5", 0.5, 84), (17, 1.0, "F#5", 1.0, 88), (17, 2.0, "A5", 1.0, 92), (17, 3.0, "F#5", 1.0, 86),
        (18, 0.0, "E5", 0.5, 84), (18, 0.5, "F#5", 0.5, 86), (18, 1.0, "A5", 1.0, 92), (18, 2.0, "B5", 1.0, 96), (18, 3.0, "A5", 1.0, 90),
        (19, 0.0, "F#5", 0.5, 88), (19, 0.5, "A5", 0.5, 92), (19, 1.0, "D6", 1.5, 100), (19, 2.5, "C#6", 0.5, 94), (19, 3.0, "B5", 1.0, 92),
        (20, 0.0, "A5", 1.0, 94), (20, 1.0, "F#5", 1.0, 90), (20, 2.0, "E5", 1.0, 88), (20, 3.0, "D5", 1.0, 86),
        (21, 0.0, "B4", 0.5, 86), (21, 0.5, "D5", 0.5, 90), (21, 1.0, "E5", 1.0, 94), (21, 2.0, "G5", 1.0, 98), (21, 3.0, "F#5", 1.0, 94),
        (22, 0.0, "C#5", 0.5, 90), (22, 0.5, "E5", 0.5, 94), (22, 1.0, "F#5", 1.0, 98), (22, 2.0, "A5", 1.0, 102), (22, 3.0, "G5", 1.0, 98),
        (23, 0.0, "D5", 0.5, 94), (23, 0.5, "F#5", 0.5, 98), (23, 1.0, "G5", 1.0, 102), (23, 2.0, "B5", 1.0, 106), (23, 3.0, "A5", 1.0, 104),
        (24, 0.0, "A5", 2.0, 112),
    ]
    for bar, beat, nm, dur, vel in pre_mel:
        piano.add_note(bar, beat, n(nm), dur * 0.96, vel)
        violin.add_note(bar, beat, n(nm), dur * 0.98, vel - 4)
        if bar >= 19:
            shakuhachi.add_note(bar, beat, n(nm), dur * 0.95, vel - 14)

    # Bar 24 beats 2-4: EXPLOSIVE IGNITION FILL into Chorus 1!
    # Piano heroic octave pickup + Koto dazzling flame glissando + Taiko/Timpani/Snare roll + Crash
    pickup_notes = [(24, 2.5, "A5", 0.5, 108), (24, 3.0, "B5", 0.5, 112), (24, 3.5, "C#6", 0.5, 116)]
    for bar, beat, nm, dur, vel in pickup_notes:
        piano.add_note(bar, beat, n(nm), dur, vel)
        piano.add_note(bar, beat, n(nm) - 12, dur, vel - 8)
        violin.add_note(bar, beat, n(nm), dur, vel - 4)

    koto_gliss_d = ["A4", "B4", "D5", "E5", "F#5", "A5", "B5", "D6", "E6", "F#6", "A6"]
    for i, nm in enumerate(koto_gliss_d):
        koto.add_note(24, 2.0 + i * (1.9 / len(koto_gliss_d)), n(nm), 0.7, 94 + i * 2)
        harp.add_note(24, 2.0 + i * (1.9 / len(koto_gliss_d)), n(nm), 1.0, 88 + i * 2)

    # Taiko + Timpani + Snare crescendo roll on bar 24
    for i in range(16):
        b = i * 0.25
        v = 76 + i * 3
        if i % 2 == 0:
            taiko.add_note(24, b, n("A2") if i < 12 else n("D3"), 0.22, v)
        timpani.add_note(24, b, n("A2"), 0.22, v - 4)
        drums.add_note(24, b, 38, 0.2, v - 8)  # Snare roll

    # =======================================================================
    # CHORUS GENERATOR (Used for Section 3 in D Major & Section 5 Climax in E Major!)
    # =======================================================================
    def write_chorus(start_bar: int, transpose: int, is_climax: bool = False):
        """
        16-bar passionate, exhilarating heroic chorus!
        Royal Road (IV-V-iii-vi-ii-V-I) + Wa-fu Koto flames + Solar Choir + Justice Brass.
        """
        t = transpose
        boost = 6 if is_climax else 0

        # Chord progression in D major (transposed by `t` semitones -> +2 = E major!)
        # (offset_bar, bass, mid_chord, hi_pad, horn_note)
        chorus_prog = [
            (0,  "G2",  ["G3", "B3", "D4", "F#4"],  ["B4", "D5", "F#5"], "B4"),   # Gmaj7 (IV)
            (1,  "G2",  ["A3", "C#4", "E4", "G4"],  ["A4", "C#5", "E5"], "C#5"),  # A/G (V/IV)
            (2,  "F#2", ["F#3", "A3", "C#4", "E4"], ["A4", "C#5", "E5"], "A4"),   # F#m7 (iii)
            (3,  "B2",  ["F#3", "B3", "D4", "F#4"], ["B4", "D5", "F#5"], "F#4"),  # Bm7 (vi)
            (4,  "E2",  ["G3", "B3", "D4", "E4"],   ["G4", "B4", "E5"],  "G4"),   # Em7 (ii)
            (5,  "A2",  ["G3", "A3", "C#4", "E4"],  ["A4", "C#5", "E5"], "A4"),   # A7 (V)
            (6,  "D2",  ["F#3", "A3", "C#4", "D4"], ["A4", "D5", "F#5"], "D5"),   # Dmaj7 (I)
            (7,  "F#2", ["A3", "C4", "D4", "F#4"],  ["A4", "D5", "F#5"], "C5"),   # D7/F# (V/IV lift!)

            (8,  "G2",  ["G3", "B3", "D4", "F#4"],  ["B4", "D5", "F#5"], "B4"),   # Gmaj7
            (9,  "G2",  ["A3", "C#4", "E4", "G4"],  ["A4", "C#5", "E5"], "C#5"),  # A/G
            (10, "F#2", ["F#3", "A3", "C#4", "E4"], ["A4", "C#5", "F#5"], "C#5"), # F#m7
            (11, "B2",  ["F#3", "B3", "D4", "F#4"], ["B4", "D5", "F#5"], "D5"),   # Bm7
            (12, "E2",  ["G3", "B3", "D4", "E4"],   ["G4", "B4", "E5"],  "B4"),   # Em7
            (13, "F#2", ["A3", "C#4", "E4", "F#4"], ["A4", "C#5", "F#5"], "C#5"), # F#m7
            (14, "G2",  ["B3", "D4", "F#4", "G4"],  ["B4", "D5", "G5"],  "D5"),   # Gmaj7
            (15, "A2",  ["A3", "C#4", "E4", "G4"],  ["A4", "C#5", "E5"], "E5"),   # A7 (or resolved E in bar 64)
        ]

        # Override bar 15 of Final Climax (bar 64) to resolve directly to dazzling E major!
        if is_climax:
            chorus_prog[14] = (14, "G2", ["B3", "D4", "F#4", "G4"], ["B4", "D5", "G5"], "D5")
            chorus_prog[15] = (15, "D2", ["F#3", "A3", "D4", "E4"], ["A4", "D5", "F#5"], "D5")  # +2 -> Emaj9!

        # Expression swells
        strings_fast.add_expression_ramp(start_bar, 0.0, start_bar + 15, 3.5, 114 + boost, 125, steps=16)
        choir.add_expression_ramp(start_bar, 0.0, start_bar + 15, 3.5, 94 + boost, 118, steps=16)
        horns.add_expression_ramp(start_bar, 0.0, start_bar + 15, 3.5, 102 + boost, 122, steps=16)

        for off, bass_nm, mid_nms, pad_nms, horn_nm in chorus_prog:
            bar = start_bar + off
            is_final_resolve = is_climax and (off == 15)
            is_climax_dom_split = is_climax and (off == 14)

            # ---- PIANO: Energetic heroic chordal drive + sparkling upper arpeggio ----
            piano.add_pedal(bar, 0.0, 2.0 if not is_final_resolve else 4.0)
            if not is_final_resolve:
                piano.add_pedal(bar, 2.0, 2.0)
                # Driving syncopated anime-battle piano rhythm: 1, 2&, 3, 4&
                rhythm_beats = [(0.0, 0.9, 102), (1.0, 0.45, 90), (1.5, 0.45, 96), (2.0, 0.9, 100), (3.0, 0.45, 92), (3.5, 0.45, 98)]
                for rb, rdur, rvel in rhythm_beats:
                    cur_bass = "A2" if (is_climax_dom_split and rb >= 2.0) else bass_nm
                    cur_mids = ["A3", "C#4", "E4", "G4"] if (is_climax_dom_split and rb >= 2.0) else mid_nms
                    piano.add_note(bar, rb, n(cur_bass, t), rdur, rvel + boost)
                    if rb in (0.0, 2.0):
                        piano.add_note(bar, rb, n(cur_bass, t) + 12, rdur, rvel - 4 + boost)
                    for cn in cur_mids:
                        piano.add_note(bar, rb, n(cn, t), rdur * 0.85, rvel - 10 + boost, humanize_ticks=4)
            else:
                # Grand final radiant rolled Emaj9 chord!
                final_chord = ["D2", "A2", "E3", "F#3", "A3", "D4", "E4", "F#4", "A4", "D5"]
                for ci, nm in enumerate(final_chord):
                    piano.add_note(bar, 0.0, n(nm, t), 4.2, 108 - ci, tick_offset=ci * 18)

            # ---- BASS & CELLO: Driving 8th-note groove ----
            if not is_final_resolve:
                for step in range(8):
                    b = step * 0.5
                    cur_bass = "A2" if (is_climax_dom_split and b >= 2.0) else bass_nm
                    # Octave jump on offbeats for exhilarating JRPG bounce!
                    pitch = n(cur_bass, t) + (12 if step in (3, 7) else 0)
                    v = (102 if step in (0, 4) else 90) + boost
                    bass.add_note(bar, b, pitch, 0.44, v)
                    if step % 2 == 0:
                        cello.add_note(bar, b, n(cur_bass, t) + 12, 0.92, v - 4)
            else:
                bass.add_note(bar, 0.0, n(bass_nm, t), 4.0, 112)
                cello.add_note(bar, 0.0, n(bass_nm, t) + 12, 4.0, 106)

            # ---- KOTO: Rapid 16th/8th shimmering solar-flame arpeggios ----
            if not is_final_resolve:
                dom_mids = ["A3", "C#4", "E4", "G4"]
                for i in range(8):
                    src_mids = dom_mids if (is_climax_dom_split and i >= 4) else mid_nms
                    pat_idx = [0, 1, 2, 3, 2, 3, 1, 2][i]
                    koto.add_note(bar, i * 0.5, n(src_mids[pat_idx], t) + 12, 0.55, 84 + boost + (8 if i in (0, 3, 6) else 0), humanize_ticks=4)
                # Extra cascading 16th-note flame flourishes every 2nd bar!
                if off % 2 == 1:
                    run_nms = ["D5", "E5", "F#5", "A5", "B5", "D6", "E6", "F#6"]
                    for ri, rnm in enumerate(run_nms[:4]):
                        koto.add_note(bar, 3.0 + ri * 0.25, n(rnm, t), 0.45, 92 + boost + ri * 2)
            else:
                # Radiant sweeping koto finish
                for ri, rnm in enumerate(["D4", "E4", "F#4", "A4", "B4", "D5", "E5", "F#5", "A5", "B5", "D6", "F#6"]):
                    koto.add_note(bar, 0.0 + ri * 0.12, n(rnm, t), 2.2, 96 + (ri % 3) * 4)
                    harp.add_note(bar, 0.0 + ri * 0.12, n(rnm, t), 2.5, 92 + (ri % 3) * 4)

            # ---- STRINGS & CHOIR: Lush soaring harmonic fire ----
            if is_climax_dom_split:
                for pn in pad_nms:
                    strings_fast.add_note(bar, 0.0, n(pn, t), 1.95, 92 + boost)
                    choir.add_note(bar, 0.0, n(pn, t), 1.95, 80 + boost)
                for pn in ["A4", "C#5", "E5"]:
                    strings_fast.add_note(bar, 2.0, n(pn, t), 1.95, 96 + boost)
                    choir.add_note(bar, 2.0, n(pn, t), 1.95, 86 + boost)
            else:
                for pn in pad_nms:
                    strings_fast.add_note(bar, 0.0, n(pn, t), 3.92 if not is_final_resolve else 4.2, 92 + boost)
                    choir.add_note(bar, 0.0, n(pn, t), 3.92 if not is_final_resolve else 4.2, 80 + boost)

            # ---- FRENCH HORNS: Noble heroic counter-melody ----
            if not is_final_resolve:
                horns.add_note(bar, 0.0, n(horn_nm, t), 1.9, 96 + boost)
                if is_climax_dom_split:
                    horns.add_note(bar, 2.0, n("E5", t), 1.9, 106 + boost)
                elif off in (1, 3, 5, 7, 9, 11, 13, 14):
                    horns.add_note(bar, 2.0, n(horn_nm, t) + 2, 1.85, 100 + boost)
                else:
                    horns.add_note(bar, 2.0, n(horn_nm, t), 1.85, 94 + boost)
            else:
                horns.add_note(bar, 0.0, n("D5", t), 4.0, 110)
                horns.add_note(bar, 0.0, n("A4", t), 4.0, 104)

            # ---- SACRED BELLS & CELESTA SPARKLE ----
            if off in (0, 6, 8, 14, 15):
                bells.add_note(bar, 0.0, n(pad_nms[2], t), 3.5, 86 + boost)
            if is_climax and not is_final_resolve:
                # Cute sparkling glockenspiel/celesta arpeggio dance on top!
                dom_pads = ["A4", "C#5", "E5"]
                for ci, cb in enumerate([0.0, 1.0, 2.0, 2.5, 3.0]):
                    src_p = dom_pads if (is_climax_dom_split and cb >= 2.0) else pad_nms
                    celesta.add_note(bar, cb, n(src_p[ci % 3], t) + 12, 0.85, 82 + (6 if ci == 0 else 0))

            # ---- PERCUSSION: Heart-pounding Taiko + Timpani + Orchestral Drums ----
            if not is_final_resolve:
                # Crash cymbal on major downbeats
                if off in (0, 4, 8, 12, 14):
                    drums.add_note(bar, 0.0, 49, 1.5, 104 + boost)  # Crash 1
                # Driving Kick & Snare (Heroic JRPG rock/orchestra rhythm)
                for kb in [0.0, 1.5, 2.0, 3.5]:
                    drums.add_note(bar, kb, 36, 0.3, 106 + boost)  # Bass Drum
                for sb in [1.0, 3.0]:
                    drums.add_note(bar, sb, 38, 0.3, 100 + boost)  # Snare
                # Crisp hi-hat / tambourine 8th shimmer
                for hb in range(8):
                    drums.add_note(bar, hb * 0.5, 42, 0.2, 68 + (10 if hb % 2 == 0 else 0))
                    if is_climax and hb % 2 == 1:
                        drums.add_note(bar, hb * 0.5, 54, 0.25, 72)  # Tambourine sparkle!

                # Taiko energetic Japanese battle rhythm!
                taiko_beats = [(0.0, "D3", 108), (0.75, "A3", 86), (1.5, "D3", 100), (2.0, "D3", 104), (2.5, "A3", 90), (3.0, "D3", 106), (3.5, "A3", 92)]
                for tb, tnm, tvel in taiko_beats:
                    taiko.add_note(bar, tb, n(tnm), 0.35, tvel + boost)

                # Timpani reinforcing chord roots
                timpani.add_note(bar, 0.0, n(bass_nm, t), 0.8, 100 + boost)
                timpani.add_note(bar, 2.0, n(bass_nm, t), 0.8, 94 + boost)
                if off in (3, 7, 11, 14):
                    # Exciting turnaround fill!
                    for fi in range(4):
                        drums.add_note(bar, 3.0 + fi * 0.25, 38, 0.2, 92 + fi * 5)
                        taiko.add_note(bar, 3.0 + fi * 0.25, n("D3"), 0.2, 96 + fi * 4)
            else:
                # Grand Victory Impact on Bar 64 beat 0!
                drums.add_note(bar, 0.0, 49, 3.5, 118)
                drums.add_note(bar, 0.0, 57, 3.5, 114)
                drums.add_note(bar, 0.0, 36, 0.6, 118)
                taiko.add_note(bar, 0.0, n("D3"), 1.5, 118)
                timpani.add_note(bar, 0.0, n("D2", t), 2.5, 116)

        # ---- SOARING HEROIC CHORUS MELODY (Violin + Piano Octaves + Flute/Shakuhachi) ----
        chorus_mel = [
            # Phrase 1: Royal Road Lift!
            (0, 0.0, "D6", 1.5, 112), (0, 1.5, "C#6", 0.5, 106), (0, 2.0, "B5", 1.0, 108), (0, 3.0, "A5", 1.0, 104),
            (1, 0.0, "A5", 1.0, 106), (1, 1.0, "B5", 0.5, 108), (1, 1.5, "C#6", 0.5, 112), (1, 2.0, "E6", 1.0, 116), (1, 3.0, "C#6", 1.0, 110),
            (2, 0.0, "C#6", 1.5, 112), (2, 1.5, "B5", 0.5, 106), (2, 2.0, "A5", 1.0, 108), (2, 3.0, "F#5", 1.0, 102),
            (3, 0.0, "F#5", 0.5, 102), (3, 0.5, "A5", 0.5, 106), (3, 1.0, "B5", 1.0, 110), (3, 2.0, "D6", 1.0, 114), (3, 3.0, "A5", 1.0, 106),

            # Phrase 2: Radiant Resolution
            (4, 0.0, "G5", 1.5, 106), (4, 1.5, "F#5", 0.5, 102), (4, 2.0, "E5", 1.0, 104), (4, 3.0, "D5", 0.5, 100), (4, 3.5, "E5", 0.5, 104),
            (5, 0.0, "F#5", 1.0, 106), (5, 1.0, "A5", 1.0, 110), (5, 2.0, "B5", 1.0, 112), (5, 3.0, "C#6", 1.0, 116),
            (6, 0.0, "D6", 2.0, 118), (6, 2.0, "A5", 1.0, 110), (6, 3.0, "F#5", 1.0, 106),
            (7, 0.0, "F#5", 1.0, 106), (7, 1.0, "A5", 1.0, 110), (7, 2.0, "B5", 1.0, 114), (7, 3.0, "C#6", 1.0, 118),

            # Phrase 3: Blazing Passion Peak!
            (8, 0.0, "D6", 1.5, 116), (8, 1.5, "C#6", 0.5, 110), (8, 2.0, "B5", 1.0, 112), (8, 3.0, "D6", 1.0, 116),
            (9, 0.0, "E6", 1.5, 120), (9, 1.5, "D6", 0.5, 114), (9, 2.0, "C#6", 1.0, 114), (9, 3.0, "A5", 1.0, 110),
            (10, 0.0, "F#6", 1.0, 122), (10, 1.0, "E6", 1.0, 118), (10, 2.0, "D6", 1.0, 116), (10, 3.0, "C#6", 1.0, 114),
            (11, 0.0, "D6", 2.0, 120), (11, 2.0, "B5", 1.0, 112), (11, 3.0, "A5", 1.0, 110),

            # Phrase 4: Triumphant Ascending Cadence
            (12, 0.0, "G5", 0.5, 108), (12, 0.5, "A5", 0.5, 110), (12, 1.0, "B5", 1.0, 114), (12, 2.0, "D6", 1.0, 118), (12, 3.0, "B5", 1.0, 112),
            (13, 0.0, "A5", 0.5, 110), (13, 0.5, "B5", 0.5, 114), (13, 1.0, "C#6", 1.0, 118), (13, 2.0, "E6", 1.0, 120), (13, 3.0, "C#6", 1.0, 116),
            (14, 0.0, "D6", 1.0, 118), (14, 1.0, "E6", 1.0, 122), (14, 2.0, "F#6", 1.0, 124), (14, 3.0, "E6", 1.0, 120),
        ]
        if not is_climax:
            chorus_mel += [(15, 0.0, "E6", 2.0, 118), (15, 2.0, "D6", 1.0, 114), (15, 3.0, "C#6", 1.0, 112)]
        else:
            # Final triumphant landing on high E6 (D6 + 2)!
            chorus_mel += [(15, 0.0, "D6", 4.0, 124)]

        for off, beat, nm, dur, vel in chorus_mel:
            bar = start_bar + off
            p = n(nm, t)
            v = clamp(vel + boost, 1, 125)
            # Soaring Solo Violin carries the blazing heart
            violin.add_note(bar, beat, p, dur * 0.98, v)
            # Piano reinforces melody cleanly (with lower octave on long/accented notes)
            piano.add_note(bar, beat, p, dur * 0.95, v - 4)
            if dur >= 1.0:
                piano.add_note(bar, beat, p - 12, dur * 0.9, v - 14)
            # Flute/Shakuhachi doubles melody with airy brilliance (an octave down if super high)
            flute_p = p if p <= 88 else p - 12
            shakuhachi.add_note(bar, beat, flute_p, dur * 0.96, v - 16)

    # =======================================================================
    # SECTION 3: CHORUS 1 (Bars 25–40, D Major)
    # =======================================================================
    write_chorus(start_bar=25, transpose=0, is_climax=False)

    # =======================================================================
    # SECTION 4: SOLAR BLESSING & MODULATION — 生ける炎の祝福 (Bars 41–48)
    # =======================================================================
    # Epic bVI (BbMaj7) -> bVII (C) -> I (D) -> D  ||  C#m7 -> B/D# -> Amaj7 -> B7sus4/B7 (into E Major!)
    bridge_chords = [
        (41, "Bb2", ["Bb3", "D4", "F4", "A4"],   ["D5", "F5", "A5"],   "F4"),
        (42, "C3",  ["C4", "E4", "G4", "C5"],    ["E5", "G5", "C6"],   "G4"),
        (43, "D3",  ["A3", "D4", "F#4", "A4"],   ["D5", "F#5", "A5"],  "A4"),
        (44, "D3",  ["A3", "D4", "F#4", "A4"],   ["D5", "F#5", "A5"],  "D5"),
        (45, "C#3", ["G#3", "B3", "C#4", "E4"],  ["B4", "E5", "G#5"],  "G#4"),
        (46, "D#3", ["F#3", "B3", "D#4", "F#4"], ["B4", "D#5", "F#5"], "B4"),
        (47, "A2",  ["A3", "C#4", "E4", "G#4"],  ["C#5", "E5", "G#5"], "C#5"),
        (48, "B2",  ["A3", "B3", "D#4", "F#4"],  ["B4", "D#5", "F#5"], "D#5"),
    ]

    choir.add_expression_ramp(41, 0.0, 48, 3.5, 108, 126, steps=16)
    horns.add_expression_ramp(41, 0.0, 48, 3.5, 108, 126, steps=16)

    for idx, (bar, bass_nm, mid_nms, pad_nms, horn_nm) in enumerate(bridge_chords):
        is_last = (bar == 48)
        piano.add_pedal(bar, 0.0, 2.0)
        if not is_last:
            piano.add_pedal(bar, 2.0, 2.0)

        # Grand cosmic chords (strings + choir + brass fanfare)
        dur_pad = 2.2 if is_last else 3.92
        for pn in pad_nms:
            strings_fast.add_note(bar, 0.0, n(pn), dur_pad, 102)
            choir.add_note(bar, 0.0, n(pn), dur_pad, 96)
        horns.add_note(bar, 0.0, n(horn_nm), dur_pad, 108)
        horns.add_note(bar, 0.0, n(horn_nm) + 12, dur_pad, 100)

        # Sacred Bells marking the solar blessing!
        if bar in (41, 42, 43, 45, 47):
            bells.add_note(bar, 0.0, n(pad_nms[2]), 3.5, 96)

        # Piano + Bass + Harp/Koto sweeping solar fire
        for step in range(8):
            if is_last and step >= 4:
                break
            b = step * 0.5
            bass.add_note(bar, b, n(bass_nm), 0.45, 104 if step % 2 == 0 else 92)
            if step in (0, 2, 4, 6):
                piano.add_note(bar, b, n(bass_nm), 0.85, 104)
                for cn in mid_nms:
                    piano.add_note(bar, b, n(cn), 0.75, 92)
            # Swirling Koto + Harp
            nm = mid_nms[step % len(mid_nms)]
            koto.add_note(bar, b, n(nm) + 12, 0.6, 92 + (step % 4) * 3)
            harp.add_note(bar, b, n(nm) + 12, 0.8, 86 + (step % 4) * 3)

        # Percussion: Heroic march into huge modulation swell
        if not is_last:
            if bar in (41, 42, 43, 45):
                drums.add_note(bar, 0.0, 49, 1.5, 110)
            for kb in [0.0, 1.5, 2.0, 3.0]:
                drums.add_note(bar, kb, 36, 0.35, 108)
                taiko.add_note(bar, kb, n("D3"), 0.4, 108)
            for sb in [1.0, 3.0]:
                drums.add_note(bar, sb, 38, 0.3, 102)
            timpani.add_note(bar, 0.0, n(bass_nm), 0.9, 106)
            timpani.add_note(bar, 2.0, n(bass_nm), 0.9, 102)
        else:
            # MASSIVE MODULATION LAUNCH ON BAR 48!
            for i in range(16):
                b = i * 0.25
                v = 84 + i * 3
                timpani.add_note(48, b, n("B2"), 0.22, v)
                drums.add_note(48, b, 38, 0.2, v - 4)
                if i % 2 == 0:
                    taiko.add_note(48, b, n("D3"), 0.22, v + 2)
            # Sweeping E-major pentatonic Koto & Harp lift!
            koto_gliss_e = ["B4", "C#5", "E5", "F#5", "G#5", "B5", "C#6", "E6", "F#6", "G#6", "B6"]
            for i, nm in enumerate(koto_gliss_e):
                koto.add_note(48, 2.0 + i * (1.9 / len(koto_gliss_e)), n(nm), 0.7, 98 + i * 2)
                harp.add_note(48, 2.0 + i * (1.9 / len(koto_gliss_e)), n(nm), 1.0, 92 + i * 2)

    # Bridge Melody (Awe-inspiring Solar Fanfare -> Key Change Pickup)
    bridge_mel = [
        (41, 0.0, "D6", 2.0, 116), (41, 2.0, "F6", 1.0, 118), (41, 3.0, "E6", 1.0, 114),
        (42, 0.0, "E6", 2.0, 118), (42, 2.0, "G6", 1.0, 122), (42, 3.0, "E6", 1.0, 116),
        (43, 0.0, "F#6", 3.5, 124),
        (44, 0.0, "F#6", 1.0, 114), (44, 1.0, "E6", 1.0, 112), (44, 2.0, "D6", 1.0, 110), (44, 3.0, "A5", 1.0, 108),
        (45, 0.0, "E6", 1.0, 116), (45, 1.0, "D#6", 1.0, 114), (45, 2.0, "C#6", 1.0, 112), (45, 3.0, "B5", 1.0, 110),
        (46, 0.0, "B5", 1.0, 112), (46, 1.0, "C#6", 1.0, 116), (46, 2.0, "D#6", 1.0, 118), (46, 3.0, "F#6", 1.0, 120),
        (47, 0.0, "E6", 1.0, 118), (47, 1.0, "C#6", 1.0, 114), (47, 2.0, "B5", 1.0, 112), (47, 3.0, "A5", 1.0, 110),
        (48, 0.0, "B5", 2.0, 118), (48, 2.5, "B5", 0.5, 116), (48, 3.0, "C#6", 0.5, 120), (48, 3.5, "D#6", 0.5, 124),
    ]
    for bar, beat, nm, dur, vel in bridge_mel:
        violin.add_note(bar, beat, n(nm), dur * 0.98, vel)
        piano.add_note(bar, beat, n(nm), dur * 0.96, vel - 2)
        if bar == 48 and beat >= 2.5:
            piano.add_note(bar, beat, n(nm) - 12, dur * 0.95, vel - 8)
        shakuhachi.add_note(bar, beat, n(nm) if n(nm) <= 88 else n(nm) - 12, dur * 0.95, vel - 14)

    # =======================================================================
    # SECTION 5: FINAL CHORUS CLIMAX! (Bars 49–64, E Major — +2 semitones!)
    # =======================================================================
    write_chorus(start_bar=49, transpose=2, is_climax=True)

    # =======================================================================
    # SECTION 6: BEAUTIFUL CALM PIANO OUTRO — 澄み渡る朝陽と祈り (Bars 65–82, E Major)
    # =======================================================================
    # Bars 65-68: Golden embers gently fading into solo piano
    strings_slow.add_expression_ramp(65, 0.0, 72, 3.0, 82, 18, steps=16)
    choir.add_expression_ramp(65, 0.0, 68, 3.5, 70, 12, steps=12)

    outro_trans_pads = [
        (65, ["G#4", "B4", "E5"], "E3"),
        (66, ["F#4", "B4", "D#5"], "D#3"),
        (67, ["G#4", "B4", "E5"], "C#3"),
        (68, ["F#4", "B4", "D#5"], "B2"),
    ]
    for bar, snms, cnm in outro_trans_pads:
        for sn in snms:
            strings_slow.add_note(bar, 0.0, n(sn), 3.95, 62 - (bar - 65) * 6)
            if bar <= 67:
                choir.add_note(bar, 0.0, n(sn), 3.9, 52 - (bar - 65) * 10)
        cello.add_note(bar, 0.0, n(cnm), 3.9, 58 - (bar - 65) * 6)

    # One final tender Koto breeze at bar 66
    for i, nm in enumerate(["B5", "G#5", "F#5", "E5", "B4"]):
        koto.add_note(66, 2.0 + i * 0.35, n(nm), 1.8, 56 - i * 4)

    # Bars 65-68: Piano serene arpeggiated transition in E Major
    outro_lh_trans = {
        65: ["E3", "B3", "F#4", "G#4", "B3", "F#4", "G#4", "B3"],
        66: ["D#3", "B3", "F#4", "B4", "B3", "F#4", "G#4", "B3"],
        67: ["C#3", "G#3", "D#4", "E4", "G#3", "B3", "E4", "G#3"],
        68: ["B2", "F#3", "B3", "E4", "F#3", "B3", "D#4", None],
    }
    for bar, arp in outro_lh_trans.items():
        piano_calm_arp(bar, arp, vel_base=60 - (bar - 65) * 2)

    outro_mel_trans = [
        (65, 2.0, "G#5", 1.0, 68), (65, 3.0, "F#5", 1.0, 64),
        (66, 0.0, "E5", 1.5, 66), (66, 1.5, "B4", 0.5, 60), (66, 2.0, "F#5", 2.0, 66),
        (67, 0.0, "G#5", 1.5, 68), (67, 1.5, "F#5", 0.5, 64), (67, 2.0, "E5", 2.0, 64),
        (68, 0.0, "D#5", 2.0, 60), (68, 2.5, "B4", 0.5, 58), (68, 3.0, "C#5", 0.5, 60), (68, 3.5, "E5", 0.5, 64),
    ]
    for bar, beat, nm, dur, vel in outro_mel_trans:
        piano.add_note(bar, beat, n(nm), dur * 0.98, vel, humanize_ticks=9, humanize_vel=3)

    # Bars 69-76: Pure Solo Piano reprising the opening melody, now luminous in E Major! (+2 semitones)
    for bar_src, arp in intro_lh_1.items():
        bar_dst = 68 + bar_src  # 69..76
        piano_calm_arp(bar_dst, arp, vel_base=58 if bar_dst <= 72 else 55, transpose=2)

    # Subtle fading strings halo only on bars 69-70
    for bar in (69, 70):
        for sn in ["B4", "E5", "F#5"]:
            strings_slow.add_note(bar, 0.0, n(sn), 3.9, 44 - (bar - 69) * 10)

    outro_mel_main = [
        # Bar 69 (Emaj9): Serene arrival of the opening theme in elevated E major
        (69, 0.0, "G#5", 1.5, 72), (69, 1.5, "F#5", 0.5, 66), (69, 2.0, "E5", 1.0, 68), (69, 3.0, "B4", 1.0, 62),
        # Bar 70 (C#m7): Tender flowing answer
        (70, 0.0, "G#5", 1.0, 70), (70, 1.0, "B5", 1.0, 74), (70, 2.0, "F#5", 1.0, 68), (70, 3.0, "E5", 1.0, 64),
        # Bar 71 (Amaj9): Warm sunlit sigh
        (71, 0.0, "C#5", 1.0, 66), (71, 1.0, "E5", 0.5, 68), (71, 1.5, "F#5", 0.5, 70), (71, 2.0, "G#5", 1.0, 74), (71, 3.0, "F#5", 1.0, 66),
        # Bar 72 (Bsus4 -> B): Open sky breath
        (72, 0.0, "E5", 1.0, 66), (72, 1.0, "C#5", 0.5, 62), (72, 1.5, "B4", 0.5, 60), (72, 2.0, "F#5", 1.8, 68),
        # Bar 73 (C#m9): Pure soaring memory of triumph
        (73, 0.0, "G#5", 1.0, 72), (73, 1.0, "B5", 0.5, 76), (73, 1.5, "C#6", 0.5, 78), (73, 2.0, "B5", 1.0, 74), (73, 3.0, "G#5", 1.0, 68),
        # Bar 74 (G#m7): Gentle Wa-fu grace
        (74, 0.0, "F#5", 1.5, 70), (74, 1.5, "E5", 0.5, 64), (74, 2.0, "D#5", 1.0, 66), (74, 3.0, "B4", 1.0, 60),
        # Bar 75 (Amaj9#11): Subtle Cthugha Lydian starlight shimmer
        (75, 0.0, "C#5", 1.0, 66), (75, 1.0, "E5", 0.5, 70), (75, 1.5, "G#5", 0.5, 74), (75, 2.0, "A#5", 0.5, 72), (75, 2.5, "B5", 0.5, 76), (75, 3.0, "G#5", 1.0, 70),
        # Bar 76 (B13sus4): Peaceful pause before the coda
        (76, 0.0, "F#5", 2.0, 68), (76, 2.0, "E5", 1.0, 62), (76, 3.0, "F#5", 0.9, 64),
    ]
    for bar, beat, nm, dur, vel in outro_mel_main:
        piano.add_note(bar, beat, n(nm), dur * 0.98, vel, humanize_ticks=9, humanize_vel=3)

    # Bars 77-82: Breathtaking Solo Piano Coda (E Major, serene, luminous, unforgettable)
    coda_lh = {
        77: ["A2", "E3", "B3", "C#4", "E3", "B3", "C#4", "E3"],     # Amaj9
        78: ["G#2", "D#3", "B3", "C#4", "C#3", "G#3", "D#4", "E4"], # G#m7 -> C#m9
        79: ["F#2", "C#3", "A3", "B3", "C#3", "E3", "A3", "B3"],    # F#m11
        80: ["B2", "F#3", "A3", "C#4", "E4", None, None, None],     # B13sus4 (gentle pause)
    }
    for bar, arp in coda_lh.items():
        if bar == 78:
            piano.add_pedal(bar, 0.0, 2.0)
            piano.add_pedal(bar, 2.0, 2.0)
        else:
            piano.add_pedal(bar, 0.0, 4.0)
        for i, nm in enumerate(arp):
            if nm is None:
                continue
            piano.add_note(bar, i * 0.5, n(nm), 1.6 if i in (0, 4) else 1.1, 54 - (bar - 77) * 3, humanize_ticks=10, humanize_vel=2)

    coda_mel = [
        (77, 0.0, "C#6", 1.0, 68), (77, 1.0, "B5", 1.0, 65), (77, 2.0, "G#5", 1.0, 64), (77, 3.0, "F#5", 1.0, 60),
        (78, 0.0, "E5", 1.5, 62), (78, 1.5, "F#5", 0.5, 58), (78, 2.0, "G#5", 2.0, 64),
        (79, 0.0, "A5", 1.0, 64), (79, 1.0, "G#5", 1.0, 60), (79, 2.0, "F#5", 1.0, 58), (79, 3.0, "E5", 1.0, 56),
        (80, 0.0, "F#5", 2.0, 56), (80, 2.0, "E5", 1.0, 52), (80, 3.0, "D#5", 1.0, 50),
    ]
    for bar, beat, nm, dur, vel in coda_mel:
        piano.add_note(bar, beat, n(nm), dur * 0.98, vel, humanize_ticks=10, humanize_vel=2)

    # Whisper of Celesta sunlight on bar 80 (lingering warmth of Cthugha's silent smile)
    celesta.add_note(80, 1.5, n("F#6"), 2.0, 42)
    celesta.add_note(80, 2.5, n("G#6"), 2.0, 44)
    celesta.add_note(80, 3.25, n("B6"), 2.5, 46)

    # Bars 81-82: Final Crystalline Rising Emaj9 Piano Arpeggio (with subtle Lydian A#5 -> B5 grace!)
    piano.add_pedal(81, 0.0, 8.0, clear_before=0)
    final_arp = [
        (81, 0.0,  "E2",  7.8, 56),
        (81, 0.45, "B2",  7.3, 52),
        (81, 0.90, "F#3", 6.8, 52),
        (81, 1.35, "G#3", 6.4, 54),
        (81, 1.80, "B3",  5.9, 54),
        (81, 2.25, "E4",  5.5, 56),
        (81, 2.75, "F#4", 5.0, 56),
        (81, 3.25, "G#4", 4.5, 58),
        (81, 3.75, "B4",  4.0, 58),
        (82, 0.25, "E5",  3.6, 60),
        (82, 0.85, "F#5", 3.0, 58),
        (82, 1.45, "A#5", 0.35, 44),  # Subtle celestial Lydian gleam of the Living Flame!
        (82, 1.80, "B5",  2.4, 54),
        (82, 2.55, "G#5", 2.2, 56),
        (82, 3.30, "E6",  3.0, 50),
    ]
    for bar, beat, nm, dur, vel in final_arp:
        piano.add_note(bar, beat, n(nm), dur, vel, humanize_ticks=6)

    # Tiny single high Celesta bell harmonic at the very end
    celesta.add_note(82, 3.30, n("E6"), 3.5, 36)

    return [
        piano, koto, celesta, harp, shakuhachi,
        violin, strings_fast, strings_slow, cello,
        drums, horns, choir, bass, taiko, timpani, bells,
    ]


def save_midi(tracks: List[TrackBuilder], path: str, stem_filter: Optional[str] = None):
    mid = mido.MidiFile(ticks_per_beat=PPQ)
    mid.tracks.append(build_tempo_track())
    for tb in tracks:
        if stem_filter is None or tb.stem == stem_filter:
            mid.tracks.append(tb.to_midi_track())
    mid.save(path)


# ---------------------------------------------------------------------------
# Studio Stem Rendering & Mastering Engine
# ---------------------------------------------------------------------------
def render_midi_to_wav(midi_path: str, wav_path: str, gain: float = 0.75, reverb_on: bool = False):
    cmd = [
        "fluidsynth",
        "-ni",
        "-F", wav_path,
        "-r", str(SAMPLE_RATE),
        "-g", str(gain),
        "-o", f"synth.reverb.active={'1' if reverb_on else '0'}",
        "-o", "synth.chorus.active=1",
        "-o", "synth.polyphony=512",
        SOUNDFONT_PATH,
        midi_path,
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def load_wav_float(path: str) -> np.ndarray:
    sr, data = wavfile.read(path)
    assert sr == SAMPLE_RATE
    if data.dtype == np.int16:
        arr = data.astype(np.float64) / 32768.0
    elif data.dtype == np.int32:
        arr = data.astype(np.float64) / 2147483648.0
    else:
        arr = data.astype(np.float64)
    if arr.ndim == 1:
        arr = np.stack([arr, arr], axis=-1)
    return arr


def highpass(audio: np.ndarray, cutoff_hz: float, order: int = 2) -> np.ndarray:
    sos = signal.butter(order, cutoff_hz / (0.5 * SAMPLE_RATE), btype="highpass", output="sos")
    return signal.sosfiltfilt(sos, audio, axis=0)


def lowshelf_or_peaking(audio: np.ndarray, freq: float, gain_db: float, q: float = 1.0, kind: str = "peak") -> np.ndarray:
    """RBJ audio EQ biquad filter (peaking / lowshelf / highshelf)."""
    a = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * freq / SAMPLE_RATE
    cw = math.cos(w0)
    sw = math.sin(w0)
    alpha = sw / (2.0 * q)

    if kind == "peak":
        b0 = 1.0 + alpha * a
        b1 = -2.0 * cw
        b2 = 1.0 - alpha * a
        a0 = 1.0 + alpha / a
        a1 = -2.0 * cw
        a2 = 1.0 - alpha / a
    elif kind == "highshelf":
        sqrt_a = math.sqrt(a)
        b0 = a * ((a + 1) + (a - 1) * cw + 2 * sqrt_a * alpha)
        b1 = -2 * a * ((a - 1) + (a + 1) * cw)
        b2 = a * ((a + 1) + (a - 1) * cw - 2 * sqrt_a * alpha)
        a0 = (a + 1) - (a - 1) * cw + 2 * sqrt_a * alpha
        a1 = 2 * ((a - 1) - (a + 1) * cw)
        a2 = (a + 1) - (a - 1) * cw - 2 * sqrt_a * alpha
    else:  # lowshelf
        sqrt_a = math.sqrt(a)
        b0 = a * ((a + 1) - (a - 1) * cw + 2 * sqrt_a * alpha)
        b1 = 2 * a * ((a - 1) - (a + 1) * cw)
        b2 = a * ((a + 1) - (a - 1) * cw - 2 * sqrt_a * alpha)
        a0 = (a + 1) + (a - 1) * cw + 2 * sqrt_a * alpha
        a1 = -2 * ((a - 1) + (a + 1) * cw)
        a2 = (a + 1) + (a - 1) * cw - 2 * sqrt_a * alpha

    b = np.array([b0 / a0, b1 / a0, b2 / a0])
    aa = np.array([1.0, a1 / a0, a2 / a0])
    return signal.lfilter(b, aa, audio, axis=0)


def make_concert_hall_ir(rt60: float = 2.2, predelay_ms: float = 18.0, damp_hz: float = 5500.0) -> np.ndarray:
    """Synthesize a rich, smooth stereo concert-hall impulse response."""
    length = int(SAMPLE_RATE * (rt60 + 0.5))
    predelay = int(SAMPLE_RATE * predelay_ms / 1000.0)
    t = np.arange(length) / SAMPLE_RATE

    # Exponential decay envelope with smooth onset
    decay = np.exp(-6.907755 * np.maximum(0.0, t - predelay_ms / 1000.0) / rt60)
    onset = np.clip((t - predelay_ms / 1000.0) / 0.04, 0.0, 1.0)
    env = decay * onset

    r = np.random.default_rng(42)
    noise_l = r.standard_normal(length) * env
    noise_r = r.standard_normal(length) * env

    # Add distinct early reflections for natural hall depth
    early_taps = [
        (0.014, 0.35, 0.25),
        (0.023, 0.24, 0.34),
        (0.037, 0.28, 0.18),
        (0.052, 0.16, 0.26),
        (0.071, 0.19, 0.14),
    ]
    ir = np.stack([noise_l, noise_r], axis=-1)
    for delay_s, gl, gr in early_taps:
        idx = int(delay_s * SAMPLE_RATE)
        if idx < length:
            ir[idx, 0] += gl * 0.45
            ir[idx, 1] += gr * 0.45

    # Warm high-frequency damping + gentle low cut on reverb tail
    sos_lp = signal.butter(2, damp_hz / (0.5 * SAMPLE_RATE), btype="lowpass", output="sos")
    sos_hp = signal.butter(2, 160.0 / (0.5 * SAMPLE_RATE), btype="highpass", output="sos")
    ir = signal.sosfilt(sos_lp, ir, axis=0)
    ir = signal.sosfilt(sos_hp, ir, axis=0)
    ir[:predelay] = 0.0

    # Normalize IR energy
    rms = np.sqrt(np.mean(ir ** 2)) + 1e-12
    ir /= rms * 18.0
    return ir


def apply_stereo_reverb(audio: np.ndarray, ir: np.ndarray, wet: float = 0.22) -> np.ndarray:
    wet_l = signal.fftconvolve(audio[:, 0], ir[:, 0], mode="full")[: len(audio)]
    wet_r = signal.fftconvolve(audio[:, 1], ir[:, 1], mode="full")[: len(audio)]
    return audio + wet * np.stack([wet_l, wet_r], axis=-1)


def stereo_width(audio: np.ndarray, width: float = 1.1) -> np.ndarray:
    mid = 0.5 * (audio[:, 0] + audio[:, 1])
    side = 0.5 * (audio[:, 0] - audio[:, 1]) * width
    return np.stack([mid + side, mid - side], axis=-1)


def soft_master_limiter(audio: np.ndarray, ceiling_db: float = -1.0, drive_db: float = 3.5) -> np.ndarray:
    """Transparent smooth bus glue + true-peak ceiling limiter (preserves dynamic arc)."""
    drive = 10.0 ** (drive_db / 20.0)
    x = audio * drive

    # Smooth RMS bus glue (gentle 1.5:1 compression above -11 dB)
    win = int(SAMPLE_RATE * 0.08)
    energy = np.mean(x ** 2, axis=1)
    kernel = np.ones(win) / win
    rms = np.sqrt(np.convolve(energy, kernel, mode="same") + 1e-12)
    thresh = 10.0 ** (-11.0 / 20.0)
    over = np.maximum(1.0, rms / thresh)
    gain_bus = over ** (-0.34)
    x = x * gain_bus[:, None]

    # Lookahead-style smooth brickwall limiter right at ceiling (-1.0 dBFS)
    ceiling = 10.0 ** (ceiling_db / 20.0)
    abs_peak = np.max(np.abs(x), axis=1)
    # 5ms lookahead max filter via block maximum + smooth release
    look_n = int(SAMPLE_RATE * 0.005)
    padded = np.pad(abs_peak, (look_n, 0), mode="edge")
    # Rolling max over 5ms window
    from scipy.ndimage import maximum_filter1d
    peak_la = maximum_filter1d(abs_peak, size=look_n, mode="nearest")
    # Smooth release envelope (~70ms)
    env = np.empty_like(peak_la)
    rel = math.exp(-1.0 / (SAMPLE_RATE * 0.07))
    cur = 0.0
    for i in range(len(peak_la)):
        v = peak_la[i]
        cur = v if v > cur else cur * rel
        env[i] = cur
    lim_gain = np.where(env > ceiling, ceiling / (env + 1e-12), 1.0)
    x = x * lim_gain[:, None]
    # Hard safety clip only if tiny residual exceeds ceiling
    x = np.clip(x, -ceiling, ceiling)
    return x


def make_smooth_automation(total_len: int, keyframes_sec_db: List[Tuple[float, float]]) -> np.ndarray:
    """Create a smooth linear-gain automation curve from (time_sec, gain_db) keyframes."""
    t_axis = np.arange(total_len) / SAMPLE_RATE
    ts = np.array([k[0] for k in keyframes_sec_db], dtype=np.float64)
    dbs = np.array([k[1] for k in keyframes_sec_db], dtype=np.float64)
    db_curve = np.interp(t_axis, ts, dbs)
    return 10.0 ** (db_curve / 20.0)


def master_stems(tracks: List[TrackBuilder]):
    with tempfile.TemporaryDirectory() as tmp:
        stem_names = ["piano", "wafu", "orch", "perc"]
        stems: Dict[str, np.ndarray] = {}

        for sname in stem_names:
            midi_p = os.path.join(tmp, f"{sname}.mid")
            wav_p = os.path.join(tmp, f"{sname}.wav")
            save_midi(tracks, midi_p, stem_filter=sname)
            render_midi_to_wav(midi_p, wav_p, gain=0.80, reverb_on=False)
            stems[sname] = load_wav_float(wav_p)

        # Pad all stems to identical length + 3.5 seconds reverb tail
        max_len = max(len(a) for a in stems.values()) + int(SAMPLE_RATE * 3.5)
        for sname in stem_names:
            arr = stems[sname]
            if len(arr) < max_len:
                stems[sname] = np.pad(arr, ((0, max_len - len(arr)), (0, 0)))

        # Build tailored concert hall IRs
        hall_piano = make_concert_hall_ir(rt60=2.4, predelay_ms=22.0, damp_hz=6400.0)
        hall_orch = make_concert_hall_ir(rt60=2.8, predelay_ms=28.0, damp_hz=5000.0)
        room_perc = make_concert_hall_ir(rt60=1.1, predelay_ms=10.0, damp_hz=4200.0)

        # ---- Stem 1: Concert Grand Piano (Cinematic fader ride: intimate & present in Intro/Outro!) ----
        piano_auto = make_smooth_automation(max_len, [
            (0.0,   +8.5),  # Calm Solo Piano Intro: clear, warm, present!
            (22.5,  +7.2),  # Intro Pt.2 as Koto/Celesta/Cello join
            (44.4,  +4.0),  # Awakening begins
            (59.8,  +0.5),  # Chorus 1: sits tightly with full orchestra
            (129.3, +1.5),  # Climax resolution
            (134.0, +7.0),  # Outro transition: piano blooms forward
            (140.0, +9.2),  # Pure Solo Piano Finale: lush & luminous
            (163.0, +10.2), # Delicate Coda: every crystalline note shines
            (195.0, +10.2),
        ])
        p = stems["piano"]
        p = highpass(p, 38.0)
        p = lowshelf_or_peaking(p, 150.0, +1.4, q=0.8, kind="lowshelf")   # Concert grand warmth
        p = lowshelf_or_peaking(p, 290.0, -1.6, q=1.1, kind="peak")       # Remove boxiness
        p = lowshelf_or_peaking(p, 2800.0, +1.8, q=1.0, kind="peak")      # Singing melody clarity
        p = lowshelf_or_peaking(p, 9500.0, +2.0, q=0.7, kind="highshelf") # Sunlit crystalline sheen
        p = apply_stereo_reverb(p, hall_piano, wet=0.24)
        p = stereo_width(p, 1.08) * 1.15 * piano_auto[:, None]

        # ---- Stem 2: Wa-fu & Sparkle (Koto, Flute/Shakuhachi, Celesta, Harp, Bells) ----
        wafu_auto = make_smooth_automation(max_len, [
            (0.0,   +5.5),  # Delicate Koto/Celesta morning sparkles in Intro
            (44.4,  +2.8),
            (59.8,  +2.2),  # Crisp Koto flames & Flute shining clearly through the Chorus
            (101.6, +3.0),  # Extra sparkle in E Major Climax!
            (129.3, +4.0),  # Gentle fading breeze & final Celesta chime
            (195.0, +6.0),
        ])
        w = stems["wafu"]
        w = highpass(w, 165.0)
        w = lowshelf_or_peaking(w, 4000.0, +2.0, q=1.2, kind="peak")      # Crisp Koto pluck & Flute air
        w = lowshelf_or_peaking(w, 10000.0, +2.2, q=0.7, kind="highshelf")
        w = apply_stereo_reverb(w, hall_orch, wet=0.26)
        w = stereo_width(w, 1.25) * 1.12 * wafu_auto[:, None]

        # ---- Stem 3: Orchestra (Strings, Solo Violin, Cello, Horns, Choir, Bass) ----
        orch_auto = make_smooth_automation(max_len, [
            (0.0,   +1.5),  # Warm Cello/Strings cradle in Intro Pt.2
            (44.4,  -1.5),
            (59.8,  -3.2),  # Tucked cleanly so Piano, Koto & Taiko punch right through!
            (101.6, -2.0),  # E Major Climax: grand lift!
            (129.3, -2.2),
            (138.0, +1.0),  # Warm fading halo in Outro
            (195.0, +1.0),
        ])
        o = stems["orch"]
        o = highpass(o, 35.0)
        o = lowshelf_or_peaking(o, 90.0, +1.5, q=0.8, kind="lowshelf")    # Warm foundation
        o = lowshelf_or_peaking(o, 320.0, -2.4, q=1.0, kind="peak")       # Clean low-mids
        o = lowshelf_or_peaking(o, 3200.0, +1.5, q=1.2, kind="peak")      # Violin/horn presence
        o = apply_stereo_reverb(o, hall_orch, wet=0.28)
        o = stereo_width(o, 1.22) * 0.96 * orch_auto[:, None]

        # ---- Stem 4: Percussion (Taiko, Timpani, Drums) ----
        perc_auto = make_smooth_automation(max_len, [
            (0.0,   +8.0),
            (59.8,  +9.5),  # Energetic driving Taiko + Drums in Chorus!
            (101.6, +10.8), # Blazing percussion impact in E Major Climax!
            (195.0, +9.5),
        ])
        d = stems["perc"]
        d = highpass(d, 38.0)
        d = lowshelf_or_peaking(d, 80.0, +3.0, q=1.0, kind="peak")        # Taiko chest punch!
        d = lowshelf_or_peaking(d, 350.0, -2.5, q=1.2, kind="peak")       # Tight clean drums
        d = lowshelf_or_peaking(d, 7500.0, +1.8, q=0.8, kind="highshelf") # Crisp cymbal sheen
        d = apply_stereo_reverb(d, room_perc, wet=0.14)
        d = stereo_width(d, 1.05) * 0.96 * perc_auto[:, None]

        # ---- Stem Balance Diagnostics during Chorus (60s-85s) ----
        c0, c1 = int(60 * SAMPLE_RATE), int(85 * SAMPLE_RATE)
        print("Chorus Stem RMS Balance (60s–85s):")
        for lbl, arr in [("Piano", p), ("Wa-fu/Koto/Celesta", w), ("Orchestra/Choir", o), ("Taiko/Drums", d)]:
            s_rms = 20.0 * math.log10(np.sqrt(np.mean(arr[c0:c1] ** 2)) + 1e-12)
            print(f"  {lbl:20s}: {s_rms:6.1f} dB")

        # ---- Master Bus Mix ----
        mix = p + w + o + d

        # Gentle master sweetening EQ
        mix = lowshelf_or_peaking(mix, 11000.0, +1.0, q=0.7, kind="highshelf")

        # Normalize pre-limiter peak to -1.5 dB then run transparent bus glue + ceiling limiter
        peak_raw = np.max(np.abs(mix)) + 1e-12
        mix = mix / peak_raw * (10.0 ** (-1.5 / 20.0))
        master = soft_master_limiter(mix, ceiling_db=-1.0, drive_db=4.0)

        # Trim trailing silence cleanly (keep 1.5s natural fade-out tail)
        mono_env = np.max(np.abs(master), axis=1)
        above = np.where(mono_env > 1e-4)[0]
        if len(above) > 0:
            end_idx = min(len(master), above[-1] + int(SAMPLE_RATE * 1.2))
            master = master[:end_idx]

        # Smooth 30ms fade-in & 2.5s fade-out to zero
        fade_in_n = int(SAMPLE_RATE * 0.03)
        fade_out_n = min(len(master), int(SAMPLE_RATE * 2.5))
        master[:fade_in_n] *= np.linspace(0.0, 1.0, fade_in_n)[:, None]
        master[-fade_out_n:] *= np.linspace(1.0, 0.0, fade_out_n)[:, None] ** 1.5

        # Save intermediate 24-bit/16-bit master WAV and encode to high-quality 320kbps MP3
        master_wav = os.path.join(tmp, "master.wav")
        pcm16 = np.clip(master * 32767.0, -32768, 32767).astype(np.int16)
        wavfile.write(master_wav, SAMPLE_RATE, pcm16)

        subprocess.run([
            "ffmpeg", "-y", "-i", master_wav,
            "-codec:a", "libmp3lame", "-b:a", "320k",
            "-metadata", "title=陽炎の陰陽師 ～黎明の焔、正義の裁き～",
            "-metadata", "artist=CoC 7th Original Victory BGM",
            "-metadata", "album=Call of Cthulhu TRPG Original Soundtrack",
            "-metadata", "genre=Soundtrack",
            MP3_OUT,
        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        # Print diagnostic audio report
        dur_sec = len(master) / SAMPLE_RATE
        peak_db = 20.0 * math.log10(np.max(np.abs(master)) + 1e-12)
        rms_db = 20.0 * math.log10(np.sqrt(np.mean(master ** 2)) + 1e-12)
        print(f"Rendered MP3: {MP3_OUT}")
        print(f"Duration: {int(dur_sec // 60)}:{dur_sec % 60:05.2f} ({dur_sec:.2f}s)")
        print(f"Peak: {peak_db:.2f} dBFS | Integrated RMS: {rms_db:.2f} dBFS")

        # Per-section RMS arc check (shows calm intro -> fiery chorus -> serene outro!)
        print("\nDynamic Arc Profile (15-second windows):")
        win_sec = 15.0
        n_wins = int(math.ceil(dur_sec / win_sec))
        for wi in range(n_wins):
            s0 = int(wi * win_sec * SAMPLE_RATE)
            s1 = min(len(master), int((wi + 1) * win_sec * SAMPLE_RATE))
            seg = master[s0:s1]
            seg_rms = 20.0 * math.log10(np.sqrt(np.mean(seg ** 2)) + 1e-12)
            bar_len = max(0, int((seg_rms + 40.0) * 1.2))
            t_lbl = f"{int(wi * win_sec // 60)}:{int(wi * win_sec % 60):02d}"
            print(f"  {t_lbl} | {seg_rms:6.1f} dB | {'#' * bar_len}")


def main():
    print("Composing 「陽炎の陰陽師 ～黎明の焔、正義の裁き～」...")
    tracks = compose_all_tracks()
    save_midi(tracks, MIDI_OUT)
    print(f"Saved full multi-track MIDI: {MIDI_OUT}")
    print("Rendering stems via FluidSynth + MuseScore General HQ & mastering...")
    master_stems(tracks)
    print("Done!")


if __name__ == "__main__":
    main()

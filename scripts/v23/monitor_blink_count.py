"""Count candidate blink events in live and recorded single-channel EEG."""

from collections import deque
import csv
from pathlib import Path

import numpy as np

LONG_PULSE_S = .35


def blink_profile(raw, fs, smooth_s, baseline_s=.8, kernel="boxcar", secondary_s=None):
    signal = np.asarray(raw, dtype=float)
    if signal.ndim != 1 or not np.isfinite(signal).all() or len(signal) < fs:
        raise ValueError("Cần ít nhất một giây EEG hữu hạn.")
    if secondary_s is not None:
        primary = blink_profile(signal, fs, smooth_s, baseline_s, kernel)
        secondary = blink_profile(signal, fs, secondary_s, baseline_s, kernel)
        agreement = np.maximum(np.sign(primary) * secondary, 0)
        return np.sign(primary) * np.sqrt(np.abs(primary) * agreement)
    if kernel == "gaussian":
        time = np.arange(-round(4 * baseline_s * fs), round(4 * baseline_s * fs) + 1) / fs
        narrow = np.exp(-.5 * (time / smooth_s) ** 2)
        broad = np.exp(-.5 * (time / baseline_s) ** 2)
        weights = narrow / narrow.sum() - broad / broad.sum()
        edge = len(weights) // 2
        smooth = np.convolve(np.pad(signal, edge, mode="reflect"), weights, mode="valid")
    else:
        widths = (max(1, round(baseline_s * fs)), max(1, round(smooth_s * fs)))
        baseline = np.convolve(signal, np.ones(widths[0]) / widths[0], mode="same")
        smooth = np.convolve(signal - baseline, np.ones(widths[1]) / widths[1], mode="same")
    smooth -= np.median(smooth)
    scale = max(1.4826 * np.median(np.abs(smooth)), np.finfo(float).eps)
    return smooth / scale


def blink_events(profile, fs, minimum, gap_s, width_s, polarity="both", max_width_s=.60):
    strength = np.abs(profile)
    peaks = np.flatnonzero((strength[1:-1] >= strength[:-2]) &
                           (strength[1:-1] > strength[2:]) &
                           (strength[1:-1] >= minimum)) + 1
    edge = round(.4 * fs)
    peaks = peaks[(peaks >= edge) & (peaks < len(profile) - edge)]
    if polarity != "both":
        peaks = peaks[(profile[peaks] > 0) if polarity == "positive" else (profile[peaks] < 0)]
    selected = []
    refractory = round(gap_s * fs)
    floor = .35 * minimum
    for index in peaks[np.argsort(strength[peaks])[::-1]]:
        if any(abs(index - previous[0]) < refractory for previous in selected):
            continue
        left = right = int(index)
        while left > 0 and strength[left] > floor:
            left -= 1
        while right + 1 < len(profile) and strength[right] > floor:
            right += 1
        width = (right - left) / fs
        if width_s <= width <= max_width_s:
            selected.append((int(index), width, float(profile[index])))
    return sorted(selected)


def read_blink_csv(source, *, segmented=False):
    with Path(source).open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        names = set(rows.fieldnames or ())
        if {"Time:512Hz", "Electrode"} <= names:
            time_key, signal_key, time_scale = "Time:512Hz", "Electrode", 1
        elif {"signal_time_ms", "raw_eeg", "fs_hz", "raw_segment"} <= names:
            time_key, signal_key, time_scale = "signal_time_ms", "raw_eeg", .001
        else:
            raise ValueError("Chọn CSV EEG thô OpenViBE hoặc CSV phiên N16 ở 512 Hz.")
        records = [(float(row[time_key]) * time_scale, float(row[signal_key]),
                    row.get("raw_segment", "1"), float(row.get("fs_hz", 512)),
                    float(row.get("poor_signal", 0))) for row in rows]
    if not records:
        raise ValueError("CSV không có mẫu EEG.")
    times, raw, segments, rates, quality = zip(*records)
    if segmented:
        if set(rates) != {512}:
            raise ValueError("Cần EEG ở 512 Hz.")
        return times, raw, quality, segments
    if set(rates) != {512} or len(set(segments)) != 1 or not np.allclose(
            np.diff(times), 1 / 512, rtol=0, atol=1e-7):
        raise ValueError("CSV cần một đoạn EEG liên tục với trục thời gian 512 Hz.")
    return times, raw, quality


def blink_options(policy):
    profile = {key: policy[key] for key in ("smooth_s", "baseline_s", "kernel", "secondary_s") if key in policy}
    events = {key: policy[key] for key in ("minimum", "gap_s", "width_s", "polarity", "max_width_s")
              if key in policy}
    return profile, events


def blink_csv(source, output, policy):
    events = [r[:3] for r in eye_replay(source,policy)]
    output = Path(output)
    with output.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("sample_index", "time_s", "width_s", "signed_score", "event_kind"))
        writer.writerows((index, times[index], width, score, "long_eye_pulse" if width >= LONG_PULSE_S
                          else "blink_candidate") for index, width, score in events)
    return len(events), sum(width >= LONG_PULSE_S for _, width, _ in events)


class LiveBlinkCounter:
    """Consume overlapping telemetry snapshots on the raw sample clock."""

    def __init__(self, fs, policy, *, long_pulses=False):
        self.fs = fs
        self.shape = policy.get("shape")
        self.hum = policy.get("hum")
        self.morphology = policy.get("morphology")
        self.confirmations = {}
        self.filtered_blocks = 0
        self.recovered = 0
        if self.hum:
            half = round(.098 * fs)
            fir = np.sinc(2 * self.hum["cutoff"] * np.arange(-half, half+1) / fs)
            fir *= np.hamming(fir.size)
            self.fir = fir / fir.sum()
        self.pending = []
        self.long_pulses = long_pulses
        self.profile_options, self.event_options = blink_options(policy)
        self.history = deque(maxlen=round(policy.get("history_s", 8) * fs))
        self.peak_context = round(policy.get("peak_context_s", 0) * fs)
        self.visible = deque()
        self.count = 0
        self.peak_by_event = {}
        self.recent_short = deque(maxlen=64)
        self.segment = None
        self.end = 0
        self.checked_until = -1
        self.last_event = None

    def update(self, trace, end, segment, poor_signal):
        if not self.shape:
            return self._consume(trace, end, segment, poor_signal)
        # Process each new raw sample once even when GUI updates are irregular.
        start = end - len(trace)
        cursor = self.end + len(self.pending)
        if segment != self.segment or end < cursor or start > cursor:
            self.pending.clear()
            self._consume([], start, segment, 0)
            cursor = start
        while self.visible and self.visible[0][0] < start:
            self.visible.popleft()
        if not 0 <= poor_signal <= 50 or not np.isfinite(trace).all():
            self.pending.clear()
            self.history.clear()
            self.last_event = None
            self.recent_short.clear()
            self.checked_until = end - 1
            self.end = end
            return []
        self.pending.extend(trace[cursor - start:])
        found = []
        step = max(1, round(self.fs / 4))
        while len(self.pending) >= step:
            found.extend(self._consume(self.pending[:step], self.end + step, segment, 0))
            del self.pending[:step]
        return found

    def _review_pulse(self, profile, index, half_width, local):
        """Return an event type or None. Inspect only buffered samples."""
        rule = self.morphology
        depth = -profile[index]
        span = np.ptp(local)
        noise = np.std(np.diff(local))
        # In a short train, distinguish consecutive dips by the intervening
        # recovery toward baseline. A single broad valley cannot qualify.
        radius = round(.25 * self.fs)
        start = max(0, index - radius)
        pre = profile[start:index]
        post = profile[index+1:index+1+radius]
        crest = start + int(np.argmax(pre))
        lead = (index - crest) / self.fs
        excursion = np.diff(profile[crest:index+1])
        coherence = -excursion.sum() / max(np.abs(excursion).sum(), 1e-12)
        adjacent = False
        for side in (pre[::-1], post):
            tail = side[round(.13*self.fs):]
            if tail.size and tail.min() <= -self.event_options["minimum"]:
                split = round(.13*self.fs) + int(tail.argmin())
                if side[:split].max() > -0.2 * depth:
                    adjacent = True
        if noise > self.shape["noise"]:
            # Narrow-band hum may dominate the derivative even when its
            # fraction of *total* power is too low for the strong-hum FIR.
            # Check on a copy only. Keep the original trough and timing.
            phase = (2*np.pi*50/self.fs)*np.arange(len(local))
            basis = np.column_stack((np.sin(phase), np.cos(phase)))
            coeff = np.linalg.lstsq(basis, local-local.mean(), rcond=None)[0]
            clean = local - basis @ coeff
            residual_noise = np.std(np.diff(clean))
            if (residual_noise <= min(.82*noise, self.shape["noise"])
                    and np.ptp(clean) >= 180 and .045 <= half_width <= .19
                    and depth >= 3.5 and profile[crest] >= 3
                    and .045 <= lead <= .25 and coherence >= .85
                    and post.max() >= -.25*depth):
                self.recovered += 1
                return "line_recovered"
            # Preserve short coherent trains even in broadband noise. Require
            # a return between dips and a high local contrast-to-noise ratio.
            if (adjacent and depth >= 5 and .045 <= half_width <= .16
                    and noise <= 32 and span >= 10*noise
                    and post.max() >= -.15*depth and pre.max() >= -.15*depth):
                return "train"
            # Independent high-slope path. A steep coherent biphasic swing
            # contributes to first differences even in the absence of noise.
            # Remove the smooth component of the local derivative, then apply
            # the original noise ceiling to the residual. Keep the trough time.
            delta = np.diff(local)
            width = max(1, round(self.fs * self.profile_options["smooth_s"]))
            residual = delta - np.convolve(delta, np.ones(width) / width, mode="same")
            if (np.std(residual) <= min(28, max(self.shape["noise"], span/38)) and depth >= rule["paired_z"]
                    and profile[crest] >= rule["paired_z"]
                    and .05 <= lead <= rule["paired_lag_s"] and coherence >= .90
                    and span >= self.shape["span"] and half_width >= self.shape["low"]):
                return "biphasic"
            return None
        if depth < self.event_options["minimum"]:
            # A compact, faint pulse needs recovery on BOTH sides at short lag.
            flank = round(.125 * self.fs)
            if (span >= rule["compact_span"] and half_width < self.shape["low"]
                    and min(pre[-flank:].max(), post[:flank].max()) >= 2):
                return "compact"
            return None
        if (adjacent and depth >= rule["train_z"] and span >= rule["train_span"]
                and half_width >= rule["train_width_s"]):
            return "train"
        if half_width < self.shape["low"]:
            return None
        strong = depth >= self.shape["contrast"]
        if span < (self.shape["weak_span"] if strong else self.shape["span"]):
            return None
        # For moderate pulses require a resolved excursion, avoiding a
        # duplicate on an oscillating edge beside a much larger deflection.
        if depth < rule["strong_z"] and span >= rule["review_span"]:
            if lead >= .25 or profile[crest] < 2 or post.max() > 2*depth:
                return None
            if profile[crest] >= self.event_options["minimum"] and coherence < rule["coherence"]:
                return None
        return "trough"

    def _line_filter(self, signal):
        # The most recent second surrounds the pending peaks. Never look
        # beyond the current telemetry snapshot or change the recorded EEG.
        window = signal[-int(self.fs):]
        power = np.abs(np.fft.rfft((window - window.mean()) * np.hanning(len(window)))) ** 2
        line = power[47:54].sum()
        if (line < self.hum["fraction"] * power.sum()
                or line < (self.hum["amplitude"] * len(window) / 4) ** 2):
            return signal, False
        self.filtered_blocks += 1
        return np.convolve(signal, self.fir, mode="same"), True

    def _consume(self, trace, end, segment, poor_signal):
        start = end - len(trace)
        if segment != self.segment or end < self.end or start > self.end:
            self.history.clear()
            self.visible.clear()
            self.recent_short.clear()
            self.end = start
            self.checked_until = start - 1
            self.last_event = None
            self.segment = segment
        while not self.shape and self.visible and self.visible[0][0] < start:
            self.visible.popleft()
        if not 0 <= poor_signal <= 50 or not np.isfinite(trace).all():
            self.history.clear()
            self.end = end
            return []
        if end == self.end:
            return []
        self.history.extend(trace[self.end - start:])
        self.end = end
        if len(self.history) < self.fs:
            return []

        origin = end - len(self.history)
        signal = np.asarray(self.history, dtype=float)
        filtered = False
        if self.hum:
            signal, filtered = self._line_filter(signal)
        profile = blink_profile(signal, self.fs, **self.profile_options)
        if 0 < self.peak_context < len(profile):
            origin = end - self.peak_context
            profile = profile[-self.peak_context:]
        ready = end - round((.65 if self.long_pulses else .45) * self.fs) - 1
        options = self.event_options
        review = self.morphology and not filtered and not self.long_pulses
        if review:
            options = dict(options, gap_s=self.morphology["train_gap_s"])
        gap = round(options["gap_s"] * self.fs)
        found = []
        self.confirmations = {}
        events = blink_events(profile, self.fs, **options)
        if review:
            # Search the compact class separately so a lower threshold cannot
            # alter ordinary pulse widths or suppress stronger events.
            weak = dict(options, minimum=self.morphology["compact_z"])
            for event in blink_events(profile, self.fs, **weak):
                if (abs(event[2]) < options["minimum"] and
                        all(abs(event[0]-other[0]) >= gap for other in events)):
                    events.append(event)
            events.sort()
        if filtered:
            # Accept a positive lobe only with a strong opposite return.
            # Suppress the return itself to avoid counting one blink twice.
            opts = dict(self.event_options, polarity="positive")
            for idx, duration, z in blink_events(profile, self.fs, **opts):
                tail = profile[idx+round(.10*self.fs):idx+round(.38*self.fs)]
                if tail.size and tail.min() <= -max(3., .35*z):
                    events.append((idx, duration, z))
            events.sort()
        for index, width, score in events:
            sample = origin + index
            if not self.checked_until < sample <= ready or (width >= LONG_PULSE_S) != self.long_pulses:
                continue
            if self.last_event is not None and sample - self.last_event < gap:
                continue
            if self.shape:
                left = right = index
                if filtered and score < 0:
                    pre = profile[max(0,index-round(.38*self.fs)):index-round(.10*self.fs)]
                    # Ignore the smaller negative side lobes induced by the
                    # moving baseline around a large positive deflection.
                    post = profile[index+round(.06*self.fs):index+round(.28*self.fs)]
                    if post.size and post.max() > -1.5 * score:
                        continue
                    if pre.size and pre.max() >= max(4., -.65*score):
                        continue
                oriented = -profile if score > 0 else profile
                while left and oriented[left] < -abs(score) / 2:
                    left -= 1
                while right + 1 < len(profile) and oriented[right] < -abs(score) / 2:
                    right += 1
                half_width = (right - left) / self.fs
                low = self.morphology["train_width_s"] if review else self.shape["low"]
                if not low <= half_width <= self.shape["high"]:
                    continue
                center = sample - end + len(self.history)
                radius = round(.176 * self.fs)
                if center < radius:
                    continue
                local = signal[center-radius:center+radius]
                # Allow smaller blinks only when their contrast against baseline is high.
                if "balance" in self.shape:
                    fraction = (index - left) / (right - left)
                    if not self.shape["balance"][0] <= fraction <= self.shape["balance"][1]:
                        continue
                if review:
                    kind = self._review_pulse(profile, index, half_width, local)
                    if kind is None:
                        continue
                    # Within the former refractory interval require evidence
                    # of a return to baseline between the two accepted dips.
                    old_gap = round(self.event_options["gap_s"] * self.fs)
                    if self.last_event is not None and sample - self.last_event < old_gap:
                        valley = profile[max(0, self.last_event-origin):index]
                        if not len(valley) or valley.max() <= .2 * score:
                            continue
                    self.confirmations[sample] = (origin + left + 1, kind)
                else:
                    strong = abs(score) >= self.shape.get("contrast", 6)
                    minimum_span = self.shape["weak_span"] if strong else self.shape["span"]
                    if (np.ptp(local) < minimum_span
                            or np.std(np.diff(local)) > self.shape["noise"]):
                        continue
            # For steep two-lobe pulses mark the descending half-height crossing.
            # Keep the physical trough and use it for all refractory checks.
            peak = sample
            if review and self.confirmations.get(peak, (None,None))[1] == "biphasic":
                sample = self.confirmations[peak][0]
            if len(self.peak_by_event) >= 256:
                self.peak_by_event.pop(next(iter(self.peak_by_event)))
            self.peak_by_event[sample] = peak
            self.recent_short.append(peak)
            self.last_event = peak
            self.count += 1
            self.visible.append((sample, self.count))
            found.append((sample, width, score))
        self.checked_until = ready
        return found


def replay_live_blinks(source, output, policy):
    times, raw, quality = read_blink_csv(source)
    fs = 512
    counter = LiveBlinkCounter(fs, policy.get("live", policy))
    step = fs // 4
    with Path(output).open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("sample_index", "time_s", "width_s", "signed_score", "confirmation_delay_s",
                         "half_depth_sample", "marker_kind"))
        for start in range(0, len(raw), step):
            end = min(start + step, len(raw))
            trace = raw[max(0, end - 3 * fs):end]
            writer.writerows((index, times[index], width, score, (end - 1 - index) / fs,
                              *counter.confirmations.get(index, (None, "filtered")))
                             for index, width, score in counter.update(trace, end, 1, max(quality[start:end])))


class BroadEyeCounter(LiveBlinkCounter):
    """Separate, delayed confirmation of a single negative excursion, not lid closure."""
    def __init__(self, short, policy):
        super().__init__(short.fs, dict(smooth_s=.06,baseline_s=1.6,minimum=6,gap_s=.5,
            width_s=.35,max_width_s=.60,polarity="negative",history_s=32,
            hum=policy["hum"],shape={"buffer": True}), long_pulses=True)
        self.short = short
        self.confirmed_width = None
        self.last_width = None
        self.last_peak = -1
        self.rejected = 0

    def _consume(self, trace, end, segment, poor_signal):
        start = end - len(trace)
        if segment != self.segment or start != self.end:
            self.segment = segment
            self.checked_until = start-1
            self.last_event = None
            self.history.clear()
            self.visible.clear()
            self.last_peak = -1
            self.last_width = None
        self.history.extend(trace)
        self.end = end
        fs = self.fs
        if len(self.history) < 2*fs:
            return []
        data = np.asarray(self.history, dtype=float)
        origin = end-len(data)
        # 0.60 s maximum extension, 0.83 s centered baseline + smoothing,
        # and 0.10 s FIR support must fit before a decision is final.
        ready = end-round(1.55*fs)-1
        if ready <= self.checked_until:
            return []
        # Test the second around the pending peak, not the current GUI tick.
        offset = ready-origin+round(.4*fs)
        section = data[:offset]
        if len(section)<fs:
            return []
        _,hum = self._line_filter(section)
        if hum:
            data = np.convolve(data,self.fir,mode="same")
        profile = blink_profile(data,fs,**self.profile_options)
        edge = round(.94*fs)
        z = profile[:-edge]
        found = []
        # Keep strict polarity, peak, width and gap. Avoid a stronger neighbouring
        # peak suppressing a valid event before testing its morphology.
        ids = np.flatnonzero((z[1:-1] <= -4.5) & (z[1:-1] < z[:-2]) & (z[1:-1] <= z[2:]))+1
        for i in ids[(ids+origin>self.checked_until)&(ids+origin<=ready)]:
            sample = int(i+origin)
            left = right = int(i)
            # Hysteresis: a deep peak must be present. Measure until the
            # filtered trace has returned to within about one robust sigma.
            while left and z[left] < -1.05:
                left-=1
            while right+1<len(z) and z[right] < -1.05:
                right+=1
            if left<edge or right+1>=len(z) or i!=left+np.argmin(z[left:right+1]):
                continue
            width=(right-left)/fs
            if width>=.06 and sample-self.last_peak>round(.14*fs):
                self.last_width=width
                self.last_peak=sample
            if not LONG_PULSE_S<=width<=.60:
                continue
            if self.last_event is not None and sample-self.last_event<round(.5*fs):
                continue
            # V17 has already confirmed short peaks inside this interval.
            # Reject their shoulders and two lobes separated by substantial recovery.
            core=-z[left+1:right]
            depth=-z[i]
            # Accept a shallower broad trough only with a sustained deep
            # core and smooth recovery. Never infer eyelid closure time.
            if depth < 6 and (np.mean(core >= .50*depth)<.60 or
                              np.count_nonzero(core>=2.1)<round(.25*fs)):
                continue
            valley=np.minimum(np.maximum.accumulate(core),np.maximum.accumulate(core[::-1])[::-1])-core
            if (any(left+origin-.12*fs <= t <= right+origin+.12*fs or abs(t-sample)<=.35*fs
                    for t in self.short.recent_short)
                or np.max(valley)>(.25 if depth < 6 else .35)*depth
                or np.mean(core>=depth*.50)<.35
                or np.count_nonzero(core>=2.1)<round(.18*fs)
                or np.max(z[left-round(.2*fs):right+round(.2*fs)])>1.5*depth):
                self.rejected+=1
                continue
            self.confirmed_width=width
            self.last_event=sample
            self.count+=1
            self.visible.append((sample,self.count))
            found.append((sample,width,float(z[i])))
        self.checked_until=ready
        return found


def eye_replay(source, policy):
    times,raw,q,segments=read_blink_csv(source, segmented=True)
    short=LiveBlinkCounter(512,policy['live'])
    broad=BroadEyeCounter(short,policy['live'])
    events=[]
    edges=[0]+[i for i in range(1,len(raw))
        if segments[i]!=segments[i-1] or abs(times[i]-times[i-1]-1/512)>1e-7]+[len(raw)]
    for segment,(lo,hi) in enumerate(zip(edges,edges[1:]),1):
        for start in range(lo,hi,128):
            end=min(start+128,hi)
            snap=(raw[max(lo,end-1536):end],end,segment,max(q[start:end]))
            for counter,kind in [(short,'blink_candidate'),(broad,'long_eye_pulse')]:
                for i,width,score in counter.update(*snap):
                    events.append((i,width,score,kind,times[i],(end-1-i)/512,counter.peak_by_event.get(i,i)))
    return sorted(events)


def replay_eye_csv(source,output,policy):
    rows=eye_replay(source,policy)
    with Path(output).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['sample_index','width_s','signed_score','event_kind','time_s','confirmation_delay_s','peak_sample'])
        w.writerows(rows)


class ManualBlinkTrial:
    """A timed comparison on the EEG sample clock. No fitted offsets."""
    def __init__(self, fs, cursor, segment):
        self.fs = fs
        self.start = cursor + 3 * fs
        self.stop = self.start + 60 * fs
        self.segment = segment
        self.cursor = cursor
        self.manual = []
        self.auto = []
        self.reason = ""

    def mark(self, index):
        if self.start <= index < self.stop:
            self.manual.append(index)

    def step(self, cursor, segment, quality, events, trace_size):
        if (segment != self.segment or cursor < self.cursor
                or cursor - trace_size > self.cursor or not 0 <= quality <= 50):
            self.reason = "Mất tín hiệu hoặc ngắt đoạn"
            return True
        self.cursor = cursor
        self.auto.extend(i for i, _, _ in events if self.start <= i < self.stop)
        return cursor >= self.stop + self.fs

    def summary(self):
        # Ordered, maximum-cardinality matching with fixed ±200 ms tolerance.
        a = sorted(self.auto)
        h = sorted(self.manual)
        i = j = hits = 0
        while i < len(a) and j < len(h):
            if abs(a[i]-h[j]) <= .2*self.fs:
                hits += 1
                i += 1
                j += 1
            elif a[i] < h[j]:
                i += 1
            else:
                j += 1
        ok = not self.reason and self.cursor >= self.stop+self.fs and bool(h)
        return dict(valid=ok, manual=len(h), auto=len(a), hits=hits,
                    missed=len(h)-hits, extra=len(a)-hits,
                    recall=hits/len(h) if ok else None,
                    precision=hits/len(a) if ok and a else None)

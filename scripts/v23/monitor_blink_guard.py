"""Identify trains of short eye-like pulses in a three-second EEG window."""

from collections import deque

import numpy as np


class BlinkBurstGuard:
    """Flag regularly repeated, same-polarity pulses above the local noise."""

    def __init__(self, fs=512, minimum_peak=24., pair_peak=None):
        self.fs = fs
        radius = round(.22 * fs)
        time = np.arange(-radius, radius + 1) / fs
        narrow = np.exp(-.5 * (time / .045)**2)
        wide = np.exp(-.5 * (time / .105)**2)
        self.kernel = narrow / narrow.sum() - wide / wide.sum()
        self.margin = round(.12 * fs)
        self.min_gap = round(.28 * fs)
        self.max_gap = round(.88 * fs)
        self.gap_tolerance = round(.14 * fs)
        self.minimum_peak = minimum_peak
        self.pair_peak = pair_peak

    def evidence(self, samples):
        signal = np.asarray(samples, dtype=float)
        response = np.convolve(signal - np.median(signal), self.kernel, mode="same")
        noise = np.quantile(np.abs(response), .40)
        return response, max(self.minimum_peak, 3.5 * noise)

    def detects_burst(self, samples):
        response, threshold = self.evidence(samples)
        for polarity in (1, -1):
            pulse = polarity * response
            peaks = np.flatnonzero((pulse[1:-1] > pulse[:-2]) & (pulse[1:-1] >= pulse[2:])
                                   & (pulse[1:-1] >= threshold)) + 1
            peaks = peaks[(peaks >= self.margin) & (peaks < len(pulse) - self.margin)]
            selected = []
            for peak in peaks[np.argsort(pulse[peaks])[::-1]]:
                if all(abs(peak - earlier) >= self.min_gap for earlier in selected):
                    selected.append(peak)
            ordered = sorted(selected)
            if self.pair_peak is not None:
                for first, second in zip(ordered, ordered[1:]):
                    heights = pulse[[first, second]]
                    if (second - first <= self.max_gap and min(heights) >= self.pair_peak
                            and min(heights) >= .60 * max(heights)):
                        return True
            for first, middle, last in zip(ordered, ordered[1:], ordered[2:]):
                gap1, gap2 = middle - first, last - middle
                if max(gap1, gap2) > self.max_gap or abs(gap1 - gap2) > self.gap_tolerance:
                    continue
                heights = pulse[[first, middle, last]]
                if min(heights) >= .45 * max(heights):
                    return True
        return False


class SustainedEvidence:
    """Use only trailing valid EEG windows. Ocular widths are proxies, not eyelid durations."""

    def __init__(self, windows, min_theta, min_width):
        self.values = deque(maxlen=windows)
        self.min_theta = min_theta
        self.min_width = min_width
        self.clear()

    def clear(self):
        self.values.clear()
        self.theta_sum = self.width_sum = 0.0

    def update(self, theta, width):
        if len(self.values) == self.values.maxlen:
            old_theta, old_width = self.values[0]
            self.theta_sum -= old_theta
            self.width_sum -= old_width
        self.values.append((theta, width))
        self.theta_sum += theta
        self.width_sum += width
        n = self.values.maxlen
        return (len(self.values) == n and self.theta_sum >= n * self.min_theta
                and self.width_sum >= n * self.min_width)


class TrailingMean:
    """Average complete, contiguous feature windows without rescanning their history."""

    def __init__(self, count, dimension):
        self.rows = deque(maxlen=count)
        self.total = np.zeros(dimension)

    def clear(self):
        self.rows.clear()
        self.total.fill(0.)

    def update(self, *values):
        if len(self.rows) == self.rows.maxlen:
            self.total -= self.rows[0]
        row = np.asarray(values, dtype=float)
        self.total += row
        self.rows.append(row)
        if len(self.rows) == self.rows.maxlen:
            return self.total / self.rows.maxlen
        return None


class SpectralContext:
    """Causal spectral context for the alert policy. Adaptive rules are enabled only by the packaged configuration."""

    def __init__(self, *, check_windows, check_alpha, check_width, max_theta_beta,
                 discount, support_windows, support_alpha, support_width,
                 trend_windows, min_trend, adaptive=None):
        self.check = TrailingMean(check_windows, 6)
        self.support = TrailingMean(support_windows, 4)
        self.trend = TrailingMean(trend_windows, 2)
        self.check_alpha, self.check_width = check_alpha, check_width
        self.max_theta_beta, self.discount = max_theta_beta, discount
        self.support_alpha, self.support_width = support_alpha, support_width
        self.min_trend = min_trend
        self.adaptive = adaptive
        self.eye_trends = [(TrailingMean(rule["windows"], 4), rule)
                           for rule in (adaptive or {}).get("eye_trends", ())]
        self.recovery = (adaptive or {}).get("recovery")
        self.quick = (adaptive or {}).get("quick")
        self.steady = (adaptive or {}).get("steady")
        self.steady_average = TrailingMean(self.steady["windows"], 3) if self.steady else None
        self.steady_clean = 0
        self.quick_average = TrailingMean(self.quick["windows"], 3) if self.quick else None
        self.recovery_averages = [(TrailingMean(rule["windows"], 5), rule)
                                  for rule in (self.recovery or {}).get("rules", ())]
        self.slow_gate = (adaptive or {}).get("slow_gate")
        if self.slow_gate:
            self.short_band = TrailingMean(self.slow_gate["short_windows"], 3)
            self.long_band = TrailingMean(self.slow_gate["long_windows"], 2)
        self.long_rule = (adaptive or {}).get("long_support")
        self.long_history = TrailingMean(self.long_rule["windows"], 3) if self.long_rule else None
        self.fast_override = None
        self.slow_override = None
        self.short_confirmation = None
        self.recovery_ready = False

    def clear(self):
        if self.slow_gate:
            self.short_band.clear()
            self.long_band.clear()
        if self.steady_average is not None:
            self.steady_average.clear()
            self.steady_clean = 0
        if self.quick_average is not None:
            self.quick_average.clear()
        for avg, _ in self.recovery_averages:
            avg.clear()
        self.check.clear()
        self.support.clear()
        self.trend.clear()
        for average, _ in self.eye_trends:
            average.clear()
        if self.long_history is not None:
            self.long_history.clear()
        self.fast_override = None
        self.slow_override = None
        self.short_confirmation = None
        self.recovery_ready = False

    def adjust(self, features, risk, blocked, policy, slow_threshold):
        self.fast_override = None
        self.slow_override = None
        self.short_confirmation = None
        self.recovery_ready = False
        cfg = self.adaptive
        alpha = float(features["rel_alpha"])
        ratio = float(features["theta_beta"])
        width = float(features["blink_width_mean"])
        theta = float(features["rel_theta"]) if cfg else 0.
        delta = float(features["rel_delta"]) if cfg else 0.
        if not np.isfinite([alpha, ratio, width, theta, delta, risk]).all():
            self.clear()
            return risk
        width = 0.0 if blocked else min(max(width, 0.0), .15)
        # A shorter confirmation still requires a fresh sequence of high scores.
        if self.quick_average is not None:
            q = self.quick_average.update(delta, width, risk)
            if (not blocked and not policy.active and q is not None
                    and q[0] <= self.quick["max_delta"] and q[1] >= self.quick["min_width"]
                    and q[2] >= self.quick["min_risk"]):
                self.short_confirmation = self.quick["consecutive"]
        if self.steady_average is not None:
            rule = self.steady
            # Keep the fast branch unchanged. Every window of the shortened
            # slow confirmation must have cleared the blink hold.
            self.steady_clean = 0 if blocked else min(rule["consecutive"], self.steady_clean + 1)
            avg = self.steady_average.update(delta + theta, width, risk)
            if (self.short_confirmation is None and not policy.active and avg is not None
                    and self.steady_clean >= rule["consecutive"]
                    and avg[0] >= rule["min_slow_power"] and avg[1] <= rule["max_width"]
                    and avg[2] >= rule["min_risk"]):
                self.short_confirmation = rule["consecutive"]
        for average, rule in self.recovery_averages:
            values = average.update(delta, theta, alpha, width, risk)
            if values is None:
                continue
            de, th, al, wd, mu = values
            # Do not shorten the hold for delta-dominated ocular pulse trains.
            if (rule["min_delta"] <= de <= self.recovery.get("max_delta", 1.)
                    and th <= rule.get("max_theta", 1.)
                    and al <= rule.get("max_alpha", 1.) and wd <= self.recovery["max_width"]
                    and mu >= self.recovery["min_risk"]):
                self.recovery_ready = True
        recent = self.check.update(alpha, width, ratio, theta, risk, delta + theta)
        history = self.support.update(alpha, width, theta, ratio)
        trend = self.trend.update(risk, delta + theta)
        # Update every history even if another rule already fires. Bursts carry zero width.
        eye_fast = False
        for average, rule in self.eye_trends:
            pair = average.update(ratio, width, theta, risk)
            if (pair is not None and pair[0] >= rule["min_theta_beta"]
                    and pair[1] >= rule["min_width"]
                    and ("confirmation" not in rule
                         or pair[2] >= rule["confirmation"]["min_theta"]
                         or pair[3] >= rule["confirmation"]["min_risk"])):
                eye_fast = True
        long_mean = self.long_history.update(alpha, theta, width) if self.long_history else None
        if cfg and not blocked:
            slow_wave = (trend is not None and trend[0] >= cfg["min_risk"]
                         and trend[1] >= cfg["min_slow_power"])
            short = cfg.get("short_trend")
            low_alpha = (short and recent is not None and recent[0] <= short["max_alpha"]
                         and recent[4] >= short["min_risk"] and recent[5] >= short["min_slow_power"])
            if slow_wave or low_alpha or eye_fast:
                self.fast_override = cfg["fast_threshold"]
        # A stricter entry threshold applies only to new slow confirmations.
        # Keep the score, fast branch, and release hysteresis independent of this gate.
        gate = self.slow_gate
        if gate:
            short_band = self.short_band.update(delta, theta, risk)
            long_band = self.long_band.update(delta, theta)
            weak = (long_band is not None and long_band[0] >= gate["long_delta"]
                    and long_band[1] <= gate["long_theta"])
            mixed = (short_band is not None and short_band[0] >= gate["short_delta"]
                     and short_band[1] >= gate["short_theta"] and short_band[2] <= gate["max_risk"])
            if not blocked and not policy.active and (weak or mixed):
                self.slow_override = gate["threshold"]
        if risk >= policy.fast_threshold:
            return risk
        # Use the larger of the two discounts. Do not accumulate penalties.
        penalty = 0.
        if recent is not None:
            a, w, tb, th, _, _ = recent
            if a >= self.check_alpha and w >= self.check_width and tb < self.max_theta_beta:
                penalty = self.discount
            elif (cfg and not blocked and a >= cfg["min_alpha"] and th >= cfg["min_theta"]
                  and w >= cfg["min_width"]):
                risk = max(risk, slow_threshold)
        sustained = cfg.get("sustained_discount") if cfg else None
        if sustained and history is not None:
            a, w, _, tb = history
            if (a >= sustained["min_alpha"] and w >= sustained["min_width"]
                    and tb < sustained["max_theta_beta"]):
                penalty = max(penalty, sustained["discount"])
        risk = max(0., risk - penalty)
        if blocked:
            return risk
        if history is not None:
            a, w, th, _ = history
            width_limit = self.support_width
            if cfg and th <= cfg["max_theta"]:
                width_limit = cfg.get("history_width", cfg["min_width"])
            if a <= self.support_alpha and w >= width_limit:
                risk = max(risk, slow_threshold)
        if (long_mean is not None and long_mean[0] >= self.long_rule["min_alpha"]
                and long_mean[1] >= self.long_rule["min_theta"]
                and long_mean[2] >= self.long_rule["min_width"]):
            risk = max(risk, slow_threshold)
        if policy.active and trend is not None and trend[0] >= self.min_trend:
            risk = max(risk, policy.release_threshold)
        return risk


class ContextVote:
    """Additional evidence only within the support of the training distribution."""

    def __init__(self, columns, short, long, trees, bias, cut, steps, support):
        if not 1 < short <= long or steps < 2 or support["radius"] <= 0:
            raise ValueError("Invalid context vote parameters")
        self.columns = tuple(columns)
        self.short = short
        self.history = deque(maxlen=long)
        self.trees, self.bias, self.cut, self.steps = trees, bias, cut, steps
        self.mean = np.asarray(support["avg"])
        self.transform = np.asarray(support["transform"])
        self.centers = np.asarray(support["center"])
        self.radius2 = support["radius"] ** 2
        self.clear()

    def clear(self):
        self.history.clear()
        self.streak = 0

    def supports(self, point):
        projected = (point - self.mean) @ self.transform
        diff = self.centers - projected
        if np.min(np.einsum("ij,ij->i", diff, diff)) > self.radius2:
            return False
        score = self.bias
        for tree in self.trees:
            node = tree[0]
            while len(node) != 1:
                feature, threshold, left, right = node
                node = tree[left if point[feature] <= threshold else right]
            score += node[0]
        return score >= self.cut

    def update(self, features, risk, burst, blocked):
        row = np.asarray([features.get(k, np.nan) for k in self.columns] + [risk, float(burst)], dtype=float)
        if not np.isfinite(row).all():
            self.clear()
            return False
        self.history.append(np.log1p(np.maximum(row, 0.)))
        if blocked or len(self.history) < self.short:
            self.streak = 0
            return False
        history = np.asarray(self.history)
        recent = history[-self.short:]
        point = np.round(np.concatenate([recent.mean(0), recent.std(0),
                                         history.mean(0), history.std(0)]), 5)
        self.streak = min(self.steps, self.streak + 1) if self.supports(point) else 0
        return self.streak >= self.steps



class TemporalConfirmation:
    """Shared causal confirmation. Never keep an alarm active on invalid EEG."""

    def __init__(self, *, review=80, history=120, min_theta=.30, max_width=.015,
                 min_slow=.78, min_delta=.40, max_fast=.08, min_alpha=.20,
                 alpha_theta=.15, clean_steps=3, prior_steps=600, repeat_span=480,
                 repeat_min=40, max_gap=20, retry_steps=120, confirm=4, entry_review=None, joint=False, spectral_review=False,
                 quiet_eye=None):
        self.quiet_eye = quiet_eye
        self.spectral_review = spectral_review
        self.joint = joint
        self.entry_review = entry_review
        self.entry_mean = TrailingMean(entry_review["windows"], 4) if entry_review else None
        self.review = TrailingMean(review, 2)
        self.history = TrailingMean(history, 5)
        self.min_theta, self.max_width = min_theta, max_width
        self.min_slow, self.min_delta, self.max_fast = min_slow, min_delta, max_fast
        self.min_alpha, self.alpha_theta = min_alpha, alpha_theta
        self.clean_steps, self.prior_steps = clean_steps, prior_steps
        self.repeat_span, self.repeat_min = repeat_span, repeat_min
        self.max_gap, self.retry_steps, self.confirm = max_gap, retry_steps, confirm
        self.starts = deque(maxlen=2)
        self.clear()

    def _clear_eeg(self):
        if self.entry_mean is not None:
            self.entry_mean.clear()
        self.review.clear()
        self.history.clear()
        self.streak = self.clean = 0
        self.defer = False

    def clear(self):
        self._clear_eeg()
        self.starts.clear()
        self.age = self.active_steps = self.retry = self.gap = 0

    def missing(self):
        # Preserve only the fact that a prior alert was sustained or repeated.
        # Each new valid run must independently meet its own entry threshold.
        self._clear_eeg()
        if self.gap == 0:
            repeated = (len(self.starts) == 2 and self.age - self.starts[0] < self.repeat_span
                        and self.active_steps >= self.repeat_min)
            self.retry = self.retry_steps if repeated or self.active_steps >= self.prior_steps else 0
        self.age += 1
        self.active_steps = 0
        self.gap += 1
        if self.gap > self.max_gap:
            self.starts.clear()
            self.retry = 0

    def observe(self, alarm):
        self.age += 1
        if alarm and not self.active_steps:
            self.starts.append(self.age)
        self.active_steps = self.active_steps + 1 if alarm else 0

    def update(self, features, risk, blocked, threshold, context):
        delta, theta, alpha, beta, gamma, width = (
            float(features.get(k, np.nan)) for k in
            ("rel_delta", "rel_theta", "rel_alpha", "rel_beta", "rel_gamma", "blink_width_mean"))
        if not np.isfinite([delta, theta, alpha, beta, gamma, width, risk]).all():
            self.clear()
            return False
        self.gap = 0
        self.clean = 0 if blocked else self.clean + 1
        recent = self.review.update(theta, 0. if blocked else min(.15, max(0., width)))
        avg = self.history.update(delta, theta, alpha, beta + gamma, gamma)
        corroborated = (avg is not None and
                        ((avg[0] + avg[1] >= self.min_slow and avg[0] >= self.min_delta
                          and avg[3] <= self.max_fast)
                         or (avg[2] >= self.min_alpha and avg[1] >= self.alpha_theta)))
        if self.joint and avg is not None:
            corroborated |= ((avg[0] <= .22 and avg[2] >= .18 and avg[1] >= .15)
                             or (avg[0] + avg[1] >= (.75 if self.spectral_review else .77) and avg[4] <= .03
                                 and avg[0] >= .50 and avg[3] <= .085))
        # Only assess a complete trailing review on cleanly separated sessions.
        # A low ocular-width average is a feature proxy, not an eye-state label.
        quiet = (self.quiet_eye and avg is not None and recent is not None
                 and recent[1] < self.quiet_eye["width"])
        if quiet and avg[2] >= self.quiet_eye["alpha"] and avg[1] >= self.alpha_theta:
            corroborated = True
        self.streak = self.streak + 1 if corroborated and not blocked and risk >= threshold else 0
        promote = self.streak >= self.clean_steps
        self.defer = bool(not promote and recent is not None and
                          recent[0] >= self.min_theta and recent[1] < self.max_width)
        if (self.joint and not promote and avg is not None and recent is not None
                and recent[0] >= .35 and recent[1] < .025 and avg[0] < .30):
            self.defer = True
        if self.spectral_review and not promote and avg is not None:
            # Review only new, uncorroborated entries on contiguous valid EEG.
            self.defer |= ((avg[4] < .05 and avg[2] > .11)
                           or (avg[3] > .30 and avg[1] > .34))
        if quiet and not promote:
            self.defer |= avg[3] > self.quiet_eye["fast"] and avg[1] < self.quiet_eye["theta"]
        if self.entry_mean is not None:
            # Recheck ambiguous onsets using valid history only. The existing
            # alarm release policy and corroborated spectral votes take priority.
            history = self.entry_mean.update(delta, theta, alpha,
                                             0. if blocked else min(.15, max(0., width)))
            if history is not None and not promote:
                d, h, a, w = history
                cfg = self.entry_review
                isolated_theta = h >= cfg["theta"] and a < cfg["alpha"] and d < cfg["delta"]
                eye_dominant = (d + h < cfg["slow"] and w > cfg["width"]
                                and cfg["low"] <= a < cfg["high"])
                self.defer = self.defer or isolated_theta or eye_dominant
        if self.retry:
            if self.clean >= self.confirm:
                context.short_confirmation = min(context.short_confirmation or self.confirm, self.confirm)
            self.retry -= 1
        return promote



class BlinkAwareModel:
    """Defer new risk confirmation during a pulse train, preserving active alarms."""

    def __init__(self, model, detector, *, minimum_peak, pair_peak, hold_windows, fast_only=False,
                 sustained_evidence=(), spectral_context=None, context_vote=None, temporal=None):
        self.review_mean = TrailingMean(160,2)
        self.review_entry = False
        self.strong_run = 0
        self.model = model
        self.detector = detector
        threshold = detector.policy.fast_threshold if fast_only else model.threshold
        if threshold is None:
            raise ValueError("A fast-only blink guard requires a fast threshold")
        self.ceiling = threshold - .0001
        self.burst_guard = BlinkBurstGuard(detector.fs, minimum_peak, pair_peak)
        self.hold_windows = hold_windows
        self.evidence = [SustainedEvidence(**rule) for rule in sustained_evidence]
        self.temporal = TemporalConfirmation(**temporal) if temporal is not None else None
        self.vote = ContextVote(**context_vote) if context_vote else None
        self.context = SpectralContext(**spectral_context) if spectral_context else None
        self.clear_history()

    def clear_history(self, *, poor_signal=False):
        self.review_mean.clear()
        self.review_entry = False
        self.strong_run = 0
        if self.temporal is not None:
            if poor_signal:
                self.temporal.missing()
            else:
                self.temporal.clear()
        if self.vote is not None:
            self.vote.clear()
        if self.context is not None:
            self.context.clear()
        self.remaining = 0
        for rule in self.evidence:
            rule.clear()

    def __getattr__(self, name):
        return getattr(self.model, name)

    def predict_feature_dict(self, features):
        # Require corroboration for new weak onsets in persistent high-frequency ocular activity.
        avg = self.review_mean.update(features["rel_gamma"],features["blink_width_mean"])
        self.review_entry = avg is not None and avg[0] > .10 and avg[1] > .03
        risk = self.model.predict_feature_dict(features)
        burst = self.burst_guard.detects_burst(self.detector.samples)
        if burst:
            self.remaining = self.hold_windows + 1
        blocked = self.remaining > 0
        self.strong_run = self.strong_run+1 if not blocked and risk >= self.detector.policy.fast_threshold else 0
        raw_risk = risk
        promote = self.vote is not None and self.vote.update(features, risk, burst, blocked)
        if self.context is not None:
            risk = self.context.adjust(features, risk, blocked, self.detector.policy, self.model.threshold)
        if self.evidence:
            theta = float(features["rel_theta"])
            width = float(features["blink_width_mean"])
            if not np.isfinite(theta) or not np.isfinite(width):
                for rule in self.evidence:
                    rule.clear()
            else:
                # Burst windows contribute zero ocular evidence, even during an active alarm.
                width = 0.0 if blocked else min(max(width, 0.0), .15)
                supported = [rule.update(theta, width) for rule in self.evidence]
                if not blocked and any(supported):
                    # Support only the slow branch. Preserve the original fast score.
                    risk = max(risk, self.model.threshold)
        if self.temporal is not None:
            promote = self.temporal.update(features, raw_risk, blocked, self.model.threshold, self.context)
        if promote:
            self.context.fast_override = self.context.adaptive["fast_threshold"]
            risk = max(risk, self.context.fast_override)
        defer = blocked and not self.detector.policy.active
        # Keep the original pulse mask for all ocular features. Only the fast
        # branch may resume sooner, after clean windows and a high current score.
        if self.context is not None and self.context.recovery_ready:
            minimum_wait = self.context.recovery["hold_windows"]
            elapsed = self.hold_windows + 1 - self.remaining
            threshold = self.context.adaptive["fast_threshold"]
            if (not blocked or elapsed > minimum_wait) and risk >= threshold:
                self.context.fast_override = threshold
                defer = False
        self.remaining = max(0, self.remaining - 1)
        if defer:
            # Stay below even the rounded threshold recorded in CSV.
            return min(risk, self.ceiling)
        return risk


def install_blink_guard(detector, options):
    model = BlinkAwareModel(detector.model, detector, **options)
    if (model.vote is not None or model.temporal is not None) and not (model.context and model.context.adaptive):
        raise ValueError("Context vote requires adaptive thresholds")
    reset = detector.reset
    add_sample = detector.add_sample

    def reset_guard():
        reset()
        model.clear_history()

    def add_guarded_sample(*args, **kwargs):
        decision = add_sample(*args, **kwargs)
        if decision is not None and decision["state"] == "TIN_HIEU_KEM":
            model.clear_history(poor_signal=True)
        return decision

    if model.context is not None and model.context.adaptive:
        policy = detector.policy
        update = policy.update
        if not model.threshold < model.context.adaptive["fast_threshold"] < policy.fast_threshold:
            raise ValueError("Adaptive fast threshold must lie between the two thresholds")

        if model.context.slow_gate:
            gate_threshold = model.context.slow_gate["threshold"]
            if not model.threshold < gate_threshold <= model.context.adaptive["fast_threshold"]:
                raise ValueError("Slow gate must preserve the adaptive fast threshold")

        for rule in (model.context.quick, model.context.steady):
            if rule and not 2 <= rule["consecutive"] <= policy.consecutive:
                raise ValueError("Invalid short confirmation length")
        if model.context.recovery and not 0 <= model.context.recovery["hold_windows"] <= model.hold_windows:
            raise ValueError("Invalid recovery hold")

        def update_with_context(risk):
            # A temporary confirmation count is safe only when every preceding
            # window in that run met its own applicable entry threshold.
            slow = model.context.slow_override
            model.context.slow_override = None
            count = model.context.short_confirmation
            model.context.short_confirmation = None
            shorten = (count is not None and risk is not None
                       and risk >= (slow if slow is not None else policy.threshold)
                       and len(policy.recent_high) >= count - 1
                       and all(list(policy.recent_high)[1-count:]))
            if shorten:
                old_count = policy.consecutive
            previous = policy.fast_threshold
            if slow is not None:
                previous_slow = policy.threshold
            override = model.context.fast_override
            model.context.fast_override = None
            try:
                if override is not None and risk is not None:
                    policy.fast_threshold = override
                if slow is not None and risk is not None:
                    policy.threshold = slow
                if shorten:
                    policy.consecutive = count
                was_active = policy.active
                alarm = update(risk)
                if model.temporal is not None and risk is not None:
                    # Postpone only a new onset. Never silence an active warning.
                    if alarm and not was_active and (model.temporal.defer or
                            (model.review_entry and model.strong_run < 2)):
                        policy.active = False
                        alarm = False
                    model.temporal.observe(alarm)
                return alarm
            finally:
                if shorten:
                    policy.consecutive = old_count
                policy.fast_threshold = previous
                if slow is not None:
                    policy.threshold = previous_slow

        policy.update = update_with_context

    detector.model = model
    detector.reset = reset_guard
    detector.add_sample = add_guarded_sample

"""Presentation layer for the packaged N16 live monitor."""

import time
import tkinter as tk
from pathlib import Path
from tkinter import ttk

from n16_eeg.monitor_hud import MonitorHUD as BaseMonitorHUD


class MonitorHUD(BaseMonitorHUD):
    INK = "#152b39"
    MUTED = "#4b6372"
    PANEL = "#f2f6f8"
    STROKE = "#d9e4e9"
    TEAL = "#126658"
    WAVE = "#0d2331"
    FONT = "Segoe UI"

    def __init__(self, app):
        super().__init__(app)
        if "N16_BLINK_POLICY" in globals():
            self.reset_blinks()
        self.root.title("N16 EEG Monitor | V23 · Theo dõi chớp mắt")
        width = min(1180, self.root.winfo_screenwidth() - 80)
        height = min(785, self.root.winfo_screenheight() - 100)
        self.root.geometry(f"{width}x{height}")

    def _text(self, parent, text="", size=10, color=None, bg="white", bold=False, **options):
        font = (self.FONT, size, "bold") if bold else (self.FONT, size)
        return tk.Label(parent, text=text, font=font, fg=color or self.INK, bg=bg,
                        anchor="w", **options)

    def _action(self, parent, text, command, *, primary=False, state="normal"):
        style = "Primary.TButton" if primary else "Monitor.TButton"
        return ttk.Button(parent, text=text, command=command, style=style, state=state)

    def monitor_panel(self):
        app = self.app
        inner = tk.Frame(self.main, bg="white", padx=20, pady=18)
        inner.pack(fill="both", expand=True)

        banner = tk.Frame(inner, bg="#edf4f8", highlightthickness=1, highlightbackground=self.STROKE)
        banner.pack(fill="x")
        self.banner = banner
        self.stripe = tk.Frame(banner, bg="#497080", width=5)
        self.stripe.pack(side="left", fill="y")
        self.banner_body = tk.Frame(banner, bg="#edf4f8", padx=14, pady=11)
        self.banner_body.pack(side="left", fill="both", expand=True)
        self.mode = self._text(self.banner_body, "THEO DÕI TRỰC TIẾP", 9,
                               self.MUTED, "#edf4f8", True)
        self.mode.pack(fill="x")
        self.title = self._text(self.banner_body, "Chờ bắt đầu", 24, bg="#edf4f8", bold=True)
        self.title.pack(fill="x")
        self.detail = self._text(self.banner_body, "Chọn cổng NeuroSky và nhập mã người đo.",
                                 10, self.MUTED, "#edf4f8", justify="left")
        self.detail.pack(fill="x", pady=(3, 0))
        self.banner_body.bind("<Configure>",
                              lambda event: self.detail.configure(wraplength=max(180, event.width - 30)))

        strip = tk.Frame(inner, bg="white")
        strip.pack(fill="x", pady=(14, 14))
        self.metric_labels, self.metric_values = [], []
        for column in range(3):
            strip.columnconfigure(column, weight=1, uniform="readout")
            tile = tk.Frame(strip, bg=self.PANEL, padx=11, pady=9)
            tile.grid(row=0, column=column, sticky="nsew", padx=(0, 6) if column < 2 else 0)
            name = self._text(tile, size=9, color=self.MUTED, bg=self.PANEL)
            name.pack(fill="x")
            value = self._text(tile, "—", 15, bg=self.PANEL, bold=True)
            value.pack(fill="x", pady=(1, 0))
            self.metric_labels.append(name)
            self.metric_values.append(value)
        self.live_metrics("—", "00:00", "—")

        wave = tk.Frame(inner, bg=self.WAVE, padx=12, pady=10)
        wave.pack(fill="both", expand=True)
        self.scope_title = self._text(wave, "Dạng sóng EEG", 12, "#e6f2f4", self.WAVE, True)
        self.scope_title.pack(fill="x")
        self.scope_unit = self._text(wave, f"EEG gốc  ·  {self.fs:g} Hz  ·  count",
                                     9, "#b4cdd8", self.WAVE)
        self.scope_unit.pack(fill="x", pady=(2, 0))
        if "N16_BLINK_POLICY" in globals():
            self.blink_readout = self._text(wave, size=10, color="#ffcb70", bg=self.WAVE, bold=True)
            self.blink_readout.pack(fill="x", pady=(5, 0))
        self.plot = tk.Canvas(wave, bg=self.WAVE, width=1, height=220, highlightthickness=0)
        self.plot.pack(fill="both", expand=True, pady=(4, 0))
        self.plot.bind("<Configure>", lambda _event: self.draw_trace(), add="+")

        file_actions = tk.Frame(inner, bg="white")
        file_actions.pack(fill="x", pady=(13, 0))
        app.review_button = self._action(file_actions, "Xem lại phiên", app.open_review, state="disabled")
        app.review_button.pack(side="left")
        app.export_button = self._action(file_actions, "Xuất phiên ZIP…", app.export_session, state="disabled")
        app.export_button.pack(side="left", padx=(6, 0))
        self._action(file_actions, "Thư mục dữ liệu", app.open_logs).pack(side="left", padx=(6, 0))
        if "N16_BLINK_POLICY" in globals():
            self.trial_button = self._action(file_actions, "Kiểm tra 60 giây", self.start_trial, state="disabled")
            self.trial_button.pack(side="left", padx=(6,0))
            marks = tk.Frame(inner, bg="white")
            marks.pack(fill="x", pady=(5,0))
            self.manual_blink_button = self._action(marks, "Mốc chớp", self.record_manual_blink)
            self.manual_blink_button.pack(side="left", padx=(6, 0))
            self.slow_button = self._action(marks, "Mốc chớp chậm",
                                            lambda: self.record_manual_blink(True), state="disabled")
            self.hold_button = ttk.Button(marks, text="Giữ khi nhắm (tay)", state="disabled")
            self.hold_button.bind("<ButtonPress-1>", self.start_eye_mark)
            self.hold_button.bind("<ButtonRelease-1>", self.end_eye_mark)

    def reset_blinks(self, csv=False):
        self.trial = None
        self.trial_button.configure(state="disabled")
        self.manual_blinks = self.manual_slow = 0
        self.hold_start = None
        self.hold_button.configure(text="Giữ khi nhắm (tay)", state="disabled")
        self.eye_width = None
        self.eye_log_failed = False
        self.eye_poor = False
        self.slow_button.configure(text="Mốc chớp chậm", state="disabled")
        self.manual_blink_button.configure(text="Mốc chớp", state="disabled")
        self.blink_counter = LiveBlinkCounter(self.fs, N16_BLINK_POLICY.get("live", N16_BLINK_POLICY))
        self.eye_pulse_counter = BroadEyeCounter(self.blink_counter, N16_BLINK_POLICY["live"])
        if csv:
            self.blink_readout.configure(text="")
        else:
            self.update_blink_readout()

    def start_trial(self):
        from tkinter import messagebox
        if self.trial or not self.app.running or not self.app.live_mode or self.eye_poor:
            return
        if not messagebox.askokcancel("Đối chiếu chớp mắt",
            "Nhờ một người quan sát và bấm Mốc chớp cho từng lần chớp thấy được. "
            "Không tự bấm theo bộ đếm. Sau 3 giây chuẩn bị, đếm liên tục trong 60 giây. "
            "Không bấm mốc chậm trong bài thử. Đợi kết quả trước khi dừng đo.", parent=self.root):
            return
        if not self.app.running or self.eye_poor or self.app.stop_event.is_set():
            return
        c = self.blink_counter
        self.trial = ManualBlinkTrial(int(self.fs), c.end+len(c.pending), c.segment)
        self.trial_button.configure(state="disabled")
        self.update_blink_readout()
        self.draw_trace()

    def finish_trial(self, reason=""):
        trial = self.trial
        if not trial:
            return
        self.trial = None
        if reason:
            trial.reason = reason
        result = trial.summary()
        if not result["valid"]:
            result["recall"] = result["precision"] = None
        why = trial.reason or ("" if result["valid"] else "Không có mốc tay")
        self.write_eye_rows("kiem_tra_60s.csv",
            ("segment","start_sample","stop_exclusive","fs","tolerance_ms",*result.keys(),"note"),
            [(trial.segment,trial.start,trial.stop,trial.fs,200,*result.values(),why)])
        self.update_blink_readout()
        self.root.after_idle(self.show_trial_result, result, why, self.eye_log_failed)

    def show_trial_result(self, result, why, failed):
        from tkinter import messagebox
        if not result["valid"]:
            text = "Chưa thể chấm lượt này. " + why
        else:
            rate = result["recall"]
            precision = result["precision"]
            prec = "—" if precision is None else f"{precision:.1%}"
            text = (f"Khớp {result['hits']}/{result['manual']} mốc tay trong ±200 ms. "
                    f"Phát hiện {rate:.1%}, precision {prec}. "
                    f"Bỏ sót {result['missed']}, dư {result['extra']}. "
                    + ("Đạt 90% trong lượt này." if rate >= .9 else "Dưới 90% trong lượt này.")
                    + " Một lượt chưa xác nhận độ chính xác chung.")
        text += " Không lưu được tệp." if failed else " Xem kiem_tra_60s.csv trong thư mục phiên."
        messagebox.showinfo("Kết quả đếm tay", text, parent=self.root)

    def update_blink_readout(self):
        if self.trial:
            t = self.trial
            if t.cursor < t.start:
                msg = f"Chuẩn bị  ·  {int(np.ceil((t.start-t.cursor)/t.fs))} giây"
            elif t.cursor < t.stop:
                msg = f"Bấm Mốc chớp mỗi lần quan sát được  ·  Còn {int(np.ceil((t.stop-t.cursor)/t.fs))} giây"
            else:
                msg = "Đã hết giờ  ·  Đang chờ xác nhận lần chớp cuối"
            self.blink_readout.configure(text=msg)
            return
        last = ""
        if self.eye_poor:
            last = "  ·  Kiểm tra tiếp xúc điện cực"
        if self.eye_log_failed:
            last = "  ·  Không lưu được mốc"
        self.blink_readout.configure(text=f"Chớp mắt  {self.blink_counter.count}{last}")

    def start_eye_mark(self, event):
        if self.app.running and self.app.live_mode and self.hold_button.instate(["!disabled"]):
            c = self.blink_counter
            self.hold_start = (time.monotonic_ns(), time.time_ns()//1000000,
                               c.end+len(c.pending)-1, c.segment)
            self.hold_button.configure(text="Thả khi mở mắt")
            self.show_hold_timer(self.hold_start)

    def show_hold_timer(self, token):
        if self.hold_start is token and self.app.running:
            elapsed = (time.monotonic_ns()-token[0])/1e9
            self.hold_button.configure(text=f"Nhắm (tay) {elapsed:.1f} s · Thả khi mở")
            self.root.after(100, lambda: self.show_hold_timer(token))

    def end_eye_mark(self, event):
        start, self.hold_start = self.hold_start, None
        if start is None:
            return
        clock, stamp, sample, segment = start
        c = self.blink_counter
        self.hold_button.configure(text="Giữ khi nhắm (tay)")
        if self.app.running and segment == c.segment and not self.eye_poor:
            elapsed = round((time.monotonic_ns()-clock)/1000000)
            self.hold_button.configure(text=f"Giữ khi nhắm · {elapsed/1000:.2f} s (tay)")
            self.write_eye_rows("nham_mat_thu_cong.csv",
                ("timestamp_ms", "start_sample", "end_sample", "raw_segment", "held_ms"),
                [(stamp,sample,c.end+len(c.pending)-1,segment,elapsed)])

    def write_eye_rows(self, filename, header, rows):
        if not self.app.current_folder:
            return
        try:
            with (self.app.current_folder / filename).open("a", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                if stream.tell() == 0:
                    writer.writerow(header)
                writer.writerows(rows)
        except OSError:
            self.eye_log_failed = True
            self.update_blink_readout()

    def record_manual_blink(self, slow=False):
        from tkinter import messagebox

        counter = self.blink_counter
        if not self.app.running or not self.app.live_mode or counter.end + len(counter.pending) == 0 or self.app.stop_event.is_set():
            return
        output = self.app.current_folder / ("chop_cham_thu_cong.csv" if slow else "chop_mat_thu_cong.csv")
        try:
            with output.open("a", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                if stream.tell() == 0:
                    writer.writerow(("timestamp_ms", "latest_sample_index", "raw_segment"))
                writer.writerow((time.time_ns() // 1_000_000, counter.end + len(counter.pending) - 1, counter.segment))
        except OSError as error:
            messagebox.showerror("Mốc chớp tay", str(error), parent=self.root)
            return
        if slow:
            self.manual_slow += 1
            self.slow_button.configure(text=f"Mốc chớp chậm ({self.manual_slow})")
            return
        if self.trial:
            self.trial.mark(counter.end + len(counter.pending) - 1)
        self.manual_blinks += 1
        self.manual_blink_button.configure(text=f"Mốc chớp ({self.manual_blinks})")

    def reset_plot(self, csv=False):
        if hasattr(self, "blink_counter"):
            self.reset_blinks(csv)
        super().reset_plot(csv)

    def draw_trace(self):
        super().draw_trace()
        if not hasattr(self, "blink_counter") or getattr(self,"trial",None) or self.mode["text"] == "KIỂM TRA CSV":
            return
        width, height = self.plot.winfo_width(), self.plot.winfo_height()
        if width <= 56 or height <= 34 or len(self.values) < 2:
            return
        # Match the viewport and sample spacing of the base EEG trace.
        for counter, color, tag in ((self.blink_counter, "#ffcb70", "blink_marker"),):
            end = counter.end + len(counter.pending)
            start = end - len(self.values)
            for index, number in counter.visible:
                if start <= index < end:
                    x = 48 + (index - start) * (width - 56) / (len(self.values) - 1)
                    self.plot.create_line(x, 10, x, height - 24, fill=color, dash=(3, 3), tags=tag)
                    label = str(number)
                    self.plot.create_text(x, 13, anchor="n", text=label, fill=color,
                                          font=(self.FONT, 9, "bold"), tags=tag)

    def control_panel(self):
        app = self.app
        rail = tk.Frame(self.rail, bg="white", padx=16, pady=16)
        rail.pack(fill="x")
        self._text(rail, "Phiên đo", 15, bold=True).pack(fill="x")
        self._text(rail, "Cổng NeuroSky", 9, self.MUTED).pack(fill="x", pady=(12, 3))
        ports = tk.Frame(rail, bg="white")
        ports.pack(fill="x")
        app.ports = ttk.Combobox(ports, textvariable=app.port, width=10)
        app.ports.pack(side="left", fill="x", expand=True)
        app.refresh_button = self._action(ports, "Quét", app.refresh_ports)
        app.refresh_button.pack(side="left", padx=(5, 0))
        self.port_hint = self._text(rail, size=9, color=self.MUTED, wraplength=215, justify="left")
        self.port_hint.pack(fill="x", pady=(3, 0))

        self._text(rail, "Mã người đo", 9, self.MUTED).pack(fill="x", pady=(10, 3))
        app.subject_entry = ttk.Entry(rail, textvariable=app.subject, width=13)
        app.subject_entry.pack(fill="x")

        connection = tk.Frame(rail, bg="white")
        connection.pack(fill="x", pady=(13, 0))
        app.start_button = self._action(connection, "Bắt đầu đo", app.start, primary=True)
        app.start_button.pack(side="left", fill="x", expand=True)
        app.stop_button = self._action(connection, "Dừng", app.stop, state="disabled")
        app.stop_button.pack(side="left", padx=(5, 0))
        audio = tk.Frame(rail, bg="white")
        audio.pack(fill="x", pady=(7, 0))
        app.sound_button = ttk.Checkbutton(audio, text="Âm cảnh báo", variable=app.sound,
                                          command=app.update_sound)
        app.sound_button.pack(side="left")
        self._action(audio, "Thử loa", app.test_sound).pack(side="right")

        ttk.Separator(rail).pack(fill="x", pady=(14, 12))
        self._text(rail, "Nhật ký KSS", 15, bold=True).pack(fill="x")
        row = tk.Frame(rail, bg="white")
        row.pack(fill="x", pady=(7, 12))
        app.kss_entry = ttk.Combobox(row, textvariable=app.kss, values=list(range(1, 10)),
                                    width=5, state="readonly")
        app.kss_entry.pack(side="left")
        app.kss_button = self._action(row, "Ghi KSS", lambda: app.mark("KSS"), state="disabled")
        app.kss_button.pack(side="left", padx=(6, 0))
        help_text = self._text(rail, size=9, color=self.MUTED, textvariable=app.kss_hint,
                               wraplength=215, justify="left")
        help_text.pack(fill="x", pady=(0, 10))
        app.feedback_button = self._action(rail, "Đánh dấu đang tỉnh",
                                           lambda: app.mark("SELF_REPORT_AWAKE"), state="disabled")
        app.feedback_button.pack(fill="x")
        app.drowsy_button = self._action(rail, "Đánh dấu buồn ngủ",
                                         lambda: app.mark("SELF_REPORT_DROWSY"), state="disabled")
        app.drowsy_button.pack(fill="x", pady=(5, 0))
        if "N16_BLINK_POLICY" in globals():
            ttk.Separator(rail).pack(fill="x", pady=(14, 10))
            self.blink_button = self._action(rail, "Đếm chớp mắt từ CSV…", self._count_file)
            self.blink_button.pack(fill="x")

    def _count_file(self):
        from queue import Empty, Queue
        from threading import Thread
        from tkinter import filedialog, messagebox

        if self.app.running:
            messagebox.showinfo("Đếm chớp mắt", "Hãy dừng phiên đo trước khi mở CSV.", parent=self.root)
            return
        source = filedialog.askopenfilename(parent=self.root, filetypes=[("EEG CSV", "*.csv")])
        if not source:
            return
        output = filedialog.asksaveasfilename(parent=self.root, defaultextension=".csv",
                                             initialfile=Path(source).stem + "_chop_mat.csv")
        if not output:
            return
        pending = Queue()
        self.blink_button.configure(text="Đang xử lý…", state="disabled")

        def work():
            try:
                events = [row for row in eye_replay(source, N16_BLINK_POLICY)
                          if row[3] == "blink_candidate"]
                with open(output, "x", encoding="utf-8-sig", newline="") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(("sample_index", "time_s"))
                    writer.writerows((row[0], row[4]) for row in events)
                count = len(events)
            except (OSError, ValueError, KeyError) as error:
                pending.put((False, str(error)))
            else:
                pending.put((True, f"Đếm được {count} lần chớp mắt.\nĐã lưu tại {output}"))

        def poll():
            try:
                ok, message = pending.get_nowait()
            except Empty:
                self.root.after(100, poll)
                return
            self.blink_button.configure(text="Đếm chớp mắt từ CSV…", state="normal")
            notification = messagebox.showinfo if ok else messagebox.showerror
            notification("Đếm chớp mắt", message, parent=self.root)

        Thread(target=work, daemon=True).start()
        self.root.after(100, poll)

    def status(self, title, detail="", color=INK):
        tone = color.casefold()
        if tone in {"#b01828", "#a92c39"}:
            background = "#fcecee"
        elif tone in {"#85520a", "#8c5000"}:
            background = "#fff3df"
        elif tone == "#146747":
            background = "#eaf6ee"
        else:
            background = "#edf4f8"
        self.banner.configure(bg=background)
        self.banner_body.configure(bg=background)
        self.mode.configure(bg=background)
        self.title.configure(text=title, fg=color, bg=background)
        self.detail.configure(text=detail, bg=background)
        self.stripe.configure(bg=color)

    def live_metrics(self, risk="—", elapsed="00:00", contact="—"):
        self.metrics(("Điểm nguy cơ", "Thời gian đo", "Tiếp xúc"), (risk, elapsed, contact))
        shade = {
            "Tốt": self.TEAL,
            "Có nhiễu": "#85520a",
            "Kém": "#a92c39",
            "Chưa tiếp xúc": "#a92c39",
        }.get(contact, self.INK)
        self.metric_values[2].configure(fg=shade)

    def metrics(self, names, values):
        for index, (name, value) in enumerate(zip(names, values)):
            self.metric_labels[index].configure(text=name)
            self.metric_values[index].configure(text=value, fg=self.INK)


if "N16_BLINK_POLICY" in globals():
    _show_original_telemetry = LiveWindow.show_telemetry
    _original_set_running = LiveWindow.set_running
    _original_export_session = LiveWindow.export_session

    def _show_blink_telemetry(self, data):
        if self.live_mode:
            snapshot = (data["trace"], data["samples"], data["segment"], data["poor_signal"])
            blink = self.hud.blink_counter.update(*snapshot)
            pulse = self.hud.eye_pulse_counter.update(*snapshot)
            poor = not 0 <= data["poor_signal"] <= 50
            refresh = poor != self.hud.eye_poor
            self.hud.eye_poor = poor
            if blink or pulse:
                events = sorted((i, kind, round(w*1000), round(float(z), 3), data["segment"], data["samples"]-1,
                                 self.hud.blink_counter.peak_by_event.get(i,i) if kind=="blink" else i)
                                for kind, group in (("blink", blink),("wide",pulse)) for i,w,z in group)
                self.hud.eye_width = events[-1][2]
                self.hud.write_eye_rows("xung_mat_tu_dong.csv",
                    ("event_sample", "kind", "width_ms", "score", "segment", "confirmed_sample", "peak_sample"), events)
            if self.hud.trial:
                if self.hud.trial.step(data["samples"], data["segment"], data["poor_signal"],
                                       blink, len(data["trace"])):
                    self.hud.finish_trial()
                refresh = True
            if blink or pulse or refresh:
                self.hud.update_blink_readout()
            if self.running and data["trace"] and 0 <= data["poor_signal"] <= 50:
                t = self.hud.trial
                self.hud.trial_button.configure(state="disabled" if t else "normal")
                self.hud.hold_button.configure(state="disabled" if t else "normal")
                self.hud.slow_button.configure(state="disabled" if t else "normal")
                self.hud.manual_blink_button.configure(state="normal" if not t or t.start < t.cursor <= t.stop else "disabled")
            else:
                self.hud.trial_button.configure(state="disabled")
                self.hud.hold_start = None
                self.hud.hold_button.configure(state="disabled", text="Giữ khi nhắm (tay)")
                self.hud.slow_button.configure(state="disabled")
                self.hud.manual_blink_button.configure(state="disabled")
        _show_original_telemetry(self, data)

    def _set_running_with_blink_marks(self, running):
        if not running and getattr(self.hud, "trial", None):
            self.hud.finish_trial("Dừng trước khi bài kiểm tra hoàn tất")
        _original_set_running(self, running)
        if not running:
            self.hud.trial_button.configure(state="disabled")
            self.hud.hold_start = None
            self.hud.hold_button.configure(state="disabled", text="Giữ khi nhắm (tay)")
            self.hud.slow_button.configure(state="disabled")
            self.hud.manual_blink_button.configure(state="disabled")

    def _export_with_blink_marks(self):
        if self.current_folder is not None:
            for name in ("chop_mat_thu_cong.csv","chop_cham_thu_cong.csv","nham_mat_thu_cong.csv","xung_mat_tu_dong.csv","kiem_tra_60s.csv"):
                manual = self.current_folder / name
                if manual.is_file() and manual not in self.session_files:
                    self.session_files.append(manual)
        _original_export_session(self)

    LiveWindow.show_telemetry = _show_blink_telemetry
    LiveWindow.set_running = _set_running_with_blink_marks
    LiveWindow.export_session = _export_with_blink_marks

#!/usr/bin/env python3
"""Windows-friendly 64-channel viewer for the 8x TMUX6208 + AD7606 FPGA DAQ."""

import csv
import math
import queue
import struct
import threading
import time
import tkinter as tk
from collections import deque
from tkinter import filedialog, messagebox, ttk

try:
    import serial
    from serial.tools import list_ports
except ImportError:
    serial = None
    list_ports = None


APP_VERSION = "v3.1-8mux-64ch-deltav-9trace"
HEADER = b"\xA5\x5A"
TAIL = b"\x00\x00\x80\x7F"
CHANNELS = 64
ROWS = 8
COLS = 8
PACKET_LENGTH = 136
DEFAULT_BAUD = 1_000_000
DEFAULT_FPS = 40.0
TRACE_LENGTH = 400
MAX_MULTI_TRACES = 9
TRACE_COLORS = (
    "#38bdf8", "#f97316", "#22c55e", "#e879f9",
    "#facc15", "#a78bfa", "#fb7185", "#2dd4bf", "#94a3b8",
)
FILTER_OPTIONS = (
    "Moving average 3 frames",
    "Moving average 5 frames",
    "Moving average 9 frames",
    "Median 3 frames",
    "Median 5 frames",
    "Median(3) + Moving average(5)",
)
FILTER_HISTORY_LENGTH = 9


def display_to_source_index(display_index, transposed=False):
    """Map a displayed 8x8 cell to the original Pad1..Pad64 stream index."""
    if not transposed:
        return display_index
    display_row = display_index // COLS
    display_col = display_index % COLS
    return display_col * COLS + display_row


def median_value(values):
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return float(ordered[middle])
    return (ordered[middle - 1] + ordered[middle]) / 2.0


def filter_raw_frames(frames, filter_name):
    """Return one filtered 64-channel frame from recent raw ADC frames."""
    if not frames:
        return [0.0] * CHANNELS
    channel_count = len(frames[-1])

    if filter_name.startswith("Moving average"):
        window_size = int(filter_name.split()[-2])
        window = frames[-window_size:]
        return [
            sum(frame[channel] for frame in window) / float(len(window))
            for channel in range(channel_count)
        ]

    if filter_name.startswith("Median "):
        window_size = int(filter_name.split()[-2])
        window = frames[-window_size:]
        return [
            median_value([frame[channel] for frame in window])
            for channel in range(channel_count)
        ]

    if filter_name == "Median(3) + Moving average(5)":
        median_frames = []
        first_index = max(0, len(frames) - 5)
        for frame_index in range(first_index, len(frames)):
            median_window = frames[max(0, frame_index - 2):frame_index + 1]
            median_frames.append([
                median_value([frame[channel] for frame in median_window])
                for channel in range(channel_count)
            ])
        return [
            sum(frame[channel] for frame in median_frames) / float(len(median_frames))
            for channel in range(channel_count)
        ]

    return [float(value) for value in frames[-1]]


class FrameParser:
    """Recover fixed-length FPGA frames from an arbitrary serial byte stream."""

    def __init__(self):
        self.buffer = bytearray()
        self.valid_packets = 0
        self.bad_packets = 0

    def feed(self, data):
        self.buffer.extend(data)
        output = []

        while len(self.buffer) >= 2:
            header_pos = self.buffer.find(HEADER)
            if header_pos < 0:
                # Preserve a possible first header byte at the end.
                if self.buffer[-1:] == HEADER[:1]:
                    del self.buffer[:-1]
                else:
                    self.buffer.clear()
                break

            if header_pos:
                del self.buffer[:header_pos]

            if len(self.buffer) < PACKET_LENGTH:
                break

            packet = self.buffer[:PACKET_LENGTH]
            if packet[132:136] != TAIL:
                del self.buffer[0]
                self.bad_packets += 1
                continue

            frame_id = struct.unpack_from("<H", packet, 2)[0]
            values = struct.unpack_from("<64h", packet, 4)
            output.append((frame_id, values))
            self.valid_packets += 1
            del self.buffer[:PACKET_LENGTH]

        return output


class SerialWorker(threading.Thread):
    def __init__(self, port, baud, output_queue):
        super().__init__(daemon=True)
        self.port = port
        self.baud = baud
        self.output_queue = output_queue
        self.stop_event = threading.Event()
        self.parser = FrameParser()
        self.serial_port = None

    def run(self):
        try:
            self.serial_port = serial.Serial(
                port=self.port,
                baudrate=self.baud,
                bytesize=serial.EIGHTBITS,
                parity=serial.PARITY_NONE,
                stopbits=serial.STOPBITS_ONE,
                timeout=0.05,
            )
            self.output_queue.put(("status", "Connected: {} @ {} baud".format(self.port, self.baud)))

            while not self.stop_event.is_set():
                data = self.serial_port.read(4096)
                if not data:
                    continue
                for frame in self.parser.feed(data):
                    self.output_queue.put(("frame", frame))
        except Exception as exc:
            self.output_queue.put(("error", "Serial error: {}".format(exc)))
        finally:
            if self.serial_port is not None:
                try:
                    self.serial_port.close()
                except Exception:
                    pass
            self.output_queue.put(("status", "Serial port disconnected"))

    def stop(self):
        self.stop_event.set()


class SimulationWorker(threading.Thread):
    def __init__(self, output_queue, fps=DEFAULT_FPS):
        super().__init__(daemon=True)
        self.output_queue = output_queue
        self.fps = fps
        self.stop_event = threading.Event()
        self.frame_id = 0

    def run(self):
        next_time = time.perf_counter()
        self.output_queue.put(("status", "Simulated data running"))
        while not self.stop_event.is_set():
            now = time.perf_counter()
            center_row = 3.5 + 2.0 * math.sin(now * 0.75)
            center_col = 3.5 + 2.2 * math.cos(now * 0.63)
            values = []
            for row in range(ROWS):
                for col in range(COLS):
                    distance = (row - center_row) ** 2 + (col - center_col) ** 2
                    signal = 22000.0 * math.exp(-distance / 2.8)
                    ripple = 180.0 * math.sin(now * 4.0 + row * 0.7 + col * 0.4)
                    values.append(int(max(-32768, min(32767, signal + ripple))))

            self.output_queue.put(("frame", (self.frame_id, tuple(values))))
            self.frame_id = (self.frame_id + 1) & 0xFFFF
            next_time += 1.0 / self.fps
            delay = next_time - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            elif delay < -0.5:
                next_time = time.perf_counter()

    def stop(self):
        self.stop_event.set()


class ViewerApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("8x8 Tactile Array Viewer {}".format(APP_VERSION))
        self.geometry("1260x920")
        self.minsize(1020, 780)

        self.event_queue = queue.Queue()
        self.worker = None
        self.latest_raw = [0] * CHANNELS
        self.raw_history = deque(maxlen=FILTER_HISTORY_LENGTH)
        self.baseline = [0] * CHANNELS
        self.latest_frame_id = None
        self.last_frame_id = None
        self.frame_count = 0
        self.last_rate_frame_count = 0
        self.dropped_frames = 0
        self.bad_packets = 0
        self.last_rate_time = time.perf_counter()
        self.selected_channel = 0
        self.trace = deque(maxlen=TRACE_LENGTH)
        self.multi_selected_channels = []
        self.multi_traces = {}
        self.multi_window = None
        self.multi_canvas = None
        self.multi_record_file = None
        self.multi_record_writer = None
        self.multi_record_start = None
        self.multi_record_rows = 0
        self.multi_record_channels = []
        self.delta_window = None
        self.delta_canvas = None
        self.delta_cell_rects = []
        self.delta_cell_texts = []
        self.delta_reference_voltage = None
        self.delta_reference_frame_id = None
        self.delta_record_file = None
        self.delta_record_writer = None
        self.delta_record_start = None
        self.delta_record_rows = 0
        self.delta_multi_selected_channels = []
        self.delta_multi_traces = {}
        self.delta_multi_window = None
        self.delta_multi_canvas = None
        self.delta_multi_record_file = None
        self.delta_multi_record_writer = None
        self.delta_multi_record_start = None
        self.delta_multi_record_rows = 0
        self.delta_multi_record_channels = []
        self.delta_heatmap_bounds = None
        self.record_file = None
        self.record_writer = None
        self.record_start = None
        self.record_rows = 0

        self.port_var = tk.StringVar(value="")
        self.baud_var = tk.StringVar(value=str(DEFAULT_BAUD))
        self.status_var = tk.StringVar(value="Waiting for connection")
        self.frame_var = tk.StringVar(value="Frame ID: --")
        self.fps_var = tk.StringVar(value="Measured frame rate: 0.0 fps")
        self.drop_var = tk.StringVar(value="Dropped frames: 0    Invalid packets: 0")
        self.stats_var = tk.StringVar(value="Min 0    Max 0    Mean 0")
        self.selected_var = tk.StringVar(value="Pad01: 0")
        self.record_var = tk.StringVar(value="Not recording")
        self.baseline_enabled = tk.BooleanVar(value=False)
        self.invert_enabled = tk.BooleanVar(value=False)
        self.transpose_enabled = tk.BooleanVar(value=False)
        self.transpose_text = tk.StringVar(value="Transpose: off")
        self.multi_curve_enabled = tk.BooleanVar(value=False)
        self.multi_curve_text = tk.StringVar(value="Multi-channel traces (0/9)")
        self.multi_record_var = tk.StringVar(value="Multi-channel: not recording")
        self.delta_enabled = tk.BooleanVar(value=False)
        self.delta_record_var = tk.StringVar(value="ΔV: not recording")
        self.delta_stats_var = tk.StringVar(value="ΔV min 0 V    max 0 V")
        self.delta_multi_enabled = tk.BooleanVar(value=False)
        self.delta_multi_text = tk.StringVar(value="ΔV multi-channel traces (0/9)")
        self.delta_multi_record_var = tk.StringVar(value="ΔV multi-channel: not recording")
        self.voltage_enabled = tk.BooleanVar(value=False)
        self.filter_enabled = tk.BooleanVar(value=False)
        self.filter_var = tk.StringVar(value="Moving average 5 frames")
        self.auto_scale_enabled = tk.BooleanVar(value=True)
        self.unit_var = tk.StringVar(value="ADC code")
        self.range_var = tk.StringVar(value="±5 V")
        self.manual_min_var = tk.StringVar(value="-32768")
        self.manual_max_var = tk.StringVar(value="32767")

        self.cell_rects = []
        self.cell_texts = []
        self.heatmap_bounds = None

        self._build_ui()
        self.refresh_ports()
        self.protocol("WM_DELETE_WINDOW", self.close_app)
        self.after(5, self.process_events)
        self.after(40, self.redraw)
        self.after(500, self.update_rate)

    def _build_ui(self):
        toolbar = ttk.Frame(self, padding=(10, 10, 10, 6))
        toolbar.pack(fill=tk.X)

        ttk.Label(toolbar, text="Serial port").pack(side=tk.LEFT)
        self.port_combo = ttk.Combobox(toolbar, textvariable=self.port_var, width=14, state="normal")
        self.port_combo.pack(side=tk.LEFT, padx=(5, 5))
        ttk.Button(toolbar, text="Refresh", command=self.refresh_ports).pack(side=tk.LEFT)
        ttk.Label(toolbar, text="Baud rate").pack(side=tk.LEFT, padx=(14, 0))
        ttk.Entry(toolbar, textvariable=self.baud_var, width=10).pack(side=tk.LEFT, padx=(5, 5))
        ttk.Button(toolbar, text="Connect", command=self.connect_serial).pack(side=tk.LEFT)
        ttk.Button(toolbar, text="Disconnect", command=self.disconnect).pack(side=tk.LEFT, padx=(5, 0))
        ttk.Button(toolbar, text="Simulated data", command=self.start_simulation).pack(side=tk.LEFT, padx=(16, 0))
        ttk.Label(toolbar, textvariable=self.status_var).pack(side=tk.RIGHT)

        main = ttk.Frame(self, padding=(10, 4, 10, 4))
        main.pack(fill=tk.BOTH, expand=True)
        main.rowconfigure(0, weight=3)
        main.rowconfigure(1, weight=1)
        main.columnconfigure(0, weight=1)

        upper = ttk.Frame(main)
        upper.grid(row=0, column=0, sticky="nsew")
        upper.rowconfigure(0, weight=1)
        upper.columnconfigure(0, weight=1)

        self.heatmap = tk.Canvas(upper, background="#0b1220", highlightthickness=0)
        self.heatmap.grid(row=0, column=0, sticky="nsew")
        self.heatmap.bind("<Configure>", self.create_heatmap)
        self.heatmap.bind("<Button-1>", self.select_cell)

        side = ttk.Frame(upper, padding=(12, 4))
        side.grid(row=0, column=1, sticky="nsew")

        ttk.Label(side, text="Acquisition status", font=("Segoe UI", 11, "bold")).grid(row=0, column=0, sticky="w")
        ttk.Label(side, textvariable=self.frame_var).grid(row=1, column=0, sticky="w", pady=(8, 0))
        ttk.Label(side, textvariable=self.fps_var).grid(row=2, column=0, sticky="w")
        ttk.Label(side, textvariable=self.drop_var).grid(row=3, column=0, sticky="w")
        ttk.Label(side, textvariable=self.stats_var, width=32).grid(row=4, column=0, sticky="w", pady=(0, 10))

        ttk.Separator(side).grid(row=5, column=0, sticky="ew", pady=6)
        ttk.Label(side, text="Display settings", font=("Segoe UI", 11, "bold")).grid(row=6, column=0, sticky="w")
        ttk.Checkbutton(side, text="Subtract baseline", variable=self.baseline_enabled, command=self.reset_trace).grid(row=7, column=0, sticky="w")
        ttk.Button(side, text="Use current frame as baseline", command=self.capture_baseline).grid(row=8, column=0, sticky="ew", pady=(3, 5))
        ttk.Checkbutton(side, text="Invert signal", variable=self.invert_enabled, command=self.reset_trace).grid(row=9, column=0, sticky="w")
        ttk.Button(side, textvariable=self.transpose_text, command=self.toggle_transpose).grid(row=10, column=0, sticky="ew", pady=(5, 2))
        ttk.Checkbutton(
            side,
            textvariable=self.multi_curve_text,
            variable=self.multi_curve_enabled,
            command=self.toggle_multi_curve_window,
        ).grid(row=11, column=0, sticky="w", pady=(5, 2))
        ttk.Checkbutton(
            side,
            text="Open ΔV heatmap",
            variable=self.delta_enabled,
            command=self.toggle_delta_window,
        ).grid(row=12, column=0, sticky="w", pady=(2, 2))

        filter_row = ttk.Frame(side)
        filter_row.grid(row=13, column=0, sticky="ew", pady=(4, 0))
        ttk.Checkbutton(
            filter_row,
            text="Enable filtering",
            variable=self.filter_enabled,
            command=self.change_filter,
        ).grid(row=0, column=0, sticky="w")
        filter_combo = ttk.Combobox(
            filter_row,
            textvariable=self.filter_var,
            values=FILTER_OPTIONS,
            width=22,
            state="readonly",
        )
        filter_combo.grid(row=1, column=0, sticky="ew", pady=(2, 0))
        filter_combo.bind("<<ComboboxSelected>>", self.change_filter)

        unit_row = ttk.Frame(side)
        unit_row.grid(row=14, column=0, sticky="ew", pady=(5, 0))
        ttk.Checkbutton(
            unit_row,
            text="Convert ADC codes to voltage",
            variable=self.voltage_enabled,
            command=self.toggle_voltage_display,
        ).grid(row=0, column=0, columnspan=2, sticky="w")
        ttk.Label(unit_row, text="Input range").grid(row=1, column=0, sticky="w", pady=(3, 0))
        range_combo = ttk.Combobox(unit_row, textvariable=self.range_var, values=("±5 V", "±10 V"), width=8, state="readonly")
        range_combo.grid(row=1, column=1, sticky="w", padx=(8, 0), pady=(3, 0))
        range_combo.bind("<<ComboboxSelected>>", self.change_voltage_range)
        ttk.Label(unit_row, text="V = ADC code × full scale / 32768").grid(
            row=2, column=0, columnspan=2, sticky="w", pady=(3, 0),
        )

        ttk.Checkbutton(side, text="Auto color scale", variable=self.auto_scale_enabled).grid(row=15, column=0, sticky="w", pady=(6, 0))
        limits = ttk.Frame(side)
        limits.grid(row=16, column=0, sticky="ew")
        ttk.Label(limits, text="Min").grid(row=0, column=0)
        ttk.Entry(limits, textvariable=self.manual_min_var, width=9).grid(row=0, column=1, padx=(4, 8))
        ttk.Label(limits, text="Max").grid(row=0, column=2)
        ttk.Entry(limits, textvariable=self.manual_max_var, width=9).grid(row=0, column=3, padx=(4, 0))

        ttk.Separator(side).grid(row=17, column=0, sticky="ew", pady=10)
        ttk.Label(side, text="Save data", font=("Segoe UI", 11, "bold")).grid(row=18, column=0, sticky="w")
        ttk.Button(side, text="Save current 64 channels", command=self.save_snapshot).grid(row=19, column=0, sticky="ew", pady=(5, 3))
        ttk.Button(side, text="Start continuous recording", command=self.start_recording).grid(row=20, column=0, sticky="ew", pady=3)
        ttk.Button(side, text="Stop recording", command=self.stop_recording).grid(row=21, column=0, sticky="ew", pady=3)
        ttk.Label(side, textvariable=self.record_var, wraplength=240).grid(row=22, column=0, sticky="w", pady=(3, 0))

        trace_frame = ttk.Frame(main)
        trace_frame.grid(row=1, column=0, sticky="nsew", pady=(8, 0))
        trace_frame.rowconfigure(0, weight=1)
        trace_frame.columnconfigure(0, weight=1)
        self.trace_canvas = tk.Canvas(trace_frame, background="#111827", highlightthickness=0)
        self.trace_canvas.grid(row=0, column=0, sticky="nsew")
        self.trace_canvas.bind("<Configure>", lambda _event: self.draw_trace())
        ttk.Label(trace_frame, textvariable=self.selected_var).grid(row=1, column=0, sticky="w", pady=(3, 0))

    def refresh_ports(self):
        if list_ports is None:
            self.port_combo["values"] = ()
            self.status_var.set("pyserial is missing; install it in your Python environment.")
            return
        ports = [item.device for item in list_ports.comports()]
        self.port_combo["values"] = ports
        if ports and self.port_var.get() not in ports:
            self.port_var.set(ports[0])
        if not ports:
            self.status_var.set("No serial ports found")

    def connect_serial(self):
        if serial is None:
            messagebox.showerror("Missing dependency", "Install pyserial in your Python environment first.")
            return
        port = self.port_var.get().strip()
        if not port:
            messagebox.showwarning("No serial port selected", "Select or enter a serial port.")
            return
        try:
            baud = int(self.baud_var.get())
        except ValueError:
            messagebox.showerror("Invalid baud rate", "The baud rate must be an integer.")
            return

        self.disconnect(set_status=False)
        self.reset_counters()
        self.worker = SerialWorker(port, baud, self.event_queue)
        self.worker.start()
        self.status_var.set("Connecting to {}...".format(port))

    def start_simulation(self):
        self.disconnect(set_status=False)
        self.reset_counters()
        self.worker = SimulationWorker(self.event_queue)
        self.worker.start()

    def disconnect(self, set_status=True):
        if self.worker is not None:
            self.worker.stop()
            self.worker = None
        if set_status:
            self.status_var.set("Stopped")

    def reset_counters(self):
        if self.multi_record_file is not None:
            self.stop_multi_recording("Acquisition source changed; multi-channel recording stopped automatically")
        if self.delta_record_file is not None:
            self.stop_delta_recording("Acquisition source changed; ΔV recording stopped automatically")
        if self.delta_multi_record_file is not None:
            self.stop_delta_multi_recording("Acquisition source changed; ΔV multi-channel recording stopped automatically")
        if self.record_file is not None:
            self.stop_recording()
        self.latest_frame_id = None
        self.last_frame_id = None
        self.frame_count = 0
        self.last_rate_frame_count = 0
        self.dropped_frames = 0
        self.bad_packets = 0
        self.last_rate_time = time.perf_counter()
        self.raw_history.clear()
        self.delta_reference_voltage = None
        self.delta_reference_frame_id = None
        self.trace.clear()
        for channel_trace in self.multi_traces.values():
            channel_trace.clear()
        for channel_trace in self.delta_multi_traces.values():
            channel_trace.clear()

    def process_events(self):
        processed = 0
        while processed < 300:
            try:
                event_type, payload = self.event_queue.get_nowait()
            except queue.Empty:
                break

            if event_type == "frame":
                self.accept_frame(*payload)
            elif event_type == "status":
                self.status_var.set(payload)
            elif event_type == "error":
                self.status_var.set(payload)
                messagebox.showerror("Serial error", payload)
            processed += 1
        self.after(5, self.process_events)

    def accept_frame(self, frame_id, values):
        if self.last_frame_id is not None:
            expected = (self.last_frame_id + 1) & 0xFFFF
            if frame_id != expected:
                self.dropped_frames += (frame_id - expected) & 0xFFFF
        self.last_frame_id = frame_id
        self.latest_frame_id = frame_id
        self.latest_raw = list(values)
        self.raw_history.append(tuple(values))
        self.frame_count += 1

        processed = self.processed_values()
        self.trace.append(processed[self.selected_channel])
        for channel in self.multi_selected_channels:
            self.multi_traces[channel].append(processed[channel])
        self.frame_var.set("Frame ID: {}".format(frame_id))
        self.drop_var.set("Dropped frames: {}    Invalid packets: {}".format(self.dropped_frames, self.bad_packets))
        self.update_stats(processed)
        self.write_record_row(frame_id, values, processed)
        self.write_multi_record_row(frame_id, values, processed)
        if (
            self.delta_window is not None
            or self.delta_record_file is not None
            or self.delta_multi_selected_channels
            or self.delta_multi_record_file is not None
        ):
            delta = self.delta_values()
            for channel in self.delta_multi_selected_channels:
                self.delta_multi_traces[channel].append(delta[channel])
            self.write_delta_record_row(frame_id, delta)
            self.write_delta_multi_record_row(frame_id, delta)

    def active_filter_name(self):
        return self.filter_var.get() if self.filter_enabled.get() else "Off"

    def filtered_raw_values(self):
        if not self.filter_enabled.get():
            return [float(value) for value in self.latest_raw]
        frames = list(self.raw_history)
        if not frames:
            frames = [tuple(self.latest_raw)]
        return filter_raw_frames(frames, self.filter_var.get())

    def processed_values(self):
        values = []
        use_baseline = self.baseline_enabled.get()
        invert = -1.0 if self.invert_enabled.get() else 1.0
        voltage_mode = self.unit_var.get() == "Voltage"
        full_scale = 10.0 if self.range_var.get() == "±10 V" else 5.0

        for index, raw_value in enumerate(self.filtered_raw_values()):
            value = raw_value - self.baseline[index] if use_baseline else raw_value
            value *= invert
            if voltage_mode:
                value = value * full_scale / 32768.0
            values.append(float(value))
        return values

    def current_voltage_values(self):
        full_scale = 10.0 if self.range_var.get() == "±10 V" else 5.0
        invert = -1.0 if self.invert_enabled.get() else 1.0
        return [
            value * invert * full_scale / 32768.0
            for value in self.filtered_raw_values()
        ]

    def delta_values(self):
        current = self.current_voltage_values()
        if self.delta_reference_voltage is None:
            self.delta_reference_voltage = current[:]
            self.delta_reference_frame_id = self.latest_frame_id
        return [
            current[index] - self.delta_reference_voltage[index]
            for index in range(CHANNELS)
        ]

    def capture_baseline(self):
        self.baseline = self.filtered_raw_values()
        self.baseline_enabled.set(True)
        self.reset_trace()
        self.status_var.set("Current frame captured as baseline")

    def reset_trace(self):
        if self.multi_record_file is not None:
            self.stop_multi_recording("Display settings changed; multi-channel recording stopped automatically")
        if self.delta_record_file is not None:
            self.stop_delta_recording("Display settings changed; ΔV recording stopped automatically")
        if self.delta_multi_record_file is not None:
            self.stop_delta_multi_recording("Display settings changed; ΔV multi-channel recording stopped automatically")
        if self.record_file is not None:
            self.stop_recording()
        self.delta_reference_voltage = None
        self.trace.clear()
        for channel_trace in self.multi_traces.values():
            channel_trace.clear()
        for channel_trace in self.delta_multi_traces.values():
            channel_trace.clear()

    def change_filter(self, _event=None):
        if _event is not None and not self.filter_enabled.get():
            self.status_var.set("Selected {}; enable filtering to apply".format(self.filter_var.get()))
            return
        self.reset_trace()
        if self.filter_enabled.get():
            self.status_var.set("Filtering enabled: {}; trace history restarted".format(self.filter_var.get()))
        else:
            self.status_var.set("Filtering disabled; displaying raw samples")

    def toggle_voltage_display(self):
        voltage_mode = self.voltage_enabled.get()
        self.unit_var.set("Voltage" if voltage_mode else "ADC code")
        full_scale = 10.0 if self.range_var.get() == "±10 V" else 5.0
        if voltage_mode:
            self.manual_min_var.set("-{:g}".format(full_scale))
            self.manual_max_var.set("{:g}".format(full_scale))
            self.status_var.set("Voltage conversion enabled; input range {}".format(self.range_var.get()))
        else:
            self.manual_min_var.set("-32768")
            self.manual_max_var.set("32767")
            self.status_var.set("Displaying raw ADC codes")
        self.reset_trace()

    def change_voltage_range(self, _event=None):
        if self.voltage_enabled.get():
            full_scale = 10.0 if self.range_var.get() == "±10 V" else 5.0
            self.manual_min_var.set("-{:g}".format(full_scale))
            self.manual_max_var.set("{:g}".format(full_scale))
            self.status_var.set("Voltage conversion range changed to {}".format(self.range_var.get()))
        self.reset_trace()

    def source_index_for_display(self, display_index):
        return display_to_source_index(display_index, self.transpose_enabled.get())

    def toggle_transpose(self):
        if self.multi_record_file is not None or self.delta_multi_record_file is not None:
            self.status_var.set("Stop multi-channel recording before changing the transpose setting")
            self.bell()
            return
        enabled = not self.transpose_enabled.get()
        self.transpose_enabled.set(enabled)
        self.transpose_text.set("Transpose: on" if enabled else "Transpose: off")
        self.trace.clear()
        if enabled:
            self.status_var.set("Transpose enabled: original R8C1 is displayed at R1C8")
        else:
            self.status_var.set("Original row/column orientation restored")

    def toggle_multi_curve_window(self):
        if self.multi_curve_enabled.get():
            self.open_multi_curve_window()
        else:
            self.close_multi_curve_window()

    def open_multi_curve_window(self):
        if self.multi_window is not None and self.multi_window.winfo_exists():
            self.multi_window.deiconify()
            self.multi_window.lift()
            return

        self.multi_window = tk.Toplevel(self)
        self.multi_window.title("Live Pad traces (up to {} channels)".format(MAX_MULTI_TRACES))
        self.multi_window.geometry("980x600")
        self.multi_window.minsize(700, 420)
        self.multi_window.protocol("WM_DELETE_WINDOW", self.close_multi_curve_window)

        toolbar = ttk.Frame(self.multi_window, padding=(10, 8))
        toolbar.pack(fill=tk.X)
        ttk.Label(
            toolbar,
            text="Click Pads in the main heatmap to select or deselect; maximum {}.".format(MAX_MULTI_TRACES),
        ).pack(side=tk.LEFT)
        ttk.Button(toolbar, text="Clear selection", command=self.clear_multi_selection).pack(side=tk.RIGHT)
        ttk.Button(toolbar, text="Stop recording", command=self.stop_multi_recording).pack(side=tk.RIGHT, padx=(4, 0))
        ttk.Button(toolbar, text="Start recording", command=self.start_multi_recording).pack(side=tk.RIGHT, padx=(4, 0))
        ttk.Button(toolbar, text="Save current values", command=self.save_multi_snapshot).pack(side=tk.RIGHT, padx=(4, 0))

        ttk.Label(
            self.multi_window, textvariable=self.multi_record_var, padding=(10, 0, 10, 6),
        ).pack(fill=tk.X)

        self.multi_canvas = tk.Canvas(self.multi_window, background="#111827", highlightthickness=0)
        self.multi_canvas.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 10))
        self.multi_canvas.bind("<Configure>", lambda _event: self.draw_multi_trace())
        self.draw_multi_trace()

    def close_multi_curve_window(self):
        if self.multi_record_file is not None:
            self.stop_multi_recording("Multi-channel window closed; recording stopped")
        if self.multi_window is not None:
            try:
                self.multi_window.destroy()
            except tk.TclError:
                pass
        self.multi_window = None
        self.multi_canvas = None
        self.multi_curve_enabled.set(False)

    def clear_multi_selection(self):
        if self.multi_record_file is not None:
            self.status_var.set("Stop multi-channel recording before clearing the selection")
            self.bell()
            return
        self.multi_selected_channels.clear()
        self.multi_traces.clear()
        self.update_multi_selection_text()
        self.status_var.set("Multi-channel selection cleared")
        self.draw_multi_trace()

    def update_multi_selection_text(self):
        self.multi_curve_text.set(
            "Multi-channel traces ({}/{})".format(len(self.multi_selected_channels), MAX_MULTI_TRACES)
        )

    def toggle_multi_channel(self, channel):
        if self.multi_record_file is not None:
            self.status_var.set("Stop multi-channel recording before changing the selected Pads")
            self.bell()
            return
        if channel in self.multi_selected_channels:
            self.multi_selected_channels.remove(channel)
            self.multi_traces.pop(channel, None)
            self.status_var.set("Pad{:02d} removed from multi-channel traces".format(channel + 1))
        elif len(self.multi_selected_channels) >= MAX_MULTI_TRACES:
            self.status_var.set("Select up to {} Pads; deselect one first".format(MAX_MULTI_TRACES))
            self.bell()
            return
        else:
            self.multi_selected_channels.append(channel)
            self.multi_traces[channel] = deque(maxlen=TRACE_LENGTH)
            self.status_var.set("Added Pad{:02d} ({}/{} selected)".format(
                channel + 1, len(self.multi_selected_channels), MAX_MULTI_TRACES,
            ))
        self.update_multi_selection_text()
        self.draw_multi_trace()

    def multi_channel_description(self, channel):
        display_index = display_to_source_index(channel, self.transpose_enabled.get())
        row = display_index // COLS + 1
        col = display_index % COLS + 1
        return "Pad{:02d}_R{}C{}".format(channel + 1, row, col)

    def save_multi_snapshot(self):
        if not self.multi_selected_channels:
            messagebox.showwarning("No Pads selected", "Select at least one Pad in the main heatmap first.")
            return
        path = filedialog.asksaveasfilename(
            parent=self.multi_window,
            title="Save current multi-channel values",
            defaultextension=".csv",
            filetypes=(("CSV files", "*.csv"), ("All files", "*.*")),
        )
        if not path:
            return

        processed = self.processed_values()
        unit = "V" if self.unit_var.get() == "Voltage" else "ADC code"
        try:
            with open(path, "w", newline="", encoding="utf-8-sig") as output:
                writer = csv.writer(output)
                writer.writerow(("Frame ID", self.latest_frame_id))
                writer.writerow(("Display Orientation", "Transposed" if self.transpose_enabled.get() else "Original"))
                writer.writerow(("Unit", unit))
                writer.writerow(("Input Range", self.range_var.get()))
                writer.writerow(("Baseline Subtracted", self.baseline_enabled.get()))
                writer.writerow(("Signal Inverted", self.invert_enabled.get()))
                writer.writerow(("Filter", self.active_filter_name()))
                writer.writerow(("Pad", "Display Row", "Display Col", "Raw ADC Code", "Curve Value"))
                for channel in self.multi_selected_channels:
                    display_index = display_to_source_index(channel, self.transpose_enabled.get())
                    writer.writerow((
                        "Pad{:02d}".format(channel + 1),
                        display_index // COLS + 1,
                        display_index % COLS + 1,
                        self.latest_raw[channel],
                        "{:.8g}".format(processed[channel]),
                    ))
        except OSError as exc:
            messagebox.showerror("Save failed", str(exc))
            return
        self.status_var.set("Current multi-channel values saved: {}".format(path))

    def start_multi_recording(self):
        if self.multi_record_file is not None:
            messagebox.showinfo("Recording in progress", "Multi-channel traces are already being recorded.")
            return
        if not self.multi_selected_channels:
            messagebox.showwarning("No Pads selected", "Select at least one Pad in the main heatmap first.")
            return
        path = filedialog.asksaveasfilename(
            parent=self.multi_window,
            title="Record multi-channel trace data",
            defaultextension=".csv",
            filetypes=(("CSV files", "*.csv"), ("All files", "*.*")),
        )
        if not path:
            return

        try:
            self.multi_record_file = open(path, "w", newline="", encoding="utf-8-sig")
            self.multi_record_writer = csv.writer(self.multi_record_file)
            self.multi_record_channels = self.multi_selected_channels[:]
            unit = "V" if self.unit_var.get() == "Voltage" else "ADC code"
            self.multi_record_writer.writerow(("Display Orientation", "Transposed" if self.transpose_enabled.get() else "Original"))
            self.multi_record_writer.writerow(("Unit", unit))
            self.multi_record_writer.writerow(("Input Range", self.range_var.get()))
            self.multi_record_writer.writerow(("Baseline Subtracted", self.baseline_enabled.get()))
            self.multi_record_writer.writerow(("Signal Inverted", self.invert_enabled.get()))
            self.multi_record_writer.writerow(("Filter", self.active_filter_name()))
            columns = ["time_s", "frame_id"]
            for channel in self.multi_record_channels:
                description = self.multi_channel_description(channel)
                columns.extend((description + "_raw", description + "_value"))
            self.multi_record_writer.writerow(columns)
            self.multi_record_start = time.perf_counter()
            self.multi_record_rows = 0
            self.multi_record_var.set("Recording {} Pads".format(len(self.multi_record_channels)))
            self.status_var.set("Multi-channel recording started: {}".format(path))
        except OSError as exc:
            if self.multi_record_file is not None:
                try:
                    self.multi_record_file.close()
                except OSError:
                    pass
            self.multi_record_file = None
            self.multi_record_writer = None
            self.multi_record_channels = []
            messagebox.showerror("Cannot create file", str(exc))

    def write_multi_record_row(self, frame_id, raw_values, processed):
        if self.multi_record_writer is None:
            return
        elapsed = time.perf_counter() - self.multi_record_start
        try:
            row = ["{:.6f}".format(elapsed), frame_id]
            for channel in self.multi_record_channels:
                row.extend((raw_values[channel], "{:.8g}".format(processed[channel])))
            self.multi_record_writer.writerow(row)
            self.multi_record_rows += 1
            if self.multi_record_rows % 40 == 0:
                self.multi_record_file.flush()
                self.multi_record_var.set("Recording: {} frames, {} Pads".format(
                    self.multi_record_rows, len(self.multi_record_channels),
                ))
        except OSError as exc:
            self.stop_multi_recording("Multi-channel recording error")
            messagebox.showerror("Recording error", str(exc))

    def stop_multi_recording(self, status_message=None):
        if self.multi_record_file is None:
            return
        if self.multi_record_file is not None:
            try:
                self.multi_record_file.flush()
                self.multi_record_file.close()
            except OSError:
                pass
        rows = self.multi_record_rows
        self.multi_record_file = None
        self.multi_record_writer = None
        self.multi_record_start = None
        self.multi_record_rows = 0
        self.multi_record_channels = []
        self.multi_record_var.set("Multi-channel recording stopped; {} frames saved".format(rows))
        if status_message:
            self.status_var.set(status_message)

    def toggle_delta_window(self):
        if self.delta_enabled.get():
            self.open_delta_window()
        else:
            self.close_delta_window()

    def open_delta_window(self):
        if self.delta_window is not None and self.delta_window.winfo_exists():
            self.delta_window.deiconify()
            self.delta_window.lift()
            return

        self.delta_window = tk.Toplevel(self)
        self.delta_window.title("64-channel ΔV heatmap")
        self.delta_window.geometry("920x760")
        self.delta_window.minsize(680, 560)
        self.delta_window.protocol("WM_DELETE_WINDOW", self.close_delta_window)

        toolbar = ttk.Frame(self.delta_window, padding=(10, 8))
        toolbar.pack(fill=tk.X)
        ttk.Label(toolbar, text="ΔV = filtered V − reference V").pack(side=tk.LEFT)
        ttk.Button(toolbar, text="Stop recording", command=self.stop_delta_recording).pack(side=tk.RIGHT)
        ttk.Button(toolbar, text="Start recording", command=self.start_delta_recording).pack(side=tk.RIGHT, padx=(4, 0))
        ttk.Button(toolbar, text="Save 64-channel ΔV", command=self.save_delta_snapshot).pack(side=tk.RIGHT, padx=(4, 0))
        ttk.Button(toolbar, text="Reset reference", command=self.capture_delta_reference).pack(side=tk.RIGHT, padx=(4, 0))

        selection_row = ttk.Frame(self.delta_window, padding=(10, 0, 10, 4))
        selection_row.pack(fill=tk.X)
        ttk.Checkbutton(
            selection_row,
            textvariable=self.delta_multi_text,
            variable=self.delta_multi_enabled,
            command=self.toggle_delta_multi_window,
        ).pack(side=tk.LEFT)
        ttk.Label(selection_row, text="Enable to select Pads in the ΔV heatmap below").pack(side=tk.LEFT, padx=(10, 0))

        status_row = ttk.Frame(self.delta_window, padding=(10, 0, 10, 6))
        status_row.pack(fill=tk.X)
        ttk.Label(status_row, textvariable=self.delta_record_var).pack(side=tk.LEFT)
        ttk.Label(status_row, textvariable=self.delta_stats_var).pack(side=tk.RIGHT)

        self.delta_canvas = tk.Canvas(self.delta_window, background="#0b1220", highlightthickness=0)
        self.delta_canvas.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 10))
        self.delta_canvas.bind("<Configure>", self.create_delta_heatmap)
        self.delta_canvas.bind("<Button-1>", self.select_delta_cell)
        self.capture_delta_reference(silent=True)
        self.create_delta_heatmap()

    def close_delta_window(self):
        if self.delta_record_file is not None:
            self.stop_delta_recording("ΔV window closed; recording stopped")
        self.close_delta_multi_window()
        if self.delta_window is not None:
            try:
                self.delta_window.destroy()
            except tk.TclError:
                pass
        self.delta_window = None
        self.delta_canvas = None
        self.delta_cell_rects = []
        self.delta_cell_texts = []
        self.delta_enabled.set(False)

    def toggle_delta_multi_window(self):
        if self.delta_multi_enabled.get():
            self.open_delta_multi_window()
        else:
            self.close_delta_multi_window()

    def open_delta_multi_window(self):
        if self.delta_multi_window is not None and self.delta_multi_window.winfo_exists():
            self.delta_multi_window.deiconify()
            self.delta_multi_window.lift()
            return

        self.delta_multi_window = tk.Toplevel(self)
        self.delta_multi_window.title("Live ΔV Pad traces (up to {} channels)".format(MAX_MULTI_TRACES))
        self.delta_multi_window.geometry("980x620")
        self.delta_multi_window.minsize(700, 440)
        self.delta_multi_window.protocol("WM_DELETE_WINDOW", self.close_delta_multi_window)

        toolbar = ttk.Frame(self.delta_multi_window, padding=(10, 8))
        toolbar.pack(fill=tk.X)
        ttk.Label(toolbar, text="Click Pads in the ΔV heatmap to select or deselect." ).pack(side=tk.LEFT)
        ttk.Button(toolbar, text="Clear selection", command=self.clear_delta_multi_selection).pack(side=tk.RIGHT)
        ttk.Button(toolbar, text="Stop recording", command=self.stop_delta_multi_recording).pack(side=tk.RIGHT, padx=(4, 0))
        ttk.Button(toolbar, text="Start recording", command=self.start_delta_multi_recording).pack(side=tk.RIGHT, padx=(4, 0))
        ttk.Button(toolbar, text="Save current values", command=self.save_delta_multi_snapshot).pack(side=tk.RIGHT, padx=(4, 0))

        ttk.Label(
            self.delta_multi_window,
            textvariable=self.delta_multi_record_var,
            padding=(10, 0, 10, 6),
        ).pack(fill=tk.X)

        self.delta_multi_canvas = tk.Canvas(
            self.delta_multi_window, background="#111827", highlightthickness=0,
        )
        self.delta_multi_canvas.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 10))
        self.delta_multi_canvas.bind("<Configure>", lambda _event: self.draw_delta_multi_trace())
        self.draw_delta_multi_trace()

    def close_delta_multi_window(self):
        if self.delta_multi_record_file is not None:
            self.stop_delta_multi_recording("ΔV multi-channel window closed; recording stopped")
        if self.delta_multi_window is not None:
            try:
                self.delta_multi_window.destroy()
            except tk.TclError:
                pass
        self.delta_multi_window = None
        self.delta_multi_canvas = None
        self.delta_multi_enabled.set(False)

    def update_delta_multi_selection_text(self):
        self.delta_multi_text.set(
            "ΔV multi-channel traces ({}/{})".format(
                len(self.delta_multi_selected_channels), MAX_MULTI_TRACES,
            )
        )

    def clear_delta_multi_selection(self):
        if self.delta_multi_record_file is not None:
            self.status_var.set("Stop ΔV multi-channel recording before clearing the selection")
            self.bell()
            return
        self.delta_multi_selected_channels.clear()
        self.delta_multi_traces.clear()
        self.update_delta_multi_selection_text()
        self.status_var.set("ΔV multi-channel selection cleared")
        self.draw_delta_multi_trace()

    def toggle_delta_multi_channel(self, channel):
        if self.delta_multi_record_file is not None:
            self.status_var.set("Stop ΔV multi-channel recording before changing the selected Pads")
            self.bell()
            return
        if channel in self.delta_multi_selected_channels:
            self.delta_multi_selected_channels.remove(channel)
            self.delta_multi_traces.pop(channel, None)
            self.status_var.set("Pad{:02d} removed from ΔV traces".format(channel + 1))
        elif len(self.delta_multi_selected_channels) >= MAX_MULTI_TRACES:
            self.status_var.set("Select up to {} Pads for ΔV traces".format(MAX_MULTI_TRACES))
            self.bell()
            return
        else:
            self.delta_multi_selected_channels.append(channel)
            self.delta_multi_traces[channel] = deque(maxlen=TRACE_LENGTH)
            self.status_var.set("Added ΔV Pad{:02d} ({}/{} selected)".format(
                channel + 1, len(self.delta_multi_selected_channels), MAX_MULTI_TRACES,
            ))
        self.update_delta_multi_selection_text()
        self.draw_delta_multi_trace()

    def select_delta_cell(self, event):
        if not self.delta_multi_enabled.get() or self.delta_heatmap_bounds is None:
            return
        left, top, cell = self.delta_heatmap_bounds
        col = int((event.x - left) / cell)
        row = int((event.y - top) / cell)
        if 0 <= row < ROWS and 0 <= col < COLS:
            display_index = row * COLS + col
            self.toggle_delta_multi_channel(self.source_index_for_display(display_index))

    def save_delta_multi_snapshot(self):
        if not self.delta_multi_selected_channels:
            messagebox.showwarning("No Pads selected", "Select at least one Pad in the ΔV heatmap first.")
            return
        path = filedialog.asksaveasfilename(
            parent=self.delta_multi_window,
            title="Save current ΔV of selected Pads",
            defaultextension=".csv",
            filetypes=(("CSV files", "*.csv"), ("All files", "*.*")),
        )
        if not path:
            return
        current_voltage = self.current_voltage_values()
        delta = self.delta_values()
        try:
            with open(path, "w", newline="", encoding="utf-8-sig") as output:
                writer = csv.writer(output)
                writer.writerow(("Frame ID", self.latest_frame_id))
                writer.writerow(("Reference Frame ID", self.delta_reference_frame_id))
                writer.writerow(("Display Orientation", "Transposed" if self.transpose_enabled.get() else "Original"))
                writer.writerow(("Filter", self.active_filter_name()))
                writer.writerow(("Input Range", self.range_var.get()))
                writer.writerow(("Signal Inverted", self.invert_enabled.get()))
                writer.writerow(("Pad", "Display Row", "Display Col", "Reference V", "Current V", "Delta V"))
                for channel in self.delta_multi_selected_channels:
                    display_index = display_to_source_index(channel, self.transpose_enabled.get())
                    writer.writerow((
                        "Pad{:02d}".format(channel + 1),
                        display_index // COLS + 1,
                        display_index % COLS + 1,
                        "{:.9g}".format(self.delta_reference_voltage[channel]),
                        "{:.9g}".format(current_voltage[channel]),
                        "{:.9g}".format(delta[channel]),
                    ))
        except OSError as exc:
            messagebox.showerror("Save failed", str(exc))
            return
        self.status_var.set("Current ΔV of selected Pads saved: {}".format(path))

    def start_delta_multi_recording(self):
        if self.delta_multi_record_file is not None:
            messagebox.showinfo("Recording in progress", "ΔV multi-channel traces are already being recorded.")
            return
        if not self.delta_multi_selected_channels:
            messagebox.showwarning("No Pads selected", "Select at least one Pad in the ΔV heatmap first.")
            return
        path = filedialog.asksaveasfilename(
            parent=self.delta_multi_window,
            title="Record ΔV traces of selected Pads",
            defaultextension=".csv",
            filetypes=(("CSV files", "*.csv"), ("All files", "*.*")),
        )
        if not path:
            return
        try:
            self.delta_multi_record_file = open(path, "w", newline="", encoding="utf-8-sig")
            self.delta_multi_record_writer = csv.writer(self.delta_multi_record_file)
            self.delta_multi_record_channels = self.delta_multi_selected_channels[:]
            self.delta_multi_record_writer.writerow(("Reference Frame ID", self.delta_reference_frame_id))
            self.delta_multi_record_writer.writerow(("Display Orientation", "Transposed" if self.transpose_enabled.get() else "Original"))
            self.delta_multi_record_writer.writerow(("Filter", self.active_filter_name()))
            self.delta_multi_record_writer.writerow(("Input Range", self.range_var.get()))
            self.delta_multi_record_writer.writerow(("Signal Inverted", self.invert_enabled.get()))
            self.delta_multi_record_writer.writerow(
                ["time_s", "frame_id"]
                + [self.multi_channel_description(channel) + "_delta_V" for channel in self.delta_multi_record_channels]
            )
            self.delta_multi_record_start = time.perf_counter()
            self.delta_multi_record_rows = 0
            self.delta_multi_record_var.set("Recording ΔV: {} Pads".format(
                len(self.delta_multi_record_channels),
            ))
            self.status_var.set("ΔV multi-channel recording started: {}".format(path))
        except OSError as exc:
            if self.delta_multi_record_file is not None:
                try:
                    self.delta_multi_record_file.close()
                except OSError:
                    pass
            self.delta_multi_record_file = None
            self.delta_multi_record_writer = None
            self.delta_multi_record_channels = []
            messagebox.showerror("Cannot create file", str(exc))

    def write_delta_multi_record_row(self, frame_id, delta):
        if self.delta_multi_record_writer is None:
            return
        elapsed = time.perf_counter() - self.delta_multi_record_start
        try:
            self.delta_multi_record_writer.writerow(
                ["{:.6f}".format(elapsed), frame_id]
                + ["{:.9g}".format(delta[channel]) for channel in self.delta_multi_record_channels]
            )
            self.delta_multi_record_rows += 1
            if self.delta_multi_record_rows % 40 == 0:
                self.delta_multi_record_file.flush()
                self.delta_multi_record_var.set("Recording ΔV: {} frames, {} Pads".format(
                    self.delta_multi_record_rows, len(self.delta_multi_record_channels),
                ))
        except OSError as exc:
            self.stop_delta_multi_recording("ΔV multi-channel recording error")
            messagebox.showerror("Recording error", str(exc))

    def stop_delta_multi_recording(self, status_message=None):
        if self.delta_multi_record_file is None:
            return
        try:
            self.delta_multi_record_file.flush()
            self.delta_multi_record_file.close()
        except OSError:
            pass
        rows = self.delta_multi_record_rows
        self.delta_multi_record_file = None
        self.delta_multi_record_writer = None
        self.delta_multi_record_start = None
        self.delta_multi_record_rows = 0
        self.delta_multi_record_channels = []
        self.delta_multi_record_var.set("ΔV multi-channel recording stopped; {} frames saved".format(rows))
        if status_message:
            self.status_var.set(status_message)

    def capture_delta_reference(self, silent=False):
        if self.delta_record_file is not None:
            self.stop_delta_recording("ΔV reference reset; recording stopped automatically")
        if self.delta_multi_record_file is not None:
            self.stop_delta_multi_recording("ΔV reference reset; multi-channel recording stopped automatically")
        self.delta_reference_voltage = self.current_voltage_values()
        self.delta_reference_frame_id = self.latest_frame_id
        for channel_trace in self.delta_multi_traces.values():
            channel_trace.clear()
        if not silent:
            self.status_var.set("ΔV reference reset using frame {}".format(self.latest_frame_id))

    def create_delta_heatmap(self, _event=None):
        canvas = self.delta_canvas
        if canvas is None:
            return
        canvas.delete("all")
        self.delta_cell_rects = []
        self.delta_cell_texts = []
        width = max(400, canvas.winfo_width())
        height = max(400, canvas.winfo_height())
        size = max(320, min(width - 100, height - 80))
        cell = size / COLS
        left = (width - size) / 2
        top = 42
        self.delta_heatmap_bounds = (left, top, cell)

        for row in range(ROWS):
            for col in range(COLS):
                display_index = row * COLS + col
                source_index = self.source_index_for_display(display_index)
                x0 = left + col * cell
                y0 = top + row * cell
                rect = canvas.create_rectangle(
                    x0, y0, x0 + cell, y0 + cell,
                    fill="#1e293b", outline="#475569", width=1,
                )
                text = canvas.create_text(
                    x0 + cell / 2, y0 + cell / 2,
                    text="Pad{:02d}\n+0.0000".format(source_index + 1),
                    fill="#f8fafc", font=("Consolas", max(8, int(cell / 9)), "bold"),
                    justify=tk.CENTER,
                )
                self.delta_cell_rects.append(rect)
                self.delta_cell_texts.append(text)

        for col in range(COLS):
            canvas.create_text(
                left + (col + 0.5) * cell, top - 15,
                text="C{}".format(col + 1), fill="#cbd5e1",
            )
        for row in range(ROWS):
            canvas.create_text(
                left - 25, top + (row + 0.5) * cell,
                text="R{}".format(row + 1), fill="#cbd5e1",
            )
        self.redraw_delta_heatmap()

    @staticmethod
    def delta_to_color(value, peak):
        ratio = max(-1.0, min(1.0, value / max(peak, 1e-12)))
        zero = (30, 41, 59)
        target = (37, 99, 235) if ratio < 0 else (239, 68, 68)
        amount = abs(ratio)
        rgb = tuple(round(zero[index] + (target[index] - zero[index]) * amount) for index in range(3))
        return "#{:02x}{:02x}{:02x}".format(*rgb)

    def redraw_delta_heatmap(self):
        canvas = self.delta_canvas
        if canvas is None or not self.delta_cell_rects:
            return
        try:
            if not canvas.winfo_exists():
                return
        except tk.TclError:
            return

        source_values = self.delta_values()
        display_values = [
            source_values[self.source_index_for_display(display_index)]
            for display_index in range(CHANNELS)
        ]
        peak = max(1e-9, max(abs(value) for value in display_values))
        for display_index, value in enumerate(display_values):
            source_index = self.source_index_for_display(display_index)
            if self.delta_multi_enabled.get() and source_index in self.delta_multi_selected_channels:
                selected_index = self.delta_multi_selected_channels.index(source_index)
                outline = TRACE_COLORS[selected_index]
                outline_width = 4
            else:
                outline = "#475569"
                outline_width = 1
            canvas.itemconfigure(
                self.delta_cell_rects[display_index],
                fill=self.delta_to_color(value, peak),
                outline=outline,
                width=outline_width,
            )
            canvas.itemconfigure(
                self.delta_cell_texts[display_index],
                text="Pad{:02d}\n{:+.4f}".format(source_index + 1, value),
            )
        self.delta_stats_var.set(
            "ΔV min {:+.5f} V    max {:+.5f} V    scale ±{:.5f} V".format(
                min(display_values), max(display_values), peak,
            )
        )
        self.draw_delta_multi_trace()

    def draw_delta_multi_trace(self):
        canvas = self.delta_multi_canvas
        if canvas is None:
            return
        try:
            if not canvas.winfo_exists():
                return
        except tk.TclError:
            return

        canvas.delete("all")
        width = max(400, canvas.winfo_width())
        height = max(280, canvas.winfo_height())
        left, right, top, bottom = 75, width - 20, 105, height - 40
        canvas.create_rectangle(left, top, right, bottom, outline="#475569")
        canvas.create_text(
            left, 16, anchor="w",
            text="Live ΔV traces of selected Pads (last {} frames; filter: {})".format(
                TRACE_LENGTH, self.active_filter_name(),
            ),
            fill="#e2e8f0", font=("Segoe UI", 11, "bold"),
        )

        for index, channel in enumerate(self.delta_multi_selected_channels):
            display_index = display_to_source_index(channel, self.transpose_enabled.get())
            row = display_index // COLS + 1
            col = display_index % COLS + 1
            legend_x = left + (index % 4) * max(150, (right - left) / 4)
            legend_y = 42 + (index // 4) * 22
            color = TRACE_COLORS[index]
            canvas.create_line(legend_x, legend_y, legend_x + 22, legend_y, fill=color, width=3)
            canvas.create_text(
                legend_x + 28, legend_y, anchor="w",
                text="Pad{:02d} (R{}C{})".format(channel + 1, row, col), fill="#e2e8f0",
            )

        traces = [
            list(self.delta_multi_traces[channel])
            for channel in self.delta_multi_selected_channels
        ]
        all_values = [value for values in traces for value in values]
        if not self.delta_multi_selected_channels:
            canvas.create_text(
                width / 2, height / 2,
                text="Click Pads in the ΔV heatmap to view traces (up to {})".format(MAX_MULTI_TRACES),
                fill="#94a3b8",
            )
            return
        if not all_values:
            canvas.create_text(width / 2, height / 2, text="Waiting for ΔV data...", fill="#94a3b8")
            return

        peak = max(1e-9, max(abs(value) for value in all_values))
        vmin, vmax = -peak, peak
        for fraction in (0.0, 0.25, 0.5, 0.75, 1.0):
            y = bottom - fraction * (bottom - top)
            value = vmin + fraction * (vmax - vmin)
            canvas.create_line(left, y, right, y, fill="#263244")
            canvas.create_text(left - 7, y, anchor="e", text="{:+.4g}".format(value), fill="#94a3b8")

        for index, values in enumerate(traces):
            if len(values) < 2:
                continue
            points = []
            first_history_index = TRACE_LENGTH - len(values)
            for value_index, value in enumerate(values):
                history_index = first_history_index + value_index
                x = left + history_index * (right - left) / max(1, TRACE_LENGTH - 1)
                y = bottom - (value - vmin) * (bottom - top) / (vmax - vmin)
                points.extend((x, y))
            canvas.create_line(*points, fill=TRACE_COLORS[index], width=2)

    def save_delta_snapshot(self):
        path = filedialog.asksaveasfilename(
            parent=self.delta_window,
            title="Save current 64-channel ΔV",
            defaultextension=".csv",
            filetypes=(("CSV files", "*.csv"), ("All files", "*.*")),
        )
        if not path:
            return
        current_voltage = self.current_voltage_values()
        delta = self.delta_values()
        try:
            with open(path, "w", newline="", encoding="utf-8-sig") as output:
                writer = csv.writer(output)
                writer.writerow(("Frame ID", self.latest_frame_id))
                writer.writerow(("Reference Frame ID", self.delta_reference_frame_id))
                writer.writerow(("Display Orientation", "Transposed" if self.transpose_enabled.get() else "Original"))
                writer.writerow(("Filter", self.active_filter_name()))
                writer.writerow(("Input Range", self.range_var.get()))
                writer.writerow(("Signal Inverted", self.invert_enabled.get()))
                writer.writerow(("Display Row", "Display Col", "Pad", "Reference V", "Current V", "Delta V"))
                for display_index in range(CHANNELS):
                    source_index = self.source_index_for_display(display_index)
                    writer.writerow((
                        display_index // COLS + 1,
                        display_index % COLS + 1,
                        "Pad{:02d}".format(source_index + 1),
                        "{:.9g}".format(self.delta_reference_voltage[source_index]),
                        "{:.9g}".format(current_voltage[source_index]),
                        "{:.9g}".format(delta[source_index]),
                    ))
        except OSError as exc:
            messagebox.showerror("Save failed", str(exc))
            return
        self.status_var.set("Current ΔV saved: {}".format(path))

    def start_delta_recording(self):
        if self.delta_record_file is not None:
            messagebox.showinfo("Recording in progress", "The ΔV heatmap is already being recorded.")
            return
        path = filedialog.asksaveasfilename(
            parent=self.delta_window,
            title="Continuously record 64-channel ΔV",
            defaultextension=".csv",
            filetypes=(("CSV files", "*.csv"), ("All files", "*.*")),
        )
        if not path:
            return
        try:
            self.delta_record_file = open(path, "w", newline="", encoding="utf-8-sig")
            self.delta_record_writer = csv.writer(self.delta_record_file)
            self.delta_record_writer.writerow(("Reference Frame ID", self.delta_reference_frame_id))
            self.delta_record_writer.writerow(("Filter", self.active_filter_name()))
            self.delta_record_writer.writerow(("Input Range", self.range_var.get()))
            self.delta_record_writer.writerow(("Signal Inverted", self.invert_enabled.get()))
            self.delta_record_writer.writerow(
                ["time_s", "frame_id"] + ["Pad{:02d}_delta_V".format(index) for index in range(1, CHANNELS + 1)]
            )
            self.delta_record_start = time.perf_counter()
            self.delta_record_rows = 0
            self.delta_record_var.set("Recording ΔV: 64 channels")
            self.status_var.set("ΔV recording started: {}".format(path))
        except OSError as exc:
            if self.delta_record_file is not None:
                try:
                    self.delta_record_file.close()
                except OSError:
                    pass
            self.delta_record_file = None
            self.delta_record_writer = None
            messagebox.showerror("Cannot create file", str(exc))

    def write_delta_record_row(self, frame_id, delta):
        if self.delta_record_writer is None:
            return
        elapsed = time.perf_counter() - self.delta_record_start
        try:
            self.delta_record_writer.writerow(
                ["{:.6f}".format(elapsed), frame_id]
                + ["{:.9g}".format(value) for value in delta]
            )
            self.delta_record_rows += 1
            if self.delta_record_rows % 40 == 0:
                self.delta_record_file.flush()
                self.delta_record_var.set("Recording ΔV: {} frames".format(self.delta_record_rows))
        except OSError as exc:
            self.stop_delta_recording("ΔV recording error")
            messagebox.showerror("Recording error", str(exc))

    def stop_delta_recording(self, status_message=None):
        if self.delta_record_file is None:
            return
        try:
            self.delta_record_file.flush()
            self.delta_record_file.close()
        except OSError:
            pass
        rows = self.delta_record_rows
        self.delta_record_file = None
        self.delta_record_writer = None
        self.delta_record_start = None
        self.delta_record_rows = 0
        self.delta_record_var.set("ΔV recording stopped; {} frames saved".format(rows))
        if status_message:
            self.status_var.set(status_message)

    def create_heatmap(self, _event=None):
        self.heatmap.delete("all")
        self.cell_rects = []
        self.cell_texts = []
        width = max(300, self.heatmap.winfo_width())
        height = max(300, self.heatmap.winfo_height())
        size = max(240, min(width - 90, height - 70))
        cell = size / COLS
        left = (width - size) / 2
        top = 30
        self.heatmap_bounds = (left, top, cell)

        for row in range(ROWS):
            for col in range(COLS):
                display_index = row * COLS + col
                source_index = self.source_index_for_display(display_index)
                x0 = left + col * cell
                y0 = top + row * cell
                rect = self.heatmap.create_rectangle(
                    x0, y0, x0 + cell, y0 + cell,
                    fill="#1e293b", outline="#475569", width=1,
                )
                text = self.heatmap.create_text(
                    x0 + cell / 2, y0 + cell / 2,
                    text="Pad{:02d}\n0".format(source_index + 1),
                    fill="#f8fafc", font=("Consolas", max(8, int(cell / 8)), "bold"),
                    justify=tk.CENTER,
                )
                self.cell_rects.append(rect)
                self.cell_texts.append(text)

        for col in range(COLS):
            self.heatmap.create_text(
                left + (col + 0.5) * cell, top - 13,
                text="C{}".format(col + 1), fill="#cbd5e1",
            )
        for row in range(ROWS):
            self.heatmap.create_text(
                left - 22, top + (row + 0.5) * cell,
                text="R{}".format(row + 1), fill="#cbd5e1",
            )

    def select_cell(self, event):
        if self.heatmap_bounds is None:
            return
        left, top, cell = self.heatmap_bounds
        col = int((event.x - left) / cell)
        row = int((event.y - top) / cell)
        if 0 <= row < ROWS and 0 <= col < COLS:
            display_index = row * COLS + col
            self.selected_channel = self.source_index_for_display(display_index)
            self.trace.clear()
            if self.multi_curve_enabled.get():
                self.toggle_multi_channel(self.selected_channel)

    def redraw(self):
        if not self.cell_rects:
            self.create_heatmap()
        source_values = self.processed_values()
        display_values = [
            source_values[self.source_index_for_display(display_index)]
            for display_index in range(CHANNELS)
        ]
        vmin, vmax = self.display_limits(display_values)

        for display_index, value in enumerate(display_values):
            source_index = self.source_index_for_display(display_index)
            selected = source_index == self.selected_channel
            if self.multi_curve_enabled.get() and source_index in self.multi_selected_channels:
                multi_index = self.multi_selected_channels.index(source_index)
                outline = TRACE_COLORS[multi_index]
                outline_width = 4
            else:
                outline = "#ffffff" if selected else "#475569"
                outline_width = 3 if selected else 1
            self.heatmap.itemconfigure(
                self.cell_rects[display_index],
                fill=self.value_to_color(value, vmin, vmax),
                outline=outline,
                width=outline_width,
            )
            number = "{:.4f}".format(value) if self.unit_var.get() == "Voltage" else "{:.0f}".format(value)
            self.heatmap.itemconfigure(
                self.cell_texts[display_index],
                text="Pad{:02d}\n{}".format(source_index + 1, number),
            )

        selected_value = source_values[self.selected_channel]
        unit = "V" if self.unit_var.get() == "Voltage" else "code"
        self.selected_var.set("Pad{:02d}: {:.5g} {}".format(self.selected_channel + 1, selected_value, unit))
        self.draw_trace()
        self.draw_multi_trace()
        self.redraw_delta_heatmap()
        self.after(40, self.redraw)

    def display_limits(self, values):
        if self.auto_scale_enabled.get():
            if self.baseline_enabled.get():
                peak = max(1e-9, max(abs(value) for value in values))
                return -peak, peak
            vmin = min(values)
            vmax = max(values)
            if abs(vmax - vmin) < 1e-9:
                return vmin - 0.5, vmax + 0.5
            return vmin, vmax
        try:
            vmin = float(self.manual_min_var.get())
            vmax = float(self.manual_max_var.get())
            if vmax <= vmin:
                raise ValueError
            return vmin, vmax
        except ValueError:
            return -32768.0, 32767.0

    @staticmethod
    def value_to_color(value, vmin, vmax):
        ratio = (value - vmin) / max(1e-12, vmax - vmin)
        ratio = max(0.0, min(1.0, ratio))
        stops = (
            (0.00, (30, 58, 138)),
            (0.35, (14, 165, 233)),
            (0.55, (34, 197, 94)),
            (0.75, (250, 204, 21)),
            (1.00, (220, 38, 38)),
        )
        for index in range(len(stops) - 1):
            p0, c0 = stops[index]
            p1, c1 = stops[index + 1]
            if ratio <= p1:
                local = (ratio - p0) / (p1 - p0)
                rgb = tuple(round(c0[i] + (c1[i] - c0[i]) * local) for i in range(3))
                return "#{:02x}{:02x}{:02x}".format(*rgb)
        return "#dc2626"

    def draw_trace(self):
        canvas = self.trace_canvas
        canvas.delete("all")
        width = max(200, canvas.winfo_width())
        height = max(100, canvas.winfo_height())
        left, right, top, bottom = 55, width - 15, 20, height - 28
        canvas.create_rectangle(left, top, right, bottom, outline="#475569")
        canvas.create_text(
            left, 9, anchor="w",
            text="Live Pad{:02d} trace (last {} frames; filter: {})".format(
                self.selected_channel + 1, TRACE_LENGTH, self.active_filter_name(),
            ),
            fill="#e2e8f0",
        )

        values = list(self.trace)
        if len(values) < 2:
            canvas.create_text(width / 2, height / 2, text="Click any Pad to view its trace", fill="#94a3b8")
            return

        vmin = min(values)
        vmax = max(values)
        if abs(vmax - vmin) < 1e-12:
            vmin -= 0.5
            vmax += 0.5
        margin = (vmax - vmin) * 0.08
        vmin -= margin
        vmax += margin

        for fraction in (0.0, 0.5, 1.0):
            y = bottom - fraction * (bottom - top)
            value = vmin + fraction * (vmax - vmin)
            canvas.create_line(left, y, right, y, fill="#263244")
            canvas.create_text(left - 5, y, anchor="e", text="{:.4g}".format(value), fill="#94a3b8")

        points = []
        for index, value in enumerate(values):
            x = left + index * (right - left) / max(1, len(values) - 1)
            y = bottom - (value - vmin) * (bottom - top) / (vmax - vmin)
            points.extend((x, y))
        canvas.create_line(*points, fill="#38bdf8", width=2)

    def draw_multi_trace(self):
        canvas = self.multi_canvas
        if canvas is None:
            return
        try:
            if not canvas.winfo_exists():
                return
        except tk.TclError:
            return

        canvas.delete("all")
        width = max(400, canvas.winfo_width())
        height = max(260, canvas.winfo_height())
        left, right, top, bottom = 70, width - 20, 105, height - 40
        canvas.create_rectangle(left, top, right, bottom, outline="#475569")
        canvas.create_text(
            left, 16, anchor="w",
            text="Live multi-channel traces (last {} frames; shared y-axis; filter: {})".format(
                TRACE_LENGTH, self.active_filter_name(),
            ),
            fill="#e2e8f0", font=("Segoe UI", 11, "bold"),
        )

        for index, channel in enumerate(self.multi_selected_channels):
            display_index = display_to_source_index(channel, self.transpose_enabled.get())
            row = display_index // COLS + 1
            col = display_index % COLS + 1
            legend_x = left + (index % 4) * max(150, (right - left) / 4)
            legend_y = 42 + (index // 4) * 22
            color = TRACE_COLORS[index]
            canvas.create_line(legend_x, legend_y, legend_x + 22, legend_y, fill=color, width=3)
            canvas.create_text(
                legend_x + 28, legend_y, anchor="w",
                text="Pad{:02d} (R{}C{})".format(channel + 1, row, col), fill="#e2e8f0",
            )

        traces = [list(self.multi_traces[channel]) for channel in self.multi_selected_channels]
        all_values = [value for values in traces for value in values]
        if not self.multi_selected_channels:
            canvas.create_text(
                width / 2, height / 2,
                text="Click Pads in the main heatmap to view traces (up to {})".format(MAX_MULTI_TRACES), fill="#94a3b8",
            )
            return
        if not all_values:
            canvas.create_text(width / 2, height / 2, text="Waiting for acquisition data...", fill="#94a3b8")
            return

        vmin = min(all_values)
        vmax = max(all_values)
        if abs(vmax - vmin) < 1e-12:
            vmin -= 0.5
            vmax += 0.5
        margin = (vmax - vmin) * 0.08
        vmin -= margin
        vmax += margin

        for fraction in (0.0, 0.25, 0.5, 0.75, 1.0):
            y = bottom - fraction * (bottom - top)
            value = vmin + fraction * (vmax - vmin)
            canvas.create_line(left, y, right, y, fill="#263244")
            canvas.create_text(left - 7, y, anchor="e", text="{:.4g}".format(value), fill="#94a3b8")

        for index, values in enumerate(traces):
            if len(values) < 2:
                continue
            points = []
            first_history_index = TRACE_LENGTH - len(values)
            for value_index, value in enumerate(values):
                history_index = first_history_index + value_index
                x = left + history_index * (right - left) / max(1, TRACE_LENGTH - 1)
                y = bottom - (value - vmin) * (bottom - top) / (vmax - vmin)
                points.extend((x, y))
            canvas.create_line(*points, fill=TRACE_COLORS[index], width=2)

    def update_stats(self, values):
        mean = sum(values) / CHANNELS
        if self.unit_var.get() == "Voltage":
            text = "Min {:.4f} V    Max {:.4f} V    Mean {:.4f} V".format(min(values), max(values), mean)
        else:
            text = "Min {:.0f}    Max {:.0f}    Mean {:.1f}".format(min(values), max(values), mean)
        self.stats_var.set(text)

    def update_rate(self):
        now = time.perf_counter()
        elapsed = now - self.last_rate_time
        if elapsed > 0:
            fps = (self.frame_count - self.last_rate_frame_count) / elapsed
            self.fps_var.set("Measured frame rate: {:.1f} fps (target {:.0f})".format(fps, DEFAULT_FPS))
            self.last_rate_frame_count = self.frame_count
            self.last_rate_time = now

        if isinstance(self.worker, SerialWorker):
            self.bad_packets = self.worker.parser.bad_packets
            self.drop_var.set("Dropped frames: {}    Invalid packets: {}".format(self.dropped_frames, self.bad_packets))
        self.after(500, self.update_rate)

    def save_snapshot(self):
        path = filedialog.asksaveasfilename(
            title="Save current 64 channels",
            defaultextension=".csv",
            filetypes=(("CSV files", "*.csv"), ("All files", "*.*")),
        )
        if not path:
            return
        processed = self.processed_values()
        with open(path, "w", newline="", encoding="utf-8-sig") as output:
            writer = csv.writer(output)
            writer.writerow(("Frame ID", self.latest_frame_id))
            writer.writerow(("Display Orientation", "Transposed" if self.transpose_enabled.get() else "Original"))
            writer.writerow(("Filter", self.active_filter_name()))
            writer.writerow(("Input Range", self.range_var.get()))
            writer.writerow(("Baseline Subtracted", self.baseline_enabled.get()))
            writer.writerow(("Signal Inverted", self.invert_enabled.get()))
            writer.writerow(("Display Row", "Display Col", "Pad", "Raw ADC Code", "Displayed Value", "Unit"))
            unit = "V" if self.unit_var.get() == "Voltage" else "ADC code"
            for display_index in range(CHANNELS):
                source_index = self.source_index_for_display(display_index)
                writer.writerow((
                    display_index // COLS + 1,
                    display_index % COLS + 1,
                    "Pad{:02d}".format(source_index + 1),
                    self.latest_raw[source_index],
                    "{:.8g}".format(processed[source_index]),
                    unit,
                ))
        self.status_var.set("Saved {}".format(path))

    def start_recording(self):
        if self.record_file is not None:
            messagebox.showinfo("Recording in progress", "Stop the current recording first.")
            return
        path = filedialog.asksaveasfilename(
            title="Continuously record 64-channel raw and processed data",
            defaultextension=".csv",
            filetypes=(("CSV files", "*.csv"), ("All files", "*.*")),
        )
        if not path:
            return
        try:
            self.record_file = open(path, "w", newline="", encoding="utf-8-sig")
            self.record_writer = csv.writer(self.record_file)
            unit = "V" if self.unit_var.get() == "Voltage" else "ADC code"
            self.record_writer.writerow(("Unit", unit))
            self.record_writer.writerow(("Input Range", self.range_var.get()))
            self.record_writer.writerow(("Baseline Subtracted", self.baseline_enabled.get()))
            self.record_writer.writerow(("Signal Inverted", self.invert_enabled.get()))
            self.record_writer.writerow(("Filter", self.active_filter_name()))
            columns = ["time_s", "frame_id"]
            for index in range(1, CHANNELS + 1):
                columns.extend(("Pad{}_raw".format(index), "Pad{}_value".format(index)))
            self.record_writer.writerow(columns)
            self.record_start = time.perf_counter()
            self.record_rows = 0
            self.record_var.set("Recording: {}".format(path))
        except OSError as exc:
            self.record_file = None
            self.record_writer = None
            messagebox.showerror("Cannot create file", str(exc))

    def write_record_row(self, frame_id, raw_values, processed):
        if self.record_writer is None:
            return
        elapsed = time.perf_counter() - self.record_start
        try:
            row = ["{:.6f}".format(elapsed), frame_id]
            for channel in range(CHANNELS):
                row.extend((raw_values[channel], "{:.8g}".format(processed[channel])))
            self.record_writer.writerow(row)
            self.record_rows += 1
            if self.record_rows % 40 == 0:
                self.record_file.flush()
                self.record_var.set("Recording: {} frames".format(self.record_rows))
        except OSError as exc:
            self.stop_recording()
            messagebox.showerror("Recording error", str(exc))

    def stop_recording(self):
        if self.record_file is not None:
            try:
                self.record_file.flush()
                self.record_file.close()
            except OSError:
                pass
        rows = self.record_rows
        self.record_file = None
        self.record_writer = None
        self.record_start = None
        self.record_rows = 0
        self.record_var.set("Recording stopped; {} frames saved".format(rows))

    def close_app(self):
        self.disconnect(set_status=False)
        self.stop_delta_multi_recording()
        self.stop_delta_recording()
        self.stop_multi_recording()
        self.stop_recording()
        self.destroy()


if __name__ == "__main__":
    ViewerApp().mainloop()

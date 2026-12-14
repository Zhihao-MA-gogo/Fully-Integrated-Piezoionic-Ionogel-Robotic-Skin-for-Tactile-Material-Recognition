# Host software

Python source code for the 8×8 tactile array and the robotic tactile palm.

| Entry point | Purpose |
| --- | --- |
| [`tactile_array_8x8_viewer.py`](tactile_array_8x8_viewer.py) | Receive 64-channel tactile data, display the 8×8 array and live traces, and record raw or processed signals. |
| [`robotic_hand_tactile_workbench.py`](robotic_hand_tactile_workbench.py) | Coordinate robotic-hand acquisition, record tactile signals without feedback, review and annotate trials, and export palm visualizations. |

The workbench uses `experiment_core.py`, `palm_paper_viewer.py`, `palm_data.py`, `palm_plot.py`, and `palm_layout.json`. Keep these files in the same directory as its entry point.

## Acquisition modes

- **Robot acquisition** sends the configured hand motion commands while recording tactile signals. This label does not imply closed-loop force control.
- **Acquisition (no feedback)** records tactile signals and provides stage prompts without sending hand motion commands. Stage timestamps indicate prompts, not detected contact or observed motion.

The legacy internal mode identifier `human` is retained for compatibility with existing trial files and motion plans. It is displayed as **Acquisition (no feedback)** in the interface.

## External dependencies

The array viewer uses Python with Tkinter and pyserial. The workbench additionally uses NumPy and Matplotlib. Control of a real robotic hand requires the separately supplied Aero Hand SDK, importable as `aero_open_sdk`. The SDK is not included here; simulation, offline review, and acquisition without hand control do not require it.

From this directory, launch the desired entry point with Python:

```bash
python tactile_array_8x8_viewer.py
python robotic_hand_tactile_workbench.py
```

These are alternative launch commands for the two applications. The workbench starts with simulation selected and does not automatically connect to hardware. Use the protocol settings appropriate to your experiment; the built-in default plan is not a fixed reproduction of the manuscript acquisition schedule.

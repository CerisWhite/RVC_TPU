#!/usr/bin/env python3
"""NiceGUI Web UI for RVC TPU pipeline."""

import argparse
import asyncio
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from nicegui import ui, app, run


def list_projects():
    p = Path("project")
    if not p.exists():
        return []
    return sorted(d.name for d in p.iterdir() if d.is_dir())


def projects_with_checkpoints():
    results = []
    for name in list_projects():
        cp = Path("project", name, "checkpoints")
        if cp.exists() and any(cp.glob("*.pth")):
            results.append(name)
    return results


async def run_command(cmd: list[str], log: ui.log, status: ui.label, btn=None, proc_holder=None):
    status.text = "Running..."
    status.classes(replace="text-yellow-500")
    if btn:
        btn.disable()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if proc_holder is not None:
        proc_holder["proc"] = proc
    try:
        while True:
            line = await run.io_bound(proc.stdout.readline)
            if not line and proc.poll() is not None:
                break
            if line:
                log.push(line.rstrip())
    finally:
        if proc_holder is not None:
            proc_holder["proc"] = None
        if btn:
            btn.enable()
    rc = proc.returncode
    if rc == 0:
        status.text = "Done"
        status.classes(replace="text-green-500")
    else:
        status.text = f"Error (exit {rc})"
        status.classes(replace="text-red-500")


@ui.page("/")
def index():
    ui.dark_mode()

    with ui.tabs().classes("w-full") as tabs:
        tab_pre = ui.tab("Preprocess")
        tab_ext = ui.tab("Extract")
        tab_train = ui.tab("Train")
        tab_infer = ui.tab("Inference")

    with ui.tab_panels(tabs, value=tab_pre).classes("w-full max-w-4xl mx-auto"):
        # ── Tab 1: Preprocess ──
        with ui.tab_panel(tab_pre):
            ui.label("Preprocess Audio").classes("text-xl font-bold")
            project_name = ui.input("Project name", value="my_voice")
            sample_rate = ui.number("Sample rate", value=44100, min=8000, max=48000, step=100)
            chunk_len = ui.number("Target chunk length (s)", value=3.7, min=0.5, max=30.0, step=0.1)

            upload_dir = tempfile.mkdtemp(prefix="rvc_upload_")
            uploaded_files = []

            def handle_upload(e):
                dst = os.path.join(upload_dir, e.name)
                with open(dst, "wb") as f:
                    f.write(e.content.read())
                uploaded_files.append(dst)
                pre_log.push(f"Uploaded: {e.name}")

            ui.upload(
                label="Upload audio files (.wav, .mp3, .flac, .ogg, .m4a)",
                multiple=True,
                auto_upload=True,
                on_upload=handle_upload,
            ).props('accept=".wav,.mp3,.flac,.ogg,.m4a"')

            pre_status = ui.label("Idle").classes("text-gray-400")
            pre_log = ui.log(max_lines=200).classes("w-full h-64")

            async def do_preprocess():
                if not uploaded_files:
                    ui.notify("Upload audio files first", type="warning")
                    return
                cmd = [
                    "python", "preprocess.py",
                    "--project", project_name.value,
                    "--dataset", upload_dir,
                    "--sample_rate", str(int(sample_rate.value)),
                    "--chunk_length", str(chunk_len.value),
                ]
                await run_command(cmd, pre_log, pre_status, pre_btn)
                # refresh project lists
                ext_project.set_options(list_projects())
                train_project.set_options(list_projects())

            pre_btn = ui.button("Preprocess", on_click=do_preprocess)

        # ── Tab 2: Extract ──
        with ui.tab_panel(tab_ext):
            ui.label("Feature Extraction").classes("text-xl font-bold")
            ext_project = ui.select(label="Project", options=list_projects()).classes("w-64")
            ext_f0 = ui.select(label="F0 method", options=["crepe", "pyin", "zero"], value="crepe").classes("w-64")
            ext_status = ui.label("Idle").classes("text-gray-400")
            ext_log = ui.log(max_lines=200).classes("w-full h-64")

            async def do_extract():
                if not ext_project.value:
                    ui.notify("Select a project", type="warning")
                    return
                cmd = [
                    "python", "extract.py",
                    "--project", ext_project.value,
                    "--f0_method", ext_f0.value,
                ]
                await run_command(cmd, ext_log, ext_status, ext_btn)
                infer_project.set_options(projects_with_checkpoints())

            ext_btn = ui.button("Extract", on_click=do_extract)

        # ── Tab 3: Train ──
        with ui.tab_panel(tab_train):
            ui.label("Training").classes("text-xl font-bold")
            train_project = ui.select(label="Project", options=list_projects()).classes("w-64")
            train_sr = ui.select(label="Target sample rate", options=["32k", "40k", "48k"], value="40k").classes("w-64")
            train_epochs = ui.number("Epochs", value=100, min=1, max=10000, step=1)
            train_save = ui.number("Save frequency (epochs)", value=10, min=1, max=1000, step=1)
            train_status = ui.label("Idle").classes("text-gray-400")
            train_log = ui.log(max_lines=500).classes("w-full h-80")
            train_proc = {"proc": None}

            async def do_train():
                if not train_project.value:
                    ui.notify("Select a project", type="warning")
                    return
                cmd = [
                    "python", "train.py",
                    "--project", train_project.value,
                    "--sample_rate", train_sr.value,
                    "--epochs", str(int(train_epochs.value)),
                    "--save_every", str(int(train_save.value)),
                ]
                await run_command(cmd, train_log, train_status, train_btn, train_proc)
                infer_project.set_options(projects_with_checkpoints())

            def stop_training():
                if train_proc["proc"] and train_proc["proc"].poll() is None:
                    train_proc["proc"].terminate()
                    train_log.push("Training interrupted by user.")
                    train_status.text = "Stopped"
                    train_status.classes(replace="text-orange-500")

            with ui.row():
                train_btn = ui.button("Train", on_click=do_train)
                ui.button("Stop", on_click=stop_training, color="red")

        # ── Tab 4: Inference ──
        with ui.tab_panel(tab_infer):
            ui.label("Inference").classes("text-xl font-bold")
            infer_project = ui.select(label="Project", options=projects_with_checkpoints()).classes("w-64")
            infer_f0 = ui.select(label="F0 method", options=["crepe", "pyin"], value="crepe").classes("w-64")
            pitch = ui.slider(min=-12, max=12, value=0, step=1).props("label-always")
            ui.label("Pitch transpose (semitones)")
            index_rate = ui.slider(min=0.0, max=1.0, value=0.0, step=0.05).props("label-always")
            ui.label("Index rate")

            infer_upload_dir = tempfile.mkdtemp(prefix="rvc_infer_")
            infer_input = {"path": None}

            def handle_infer_upload(e):
                dst = os.path.join(infer_upload_dir, e.name)
                with open(dst, "wb") as f:
                    f.write(e.content.read())
                infer_input["path"] = dst
                infer_log.push(f"Input: {e.name}")

            ui.upload(
                label="Upload input audio",
                auto_upload=True,
                on_upload=handle_infer_upload,
            ).props('accept=".wav,.mp3,.flac,.ogg,.m4a"')

            infer_status = ui.label("Idle").classes("text-gray-400")
            infer_log = ui.log(max_lines=200).classes("w-full h-48")
            audio_container = ui.column()

            async def do_infer():
                if not infer_project.value:
                    ui.notify("Select a project", type="warning")
                    return
                if not infer_input["path"]:
                    ui.notify("Upload an input audio file", type="warning")
                    return
                out_path = os.path.join(infer_upload_dir, "output.wav")
                cmd = [
                    "python", "inference.py",
                    "--project", infer_project.value,
                    "--input", infer_input["path"],
                    "--output", out_path,
                    "--transpose", str(int(pitch.value)),
                    "--f0_method", infer_f0.value,
                    "--index_rate", str(index_rate.value),
                ]
                await run_command(cmd, infer_log, infer_status, infer_btn)
                if os.path.exists(out_path):
                    audio_container.clear()
                    with audio_container:
                        ui.audio(out_path)
                        ui.link("Download", f"/download/{os.path.basename(out_path)}")
                    # serve the file
                    app.add_static_files("/download", infer_upload_dir)

            infer_btn = ui.button("Convert", on_click=do_infer)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--host", type=str, default="0.0.0.0")
    args = parser.parse_args()
    ui.run(port=args.port, host=args.host, title="RVC TPU", reload=False)

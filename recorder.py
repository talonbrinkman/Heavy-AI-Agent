import time
import threading
import numpy as np
import cv2
from mss import mss
from pynput import keyboard, mouse
from pathlib import Path
import sys

preview = False
forceSaveFrames = 6000
chunkIndex = 0
fps = 30
monitorWidth = 2560
monitorHeight = 1440
frameWidth = 640 #1/3 1920x1080
frameHeight = 360
monitorIndex = 1
outputDirectory = Path(__file__).resolve().parent / "recordings"
outputDirectory.mkdir(exist_ok=True)

trackedKeys = [
    "w", "a", "s", "d",
    "space", "shift", "ctrl",
    "r", "q", "e",
    "1", "2", "3"
]
keyState = {k: 0 for k in trackedKeys}
mouseButtons = {
    "left": 0,
    "right": 0
}
mouseDx = 0.0
mouseDy = 0.0

recordingActive = False
programRunning = True

frames = []
actions = []
lock = threading.Lock()

def center_crop(monitor, cropW, cropH):
    return {
        "left": monitor["left"] + (monitor["width"] - cropW) // 2,
        "top": monitor["top"] + (monitor["height"] - cropH) // 2,
        "width": cropW,
        "height": cropH
    }

def on_key_press(key):
    global recordingActive, preview, programRunning
    try:
        k = key.char.lower()
    except AttributeError:
        k = str(key).replace("Key.", "")
    if k == "[":
        if not recordingActive:
            print("\nRecording STARTED\n")
            frames.clear()
            actions.clear()
            recordingActive = True
        return
    if k == "]":
        if recordingActive:
            print("\nRecording STOPPED\n")
            recordingActive = False
            save()
        return
    if k == ";":
        preview = not preview
    if k == "'":
        print("\nExiting program\n")
        programRunning = False
        return False
    if k in keyState:
        keyState[k] = 1

def on_key_release(key):
    try:
        k = key.char.lower()
    except AttributeError:
        k = str(key).replace("Key.", "")

    if k in keyState:
        keyState[k] = 0

def on_mouse_move(x, y):
    global mouseDx, mouseDy
    with lock:
        dx = x - on_mouse_move.lastX
        dy = y - on_mouse_move.lastY
        mouseDx += dx
        mouseDy += dy
        on_mouse_move.lastX = x
        on_mouse_move.lastY = y

def on_mouse_click(x, y, button, pressed):
    if button == mouse.Button.left:
        mouseButtons["left"] = int(pressed)
    elif button == mouse.Button.right:
        mouseButtons["right"] = int(pressed)

on_mouse_move.lastX = 0
on_mouse_move.lastY = 0

def record_loop():
    global mouseDx, mouseDy, programRunning, chunkIndex

    sct = mss()
    base = sct.monitors[monitorIndex]
    monitor = center_crop(base, monitorWidth, monitorHeight)

    frameInterval = 1.0 / fps
    frameBudgetMs = frameInterval * 1000.0

    frameCount = 0

    print("[ = Start ] = Stop ; = Preview ' = Quit")

    if preview:
        cv2.namedWindow("TF2 Recorder Preview", cv2.WINDOW_NORMAL)

    while programRunning:
        loopStart = time.perf_counter()

        raw = np.array(sct.grab(monitor))#BGRA
        frame = raw[:, :, :3]#BGR
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = cv2.resize(
            frame,
            (frameWidth, frameHeight),
            interpolation=cv2.INTER_AREA
        )

        if preview:
            cv2.imshow(
                "TF2 Recorder Preview",
                cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            )
            if cv2.waitKey(1) & 0xFF == 27:
                programRunning = False
                break
        
        if not recordingActive:
            time.sleep(0.01)
            continue

        with lock:
            dx = mouseDx
            dy = mouseDy
            mouseDx = 0.0
            mouseDy = 0.0

        actionVector = []
        pressedKeys = []

        for k in trackedKeys:
            val = keyState[k]
            actionVector.append(val)
            if val:
                pressedKeys.append(k)

        actionVector.append(mouseButtons["left"])
        actionVector.append(mouseButtons["right"])
        actionVector.extend([dx, dy])

        frameChw = np.transpose(frame, (2, 0, 1))
        frames.append(frameChw.astype(np.uint8))
        actions.append(np.array(actionVector, dtype=np.float16))

        frameCount += 1
        if frameCount % forceSaveFrames == 0:
            print(f"\nAuto-saving at {frameCount} frames")
            save(chunked=True)
        elapsed = time.perf_counter() - loopStart
        elapsedMs = elapsed * 1000.0
        slackMs = frameBudgetMs - elapsedMs

        sys.stdout.write(
            f"\rFrames: {frameCount:6d} | "
            f"Frame: {elapsedMs:6.2f} ms | "
            f"Budget: {frameBudgetMs:6.2f} ms | "
            f"Slack: {slackMs:6.2f} ms | "
            f"LMB:{mouseButtons['left']} "
            f"RMB:{mouseButtons['right']} | "
            f"dx:{dx:7.1f} dy:{dy:7.1f} | "
            f"Keys:{pressedKeys}"
        )
        sys.stdout.flush()

        if slackMs > 0:
            time.sleep(slackMs / 1000.0)

    if preview:
        cv2.destroyAllWindows()

    print("\nProgram terminated.")
def save(chunked=False):
    global chunkIndex

    if len(frames) == 0:
        print("[WARN] No frames recorded, skipping save.")
        return

    timestamp = time.strftime("%Y%m%d_%H%M%S")

    suffix = f"_chunk{chunkIndex:03d}" if chunked else ""
    path = outputDirectory / f"episode_{timestamp}{suffix}.npz"

    framesNp = np.stack(frames)
    actionsNp = np.stack(actions)

    np.savez_compressed(
        path,
        frames=framesNp,
        actions=actionsNp,
        fps=fps,
        resolution=(frameWidth, frameHeight),
        action_format=[
            *trackedKeys,
            "mouse_left",
            "mouse_right",
            "mouseDx",
            "mouseDy"
        ]
    )

    print(f"\nSaved recording to {path}")
    print(f"Frames: {len(frames)} | Action dim: {actionsNp.shape[1]}")

    if chunked:
        frames.clear()
        actions.clear()
        chunkIndex += 1

if __name__ == "__main__":
    kbListener = keyboard.Listener(
        on_press=on_key_press,
        on_release=on_key_release
    )

    msListener = mouse.Listener(
        on_move=on_mouse_move,
        on_click=on_mouse_click
    )

    kbListener.start()
    msListener.start()

    record_loop()

    kbListener.join()
    msListener.join()

import time
import threading
import numpy as np
import cv2
from mss import mss
from pynput import keyboard, mouse
from pynput.keyboard import Key
import torch
import torch.nn as nn
from pathlib import Path
import ctypes

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
modelPath = Path(__file__).resolve().parent/"models"/"tf2_model_trainingTime13h_2m_58s_loss0.064749_epochs48_stack10_parameters189508913.pth"
frameWidth = 640
frameHeight = 360
frameStack = 10
recordFps = 30
mouseDeltaScale = 50.0
trackedKeys = [
    "space",
    "shift",
    "ctrl",
    "w",
    "a",
    "s",
    "d",
    "r",
    "q",
    "e",
    "1",
    "2",
    "3"
]
keyMap = {
    "space": Key.space,
    "shift": Key.shift,
    "ctrl": Key.ctrl,
    "w": "w",
    "a": "a",
    "s": "s",
    "d": "d",
    "r": "r",
    "q": "q",
    "e": "e",
    "1": "1",
    "2": "2",
    "3": "3"
}

class MOUSEINPUT(ctypes.Structure):
    _fields_ = [("dx", ctypes.c_long),
                ("dy", ctypes.c_long),
                ("mouseData", ctypes.c_ulong),
                ("dwFlags", ctypes.c_ulong),
                ("time", ctypes.c_ulong),
                ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong))]

class INPUT(ctypes.Structure):
    class _INPUT(ctypes.Union):
        _fields_ = [("mi", MOUSEINPUT)]
    _anonymous_ = ("_input",)
    _fields_ = [("type", ctypes.c_ulong), ("_input", _INPUT)]

inputMouse = 0
mouseeventfMove = 0x0001
mouseeventfAbsolute = 0x8000

sendInput = ctypes.windll.user32.SendInput

def move_mouse(dx, dy):
    mi = MOUSEINPUT(dx=int(dx), dy=int(dy),
                    mouseData=0,
                    dwFlags=mouseeventfMove,
                    time=0,
                    dwExtraInfo=None)
    inp = INPUT(type=inputMouse, mi=mi)
    sendInput(1, ctypes.byref(inp), ctypes.sizeof(inp))

actionDim = len(trackedKeys) + 2 + 2

running = False
programRunning = True
lock = threading.Lock()

class TF2Net(nn.Module):
    def __init__(self, inputChannels, actionDim):
        super().__init__()

        self.cnn = nn.Sequential(
            nn.Conv2d(inputChannels, 32, 8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=1),
            nn.ReLU(),
            nn.Flatten()
        )

        with torch.no_grad():
            dummy = torch.zeros(1, inputChannels, frameHeight, frameWidth)
            cnnOut = self.cnn(dummy).shape[1]

        self.fc = nn.Sequential(
            nn.Linear(cnnOut, 512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, actionDim)
        )

    def forward(self, x):
        return self.fc(self.cnn(x))
def on_key_press(key):
    global running, programRunning
    try:
        k = key.char.lower()
    except AttributeError:
        k = str(key).replace("Key.", "")
    if k == "[":
        running = True
    elif k == "]":
        running = False
    elif k == "'":
        programRunning = False
        return False
def on_key_release(key):
    pass
def main():
    global running

    model = TF2Net(frameStack*3, actionDim).to(device)
    model.load_state_dict(torch.load(modelPath, map_location=device))
    model.eval()
    
    sct = mss()
    monitor = sct.monitors[1]

    kbController = keyboard.Controller()
    msController = mouse.Controller()

    frameBuffer = []

    print("Press [ to start, ] to stop, ' to quit.")

    while programRunning:
        loopStart = time.time()

        raw = np.array(sct.grab(monitor))
        frame = cv2.cvtColor(raw[:, :, :3], cv2.COLOR_BGR2RGB)
        frame = cv2.resize(frame, (frameWidth, frameHeight))
        frameBuffer.append(frame.astype(np.float32)/255.0)
        if len(frameBuffer) > frameStack:
            frameBuffer.pop(0)

        if running and len(frameBuffer) == frameStack:
            inputFrames = np.stack(frameBuffer, axis=0)  #[stack, H, W, C]
            inputFrames = np.transpose(inputFrames, (0, 3, 1, 2))  #[stack, C, H, W]
            inputFrames = inputFrames.reshape(1, -1, frameHeight, frameWidth)  #[1, C*stack, H, W]
            inputTensor = torch.from_numpy(inputFrames).to(device)

            with torch.no_grad():
                output = model(inputTensor).cpu().numpy()[0]

            pressedKeys = []
            for i, keyName in enumerate(trackedKeys):
                keyObj = keyMap[keyName]
                try:
                    if output[i] > 0.5:
                        kbController.press(keyObj)
                        pressedKeys.append(keyName)
                    else:
                        kbController.release(keyObj)
                except Exception:
                    pass

            if output[len(trackedKeys)] > 0.5:
                msController.press(mouse.Button.left)
            else:
                msController.release(mouse.Button.left)
            if output[len(trackedKeys)+1] > 0.5:
                msController.press(mouse.Button.right)
            else:
                msController.release(mouse.Button.right)

            mouseSensitivity = 10
            dxRaw, dyRaw = float(output[-2] * mouseDeltaScale * mouseSensitivity), float(output[-1] * mouseDeltaScale * mouseSensitivity)

            if dxRaw != 0 or dyRaw != 0:
                move_mouse(dxRaw, dyRaw)

            mouseState = {
                "left": bool(output[len(trackedKeys)] > 0.5),
                "right": bool(output[len(trackedKeys)+1] > 0.5),
                "dx_raw": round(dxRaw, 2),
                "dy_raw": round(dyRaw, 2),
            }
            print(f"Keys: {pressedKeys} | Mouse: {mouseState}", end="\r")

        elapsed = time.time() - loopStart
        time.sleep(max(0, 1.0/recordFps - elapsed))

if __name__ == "__main__":
    kbListener = keyboard.Listener(
        on_press=on_key_press,
        on_release=on_key_release
    )
    kbListener.start()

    main()

    kbListener.join()
    print("\nProgram exited.")

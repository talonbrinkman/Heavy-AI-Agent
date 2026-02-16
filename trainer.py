import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from pathlib import Path
import time
from tqdm import tqdm

startTime = time.time()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
resumeModel = "tf2_model_trainingTime8h_47m_2s_loss0.149851_epochs19_stack10_parameters189508913.pth"
recordingsDirectory = Path(__file__).resolve().parent / "recordings"
modelDirectory = Path(__file__).resolve().parent / "models"
modelDirectory.mkdir(exist_ok=True)
frameWidth = 640
frameHeight = 360
frameStack = 10
mouseDeltaScale = 50.0
batchSize = 1
epochs = 30
lr = 1e-4

class SingleFileTF2Dataset(Dataset):
    def __init__(self, recordingsPath, frameStack=4):
        self.frameStack = frameStack
        self.files = sorted(Path(recordingsPath).glob("*.npz"))

        self.idxMap = []
        self.fileLengths = []

        for fIdx, f in enumerate(tqdm(self.files, desc="Scanning files", unit="file", ncols=150)):
            try:
                npz = np.load(f)
            except Exception as e:
                print(f"Skipping corrupted file: {f.name} ({e})")
                continue
            T = npz['frames'].shape[0]
            npz.close()
            self.fileLengths.append(T)
            for i in range(frameStack - 1, T):
                self.idxMap.append((fIdx, i))

        self.currentFileIdx = None
        self.frames = None
        self.actions = None

        npz = np.load(self.files[0])
        self.actionDim = npz['actions'].shape[1]
        npz.close()

    def __len__(self):
        return len(self.idxMap)

    def _load_file(self, fileIdx):
        if self.currentFileIdx == fileIdx:
            return

        npz = np.load(self.files[fileIdx])
        self.frames = npz['frames']
        self.actions = npz['actions']
        self.actions[:, -2:] /= mouseDeltaScale
        npz.close()
        self.currentFileIdx = fileIdx

    def __getitem__(self, idx):
        fileIdx, i = self.idxMap[idx]
        self._load_file(fileIdx)

        start = i - self.frameStack + 1
        stack = self.frames[start:i + 1]
        stacked = stack.reshape(self.frameStack * stack.shape[1], stack.shape[2], stack.shape[3])

        return torch.from_numpy(stacked), torch.from_numpy(self.actions[i])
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

def saveModel(model, avgLoss, epoch, totalParams, previousTrainingSeconds):
    currentTrainingSeconds = time.time() - startTime
    totalTrainingSeconds = previousTrainingSeconds + currentTrainingSeconds
    trainingTimeStr = formatSeconds(totalTrainingSeconds)
    filename = (
        f"tf2_model_trainingTime{trainingTimeStr}_"
        f"loss{avgLoss:.6f}_"
        f"epochs{epoch}_"
        f"stack{frameStack}_"
        f"parameters{totalParams}.pth"
    )
    torch.save(model.state_dict(), modelDirectory / filename)
    print(f"Saved model: {filename}", flush=True)
def parseEpoch(filename):
    try:
        for part in filename.split("_"):
            if part.startswith("epochs"):
                return int(part.replace("epochs", ""))
    except Exception:
        pass
    return 0
def parseTrainingTime(filename):
    try:
        for part in filename.split("_"):
            if "h" in part and "m" in part and "s" in part:
                h, m, s = part.replace("h", "").replace("m", "").replace("s", "").split("_")
                return int(h) * 3600 + int(m) * 60 + int(s)
    except Exception:
        pass
    return 0
def formatSeconds(seconds):
    hours, remainder = divmod(int(seconds), 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours}h_{minutes}m_{seconds}s"
def main():
    print("Current device:", torch.cuda.get_device_name(torch.cuda.current_device()))
    print("Batch Size:", batchSize, "| Frame Stack:", frameStack)

    dataset = SingleFileTF2Dataset(recordingsDirectory, frameStack)

    dataloader = DataLoader(
        dataset,
        batchSize=batchSize,
        shuffle=False,
        num_workers=2,#important for Windows (0)
        pin_memory=True,
        persistent_workers=True
    )

    inputChannels = frameStack * 3
    model = TF2Net(inputChannels, dataset.actionDim).to(device)
    startEpoch = 0
    if resumeModel is not None:
        resumePath = modelDirectory / resumeModel
        if resumePath.exists():
            print(f"Resuming from model: {resumeModel}")
            model.load_state_dict(torch.load(resumePath, map_location=device))

            startEpoch = parseEpoch(resumeModel)
            previousTrainingSeconds = parseTrainingTime(resumeModel)

            print(f"Resuming at epoch {startEpoch}")
            print(f"Previous training time: {formatSeconds(previousTrainingSeconds)}")
        else:
            print(f"Resume model not found: {resumePath}")
    totalParams = sum(p.numel() for p in model.parameters())
    print(f"Total Parameters: {totalParams:,}")
    optimizer = optim.Adam(model.parameters(), lr=lr)

    nBinary = dataset.actionDim - 2
    criterionBinary = nn.BCEWithLogitsLoss()
    criterionCont = nn.MSELoss()

    scaler = torch.amp.GradScaler()
    for epoch in tqdm(range(startEpoch, startEpoch + epochs), desc="epochs", unit="epoch", ncols=150):
        model.train()
        runningLoss = 0.0
        for fileIdx, filePath in enumerate(tqdm(dataset.files, desc="Files", unit="file", ncols=150, leave=False)):
            dataset._load_file(fileIdx)
            T = dataset.fileLengths[fileIdx]
            for i in tqdm(range(dataset.frameStack - 1, T, batchSize),
                        desc=f"Frames in file {fileIdx+1}", unit="frame", ncols=150, leave=False):

                batchIndices = range(i, min(i + batchSize, T))
                framesBatch = []
                actionsBatch = []

                for idx in batchIndices:
                    start = idx - dataset.frameStack + 1
                    stack = dataset.frames[start:idx + 1]
                    stacked = stack.reshape(dataset.frameStack * stack.shape[1], stack.shape[2], stack.shape[3])
                    framesBatch.append(stacked)
                    actionsBatch.append(dataset.actions[idx])

                framesBatch = torch.tensor(np.stack(framesBatch), dtype=torch.float16).to(device) / 255.0
                actionsBatch = torch.tensor(np.stack(actionsBatch), dtype=torch.float16).to(device)

                optimizer.zero_grad(set_to_none=True)

                with torch.amp.autocast(device_type='cuda'):
                    mouseWeight = 10  #3–10
                    outputs = model(framesBatch)
                    lossBinary = criterionBinary(outputs[:, :nBinary], actionsBatch[:, :nBinary])
                    lossCont = criterionCont(outputs[:, -2:], actionsBatch[:, -2:])
                    loss = lossBinary + mouseWeight * lossCont
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                runningLoss += loss.item() * framesBatch.size(0)
        avgLoss = runningLoss / sum(dataset.fileLengths)
        print(f"Epoch {epoch+1}/{epochs} | Loss: {avgLoss:.6f}", flush=True)
        saveModel(model, avgLoss, epoch, totalParams, previousTrainingSeconds)

if __name__ == "__main__":
    main()

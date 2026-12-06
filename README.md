# hand-gesture-controller
This is a python program that uses open cv and google hand landmarker model to track a person's hand and perform different actions such as moving cursor and clicking in the user's computer according to the user's hand gesture.

## Project Structure

```text
main/
├── hand_gesture_controller/               
│   ├── code/
|   |   └── main.py                   # Program file
│   └── hand_landmarker_model/
|       ├── README.md
|       └── hand_landmarker.task      # Google hand landmarker model  
├── .gitignore          
├── LICENCE
├── README.md                         # This file
└──requirements.txt                   # All the libraries used in the project
```

<br>
<br>

## How To Run

1. Clone the repository:
```bash
git clone https://github.com/Safal027/hand_gesture_controller.git
cd hand_gesture_controller
```
<br>

2. Install the dependencies:
```bash
pip install -r requirements.txt
```
<br>

3. Download the 'hand_landmarker.task' model file from [README](https://github.com/Safal027/hand_gesture_controller/blob/main/hand_gesture_controller/hand_landmarker_model/README.md), or you can completely skip this step since the program automatically downloads the model file in its first run if you have internet.
<br>

4. From the repository root:
```bash
python hand_gesture_controller/code/main.py
```
<br>

**OR**

You can directly download and run the '.exe' file from the [Releases](https://github.com/Safal027/hand_gesture_controller/releases/tag/v1)

<br>
<br>

## Gestures
```text
Move Cursor: Hold your thumb tip and middle fingertip together.

Left Click: Pinch your thumb tip and index fingertip together, then release.

Right Click: Pinch your thumb tip and ring fingertip together, then release.

Scroll Down: Touch your thumb tip to the middle joint of your middle finger.

Scroll Up: Touch your thumb tip to the middle joint of your ring finger.

Copy & Paste: Pinch your thumb tip and pinky fingertip together, then release. The first pinch copies (`Ctrl/Cmd + C`), and the second pinch pastes (`Ctrl/Cmd + V`).
```

<br>
<br>

**Thank You!**

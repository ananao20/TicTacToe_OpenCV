MediaPipe Tic-Tac-Toe (Hand-Gesture Controlled)

Play tic-tac-toe against an unbeatable AI using your webcam and simple hand gestures.
Point with your index fingertip to hover a cell, then pinch your thumb + index to place your move.

✨ Features

Hands-free control with MediaPipe Hands + OpenCV.

Unbeatable AI using minimax with alpha–beta pruning.

Auto-fit UI: the board sizes itself to your actual camera frame (no clipping).

Debounced “pinch” detection for stable selections.

🖥️ Demo

![alt text](image.png)
![alt text](image-1.png)
![alt text](image-2.png)
![alt text](image-3.png)
![alt text](image-4.png)

📦 Requirements

Python 3.9+ (3.10/3.11 work great)

Webcam

pip install opencv-python mediapipe numpy


Tip (Windows): If you have multiple Python versions, use py -m pip install ....

🚀 Quick Start

Clone or download this repo.

Install dependencies (above).

Run:

python mediapipe_tictactoe.py


When the window opens, make sure your hand is visible to the camera.

🕹️ Controls

Hover: Move your index fingertip over a cell to highlight it.

Place X: Pinch your thumb + index (bring tips together) while hovering a cell.

Reset: Press R.

Quit: Press Q or Esc.

HUD text at the top shows whose turn it is and the game result.

⚙️ How It Works

Hand tracking: MediaPipe Hands detects 21 landmarks per hand.

Cursor: We use the index fingertip (landmark 8) as a pointer.

Pinch detection: We measure the normalized distance between thumb tip (4) and index tip (8).

If the ratio falls below a threshold (default 0.35), it counts as a “pinch.”

Board mapping: The pointer’s (x, y) is mapped to one of the 9 board cells.

AI: A classic minimax with alpha–beta pruning plays O (and can’t be beaten).

If multiple best moves are equal, the AI picks one at random for variety.

🔧 Configuration (edit in mediapipe_tictactoe.py)

Pinch sensitivity

pinch_threshold = 0.35  # try 0.28–0.42 depending on your camera/lighting


AI first

# In TicTacToe.reset():
self.turn = -1  # let AI start


Tracking speed/quality (lower complexity = faster, but less robust)

with mp_hands.Hands(
    model_complexity=1,           # 0=faster, 1=default, 2=highest quality
    min_detection_confidence=0.6,
    min_tracking_confidence=0.5,
    max_num_hands=1
) as hands:


Resolution
The app auto-detects the camera’s real size on the first frame and resizes the board accordingly.
(It also refits if the camera changes resolution mid-run.)

🗂️ Project Structure
mediapipe-tictactoe/
├─ mediapipe_tictactoe.py    # main script
└─ README.md


🧰 Troubleshooting

Board is cropped / some cells off-screen
Fixed by auto-fitting to the actual camera frame. If your webcam is low-res, try:

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)


(The code still uses the actual frame size for drawing.)

Pinch triggers too easily or not at all
Adjust pinch_threshold (0.28–0.42). Improve lighting and keep the hand within frame.

Low FPS
Set model_complexity=0. Close other apps using the camera. Reduce requested resolution.

No camera
Ensure no other app is using the webcam. Try a different camera index: cv2.VideoCapture(1).

🔒 Privacy

All processing runs locally on your machine. No images are uploaded anywhere.



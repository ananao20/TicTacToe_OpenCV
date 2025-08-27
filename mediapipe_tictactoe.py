import cv2
import mediapipe as mp
import numpy as np
import time
import math
import random

# -----------------------------
# Tic-Tac-Toe game (AI = minimax)
# -----------------------------
class TicTacToe:
    # board values: 0 empty, +1 human (X), -1 AI (O)
    def __init__(self):
        self.reset()

    def reset(self):
        self.board = [0]*9
        self.turn = +1  # human starts
        self.winner = None  # +1 human wins, -1 ai wins, 0 draw, None ongoing

    def valid_moves(self):
        return [i for i, v in enumerate(self.board) if v == 0]

    def check_winner(self):
        b = self.board
        lines = [
            (0,1,2),(3,4,5),(6,7,8), # rows
            (0,3,6),(1,4,7),(2,5,8), # cols
            (0,4,8),(2,4,6)          # diagonals
        ]
        for a,b_,c in lines:
            s = self.board[a] + self.board[b_] + self.board[c]
            if s == 3:  return +1
            if s == -3: return -1
        if all(v != 0 for v in self.board):
            return 0  # draw
        return None

    def make_move(self, idx, player):
        if self.board[idx] == 0 and self.winner is None and player == self.turn:
            self.board[idx] = player
            self.winner = self.check_winner()
            self.turn = -self.turn
            return True
        return False

    # Minimax with alpha-beta pruning
    def best_move(self):
        assert self.turn == -1 and self.winner is None  # AI's turn
        def minimax(board, player, alpha, beta):
            # terminal?
            lines = [
                (0,1,2),(3,4,5),(6,7,8),
                (0,3,6),(1,4,7),(2,5,8),
                (0,4,8),(2,4,6)
            ]
            for a,b,c in lines:
                s = board[a] + board[b] + board[c]
                if s == 3:  return (+1, None)
                if s == -3: return (-1, None)
            if all(v != 0 for v in board):
                return (0, None)  # draw

            if player == -1:  # AI minimizing human (+1) score
                best = (math.inf, None)
                for i in range(9):
                    if board[i] == 0:
                        board[i] = -1
                        score, _ = minimax(board, +1, alpha, beta)
                        board[i] = 0
                        if score < best[0]:
                            best = (score, i)
                        beta = min(beta, score)
                        if beta <= alpha:
                            break
                return best
            else:  # human (+1) maximizing
                best = (-math.inf, None)
                for i in range(9):
                    if board[i] == 0:
                        board[i] = +1
                        score, _ = minimax(board, -1, alpha, beta)
                        board[i] = 0
                        if score > best[0]:
                            best = (score, i)
                        alpha = max(alpha, score)
                        if beta <= alpha:
                            break
                return best

        # Small randomness if many equal-best moves (keeps it lively)
        scores = []
        alpha, beta = -math.inf, math.inf
        best_score = math.inf
        best_indices = []
        for i in range(9):
            if self.board[i] == 0:
                self.board[i] = -1
                score, _ = minimax(self.board, +1, alpha, beta)
                self.board[i] = 0
                scores.append((score, i))
                if score < best_score:
                    best_score = score
                    best_indices = [i]
                elif score == best_score:
                    best_indices.append(i)
        return random.choice(best_indices) if best_indices else None


# -----------------------------
# Visuals & interaction helpers
# -----------------------------
class BoardView:
    def __init__(self, W=960, H=720):
        self.W = W
        self.H = H
        # Board rectangle with margins (nice big target area)
        margin_x = int(0.15 * W)
        margin_y = int(0.12 * H)
        size = min(W - 2*margin_x, H - 2*margin_y)
        self.x0 = (W - size)//2
        self.y0 = (H - size)//2
        self.size = size
        self.cell = size // 3

    def cell_rect(self, idx):
        r = idx // 3
        c = idx % 3
        x1 = self.x0 + c * self.cell
        y1 = self.y0 + r * self.cell
        x2 = x1 + self.cell
        y2 = y1 + self.cell
        return (x1, y1, x2, y2)

    def point_to_cell(self, x, y):
        if x < self.x0 or x >= self.x0 + self.size or y < self.y0 or y >= self.y0 + self.size:
            return None
        c = int((x - self.x0) // self.cell)
        r = int((y - self.y0) // self.cell)
        idx = r*3 + c
        if 0 <= idx < 9:
            return idx
        return None

    def draw(self, frame, game: TicTacToe, hover_idx=None):
        # grid
        for i in range(1, 3):
            # vertical
            x = self.x0 + i*self.cell
            cv2.line(frame, (x, self.y0), (x, self.y0 + self.size), (255,255,255), 2)
            # horizontal
            y = self.y0 + i*self.cell
            cv2.line(frame, (self.x0, y), (self.x0 + self.size, y), (255,255,255), 2)

        # marks
        for i, v in enumerate(game.board):
            x1, y1, x2, y2 = self.cell_rect(i)
            cx = (x1 + x2)//2
            cy = (y1 + y2)//2
            r = int(0.33 * self.cell)
            if v == +1:  # X
                off = int(r * 0.75)
                cv2.line(frame, (cx-off, cy-off), (cx+off, cy+off), (0,255,0), 3)
                cv2.line(frame, (cx+off, cy-off), (cx-off, cy+off), (0,255,0), 3)
            elif v == -1:  # O
                cv2.circle(frame, (cx, cy), r, (0,128,255), 3)

        # hover highlight
        if hover_idx is not None and game.board[hover_idx] == 0 and game.winner is None and game.turn == +1:
            x1, y1, x2, y2 = self.cell_rect(hover_idx)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (200, 200, 200), 2)

        # status text
        status = ""
        if game.winner is None:
            status = "Your turn: pinch to place X" if game.turn == +1 else "AI is thinking..."
        else:
            if game.winner == +1: status = "You win! Press R to restart."
            elif game.winner == -1: status = "AI wins! Press R to restart."
            else: status = "Draw! Press R to restart."

        cv2.rectangle(frame, (0,0), (self.W, 40), (0,0,0), -1)
        cv2.putText(frame, status, (20, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)


# -----------------------------
# MediaPipe hand utilities
# -----------------------------
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

def landmark_to_px(lm, width, height):
    return int(lm.x * width), int(lm.y * height)

def pinch_ratio(landmarks, w, h):
    # thumb tip (4) & index tip (8)
    x4,y4 = landmark_to_px(landmarks[4], w, h)
    x8,y8 = landmark_to_px(landmarks[8], w, h)
    dist = math.hypot(x4-x8, y4-y8)

    # hand scale proxy: distance between index MCP(5) and wrist(0)
    x5,y5 = landmark_to_px(landmarks[5], w, h)
    x0,y0 = landmark_to_px(landmarks[0], w, h)
    scale = max(math.hypot(x5-x0, y5-y0), 1.0)
    return dist/scale, (x8, y8)  # normalized pinch distance & index tip px


# -----------------------------
# Main loop
# -----------------------------
def main():
    # Ask nicely for 960x720, but don't assume we'll get it
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    ok, frame = cap.read()
    if not ok:
        print("Camera not available"); return

    frame = cv2.flip(frame, 1)
    H, W = frame.shape[:2]           # <— actual camera size
    board = BoardView(W, H)          # <— build board from real size
    game = TicTacToe()

    # Nice: resizable window sized to the real frame
    win_name = "MediaPipe Tic-Tac-Toe (Pinch to place X, R to reset, Q to quit)"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win_name, W, H)

    pinch_threshold = 0.35
    was_pinch = False
    last_action_time = 0.0
    action_cooldown = 0.5

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        model_complexity=1,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.5
    ) as hands:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)

            # If the camera ever changes resolution mid-run, re-fit the board
            h, w = frame.shape[:2]
            if (w, h) != (W, H):
                W, H = w, h
                board = BoardView(W, H)
                cv2.resizeWindow(win_name, W, H)

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = hands.process(rgb)

            hover_idx = None
            now = time.time()

            if game.winner is None and game.turn == -1:
                if now - last_action_time > 0.2:
                    mv = game.best_move()
                    if mv is not None:
                        game.make_move(mv, -1)
                        last_action_time = now

            if res.multi_hand_landmarks:
                hand_landmarks = res.multi_hand_landmarks[0]
                mp_drawing.draw_landmarks(
                    frame, hand_landmarks, mp_hands.HAND_CONNECTIONS,
                    mp_drawing.DrawingSpec(color=(120,120,255), thickness=2, circle_radius=2),
                    mp_drawing.DrawingSpec(color=(80,80,200), thickness=2)
                )

                ratio, (ix, iy) = pinch_ratio(hand_landmarks.landmark, W, H)
                cv2.circle(frame, (ix, iy), 6, (255,255,255), -1)
                hover_idx = board.point_to_cell(ix, iy)

                is_pinch = ratio < pinch_threshold
                if is_pinch and not was_pinch and (now - last_action_time) > action_cooldown:
                    if hover_idx is not None and game.winner is None and game.turn == +1:
                        if game.make_move(hover_idx, +1):
                            last_action_time = now
                was_pinch = is_pinch
            else:
                was_pinch = False

            board.draw(frame, game, hover_idx)

            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord('q')): break
            if key in (ord('r'), ord('R')):
                game.reset()
                last_action_time = time.time()
                was_pinch = False

            cv2.imshow(win_name, frame)

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
import cv2
from collections.abc import Iterable, Mapping
from typing import Any, Literal
from camera import CameraStream
from media_pipe_hands import HandShapeDetector
from nash_equilibrium import determine_winner, recommend_pair, recommend_move

UNTIL_WINNER = True
SHOW_ADVICE = True  # Bottom-player advice only; A toggles overlay.
VALID = {"rock", "paper", "scissors"}


def valid_hands(team: Iterable[Mapping[str, Any]]) -> list[str]:
    hands = []
    for hand in team:
        gesture = str(hand.get("gesture", "")).strip().casefold()
        if gesture in VALID:
            hands.append(gesture)
    return hands


def format_probs(probabilities: Mapping[str, float]) -> str:
    return ", ".join(f"{move}: {p:.0%}" for move, p in probabilities.items())


def draw_overlay_lines(frame, lines, x=12, y_start=28, line_height=28, scale=0.6):
    font = cv2.FONT_HERSHEY_SIMPLEX
    pad_x, pad_y = 6, 4

    # Draw a dark semi-transparent panel behind the text block so letters stay legible
    # regardless of background or hand landmarks behind them.
    if lines:
        max_w = 0
        for text, _ in lines:
            (tw, th), _ = cv2.getTextSize(text, font, scale, 1)
            if tw > max_w:
                max_w = tw
        box_left = max(0, x - pad_x)
        box_top = max(0, y_start - int(round(20 * scale)) - pad_y)
        box_right = min(frame.shape[1], x + max_w + pad_x)
        box_bottom = min(frame.shape[0], y_start + (len(lines) - 1) * line_height + pad_y + 4)

        overlay = frame.copy()
        cv2.rectangle(overlay, (box_left, box_top), (box_right, box_bottom), (15, 15, 15), -1)
        cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

    for i, (line, color) in enumerate(lines):
        y = y_start + i * line_height
        cv2.putText(frame, line, (x, y), font, scale, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(frame, line, (x, y), font, scale, color, 1, cv2.LINE_AA)


class HumanMatch:
    def __init__(self):
        self.stage: Literal["reveal", "eliminate", "result"] = "reveal"
        self.bottom_pair: tuple[str, ...] | None = None
        self.top_pair: tuple[str, ...] | None = None
        self.bottom_advice: dict[str, float] | None = None
        self.recommended_move: str | None = None
        self.outcome: Literal["player", "opponent", "tie"] | None = None
        self.recommended_pair: tuple[str, ...] = ()
        self.message = ""
        self.reset()

    def reset(self):
        self.stage = "reveal"
        self.bottom_pair = self.top_pair = None
        self.bottom_advice = None
        self.recommended_move = None
        self.outcome = None
        self.recommended_pair = tuple(str(move) for move in recommend_pair(UNTIL_WINNER))
        self.message = "Show 2 hands each; SPACE to lock."

    def confirm(self, bottom, top, bottom_count, top_count):
        if self.stage == "result":
            if self.outcome == "tie" and UNTIL_WINNER:
                self.reset()
            return
        if self.stage == "reveal":
            if not (len(bottom) == len(top) == bottom_count == top_count == 2):
                self.message = "Need exactly 2 valid hands per player."
                return
            self.bottom_pair, self.top_pair = tuple(bottom), tuple(top)
            self.recommended_move, self.bottom_advice = recommend_move(
                self.bottom_pair, self.top_pair, UNTIL_WINNER
            )
            print(f"Bottom recommendation: keep {self.recommended_move}")
            if self.bottom_advice is not None:
                print(f"Bottom strategy: {format_probs(self.bottom_advice)}")
            self.stage = "eliminate"
            self.message = "Remove one hand each; SPACE to lock."
            return
        if not (len(bottom) == len(top) == bottom_count == top_count == 1):
            self.message = "Need exactly 1 valid hand per player."
            return
        if (self.bottom_pair is None or self.top_pair is None
                or bottom[0] not in self.bottom_pair
                or top[0] not in self.top_pair):
            self.message = "Keep an original gesture; do not change it."
            return
        self.outcome = determine_winner(bottom[0], top[0])
        self.stage = "result"
        label = {"player": "BOTTOM PLAYER WINS", "opponent": "TOP PLAYER WINS", "tie": "TIE"}[self.outcome]
        self.message = f"{label}! ({bottom[0]} vs {top[0]})"
        print(self.message)
        advice = self.bottom_advice
        if advice is not None:
            print(f"Bottom strategy: {format_probs(advice)}")


def main():
    cam = CameraStream(camera_index=0)
    detector = HandShapeDetector(model_path="hand_landmarker.task", num_hands=4)
    match = HumanMatch()
    show_advice = SHOW_ADVICE
    window_name = "RPS-1: Human vs Human"
    try:
        cam.start()
        print("SPACE confirms hands; A toggles advice; R resets; Q exits.")
        while True:
            success, frame = cam.get_frame(mirror=True)
            if not success or frame is None:
                if cv2.waitKey(30) & 0xFF == ord("q"):
                    break
                continue
            annotated_frame, detections = detector.detect_hands(frame)
            top_team, bottom_team = detector.assign_teams(annotated_frame, detections)
            bottom, top = valid_hands(bottom_team), valid_hands(top_team)
            outcome_colors = {
                "player": (0, 255, 0),
                "opponent": (0, 100, 255),
                "tie": (0, 255, 255),
            }
            color = outcome_colors.get(match.outcome, (255, 255, 255)) if match.outcome is not None else (255, 255, 255)
            lines = [
                (f"Top: {', '.join(top)}", (0, 255, 0)),
                (match.message, color),
                (f"Bottom: {', '.join(bottom)}", (0, 255, 0)),
            ]
            if match.bottom_pair is not None and match.top_pair is not None:
                lines.append((f"Locked: bottom {', '.join(match.bottom_pair)} / top {', '.join(match.top_pair)}", (255, 255, 255)))
            if show_advice and match.stage == "reveal":
                lines.append((f"BOTTOM: show {' + '.join(match.recommended_pair)}", (255, 255, 0)))
            if match.bottom_advice and (show_advice or match.stage == "result"):
                advice = match.bottom_advice
                recommended_move = match.recommended_move.upper() if match.recommended_move is not None else "UNKNOWN"
                lines.append((f"BOTTOM: keep {recommended_move}", (255, 255, 0)))
                lines.append((f"Bottom strategy: {format_probs(advice)}", (255, 255, 255)))
            if match.stage == "result":
                lines.append(("SPACE: next round" if match.outcome == "tie" and UNTIL_WINNER else "R: new match", (255, 255, 255)))

            frame_out = annotated_frame.copy()
            draw_overlay_lines(frame_out, lines)
            cv2.imshow(window_name, frame_out)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("r"):
                match.reset()
            elif key == ord("a"):
                show_advice = not show_advice
            elif key == 32:
                match.confirm(bottom, top, len(bottom_team), len(top_team))
    finally:
        detector.close()
        cam.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()